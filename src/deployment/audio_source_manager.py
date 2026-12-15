"""Dynamic audio-source registry: identity, association and lifecycle of candidate talkers.

Maintains explicit identities for every candidate audio source so downstream
selectors/controllers never rely on a fixed chair layout or on array position:

  * ``source_id``       - stable external/semantic identity (survives re-association)
  * ``track_id``        - monotonically increasing internal track number (never reused)
  * ``stream_id``       - audio stream/bus the source is currently rendered on
  * ``candidate_index`` - stable slot in the model's ``(B, K_max)`` candidate tensor
                          (lowest free slot, released when the track is DELETED)

Lifecycle: ``TENTATIVE -> CONFIRMED -> COASTING -> DELETED``.

  * TENTATIVE: new detection, needs ``confirm_hits`` associations to be confirmed;
    deleted after ``tentative_max_misses`` consecutive misses.
  * CONFIRMED: reliably tracked.
  * COASTING: confirmed track with no recent detection; its direction is propagated
    by head-motion prediction and ``doa_conf`` decays. Re-detection -> CONFIRMED.
  * DELETED: coasted longer than ``max_coast_sec``; reported once and pruned.

Association is Hungarian bipartite matching (``scipy.optimize.linear_sum_assignment``)
on angular distance between head-motion-predicted track directions and detections.

Frame convention: all directions are unit vectors in the *headset* frame
(+x right, +y up, +z forward). A world-fixed source rotates by ``-omega * dt`` in
the head frame when the head turns with angular velocity ``omega`` (rad/s, head
frame). Without a magnetometer this is only a short-horizon relative prediction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment


class TrackState(str, Enum):
    TENTATIVE = "TENTATIVE"
    CONFIRMED = "CONFIRMED"
    COASTING = "COASTING"
    DELETED = "DELETED"


@dataclass(frozen=True)
class SourceDetection:
    """One observed source (e.g. DOA estimate / stream arrival) at an update step."""

    direction: np.ndarray  # (3,) headset-frame direction (normalised internally)
    stream_id: str | None = None
    source_id: str | None = None  # optional externally-known identity
    confidence: float = 1.0


@dataclass
class SourceTrack:
    source_id: str
    track_id: int
    stream_id: str | None
    candidate_index: int
    state: TrackState
    direction: np.ndarray
    created_t: float
    last_update_t: float
    last_detect_t: float
    hits: int = 1
    misses: int = 0
    confidence: float = 1.0


@dataclass
class AudioSourceManagerConfig:
    k_max: int = 6
    confirm_hits: int = 3
    tentative_max_misses: int = 2
    max_coast_sec: float = 2.0
    max_assoc_angle_deg: float = 35.0
    stream_mismatch_penalty_deg: float = 20.0
    direction_blend: float = 0.5  # weight of new detection when updating direction
    doa_conf_decay_sec: float = 1.0  # exp decay constant of doa_conf while COASTING
    include_tentative_in_candidates: bool = False


@dataclass
class SourceUpdateReport:
    t: float
    new_source_ids: list[str] = field(default_factory=list)
    confirmed_source_ids: list[str] = field(default_factory=list)
    coasting_source_ids: list[str] = field(default_factory=list)
    deleted_source_ids: list[str] = field(default_factory=list)
    dropped_detections: int = 0  # detections discarded because all K_max slots were busy
    active_source_id: str | None = None
    active_source_disappeared: str | None = None  # id of the active source if it was just deleted


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(v))
    if not math.isfinite(n) or n < 1e-9:
        raise ValueError("direction must be a finite non-zero 3-vector")
    return v / n


def predict_direction_under_head_motion(direction: np.ndarray, omega_head: np.ndarray, dt: float) -> np.ndarray:
    """Rotate a world-fixed head-frame direction by ``-omega*dt`` (Rodrigues)."""
    d = _unit(direction)
    w = np.asarray(omega_head, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(w)) * float(dt)
    if theta < 1e-12:
        return d
    k = w / np.linalg.norm(w)
    ang = -theta
    out = d * math.cos(ang) + np.cross(k, d) * math.sin(ang) + k * float(np.dot(k, d)) * (1.0 - math.cos(ang))
    return out / np.linalg.norm(out)


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    c = float(np.clip(np.dot(_unit(a), _unit(b)), -1.0, 1.0))
    return math.degrees(math.acos(c))


class AudioSourceManager:
    """Track registry with Hungarian association and explicit lifecycle."""

    def __init__(self, config: AudioSourceManagerConfig | None = None) -> None:
        self.cfg = config or AudioSourceManagerConfig()
        self._tracks: dict[int, SourceTrack] = {}
        self._next_track_id = 0
        self._last_t: float | None = None
        self.active_source_id: str | None = None

    # ------------------------------------------------------------------ views
    @property
    def tracks(self) -> list[SourceTrack]:
        return sorted(self._tracks.values(), key=lambda tr: tr.candidate_index)

    def get_by_source_id(self, source_id: str) -> SourceTrack | None:
        for tr in self._tracks.values():
            if tr.source_id == source_id:
                return tr
        return None

    def set_active_source(self, source_id: str | None) -> None:
        if source_id is not None and self.get_by_source_id(source_id) is None:
            raise KeyError(f"unknown source_id {source_id!r}")
        self.active_source_id = source_id

    def _is_candidate(self, tr: SourceTrack) -> bool:
        if tr.state == TrackState.CONFIRMED or tr.state == TrackState.COASTING:
            return True
        return tr.state == TrackState.TENTATIVE and self.cfg.include_tentative_in_candidates

    def _doa_conf(self, tr: SourceTrack, t: float) -> float:
        if tr.state == TrackState.COASTING:
            return float(math.exp(-max(t - tr.last_detect_t, 0.0) / max(self.cfg.doa_conf_decay_sec, 1e-6)))
        return float(np.clip(tr.confidence, 0.0, 1.0))

    def candidate_arrays(self, t: float | None = None) -> dict[str, object]:
        """Model-ready arrays: ``cand_dir (K_max,3)``, ``cand_mask (K_max,)``, ``doa_conf``, ``source_ids``."""
        k = self.cfg.k_max
        t = self._last_t if t is None else t
        t = 0.0 if t is None else float(t)
        dirs = np.zeros((k, 3), dtype=np.float32)
        dirs[:, 2] = 1.0
        mask = np.zeros(k, dtype=bool)
        conf = np.zeros(k, dtype=np.float32)
        ids: list[str | None] = [None] * k
        streams: list[str | None] = [None] * k
        for tr in self._tracks.values():
            if not self._is_candidate(tr):
                continue
            i = tr.candidate_index
            dirs[i] = tr.direction
            mask[i] = True
            conf[i] = self._doa_conf(tr, t)
            ids[i] = tr.source_id
            streams[i] = tr.stream_id
        return {"cand_dir": dirs, "cand_mask": mask, "doa_conf": conf, "source_ids": ids, "stream_ids": streams}

    # ----------------------------------------------------------------- update
    def _free_slot(self) -> int | None:
        used = {tr.candidate_index for tr in self._tracks.values()}
        for i in range(self.cfg.k_max):
            if i not in used:
                return i
        return None

    def _predict(self, omega_head: np.ndarray | None, t: float) -> None:
        if self._last_t is None:
            return
        dt = max(t - self._last_t, 0.0)
        if omega_head is None or dt <= 0.0:
            return
        for tr in self._tracks.values():
            tr.direction = predict_direction_under_head_motion(tr.direction, omega_head, dt)

    def update(
        self,
        detections: Sequence[SourceDetection],
        t: float,
        *,
        omega_head: np.ndarray | None = None,
    ) -> SourceUpdateReport:
        """Advance to time ``t`` (s) with head angular velocity ``omega_head`` (rad/s, head frame)."""
        t = float(t)
        if self._last_t is not None and t < self._last_t:
            raise ValueError("time must be non-decreasing")
        cfg = self.cfg
        report = SourceUpdateReport(t=t)

        self._predict(omega_head, t)

        track_list = list(self._tracks.values())
        dets = list(detections)
        det_dirs = [_unit(d.direction) for d in dets]
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        if track_list and dets:
            big = 1e6
            cost = np.full((len(track_list), len(dets)), big, dtype=np.float64)
            for i, tr in enumerate(track_list):
                for j, d in enumerate(dets):
                    ang = angle_deg(tr.direction, det_dirs[j])
                    if d.source_id is not None and d.source_id == tr.source_id:
                        cost[i, j] = 0.5 * ang  # explicit identity match is strongly preferred
                        continue
                    if ang > cfg.max_assoc_angle_deg:
                        continue
                    pen = 0.0
                    if d.stream_id is not None and tr.stream_id is not None and d.stream_id != tr.stream_id:
                        pen = cfg.stream_mismatch_penalty_deg
                    cost[i, j] = ang + pen
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols):
                if cost[i, j] >= big:
                    continue
                matched_tracks.add(i)
                matched_dets.add(j)
                self._apply_detection(track_list[i], dets[j], det_dirs[j], t, report)

        # unmatched tracks
        for i, tr in enumerate(track_list):
            if i in matched_tracks:
                continue
            tr.misses += 1
            tr.last_update_t = t
            if tr.state == TrackState.TENTATIVE:
                if tr.misses > cfg.tentative_max_misses:
                    tr.state = TrackState.DELETED
            elif tr.state == TrackState.CONFIRMED:
                tr.state = TrackState.COASTING
            if tr.state == TrackState.COASTING and (t - tr.last_detect_t) > cfg.max_coast_sec:
                tr.state = TrackState.DELETED

        # unmatched detections -> new tentative tracks
        for j, d in enumerate(dets):
            if j in matched_dets:
                continue
            slot = self._free_slot()
            if slot is None:
                report.dropped_detections += 1
                continue
            tid = self._next_track_id
            self._next_track_id += 1
            sid = d.source_id if d.source_id is not None else f"src_{tid}"
            if any(tr.source_id == sid for tr in self._tracks.values()):
                sid = f"{sid}#{tid}"
            tr = SourceTrack(
                source_id=sid, track_id=tid, stream_id=d.stream_id, candidate_index=slot,
                state=TrackState.TENTATIVE, direction=det_dirs[j].copy(), created_t=t,
                last_update_t=t, last_detect_t=t, confidence=float(d.confidence),
            )
            if cfg.confirm_hits <= 1:
                tr.state = TrackState.CONFIRMED
                report.confirmed_source_ids.append(sid)
            self._tracks[tid] = tr
            report.new_source_ids.append(sid)

        # stale pruning + disappearance reporting
        for tid in [k for k, v in self._tracks.items() if v.state == TrackState.DELETED]:
            tr = self._tracks.pop(tid)
            report.deleted_source_ids.append(tr.source_id)
            if self.active_source_id == tr.source_id:
                report.active_source_disappeared = tr.source_id
                self.active_source_id = None
        report.coasting_source_ids = [tr.source_id for tr in self.tracks if tr.state == TrackState.COASTING]
        report.active_source_id = self.active_source_id
        self._last_t = t
        return report

    def _apply_detection(
        self, tr: SourceTrack, det: SourceDetection, d_unit: np.ndarray, t: float, report: SourceUpdateReport
    ) -> None:
        b = float(self.cfg.direction_blend)
        mixed = (1.0 - b) * tr.direction + b * d_unit
        n = float(np.linalg.norm(mixed))
        tr.direction = mixed / n if n > 1e-9 else d_unit
        tr.hits += 1
        tr.misses = 0
        tr.last_update_t = t
        tr.last_detect_t = t
        tr.confidence = float(det.confidence)
        if det.stream_id is not None:
            tr.stream_id = det.stream_id
        if tr.state == TrackState.COASTING:
            tr.state = TrackState.CONFIRMED
        elif tr.state == TrackState.TENTATIVE and tr.hits >= self.cfg.confirm_hits:
            tr.state = TrackState.CONFIRMED
            report.confirmed_source_ids.append(tr.source_id)
