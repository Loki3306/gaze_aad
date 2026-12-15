"""Stateful, strictly causal incremental Tobii IMU streaming preprocessor for Stage 3.6.

Ingests raw recorded IMU packets (`['t', 'ax', 'ay', 'az', 'gx', 'gy', 'gz']` at ~120.6 Hz)
chronologically and produces trial-continuous 64 Hz causal slow orientation (`9` channels:
`SLOW_V2_CHANNELS`) and fast motion (`12` channels: `FAST_V2_CHANNELS`) ring buffers matching
`src.data.imu_sequence_builder.build_trial_causal_imu_sequences` + Stage 3.6 `compute_world_yaw`.

Key real-time & scientific guarantees:
1. Live raw-packet hygiene: filters interleaved all-NaN Tobii placeholder rows and non-finite
   values per packet, mergesorts within-packet timestamps, deduplicates identical timestamps,
   and detects/logs backward timestamps or large inter-sample gaps without silent interpolation.
2. Trial-continuous state: quiet-only gyroscope bias initialization (`||g|| <= 6.0 deg/s`,
   `min_init_samples = 12`, robust median), dual-gate online EWMA bias tracking (`alpha = 0.005`),
   relative yaw integration, stateful 2nd-order 1.0 Hz gravity Butterworth LP (`sosfilt` with
   persistent `zi`), stateful 2nd-order 20.0 Hz anti-alias LP (`sosfilt` with persistent `zi`),
   sample-interleaved causal zero-order hold (ZOH) resampling onto `t_grid = k / 64.0`, and
   gravity-projected world-vertical yaw integration are NEVER reset at overlapping 5 s hops.
3. Strict causality: output at 64 Hz sample `k` (`t = k / 64.0 s`) never reads any IMU sample
   with `t_rel > k / 64.0 s`. Pre-anchor warmup samples (`t_rel < 0.0 s`) are already in the
   past before `k = 0` (`t = 0.0 s`) and estimate `fs_src` causally before post-anchor emission.
4. Exact missing-sensor fallback: when IMU is absent (e.g. `S02/eval_077`, `S02/eval_078`, or
   live sensor disconnect) or `sample_valid_frac < 0.5`, `read_window` emits exact float32 zero
   tensors `(640, 9)` and `(640, 12)` with `has_imu = False`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, sosfilt_zi

from src.data.imu_sequence_builder import (
    ACC_SCALE_MPS2,
    FAST_CHANNELS,
    GYRO_SCALE_DPS,
    HOP_SAMPLES_64HZ,
    SLOW_CHANNELS,
    TARGET_FS,
    WINDOW_SAMPLES_64HZ,
)
from src.deployment.streaming_runtime import RingBuffer2D, StreamTimestampError
from src.preprocessing.imu_preprocessing import IMU_COLS

SLOW_V2_CHANNELS: tuple[str, ...] = (*SLOW_CHANNELS, "world_yaw_rad")
FAST_V2_CHANNELS: tuple[str, ...] = (*FAST_CHANNELS, "omega_up_s", "cum_abs_yaw_s")

NOMINAL_TOBII_IMU_FS_HZ = 120.612


# Sensor -> VQF body frame. Assumption (documented, configurable): the Tobii IMU "up" axis is sensor +y
# (yaw is integrated about gyro y above) and the accelerometer reads +up at rest. Cyclic permutation
# (x_b, y_b, z_b) = (z, x, y) is right-handed (det = +1) and maps sensor +y to body +z (up).
TOBII_SENSOR_TO_BODY = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
GRAVITY_MPS2_VQF = 9.80665


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def _rotvec_to_q(v: np.ndarray) -> np.ndarray:
    ang = float(np.linalg.norm(v))
    if ang < 1e-12:
        return np.array([1.0, 0.5 * v[0], 0.5 * v[1], 0.5 * v[2]]) / np.sqrt(1.0 + 0.25 * ang * ang)
    ax = v / ang
    return np.concatenate(([np.cos(0.5 * ang)], np.sin(0.5 * ang) * ax))


def _q_to_R(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _q_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimal rotation quaternion taking unit vector a onto unit vector b."""
    c = np.cross(a, b)
    d = float(np.dot(a, b))
    if d < -1.0 + 1e-9:
        perp = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(perp) < 1e-6:
            perp = np.cross(a, [0.0, 1.0, 0.0])
        perp /= np.linalg.norm(perp)
        return np.concatenate(([0.0], perp))
    q = np.concatenate(([1.0 + d], c))
    return q / np.linalg.norm(q)


class CausalVQF6D:
    """Strictly causal 6D (gyro + accelerometer) orientation filter, VQF-style.

    * Strapdown quaternion integration of bias-corrected gyro (body -> world, world z = up).
    * Accelerometer inclination correction: the specific force is rotated into the world frame,
      low-passed there (`tau_acc_sec`), and the residual tilt is removed by a rotation about a
      *horizontal* world axis only, so yaw is never altered by the accelerometer.
      Motion gate: the LP is frozen whenever ``| |a| - g | > acc_norm_gate_mps2``.
    * Online gyro bias: updated only during detected rest (low gyro scatter, |a| ~ g, small
      acceleration change) with a clip on |bias| change (`bias_clip_dps`).
    * Relative yaw: heading increments (world-vertical component of angular velocity) are
      accumulated; `relative_yaw_rad(horizon_sec<=10)` returns the heading change over the last
      <= 10 s.

    NO MAGNETOMETER: absolute/world heading is unobservable. Yaw is only a *short-horizon relative*
    quantity (gyro-integrated, drifts with residual bias); it must never be used as compass heading.
    """

    MAX_YAW_HORIZON_SEC = 10.0

    def __init__(
        self,
        *,
        tau_acc_sec: float = 1.5,
        acc_norm_gate_mps2: float = 1.0,
        rest_gyro_dev_dps: float = 1.0,
        rest_acc_dev_mps2: float = 0.5,
        rest_min_sec: float = 1.0,
        bias_tau_sec: float = 5.0,
        bias_clip_dps: float = 4.0,
        sensor_to_body: np.ndarray = TOBII_SENSOR_TO_BODY,
        max_dt_sec: float = 0.1,
        bias_motion_tau_sec: float = 6.0,
    ) -> None:
        self.tau_acc = float(tau_acc_sec)
        self.bias_motion_tau = float(bias_motion_tau_sec)
        self.acc_gate = float(acc_norm_gate_mps2)
        self.rest_gyro_dev = float(rest_gyro_dev_dps)
        self.rest_acc_dev = float(rest_acc_dev_mps2)
        self.rest_min = float(rest_min_sec)
        self.bias_tau = float(bias_tau_sec)
        self.bias_clip = float(bias_clip_dps)
        self.S = np.asarray(sensor_to_body, dtype=np.float64)
        self.max_dt = float(max_dt_sec)
        self.reset()

    def reset(self) -> None:
        self.q = np.array([1.0, 0.0, 0.0, 0.0])
        self.bias_dps = np.zeros(3)  # body frame
        self._t_prev: float | None = None
        self._acc_lp_w = np.array([0.0, 0.0, GRAVITY_MPS2_VQF])
        self._gyro_lp = np.zeros(3)
        self._acc_lp_fast = np.zeros(3)
        self._rest_time = 0.0
        self._yaw_cum = 0.0
        self._yaw_hist: list[tuple[float, float]] = []
        self.n_updates = 0
        self.n_acc_gated = 0

    def update(self, t: float, acc_sensor: np.ndarray, gyro_dps_sensor: np.ndarray) -> None:
        a = self.S @ np.asarray(acc_sensor, dtype=np.float64)
        g = self.S @ np.asarray(gyro_dps_sensor, dtype=np.float64)
        anorm = float(np.linalg.norm(a))
        if self._t_prev is None:
            if anorm > 1e-6:
                self.q = _q_between(a / anorm, np.array([0.0, 0.0, 1.0]))  # tilt only, yaw := 0
                self._acc_lp_w = _q_to_R(self.q) @ a
            self._gyro_lp = g.copy()
            self._acc_lp_fast = a.copy()
            self._t_prev = float(t)
            self._yaw_hist.append((float(t), 0.0))
            self.n_updates += 1
            return
        dt = float(np.clip(t - self._t_prev, 0.0, self.max_dt))
        self._t_prev = float(t)
        if dt <= 0.0:
            return

        # ---- rest detection & bias (uses only current/past samples) ----
        k_fast = dt / (0.5 + dt)
        self._gyro_lp += k_fast * (g - self._gyro_lp)
        self._acc_lp_fast += k_fast * (a - self._acc_lp_fast)
        at_rest = (
            float(np.linalg.norm(g - self._gyro_lp)) < self.rest_gyro_dev
            and float(np.linalg.norm(a - self._acc_lp_fast)) < self.rest_acc_dev
            and abs(anorm - GRAVITY_MPS2_VQF) < self.acc_gate
            and float(np.linalg.norm(self._gyro_lp - self.bias_dps)) < self.bias_clip
        )
        self._rest_time = self._rest_time + dt if at_rest else 0.0
        if self._rest_time >= self.rest_min:
            self.bias_dps += (dt / (self.bias_tau + dt)) * (self._gyro_lp - self.bias_dps)

        # ---- strapdown ----
        w = np.radians(g - self.bias_dps)
        self.q = _qmul(self.q, _rotvec_to_q(w * dt))
        self.q /= np.linalg.norm(self.q)
        R = _q_to_R(self.q)
        self._yaw_cum += float((R @ w)[2]) * dt
        self._yaw_hist.append((float(t), self._yaw_cum))
        while self._yaw_hist and self._yaw_hist[0][0] < t - self.MAX_YAW_HORIZON_SEC - 1.0:
            self._yaw_hist.pop(0)

        # ---- motion-gated inclination correction ----
        a_w = R @ a
        if abs(anorm - GRAVITY_MPS2_VQF) <= self.acc_gate:
            kk = dt / (self.tau_acc + dt)
            self._acc_lp_w += kk * (a_w - self._acc_lp_w)
            n = float(np.linalg.norm(self._acc_lp_w))
            up_est = self._acc_lp_w / n
            axis = np.cross(up_est, [0.0, 0.0, 1.0])  # horizontal by construction
            s = float(np.linalg.norm(axis))
            if s > 1e-9:
                angle = float(np.arctan2(s, up_est[2]))
                rv = axis / s * (angle * kk)
                dq = _rotvec_to_q(rv)
                self.q = _qmul(dq, self.q)
                self.q /= np.linalg.norm(self.q)
                self._acc_lp_w = _q_to_R(dq) @ self._acc_lp_w
                # In-motion bias observability (horizontal axes only, PI integral term):
                # steady-state tilt correction rate rv/dt tracks -R(b_true - b_est)_h.
                if self.bias_motion_tau > 0.0:
                    self.bias_dps -= (dt / self.bias_motion_tau) * np.degrees(R.T @ (rv / dt))
                    bn = float(np.linalg.norm(self.bias_dps))
                    if bn > self.bias_clip:
                        self.bias_dps *= self.bias_clip / bn
        else:
            self.n_acc_gated += 1
        self.n_updates += 1

    # ---- outputs ----
    def rotation_body_to_world(self) -> np.ndarray:
        return _q_to_R(self.q)

    def up_in_body(self) -> np.ndarray:
        """Unit world-up expressed in VQF body frame."""
        return _q_to_R(self.q).T @ np.array([0.0, 0.0, 1.0])

    def tilt_deg(self) -> tuple[float, float]:
        """(roll, pitch) in degrees from the up vector (body x forward, y left, z up)."""
        u = self.up_in_body()
        return float(np.degrees(np.arctan2(u[1], u[2]))), float(np.degrees(np.arcsin(np.clip(-u[0], -1, 1))))

    def relative_yaw_rad(self, horizon_sec: float = 10.0) -> float:
        """Heading change over the last `horizon_sec` (<= 10 s). NOT a world heading (no magnetometer)."""
        h = min(float(horizon_sec), self.MAX_YAW_HORIZON_SEC)
        if not self._yaw_hist:
            return 0.0
        t_now, y_now = self._yaw_hist[-1]
        y_ref = self._yaw_hist[0][1]
        for tt, yy in self._yaw_hist:
            if tt >= t_now - h:
                y_ref = yy
                break
        return float(y_now - y_ref)

class StatefulCausalIMUPreprocessor:
    """Incremental packet-by-packet causal IMU preprocessor producing `slow_v2 (9ch)` & `fast_v2 (12ch)`."""

    def __init__(
        self,
        *,
        fs_out: float = TARGET_FS,
        ring_capacity_sec: float = 35.0,
        gravity_lp_hz: float = 1.0,
        antialias_lp_hz: float = 20.0,
        warmup_sec: float = 0.5,
        stationary_dps: float = 2.0,
        quiet_init_dps: float = 6.0,
        min_init_samples: int = 12,
        bias_alpha: float = 0.005,
        nominal_fs_in_hz: float = NOMINAL_TOBII_IMU_FS_HZ,
        max_gap_sec: float = 0.500,
        out_of_order_tol_sec: float = 1e-6,
        out_of_order_policy: str = "drop_late",
        gap_policy: str = "record",
        max_zoh_hold_sec: float | None = None,
        enable_vqf: bool = True,
    ) -> None:
        if out_of_order_policy not in ("drop_late", "raise"):
            raise ValueError(f"Unsupported IMU out_of_order_policy '{out_of_order_policy}'")
        if gap_policy not in ("record", "raise"):
            raise ValueError(f"Unsupported IMU gap_policy '{gap_policy}'")

        self.fs_out = float(fs_out)
        self.dt_out = 1.0 / self.fs_out
        self.gravity_lp_hz = float(gravity_lp_hz)
        self.antialias_lp_hz = float(antialias_lp_hz)
        self.warmup_sec = float(warmup_sec)
        self.stationary_dps = float(stationary_dps)
        self.quiet_init_dps = float(quiet_init_dps)
        self.min_init_samples = int(min_init_samples)
        self.bias_alpha = float(bias_alpha)
        self.nominal_fs_in_hz = float(nominal_fs_in_hz)
        self.max_gap_sec = float(max_gap_sec)
        self.out_of_order_tol_sec = float(out_of_order_tol_sec)
        self.out_of_order_policy = out_of_order_policy
        self.gap_policy = gap_policy
        self.max_zoh_hold_sec = float(max_zoh_hold_sec) if max_zoh_hold_sec is not None else None
        self.vqf: CausalVQF6D | None = CausalVQF6D() if enable_vqf else None
        self._max_init_buf = max(self.min_init_samples, int(round(max(0.1, self.warmup_sec) * 125.0)))

        cap_64 = max(WINDOW_SAMPLES_64HZ * 2, int(round(float(ring_capacity_sec) * self.fs_out)))
        self.slow_ring = RingBuffer2D(capacity=cap_64, n_channels=len(SLOW_V2_CHANNELS), dtype=np.float32)
        self.fast_ring = RingBuffer2D(capacity=cap_64, n_channels=len(FAST_V2_CHANNELS), dtype=np.float32)

        # Session & signal states initialized in reset()
        self.anchor_unix: float | None = None
        self.tobii_recording_start_unix: float | None = None
        self._fallback_t0_raw: float | None = None

        self._warmup_staging_t: list[float] = []
        self._warmup_staging_acc: list[np.ndarray] = []
        self._warmup_staging_gyro: list[np.ndarray] = []
        self._filters_initialized = False
        self.latched_fs_src_hz: float = self.nominal_fs_in_hz

        self._grav_sos: np.ndarray | None = None
        self._grav_zi_unit: np.ndarray | None = None
        self._grav_zi: np.ndarray | None = None

        self._aa_sos: np.ndarray | None = None
        self._aa_zi_unit: np.ndarray | None = None
        self._gyro_aa_zi: np.ndarray | None = None
        self._accdyn_aa_zi: np.ndarray | None = None
        self._accmag_aa_zi: np.ndarray | None = None

        self._bias = np.zeros(3, dtype=np.float64)
        self._bias_initialized = False
        self._quiet_buf: list[np.ndarray] = []
        self._yaw_deg = 0.0
        self._prev_kin_t_rel: float | None = None
        self._prev_g_corr_mag_lp: float | None = None

        # ZOH & 64 Hz world-yaw state
        self._last_t_rel: float | None = None
        self._last_accepted_t_rel: float | None = None
        self._last_slow7 = np.zeros(7, dtype=np.float64)
        self._last_fast9 = np.zeros(9, dtype=np.float64)
        self._next_k_64 = 0
        self._world_yaw_rad = 0.0
        self._cum_abs_yaw = 0.0

        # Telemetry counters & incident logs
        self.raw_rows_received = 0
        self.nan_rows_dropped = 0
        self.duplicate_rows_dropped = 0
        self.out_of_order_rows_dropped = 0
        self.valid_samples_processed = 0
        self.gap_events: list[dict[str, Any]] = []
        self.out_of_order_events: list[dict[str, Any]] = []

    def reset(
        self,
        *,
        anchor_unix: float | None = None,
        tobii_recording_start_unix: float | None = None,
    ) -> None:
        """Reset all trial-level IMU filter, bias, ZOH, and world-yaw states."""
        self.slow_ring.reset()
        self.fast_ring.reset()

        self.anchor_unix = float(anchor_unix) if anchor_unix is not None else None
        self.tobii_recording_start_unix = (
            float(tobii_recording_start_unix) if tobii_recording_start_unix is not None else None
        )
        self._fallback_t0_raw = None

        self._warmup_staging_t.clear()
        self._warmup_staging_acc.clear()
        self._warmup_staging_gyro.clear()
        self._filters_initialized = False
        self.latched_fs_src_hz = self.nominal_fs_in_hz

        self._grav_sos = None
        self._grav_zi_unit = None
        self._grav_zi = None
        self._aa_sos = None
        self._aa_zi_unit = None
        self._gyro_aa_zi = None
        self._accdyn_aa_zi = None
        self._accmag_aa_zi = None

        if self.vqf is not None:
            self.vqf.reset()
        self._bias.fill(0.0)
        self._bias_initialized = False
        self._quiet_buf.clear()
        self._yaw_deg = 0.0
        self._prev_kin_t_rel = None
        self._prev_g_corr_mag_lp = None

        self._last_t_rel = None
        self._last_accepted_t_rel = None
        self._last_slow7.fill(0.0)
        self._last_fast9.fill(0.0)
        self._next_k_64 = 0
        self._world_yaw_rad = 0.0
        self._cum_abs_yaw = 0.0

        self.raw_rows_received = 0
        self.nan_rows_dropped = 0
        self.duplicate_rows_dropped = 0
        self.out_of_order_rows_dropped = 0
        self.valid_samples_processed = 0
        self.gap_events.clear()
        self.out_of_order_events.clear()

    def _init_butterworth_filters(self, candidate_t_rels: np.ndarray, first_acc: np.ndarray) -> None:
        """Latch `fs_src` causally from observed initial samples (`t <= current_packet`) and init `sosfilt` `zi`."""
        dt_pos = np.diff(candidate_t_rels) if len(candidate_t_rels) >= 2 else np.zeros(0, dtype=np.float64)
        dt_pos = dt_pos[dt_pos > 0.0]
        if dt_pos.size >= 4:
            fs_est = float(1.0 / np.median(dt_pos))
            # Guard against pathological initial packet jitter while allowing exact Tobii crystal rate (~120.6 Hz)
            if 50.0 <= fs_est <= 400.0:
                self.latched_fs_src_hz = fs_est
            else:
                self.latched_fs_src_hz = self.nominal_fs_in_hz
        else:
            self.latched_fs_src_hz = self.nominal_fs_in_hz

        nyq = 0.5 * self.latched_fs_src_hz
        wn_grav = float(np.clip(self.gravity_lp_hz / max(nyq, 1e-6), 1e-4, 0.99))
        wn_aa = float(np.clip(self.antialias_lp_hz / max(nyq, 1e-6), 1e-4, 0.99))

        self._grav_sos = butter(2, wn_grav, btype="low", output="sos")
        self._grav_zi_unit = sosfilt_zi(self._grav_sos)
        self._grav_zi = self._grav_zi_unit[:, :, None] * first_acc[None, :]

        self._aa_sos = butter(2, wn_aa, btype="low", output="sos")
        self._aa_zi_unit = sosfilt_zi(self._aa_sos)
        self._filters_initialized = True

    def _emit_64hz_tick(self, t_g: float) -> None:
        """Emit one strictly causal 64 Hz ZOH sample at `t_g = k / 64.0` and step world-vertical yaw."""
        is_valid = False
        if self._last_t_rel is not None and self._last_t_rel <= t_g:
            if self.max_zoh_hold_sec is None or (t_g - self._last_t_rel) <= self.max_zoh_hold_sec:
                is_valid = True

        if is_valid:
            sv_flag = np.float32(1.0)
            slow8 = np.empty(8, dtype=np.float32)
            slow8[:7] = self._last_slow7.astype(np.float32)
            slow8[7] = sv_flag

            fast10 = np.empty(10, dtype=np.float32)
            fast10[:9] = self._last_fast9.astype(np.float32)
            fast10[9] = sv_flag
        else:
            slow8 = np.zeros(8, dtype=np.float32)
            fast10 = np.zeros(10, dtype=np.float32)

        # Match `compute_world_yaw` in Stage 3.6 exactly (uses float32-quantized slow8/fast10 promoted to float64)
        if slow8[7] > 0.5:
            om = float(np.sum(fast10[0:3].astype(np.float64) * slow8[0:3].astype(np.float64)))
        else:
            om = 0.0
        self._world_yaw_rad += float(np.radians(om * GYRO_SCALE_DPS) * self.dt_out)
        self._cum_abs_yaw += float(abs(om) * self.dt_out)
        ca_s = self._cum_abs_yaw * 0.2

        slow_v2 = np.empty((1, 9), dtype=np.float32)
        slow_v2[0, :8] = slow8
        slow_v2[0, 8] = np.float32(self._world_yaw_rad)

        fast_v2 = np.empty((1, 12), dtype=np.float32)
        fast_v2[0, :10] = fast10
        fast_v2[0, 10] = np.float32(om)
        fast_v2[0, 11] = np.float32(ca_s)

        self.slow_ring.append(slow_v2)
        self.fast_ring.append(fast_v2)
        self._next_k_64 += 1

    def _step_one_clean_sample(self, t_rel: float, acc_i: np.ndarray, gyro_i: np.ndarray) -> None:
        """Advance causal kinematics + IIR filters by one clean sample `(t_rel, acc_i, gyro_i)`."""
        assert self._filters_initialized
        assert self._grav_sos is not None and self._grav_zi is not None
        assert self._aa_sos is not None and self._aa_zi_unit is not None

        # Before overwriting `_last_*` with `t_rel`, emit all 64 Hz grid points strictly `< t_rel`
        while (self._next_k_64 * self.dt_out) < t_rel:
            self._emit_64hz_tick(self._next_k_64 * self.dt_out)

        # 0. Additive 6D VQF orientation (does not feed any ring channel; read via self.vqf)
        if self.vqf is not None:
            self.vqf.update(t_rel, acc_i, gyro_i)

        # 1. Causal kinematics (quiet-only median bias init + dual-gate EWMA + relative yaw integration)
        if self._prev_kin_t_rel is None:
            dt_i = 0.0
        else:
            dt_i = float(np.clip(t_rel - self._prev_kin_t_rel, 0.0, 0.1))

        g_raw_mag = float(np.linalg.norm(gyro_i))
        if not self._bias_initialized:
            if g_raw_mag <= self.quiet_init_dps:
                self._quiet_buf.append(gyro_i.copy())
                if len(self._quiet_buf) >= self.min_init_samples:
                    self._bias = np.median(
                        np.asarray(self._quiet_buf[-self._max_init_buf :], dtype=np.float64),
                        axis=0,
                    )
                    self._bias_initialized = True
        else:
            dev = float(np.linalg.norm(gyro_i - self._bias))
            if g_raw_mag <= self.quiet_init_dps and dev <= self.stationary_dps:
                self._bias = (1.0 - self.bias_alpha) * self._bias + self.bias_alpha * gyro_i

        gc = gyro_i - self._bias
        if self._prev_kin_t_rel is not None:
            self._yaw_deg += float(gc[1]) * dt_i
        self._prev_kin_t_rel = t_rel

        # 2. Stateful 1 Hz gravity separation & inclination
        acc_2d = acc_i[None, :]  # (1, 3)
        acc_grav_2d, self._grav_zi = sosfilt(self._grav_sos, acc_2d, axis=0, zi=self._grav_zi)
        acc_grav = acc_grav_2d[0]
        acc_grav_norm = max(float(np.linalg.norm(acc_grav)), 1e-6)
        grav_dir = acc_grav / acc_grav_norm
        acc_dyn_vec = acc_i - acc_grav
        acc_dyn_mag = float(np.linalg.norm(acc_dyn_vec))

        pitch_rad = float(np.arctan2(acc_grav[2], max(float(np.sqrt(acc_grav[0] ** 2 + acc_grav[1] ** 2)), 1e-6)))
        roll_rad = float(np.arctan2(acc_grav[0], max(float(acc_grav[1]), 1e-6)))
        rel_yaw_rad = float(np.radians(self._yaw_deg))
        bias_valid_f = 1.0 if self._bias_initialized else 0.0

        # 3. Stateful 20 Hz anti-alias LP on fast motion channels
        if self._gyro_aa_zi is None:
            self._gyro_aa_zi = self._aa_zi_unit[:, :, None] * gc[None, :]
            self._accdyn_aa_zi = self._aa_zi_unit[:, :, None] * acc_dyn_vec[None, :]
            self._accmag_aa_zi = self._aa_zi_unit * acc_dyn_mag

        gc_lp_2d, self._gyro_aa_zi = sosfilt(self._aa_sos, gc[None, :], axis=0, zi=self._gyro_aa_zi)
        ad_lp_2d, self._accdyn_aa_zi = sosfilt(self._aa_sos, acc_dyn_vec[None, :], axis=0, zi=self._accdyn_aa_zi)
        am_lp_1d, self._accmag_aa_zi = sosfilt(
            self._aa_sos, np.array([acc_dyn_mag], dtype=np.float64), zi=self._accmag_aa_zi
        )

        gc_lp = gc_lp_2d[0]
        ad_lp = ad_lp_2d[0]
        am_lp = float(am_lp_1d[0])
        g_corr_mag_lp = float(np.linalg.norm(gc_lp))
        if self._prev_g_corr_mag_lp is None:
            ang_rate_diff = 0.0
        else:
            ang_rate_diff = abs(g_corr_mag_lp - self._prev_g_corr_mag_lp)
        self._prev_g_corr_mag_lp = g_corr_mag_lp

        self._last_slow7[0:3] = grav_dir
        self._last_slow7[3] = pitch_rad
        self._last_slow7[4] = roll_rad
        self._last_slow7[5] = rel_yaw_rad
        self._last_slow7[6] = bias_valid_f

        self._last_fast9[0:3] = gc_lp / GYRO_SCALE_DPS
        self._last_fast9[3:6] = ad_lp / ACC_SCALE_MPS2
        self._last_fast9[6] = am_lp / ACC_SCALE_MPS2
        self._last_fast9[7] = g_corr_mag_lp / GYRO_SCALE_DPS
        self._last_fast9[8] = ang_rate_diff / GYRO_SCALE_DPS

        self._last_t_rel = t_rel
        self.valid_samples_processed += 1

    def clean_and_align_packet(
        self,
        raw_packet: np.ndarray | pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
        """Clean raw `[t, ax, ay, az, gx, gy, gz]` rows, convert to `t_rel`, sort, and validate continuity."""
        if self.anchor_unix is None:
            raise RuntimeError("StatefulCausalIMUPreprocessor.reset(anchor_unix=...) must be called before push.")

        if isinstance(raw_packet, pd.DataFrame):
            missing = [c for c in IMU_COLS if c not in raw_packet.columns]
            if missing:
                raise ValueError(f"Missing required IMU columns {missing}")
            mat = raw_packet[list(IMU_COLS)].to_numpy(dtype=np.float64)
        else:
            mat = np.asarray(raw_packet, dtype=np.float64)
            if mat.ndim == 1 and mat.size == 0:
                mat = np.zeros((0, 7), dtype=np.float64)
            if mat.ndim != 2 or mat.shape[1] != 7:
                raise ValueError(f"Expected raw IMU packet shape (N, 7), got {mat.shape}")

        n_raw = int(mat.shape[0])
        self.raw_rows_received += n_raw
        stats = {"n_raw": n_raw, "n_nan_dropped": 0, "n_dup_dropped": 0, "n_ooo_dropped": 0, "n_accepted": 0}
        if n_raw == 0:
            return (
                np.zeros(0, dtype=np.float64),
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0, 3), dtype=np.float64),
                stats,
            )

        finite_mask = np.all(np.isfinite(mat), axis=1)
        n_nan = n_raw - int(np.sum(finite_mask))
        self.nan_rows_dropped += n_nan
        stats["n_nan_dropped"] = n_nan
        mat = mat[finite_mask]
        if mat.shape[0] == 0:
            return (
                np.zeros(0, dtype=np.float64),
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0, 3), dtype=np.float64),
                stats,
            )

        # Stable mergesort by raw timestamp `t` and deduplicate identical `t` keeping first
        order = np.argsort(mat[:, 0], kind="mergesort")
        mat = mat[order]
        if mat.shape[0] > 1:
            keep = np.ones(mat.shape[0], dtype=bool)
            keep[1:] = np.diff(mat[:, 0]) > 0.0
            n_dup = int(mat.shape[0] - np.sum(keep))
            self.duplicate_rows_dropped += n_dup
            stats["n_dup_dropped"] = n_dup
            mat = mat[keep]

        t_raw = mat[:, 0]
        if self.tobii_recording_start_unix is not None:
            t_rel = (self.tobii_recording_start_unix + t_raw) - self.anchor_unix
        else:
            if self._fallback_t0_raw is None:
                self._fallback_t0_raw = float(t_raw[0])
            t_rel = t_raw - self._fallback_t0_raw

        # Keep only samples within causal warmup horizon `>= -warmup_sec`
        in_horizon = t_rel >= -self.warmup_sec
        mat = mat[in_horizon]
        t_rel = t_rel[in_horizon]
        if t_rel.size == 0:
            return (
                np.zeros(0, dtype=np.float64),
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0, 3), dtype=np.float64),
                stats,
            )

        # Cross-packet monotonicity & gap checks against `_last_accepted_t_rel`
        acc_t: list[float] = []
        acc_a: list[np.ndarray] = []
        acc_g: list[np.ndarray] = []
        for idx in range(len(t_rel)):
            tr = float(t_rel[idx])
            if self._last_accepted_t_rel is not None:
                delta = tr - self._last_accepted_t_rel
                if abs(delta) <= 1e-12:
                    self.duplicate_rows_dropped += 1
                    stats["n_dup_dropped"] += 1
                    continue
                if delta < -self.out_of_order_tol_sec:
                    ev = {
                        "stream": "imu",
                        "expected_after_rel_sec": self._last_accepted_t_rel,
                        "actual_rel_sec": tr,
                        "delta_sec": delta,
                    }
                    self.out_of_order_events.append(ev)
                    if self.out_of_order_policy == "raise":
                        raise StreamTimestampError(
                            f"Out-of-order IMU sample at t_rel={tr:.6f}s < last={self._last_accepted_t_rel:.6f}s"
                        )
                    self.out_of_order_rows_dropped += 1
                    stats["n_ooo_dropped"] += 1
                    continue
                if delta < 0.0:
                    # Within floating-point tolerance -> treat as duplicate
                    self.duplicate_rows_dropped += 1
                    stats["n_dup_dropped"] += 1
                    continue
                if delta > self.max_gap_sec:
                    gev = {
                        "stream": "imu",
                        "prev_rel_sec": self._last_accepted_t_rel,
                        "actual_rel_sec": tr,
                        "gap_sec": delta,
                    }
                    self.gap_events.append(gev)
                    if self.gap_policy == "raise":
                        raise StreamTimestampError(
                            f"Missing IMU gap of {delta * 1000.0:.2f} ms > max_gap={self.max_gap_sec * 1000.0:.2f} ms"
                        )
            self._last_accepted_t_rel = tr
            acc_t.append(tr)
            acc_a.append(mat[idx, 1:4].copy())
            acc_g.append(mat[idx, 4:7].copy())

        stats["n_accepted"] = len(acc_t)
        if not acc_t:
            return (
                np.zeros(0, dtype=np.float64),
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0, 3), dtype=np.float64),
                stats,
            )
        return (
            np.asarray(acc_t, dtype=np.float64),
            np.asarray(acc_a, dtype=np.float64),
            np.asarray(acc_g, dtype=np.float64),
            stats,
        )

    def push_cleaned_samples(
        self,
        t_rel: np.ndarray,
        acc: np.ndarray,
        gyro: np.ndarray,
        *,
        covered_until_rel_sec: float | None = None,
    ) -> int:
        """Advance stateful IMU filters, kinematics, ZOH 64 Hz grid, and world-yaw up to `covered_until_rel_sec`."""
        before_64 = self.slow_ring.total_written

        for i in range(len(t_rel)):
            tr = float(t_rel[i])
            if not self._filters_initialized:
                self._warmup_staging_t.append(tr)
                self._warmup_staging_acc.append(acc[i])
                self._warmup_staging_gyro.append(gyro[i])
                # Flush pre-anchor warmup staging as soon as we reach `t_rel >= 0.0` (before any `k=0` 64 Hz tick!)
                if tr >= 0.0:
                    st_t = np.asarray(self._warmup_staging_t, dtype=np.float64)
                    self._init_butterworth_filters(st_t, self._warmup_staging_acc[0])
                    for st_tr, st_a, st_g in zip(
                        self._warmup_staging_t, self._warmup_staging_acc, self._warmup_staging_gyro
                    ):
                        self._step_one_clean_sample(st_tr, st_a, st_g)
                    self._warmup_staging_t.clear()
                    self._warmup_staging_acc.clear()
                    self._warmup_staging_gyro.clear()
            else:
                self._step_one_clean_sample(tr, acc[i], gyro[i])

        if covered_until_rel_sec is not None:
            self.advance_clock_to(float(covered_until_rel_sec))

        return self.slow_ring.total_written - before_64

    def push_raw_packet(
        self,
        raw_packet: np.ndarray | pd.DataFrame,
        *,
        covered_until_rel_sec: float | None = None,
    ) -> tuple[int, dict[str, int]]:
        """Clean, align, and causally ingest a raw IMU packet; returns `(n_emitted_64hz, packet_stats)`."""
        t_rel, acc, gyro, stats = self.clean_and_align_packet(raw_packet)
        n_emit = self.push_cleaned_samples(t_rel, acc, gyro, covered_until_rel_sec=covered_until_rel_sec)
        return n_emit, stats

    def advance_clock_to(self, target_rel_sec: float) -> int:
        """Advance 64 Hz ZOH grid ticks up to `target_rel_sec` (e.g. when EEG+Audio reach a window milestone)."""
        before_64 = self.slow_ring.total_written
        tgt = float(target_rel_sec)
        if tgt >= 0.0 and not self._filters_initialized and self._warmup_staging_t:
            st_t = np.asarray(self._warmup_staging_t, dtype=np.float64)
            self._init_butterworth_filters(st_t, self._warmup_staging_acc[0])
            for st_tr, st_a, st_g in zip(
                self._warmup_staging_t, self._warmup_staging_acc, self._warmup_staging_gyro
            ):
                self._step_one_clean_sample(st_tr, st_a, st_g)
            self._warmup_staging_t.clear()
            self._warmup_staging_acc.clear()
            self._warmup_staging_gyro.clear()

        # Emit all 64 Hz ticks `k / 64.0 <= tgt + 1e-12` (never exceeding `k / 64.0 <= tgt`)
        while (self._next_k_64 * self.dt_out) <= tgt + 1e-12:
            self._emit_64hz_tick(self._next_k_64 * self.dt_out)
        return self.slow_ring.total_written - before_64

    def read_window(
        self,
        end_sample_64: int,
        window_len: int = WINDOW_SAMPLES_64HZ,
    ) -> dict[str, Any]:
        """Read `(640, 9)` `slow_v2` and `(640, 12)` `fast_v2` ending at `end_sample_64` with missing-sensor hygiene.

        Note: In MAESTRO trials with <10 total clean IMU samples across the trial, `load_and_clean_imu_trial`
        sets `has_imu = False`. Here, both `<10` cumulative clean samples at window readiness OR
        `sample_valid_frac < 0.5` trigger exact-zero fallback and `has_imu = False`.
        """
        end_idx = int(end_sample_64)
        wlen = int(window_len)
        target_end_sec = (end_idx - 1) * self.dt_out
        if self.slow_ring.total_written < end_idx:
            self.advance_clock_to(target_end_sec)

        raw_slow = self.slow_ring.read_window_ending_at(end_idx, wlen)  # (640, 9)
        raw_fast = self.fast_ring.read_window_ending_at(end_idx, wlen)  # (640, 12)

        sv_col = raw_slow[:, 7]
        sfrac = float(np.mean(sv_col))
        bfrac = float(np.mean(raw_slow[:, 6]))
        if self.valid_samples_processed < 10 or sfrac < 0.5:
            return {
                "slow_v2": np.zeros((wlen, len(SLOW_V2_CHANNELS)), dtype=np.float32),
                "fast_v2": np.zeros((wlen, len(FAST_V2_CHANNELS)), dtype=np.float32),
                "has_imu": False,
                "sample_valid_frac": sfrac,
                "bias_valid_frac": 0.0,
            }

        return {
            "slow_v2": raw_slow.astype(np.float32, copy=True),
            "fast_v2": raw_fast.astype(np.float32, copy=True),
            "has_imu": True,
            "sample_valid_frac": sfrac,
            "bias_valid_frac": bfrac,
        }


__all__ = [
    "CausalVQF6D",
    "FAST_V2_CHANNELS",
    "HOP_SAMPLES_64HZ",
    "NOMINAL_TOBII_IMU_FS_HZ",
    "SLOW_V2_CHANNELS",
    "StatefulCausalIMUPreprocessor",
]
