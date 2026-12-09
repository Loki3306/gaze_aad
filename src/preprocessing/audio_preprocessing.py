"""Official MAESTRO audio preprocessing, qmatch candidate bank, and audio-only probe.

Reference source of truth:
    ASPIRE-OSU/MAESTRO `scripts/dataloader.py`:
    - `extract_envelope()` (lines 241-270)
    - `quantile_match_candidates()` (lines 275-321)
    - `build_shifted_candidates()` (lines 324-365)
    - `make_candidate_bank()` (lines 368-415)
    - `load_trial()` audio slicing & two-pass RMS equalization (lines 664-699)
    - `_shape_features()` & `audio_only_probe()` (lines 1272-1327)
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt, welch
from scipy.stats import kurtosis, skew

from src.preprocessing.eeg_preprocessing import TARGET_FS, resample_signal, zscore_channels
from src.synchronization.clock_alignment import get_audio_device_start_unix
from src.synchronization.timing_parser import TrialTimingInfo

AUDIO_FS_RAW = 16_000
N_SPEAKERS = 4


def extract_envelope(
    audio: np.ndarray,
    fs_in: int = AUDIO_FS_RAW,
    target_rms: float | None = None,
    fs_out: int = TARGET_FS,
) -> np.ndarray:
    """Official speech amplitude envelope extraction (`dataloader.extract_envelope`).

    Returns shape `(T, 1)` float32.
    """
    x = audio.astype(np.float64)
    if target_rms is not None:
        current_rms = float(np.sqrt(np.mean(x ** 2))) + 1e-8
        x = x * (target_rms / current_rms)

    env = np.abs(hilbert(x)).astype(np.float32)
    sos = butter(4, 20.0 / (fs_in / 2.0), btype="low", output="sos")
    env = sosfiltfilt(sos, env).astype(np.float32)
    env = resample_signal(env, fs_in, fs_out)
    return zscore_channels(env)[:, np.newaxis]


def extract_trial_attendable_envelopes_with_mask(
    audio_files: dict[int, dict[str, Any]],
    audio_layout: dict[str, Any],
    timing: TrialTimingInfo,
    fs_out: int = TARGET_FS,
    align_mode: str = "legacy",
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Slice attendable speakers 1-4, extract 64 Hz envelopes, and return `(envelopes, valid_masks)`.

    Args:
        align_mode: 'legacy' preserves official `i0 = max(0, ...)` slicing;
            'anchor_pad' extracts envelope on recorded audio then maps onto `[anchor_unix, ...]`
            with zero-fill + `valid_mask=0` when `audio_t0 > anchor_unix`;
            'abs_time_pad' enforces unified `[anchor_unix, anchor_unix + overlap_sec]`
            time coordinates, extracting the envelope on recorded audio first (no pre-Hilbert
            zero-pad ringing or z-score shift) and tracking missing intervals in `valid_masks`.
    """
    if align_mode not in ("legacy", "anchor_pad", "abs_time_pad"):
        raise ValueError(
            f"Unknown align_mode '{align_mode}'. Expected 'legacy', 'anchor_pad', or 'abs_time_pad'."
        )

    attendable = sorted(
        [spk for spk in audio_layout["speakers"] if spk.get("attendable", True)],
        key=lambda x: int(x["speaker"]),
    )
    anchor_unix = timing.anchor_unix
    trial_end_sec = timing.overlap_sec

    raw_waveforms: list[tuple[np.ndarray, int, int, int]] = []
    for spk in attendable:
        spk_n = int(spk["speaker"])
        dev_id = spk.get("device")
        audio_t0, _ = get_audio_device_start_unix(dev_id, timing)
        ainfo = audio_files[spk_n]
        wav = ainfo["waveform"]
        sr = int(ainfo["sample_rate"])

        raw_i0 = int(round((anchor_unix - audio_t0) * sr))
        raw_i1 = int(round((anchor_unix + trial_end_sec - audio_t0) * sr))
        i0 = max(0, raw_i0)
        i1 = min(len(wav), raw_i1) if align_mode == "abs_time_pad" else raw_i1
        pad_left = max(0, -raw_i0) if align_mode in ("anchor_pad", "abs_time_pad") else 0
        pad_right = max(0, raw_i1 - len(wav)) if align_mode == "abs_time_pad" else 0
        seg = wav[i0:max(i0, i1)]
        raw_waveforms.append((seg, sr, pad_left, pad_right))

    valid_rms = [
        float(np.sqrt(np.mean(w.astype(np.float64) ** 2)))
        for w, _, _, _ in raw_waveforms
        if len(w) > 0
    ]
    trial_target_rms = float(np.mean(valid_rms)) if valid_rms else 1.0
    total_len = max(1, int(round(trial_end_sec * fs_out)))

    envs: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for w, sr, pad_left, pad_right in raw_waveforms:
        if align_mode == "legacy":
            env = extract_envelope(w, sr, target_rms=trial_target_rms, fs_out=fs_out)
            envs.append(env)
            masks.append(np.ones((len(env), 1), dtype=np.uint8))
            continue

        if len(w) == 0:
            envs.append(np.zeros((total_len, 1), dtype=np.float32))
            masks.append(np.zeros((total_len, 1), dtype=np.uint8))
            continue

        # Extract envelope strictly on recorded audio `w` so missing segments do not
        # introduce Hilbert/filter boundary transients or z-score mean/std shifts.
        env_valid = extract_envelope(w, sr, target_rms=trial_target_rms, fs_out=fs_out)
        start_idx = max(0, int(round((pad_left / float(sr)) * fs_out)))
        grid = np.zeros((total_len, 1), dtype=np.float32)
        mask = np.zeros((total_len, 1), dtype=np.uint8)
        n_copy = min(len(env_valid), max(0, total_len - start_idx))
        if n_copy > 0:
            grid[start_idx : start_idx + n_copy] = env_valid[:n_copy]
            mask[start_idx : start_idx + n_copy] = 1
        envs.append(grid)
        masks.append(mask)
    return envs, masks


def extract_trial_attendable_envelopes(
    audio_files: dict[int, dict[str, Any]],
    audio_layout: dict[str, Any],
    timing: TrialTimingInfo,
    fs_out: int = TARGET_FS,
    align_mode: str = "legacy",
) -> list[np.ndarray]:
    """Slice attendable speakers 1-4 and extract 64 Hz envelopes."""
    envs, _ = extract_trial_attendable_envelopes_with_mask(
        audio_files,
        audio_layout,
        timing,
        fs_out=fs_out,
        align_mode=align_mode,
    )
    return envs


def quantile_match_candidates(A: np.ndarray, chunk: int = 1000) -> np.ndarray:
    """Equalize candidate marginal distributions per window (`dataloader.quantile_match_candidates`).

    A: `(N, K, T)` -> `(N, K, T)` float32.
    """
    N, K, T = A.shape
    out = np.empty_like(A, dtype=np.float32)
    ar = np.arange(T)
    for s0 in range(0, N, chunk):
        a = A[s0:s0 + chunk]
        n = a.shape[0]
        order = np.argsort(a, axis=2, kind="stable")
        ranks = np.empty_like(order)
        np.put_along_axis(ranks, order, np.broadcast_to(ar, (n, K, T)), axis=2)
        ref = np.sort(a, axis=2).mean(axis=1, keepdims=True)
        matched = np.take_along_axis(np.broadcast_to(ref, (n, K, T)), ranks, axis=2)
        mu = matched.mean(axis=2, keepdims=True)
        sd = matched.std(axis=2, keepdims=True) + 1e-8
        out[s0:s0 + chunk] = ((matched - mu) / sd).astype(np.float32)
    return out


def build_shifted_candidates(
    trial_ids: np.ndarray,
    window_sec: float,
    hop_sec: float,
    n_neg: int = 2,
    seed: int = 0,
) -> tuple[np.ndarray, int]:
    """Same-talker temporal negatives (`dataloader.build_shifted_candidates`)."""
    gap = max(1, int(np.ceil(window_sec / hop_sec)))
    out = np.full((len(trial_ids), n_neg), -1, dtype=np.int64)
    rng = np.random.default_rng(seed)
    n_fallback = 0
    for t in np.unique(trial_ids):
        idx = np.where(trial_ids == t)[0]
        n = len(idx)
        for p in range(n):
            valid = [q for q in range(n) if abs(q - p) >= gap]
            rng.shuffle(valid)
            if len(valid) < n_neg:
                n_fallback += 1
                extra = [q for q in range(n) if q != p and q not in valid]
                valid = valid + list(rng.permutation(extra))
            if not valid:
                out[idx[p]] = idx[p]
                continue
            pick = (valid * n_neg)[:n_neg]
            out[idx[p]] = idx[np.asarray(pick)]
    assert (out >= 0).all(), "imposter index not assigned"
    return out, n_fallback


def make_candidate_bank(
    data: dict[str, Any],
    construction: str = "qmatch",
    window_sec: float = 30.0,
    hop_sec: float | None = None,
    n_cand: int = N_SPEAKERS,
    seed: int = 0,
) -> dict[str, Any]:
    """Assemble candidate arrays (`dataloader.make_candidate_bank`)."""
    hop_eff = hop_sec if hop_sec is not None else window_sec
    N = len(data["trial_ids"])

    if construction in ("raw", "qmatch"):
        A = np.stack([data["audio"][k][:, :, 0] for k in range(n_cand)], axis=1)
        if construction == "qmatch":
            A = quantile_match_candidates(A)
        return {
            "construction": construction,
            "A": np.ascontiguousarray(A, dtype=np.float32),
            "pos": data["att_idxs"].astype(np.int64),
            "spk_meaningful": True,
        }

    if construction in ("shifted", "shifted_qm"):
        att = np.stack([data["audio"][a][i, :, 0] for i, a in enumerate(data["att_idxs"])]).astype(np.float32)
        imp, n_fb = build_shifted_candidates(data["trial_ids"], window_sec, hop_eff, n_neg=n_cand - 1, seed=seed)
        A = np.stack([att] + [att[imp[:, j]] for j in range(n_cand - 1)], axis=1)
        if construction == "shifted_qm":
            A = quantile_match_candidates(A)
        return {
            "construction": construction,
            "A": np.ascontiguousarray(A, dtype=np.float32),
            "pos": np.zeros(N, dtype=np.int64),
            "spk_meaningful": False,
            "n_fallback": int(n_fb),
        }

    raise ValueError(f"Unknown candidate construction: {construction}")


def shape_features(E: np.ndarray) -> np.ndarray:
    """Eight affine-invariant shape statistics (`dataloader._shape_features`)."""
    M, T = E.shape
    p5, p95 = np.percentile(E, [5, 95], axis=1)
    f, P = welch(E, fs=TARGET_FS, nperseg=min(256, T), axis=1)
    tot = P.sum(1) + 1e-12

    def band(lo: float, hi: float) -> np.ndarray:
        return P[:, (f >= lo) & (f < hi)].sum(1) / tot

    a = np.sort(np.abs(E), axis=1)
    w = np.arange(1, T + 1)
    gini = 2 * (a * w).sum(1) / (T * a.sum(1) + 1e-12) - (T + 1) / T
    return np.stack(
        [
            kurtosis(E, axis=1),
            skew(E, axis=1),
            p95 - p5,
            (E < -0.5).mean(1),
            band(0.5, 4.0),
            band(4.0, 8.0),
            band(8.0, 20.0),
            gini,
        ],
        axis=1,
    ).astype(np.float64)


def audio_only_probe(
    bank: dict[str, Any],
    groups: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Model-independent logistic probe on candidate audio shapes (`dataloader.audio_only_probe`)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    A, labels = bank["A"], bank["pos"]
    N, K, T = A.shape
    X = shape_features(A.reshape(N * K, T))
    y = np.zeros(N * K, dtype=np.int64)
    y[np.arange(N) * K + labels] = 1
    g = np.repeat(groups, K)

    oof = np.zeros(N * K, dtype=np.float64)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups=g):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=2000, random_state=seed).fit(sc.transform(X[tr]), y[tr])
        oof[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]

    preds = oof.reshape(N, K).argmax(1)
    acc = float((preds == labels).mean())
    uniq, cnts = np.unique(labels, return_counts=True)
    return {
        "construction": bank["construction"],
        "accuracy": acc,
        "chance_level": 1.0 / K,
        "n_windows": int(N),
        "n_candidates": int(K),
        "n_splits": int(n_splits),
        "seed": int(seed),
        "class_balance": {int(u): int(c) for u, c in zip(uniq, cnts)},
    }
