"""Validate Mode B causal DSP cold-start warm-up durations and full-path EEG/audio differential delay.

Addresses:
- Warm-up duration sensitivity (0.0, 0.5, 1.0, 2.0, 3.0 s) on first-window signal distortion.
- Complete-path differential delay between causal 6ch EEG (500->64 Hz) and 8-band Gammatone
  audio (16k->64 Hz) across 2-8 Hz modulation frequencies.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.deployment.causal_dsp import (  # noqa: E402
    AUDIO_FS_RAW,
    EEG_FS_RAW,
    TARGET_FS,
    StatefulCausalEEGPreprocessor,
    StatefulCausalGammatonePreprocessor,
)


def measure_warmup_distortion(
    warmup_durations_sec: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 3.0),
    active_sec: float = 10.0,
    seed: int = 42,
) -> list[dict[str, float]]:
    """Measure first-window EEG & audio distortion vs a long (5.0s) steady-state warm-up reference."""
    rng = np.random.default_rng(seed)
    ref_warm_sec = 5.0
    n_ref_500 = int(round((ref_warm_sec + active_sec) * EEG_FS_RAW))
    n_ref_16k = int(round((ref_warm_sec + active_sec) * AUDIO_FS_RAW))

    t_500 = np.arange(n_ref_500, dtype=np.float64) / float(EEG_FS_RAW)
    # Multi-band EEG test signal (1.5 Hz, 4 Hz, 10 Hz + 50 Hz line noise + pink-like noise)
    eeg_sig = (
        np.sin(2 * np.pi * 1.5 * t_500)[:, None]
        + 0.7 * np.sin(2 * np.pi * 4.0 * t_500)[:, None]
        + 0.4 * np.sin(2 * np.pi * 10.0 * t_500)[:, None]
        + 0.5 * np.sin(2 * np.pi * 50.0 * t_500)[:, None]
        + 0.1 * rng.normal(size=(n_ref_500, 6))
    )
    eeg_sig = np.broadcast_to(eeg_sig, (n_ref_500, 6)).copy()

    t_16k = np.arange(n_ref_16k, dtype=np.float64) / float(AUDIO_FS_RAW)
    carrier = np.sin(2 * np.pi * 1000.0 * t_16k)
    mod = 0.5 * (1.0 + np.sin(2 * np.pi * 4.0 * t_16k))
    aud_sig = np.tile((carrier * mod)[None, :], (4, 1))

    # Steady-state reference (5.0s warm-up)
    n_ref_pre_500 = int(round(ref_warm_sec * EEG_FS_RAW))
    n_ref_pre_16k = int(round(ref_warm_sec * AUDIO_FS_RAW))
    ep_ref = StatefulCausalEEGPreprocessor()
    ep_ref.process_chunk(eeg_sig[:n_ref_pre_500], emit_64hz=False)
    eeg_ref_64 = ep_ref.process_chunk(eeg_sig[n_ref_pre_500:], emit_64hz=True)

    ap_ref = StatefulCausalGammatonePreprocessor()
    ap_ref.process_synchronized_chunk(aud_sig[:, :n_ref_pre_16k], emit_64hz=False)
    aud_ref_64 = ap_ref.process_synchronized_chunk(aud_sig[:, n_ref_pre_16k:], emit_64hz=True)[0]

    rows: list[dict[str, float]] = []
    for w_sec in warmup_durations_sec:
        n_w_500 = int(round(w_sec * EEG_FS_RAW))
        n_w_16k = int(round(w_sec * AUDIO_FS_RAW))
        start_500 = n_ref_pre_500 - n_w_500
        start_16k = n_ref_pre_16k - n_w_16k

        ep = StatefulCausalEEGPreprocessor()
        if n_w_500 > 0:
            ep.process_chunk(eeg_sig[start_500:n_ref_pre_500], emit_64hz=False)
        eeg_64 = ep.process_chunk(eeg_sig[n_ref_pre_500:], emit_64hz=True)

        ap = StatefulCausalGammatonePreprocessor()
        if n_w_16k > 0:
            ap.process_synchronized_chunk(aud_sig[:, start_16k:n_ref_pre_16k], emit_64hz=False)
        aud_64 = ap.process_synchronized_chunk(aud_sig[:, n_ref_pre_16k:], emit_64hz=True)[0]

        n_min_e = min(len(eeg_64), len(eeg_ref_64))
        n_min_a = min(len(aud_64), len(aud_ref_64))
        eeg_rms_diff = float(np.sqrt(np.mean((eeg_64[:n_min_e] - eeg_ref_64[:n_min_e]) ** 2)))
        eeg_first2s_diff = float(np.sqrt(np.mean((eeg_64[: 2 * TARGET_FS] - eeg_ref_64[: 2 * TARGET_FS]) ** 2)))
        aud_rms_diff = float(np.sqrt(np.mean((aud_64[:n_min_a] - aud_ref_64[:n_min_a]) ** 2)))
        rows.append({
            "warmup_sec": float(w_sec),
            "eeg_10s_rms_diff": eeg_rms_diff,
            "eeg_first2s_rms_diff": eeg_first2s_diff,
            "audio_10s_rms_diff": aud_rms_diff,
        })
    return rows


def measure_complete_path_differential_delay(
    mod_freqs_hz: tuple[float, ...] = (2.0, 4.0, 6.0, 8.0),
    dur_sec: float = 12.0,
) -> list[dict[str, Any]]:
    """Measure full-pipeline differential delay (audio_band_lag - eeg_lag) in ms at 64 Hz."""
    n_500 = int(round(dur_sec * EEG_FS_RAW))
    n_16k = int(round(dur_sec * AUDIO_FS_RAW))
    t_500 = np.arange(n_500, dtype=np.float64) / float(EEG_FS_RAW)
    t_16k = np.arange(n_16k, dtype=np.float64) / float(AUDIO_FS_RAW)

    # Use broadband multi-tone carrier (150, 400, 900, 1800, 3200 Hz) so all 8 Gammatone bands respond
    carriers = sum(np.sin(2 * np.pi * fc * t_16k) for fc in (150.0, 400.0, 900.0, 1800.0, 3200.0))

    results: list[dict[str, Any]] = []
    for f_mod in mod_freqs_hz:
        mod_500 = np.sin(2 * np.pi * f_mod * t_500)
        mod_16k = 0.5 * (1.0 + np.sin(2 * np.pi * f_mod * t_16k))

        ep = StatefulCausalEEGPreprocessor()
        eeg_in = np.tile(mod_500[:, None], (1, 6))
        eeg_64 = ep.process_chunk(eeg_in, emit_64hz=True)

        ap = StatefulCausalGammatonePreprocessor()
        aud_in = np.tile((carriers * mod_16k)[None, :], (4, 1))
        aud_64 = ap.process_synchronized_chunk(aud_in, emit_64hz=True)[0]  # (N_64, 8)

        # Steady-state slice [4s .. 11s] at 64 Hz
        s0, s1 = 4 * TARGET_FS, 11 * TARGET_FS
        t_64 = np.arange(len(eeg_64), dtype=np.float64) / float(TARGET_FS)
        ref_mod = np.sin(2 * np.pi * f_mod * t_64)

        def _lag_ms(sig_1d: np.ndarray, ref_1d: np.ndarray) -> float:
            x = sig_1d[s0:s1] - np.mean(sig_1d[s0:s1])
            r = ref_1d[s0:s1] - np.mean(ref_1d[s0:s1])
            max_lag = int(round(0.25 * TARGET_FS))
            best_lag = 0
            best_corr = -1e18
            for lag in range(-max_lag, max_lag + 1):
                if lag >= 0:
                    c = float(np.dot(x[lag:], r[: len(x) - lag]))
                else:
                    c = float(np.dot(x[: len(x) + lag], r[-lag:]))
                if c > best_corr:
                    best_corr = c
                    best_lag = lag
            return 1000.0 * float(best_lag) / float(TARGET_FS)

        eeg_lag_ms = _lag_ms(eeg_64[:, 0], ref_mod)
        band_delays_ms = []
        for b in range(aud_64.shape[1]):
            band_lag = _lag_ms(aud_64[:, b], ref_mod)
            band_delays_ms.append(round(band_lag - eeg_lag_ms, 2))
        results.append({
            "mod_hz": float(f_mod),
            "eeg_delay_ms": round(eeg_lag_ms, 2),
            "diff_delay_audio_minus_eeg_ms_by_band": band_delays_ms,
        })
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Validate Mode B causal DSP warm-up and differential delay.")
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()

    warmup_rows = measure_warmup_distortion()
    delay_rows = measure_complete_path_differential_delay()
    out = {"warmup_distortion": warmup_rows, "differential_delay": delay_rows}
    print(json.dumps(out, indent=2))
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
