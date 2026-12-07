# Frozen Baseline Snapshot: `maestro-near-ear-baseline-v1`

- **Git Tag**: `maestro-near-ear-baseline-v1`
- **Pinned Commit**: `e296664` (`origin/main`)
- **Dataset Revision**: `aspire-osu/maestro-eeg-dataset` @ `534710be3a1132a83774bb6a80b7bf3f69a6d511`
- **Target Primary Montage (Retrospective Proxy)**: `temporal_6ch_fc_cp` (`FC5, T7, CP5, FC6, T8, CP6`)
  - *Caveat*: `FT7, TP7, FT8, TP8` are absent in MAESTRO; `temporal_6ch_fc_cp` is a lateral-temporal scalp proxy, not the physical C-shaped ear montage.

## Preserved Baseline Results (32-Channel Reference)

| Split | Window / Hop | Status | Accuracy (mean ± std) | Published Reference |
| :--- | :--- | :--- | :---: | :---: |
| Within-Subject (5-fold) | 30.0s / 15.0s | **Completed** | `0.6050 ± 0.0109` | `0.5906 ± 0.0204` |
| Within-Subject (5-fold) | 10.0s / 5.0s | **Completed** | `0.5009 ± 0.0312` | `0.4757 ± 0.0408` |
| Within-Subject (5-fold) | 5.0s / 2.5s | **Completed** | `0.4336 ± 0.0125` | `0.4363 ± 0.0176` |
| LOSO (16-fold) | 5.0s / 2.5s | **Interrupted (Partial — Not Reported)** | Preserved in logs only (`Fold 00–05` logged; terminated early) | `0.4364 ± 0.0318` |

## Immutability Rules
1. Do **not** modify `scripts/12_run_official_benchmark.py`, `scripts/13_run_near_ear_benchmark.py`, `src/models/maestro_classification.py`, or any frozen preprocessing/split/cache files.
2. Every new fusion experiment (`E1`–`E7`) uses its own config, run ID (`fusion_<exp>_...`), output directory, and `scripts/14_run_6ch_fusion_ablation.py`.
3. Gaze, video, IMU, and pupil modalities remain strictly excluded.
