# Frozen Stage 3.2 Causal 6-ch EEG + 6-axis IMU AAD Report

- **Branch**: `final-causal-eeg-imu-47pct` (frozen from `imu-sensor-fusion` at `1cff57a42134520f60549ea3ca0cca10a568f7cd`)
- **Dataset**: MAESTRO (`aspire-osu/maestro-eeg-dataset`, rev `534710be3a1132a83774bb6a80b7bf3f69a6d511`)
- **Protocol**: 16 subjects (`S01..S16`), 1,600 main 30 s trials, 8,000 10 s windows (5 s hop), `7,990` valid IMU windows (`S02/eval_077`, `S02/eval_078` missing on HF → exact EEG-only fallback), 5 official within-subject content-disjoint folds (`64` train / `16` cal / `20` outer test).
- **Modalities**: Strictly causal 6-ch EEG (`FC5, T7, CP5, FC6, T8, CP6`, 64 Hz) + 8-band ERB Gammatone audio (`modeq4_8_qmatch`) + strictly causal 6-axis Tobii IMU (`~120.6 → 64 Hz`). No magnetometer, no gaze, no video.

## 1. Full Verified Progression (`n = 7,990` valid 10 s windows)

| Model | 10s Acc | 30s Acc | CE (bits) | `ΔAcc` vs `H1b` | `ΔAcc` vs `M1` (CI95) | `ΔCE` vs `M1` (CI95) |
|---|---:|---:|---:|---:|---|---|
| **`M0`: Frozen `H1b-Causal v2` EEG** | `0.4025` | `0.5200` | `1.85581` | — | — | — |
| `H1b + EEGLat` *(EEG-only + spectral lat)* | `0.4208` | `0.5337` | `1.81990` | `+0.0183` | `-0.0347` `[-0.0479, -0.0217]` | `-0.07366` `[-0.09510, -0.05153]` |
| Stage 3.0 Linear IMU + Cal Static | `0.4353` | `0.5487` | `1.78584` | `+0.0328` | — | — |
| Stage 3.1A Linear IMU + `B_MonoTime` | `0.4360` | `0.5525` | `1.78427` | `+0.0335` | — | — |
| `M1` Dual-Path Causal TCN (3-seed) + `H1b` | `0.4554` | `0.5656` | `1.74624` | `+0.0529` | *(ref)* | *(ref)* |
| `H1b + M1 v2` *(world-vertical yaw, 5-seed)* | `0.4702` | `0.5531` | `1.72560` | `+0.0677` | `+0.0148` `[+0.0031, +0.0265]` | `+0.02064` `[+0.00429, +0.03658]` |
| `H1b + M1 + M1 v2` | `0.4731` | `0.5556` | `1.72189` | `+0.0706` | `+0.0176` `[+0.0081, +0.0271]` | `+0.02435` `[+0.01063, +0.03775]` |
| `H1b + M1 v2 + EEGLat` | `0.4772` | **`0.5656`** | `1.70394` | `+0.0747` | `+0.0218` `[+0.0110, +0.0330]` | `+0.04230` `[+0.02531, +0.05901]` |
| **`FULL: H1b + M1 + M1 v2 + EEGLat`** | **`0.4776`** | `0.5650` | **`1.70108`** | **`+0.0751`** | **`+0.0222`** `[+0.0126, +0.0320]` | **`+0.04516`** `[+0.02993, +0.06035]` |

- **Standalone `M1 v2` IMU-only (5-seed)**: **`0.3907`** (seeds: `0.3740, 0.3687, 0.3715, 0.3703, 0.3732`), beating official MAESTRO offline IMU-only (`0.3875`).
- **Standalone Causal 6-ch `EEGLat` (24 features)**: Hemisphere `L/R` = **`0.6061`**, 4-speaker = **`0.3165`**.
- **Exact `zero_imu` fallback**: `max |logit| = 0.00e+00` (`DualPathCausalIMUTCN` uses `bias=False` + strictly causal per-frame `CausalChannelGroupNorm`).

## 2. Comparison vs Official MAESTRO (`fixes`, `RESULTS.md`, 10 s Within-Subject)

| Metric | Official MAESTRO (32-ch offline) | Ours (`FULL`, 6-ch causal) |
|---|---:|---:|
| Raw 10 s accuracy | `0.5150` *(EEG-only: `0.4757`)* | **`0.4776`** *(beats 32-ch EEG-only)* |
| Audio-only / null floor | `0.2777` | **`0.2500`** |
| **Pure recording contribution** (`Acc − Floor`) | **`+0.2373`** | **`+0.2276`** *(95.9% of 32-ch offline)* |

## 3. Verified Path Ablations (Stage 3.1C, vs `M1`)
- `slow_only` (drops Fast path): IMU `0.3488`, Fusion `0.4365` (`-0.0189`, CI `[-0.0306, -0.0070]`), `time_rev` `0.3382`.
- `fast_only` (drops Slow path): IMU `0.3304`, Fusion `0.4258` (`-0.0297`, CI `[-0.0399, -0.0198]`), `time_rev` **`0.2955`** (`-0.0349` drop — confirms directed temporal motion signal).
- `slow_no_rel_yaw` (drops `rel_yaw_rad`): IMU `0.3080`, Fusion `0.4064` (`-0.0491`, CI `[-0.0661, -0.0321]`).

## 4. Known Caveats & Next Checks
- Fixed-room speaker logits (`S1..S4`) — establishes within-layout multimodal complementarity, **not** room-layout invariance.
- `EEGLat` band-by-band ablation (`theta`, `alpha`, `lbeta`, `hbeta`) and negative controls (`zero_eeg`, `shuffled_eeg`) should be run before publication claims to confirm cortical vs. EMG origin.
- 16-fold LOSO validation of `M1 v2` + `EEGLat` has not yet been run (only within-subject 5-fold).
- Key scripts: [imu_sequence_builder.py](src/data/imu_sequence_builder.py), [imu_dual_path_tcn.py](src/models/imu_dual_path_tcn.py), [45_train_stage3_1b_m1_imu_tcn.py](scripts/45_train_stage3_1b_m1_imu_tcn.py), [47_stage3_1c_imu_path_ablation_and_boost.py](scripts/47_stage3_1c_imu_path_ablation_and_boost.py), [48_stage3_2_world_yaw_and_eeg_lat.py](scripts/48_stage3_2_world_yaw_and_eeg_lat.py).
