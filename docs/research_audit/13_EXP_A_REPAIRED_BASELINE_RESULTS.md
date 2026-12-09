# 13. Experiment A: Repaired-Cache Six-Channel Baseline (`v2_repaired + legacy`) & `abs_time_pad` Forensic Audit

## 1. Exact Experiment Configuration (Exp A)
- **Dataset**: `aspire-osu/maestro-eeg-dataset` (`hf_revision = 534710be3a1132a83774bb6a80b7bf3f69a6d511`)
- **Model**: `RefCAADModel` (`eeg_backbone = ref_c`, `norm_mode = group`, `n_segments = 5`, `RF = 63`, `cropped_seq_len = 578`, `9,758` params)
- **Montage / Ref / Policy**: `temporal_6ch_fc_cp` (`FC5, T7, CP5, FC6, T8, CP6`), `good_subset_car`, `bad_ch_policy = keep`
- **Cache / Alignment**: `cache_version = v2_repaired`, `align_mode = legacy`
- **Loss / Selection**: `loss_mode = L1` (`lambda_nce = 0.3`, `lambda_rank = 0.0`, `w_aux = 0.3`, `w_adv = 0.3`), `val_metric = coupling` (inner validation only)
- **Split / Window / Seed**: Official 5-fold within-subject (`1,600` trials, `8,000` windows, `10s / 5s` hop), `seed = 42`
- **Completed 5-Fold Output Dir**: `/kaggle/working/gaze_aad/outputs/ref_c_groupnorm_nce0.3_rank0_seg5_v2_repaired_temporal_6ch_fc_cp_good_subset_car_within_w10_h5_s42_20261209T190911Z`

---

## 2. Phase 0: Fold 00 Artifact Verification
The standalone Fold 00 run (`..._20261209T190028Z`, `ep=08`, `fold_00.pt` SHA-256 `41eb192a...`) was verified complete with `real = 0.3881`, `zero = 0.2500`, `shuf = 0.2512`, `ssdt = 0.2469`, `tshift = 0.2544`, `mis = 0.2625`, `audio_probe = 0.2600`, `subjects > zero = 16/16`. Its `ref_c_experiment_metadata.json` confirmed exact parity with the 5-fold run below.

---

## 3. Complete 5-Fold Exp A Results (`20261209T190911Z`)

### 3.1 Aggregate Metrics & Negative Controls
- **Pooled 10-second 4-class accuracy (principal metric)**: **`0.3804`** (`coupling = 0.3826`, `n = 8,000`)
- **Per-fold mean ± std**: **`0.3804 ± 0.0084`**
- **30-second trial-aggregated accuracy (separate metric)**: fused = `0.4825`, coupling = `0.4944`
- **Audio-only probe (`qmatch`)**: `0.2600` (passes `<= 0.2800` gate)
- **Negative controls (pooled 10s)**:
  - `zero_eeg`: **`0.2500`** (`couple_logits <= 1e-6` verified)
  - `shuffled_eeg`: **`0.2521`**
  - `same_subj_diff_trial`: **`0.2481`**
  - `time_shift`: **`0.2521`**
  - `wrong_labels`: **`0.2009`**
  - `mismatched_audio`: **`0.2497`**
  - `zero_brain_emb`: **`0.2500`**
- **Exploratory paired gains**:
  - `real_eeg` vs `zero_eeg`: `+0.1304` (95% CI `[+0.0392, +0.2142]`, `n_groups = 100`)
  - `real_eeg` vs `shuffled_eeg`: `+0.1283` (95% CI `[+0.1115, +0.1461]`)
  - Listeners beating `zero_eeg`: **`16/16`**; beating `shuffled_eeg`: **`16/16`**

### 3.2 Per-Fold Breakdown
| Fold | Best Epoch | Real Fused | Coupling | Spatial | Zero EEG | Shuffled | SSDT | Time Shift | Mismatched | Evaluator `null_trial` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `00` | 17 | `0.3688` | `0.3769` | `0.2500` | `0.2500` | `0.2500` | `0.2550` | `0.2475` | `0.2494` | `0.2636` |
| `01` | 25 | `0.3731` | `0.3706` | `0.2500` | `0.2500` | `0.2469` | `0.2469` | `0.2450` | `0.2512` | `0.2724` |
| `02` | 17 | `0.3919` | `0.3944` | `0.2494` | `0.2500` | `0.2506` | `0.2594` | `0.2550` | `0.2281` | `0.2832` |
| `03` | 13 | `0.3825` | `0.3831` | `0.2506` | `0.2500` | `0.2556` | `0.2225` | `0.2594` | `0.2394` | `0.2742` |
| `04` | 14 | `0.3856` | `0.3881` | `0.2500` | `0.2500` | `0.2575` | `0.2569` | `0.2537` | `0.2806` | `0.2782` |

### 3.3 Per-Listener Summary (`n = 500` windows each)
Mean = `0.3804`, std = `0.0578`, range = `[0.2720 (S07), 0.5100 (S08)]`. Every listener (`16/16`) beats `0.2500` (`delta = +0.0220` to `+0.2600`).
- Top listeners: `S08 (0.5100)`, `S06 (0.4600)`, `S14 (0.4500)`, `S03 (0.4240)`, `S05 (0.4020)`, `S10 (0.4000)`.
- Bottom listeners: `S07 (0.2720)`, `S12 (0.3200)`, `S04 (0.3260)`, `S02 (0.3360)`.

### 3.4 Within-Trial Position & Speaker Breakdown
- **Target speakers (0–3)**: `0 = 0.3955`, `1 = 0.3275`, `2 = 0.4030`, `3 = 0.3955`.
- **Window positions (0–4)**: `pos0 = 0.3312`, `pos1 = 0.3700`, `pos2 = 0.4062`, `pos3 = 0.4100`, `pos4 = 0.3844` (`pos_1to4_mean_minus_pos_0 = +0.0614`, `[+0.0376, +0.0862]`, `16/16` listeners).

### 3.5 Comparison vs Historical `v1_legacy` `Ref-C seg5` (`0.3945`)
- Fixing the `S02..S16` subject-specific audio cache (`v2_repaired`) lowered 5-fold pooled accuracy slightly from `0.3945 ± 0.0099` (`v1_legacy`) to **`0.3804 ± 0.0084`** (`-1.41 pp`), while preserving `16/16` listener consistency and strict chance-level negative controls (`zero=0.2500`, `shuf=0.2521`, `mis=0.2497`).

---

## 4. Phase 2: Forensic Audit of `abs_time_pad` vs `legacy`

### 4.1 Tensor-Level Cache Comparison (All 1,600 `.npz` Trials = 6,400 Audio Arrays)
- **`eeg_diffs = 0`**: EEG tensors are bit-for-bit identical (`atol=1e-6`) across all 1,600 trials.
- **`len_diffs = 3212`**: Half of all audio arrays (`3,212 / 6,400`) differ in raw cached length (`1910–1916` in `legacy` vs `1920` in `abs_time_pad`), which `window_trial_arrays` end-pads to `1920`.
- **Exact lag & leading-zero correspondence**:
  - `lag_dist`: `{0: 3188, 4: 10, 5: 2876, 6: 192, 7: 10, 8: 4, 9: 2, 10: 78, 11: 38, 12: 2}`
  - `abs_time_pad_leading_zeros_dist`: `{0: 3188, 4: 10, 5: 2876, 6: 192, 7: 10, 8: 4, 9: 2, 10: 78, 11: 38, 12: 2}`
  - Correlation after lag shift is **`1.0000`** for all inspected anomalies.
  - Thus, `abs_time_pad` literally adds `4–12` leading zeros (mostly `5–6` samples = `78–94 ms`) to ~2 delayed-device speakers per trial, shifting them later by `5–6` samples relative to `legacy`.

### 4.2 Fold 00 Error-Audit Comparison (`legacy 0.3881` vs `abs_time_pad 0.3031`)
| Within-Trial Position | `legacy` Fused (`n=320`) | `abs_time_pad` Fused (`n=320`) | Delta |
|---|---:|---:|---:|
| `0` | `0.3500` | `0.2906` | `-0.0594` |
| `1` | `0.3875` | `0.3031` | `-0.0844` |
| `2` | `0.3625` | `0.3281` | `-0.0344` |
| **`3`** | **`0.4375`** | **`0.2969`** | **`-0.1406`** |
| **`4`** | **`0.4031`** | **`0.2969`** | **`-0.1062`** |

- **Key forensic proof**: The `-8.50 pp` drop is **not** isolated to Window 0 (where the `5–6` leading zeros reside). Windows 3 and 4—which contain **zero** padded samples—dropped by **`-14.06 pp`** and **`-10.62 pp`** respectively, and high-performing listeners collapsed (`S01: 0.54→0.32`, `S14: 0.50→0.25`, `S06: 0.49→0.23`).
- **Conclusion**: Leading-zero edge transients in Window 0 are **not** the sole cause of the collapse; rather, the `+5..+12` sample relative shift of the delayed-device speakers (`playback_start_unix - anchor_unix`) degraded `Ref-C` decoding across the entire 30s trial (and `valid_mask` was never propagated). Keep **`align_mode = legacy`** as the validated baseline until the physiological/clock meaning of `playback_start_unix` vs `anchor_unix` is resolved with a controlled lag-alignment test.

---

## 5. Reproduction Command
```bash
python3 scripts/24_train_ref_c.py \
  --norm-mode group --n-segments 5 --lambda-nce 0.3 --loss-mode L1 \
  --cache-version v2_repaired --align-mode legacy --bad-ch-policy keep \
  --montage temporal_6ch_fc_cp --ref-mode good_subset_car --seed 42 \
  --cache-dir /kaggle/working/maestro_cache
```

## 6. Recommendation for Next Experiment
Run **Exp D (`--loss-mode L3`)** on the exact same `v2_repaired + legacy` cache, 5 folds, and `seed = 42` (~12–15 min on Kaggle T4, zero code changes):
- `Exp A` (`L1`) still excludes `trial_id` from `contrastive` and `null_hinges`, treating overlapping 10s windows from the same 30s trial as negative pairs.
- Switching only `--loss-mode L1` → `--loss-mode L3` isolates the effect of trial-aware contrastive masking on our newly established `0.3804` 5-fold baseline.
