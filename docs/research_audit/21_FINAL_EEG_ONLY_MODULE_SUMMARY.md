# Final EEG-Only Module (Frozen Milestone: `final-eeg-only-module`)

This branch freezes the verified 6-channel EEG-only Auditory Attention Decoding (AAD) system (**Exp H1b**) prior to multi-modal **IMU sensor** integration.

## 1. Frozen Model Configuration (`Exp H1b`)
- **Architecture**: `RefCAADModel` ([ref_c_aad.py](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/models/ref_c_aad.py))
  - EEG encoder: `DilatedEncoder(in_channels=6, spatial_filters=8, dilation_filters=16, layers=5, kernel_size=3)` (`GroupNorm`, `RF=63`, cropped length `578` at `64 Hz`).
  - Audio encoder: Shared `CroppedAudioEncoder` across 8 ERB-spaced Gammatone subbands (`+8` learnable softmax band-weight parameters `band_logits`).
  - Coupling head: `SegmentedCouplingHead(D_common=16, n_segments=5)`.
- **Montage & Preprocessing**: `temporal_6ch_fc_cp` (`FC5, T7, CP5, FC6, T8, CP6`), `good_subset_car`, `v2_repaired` cache, `align_mode=legacy`, `bad_ch_policy=keep`.
- **Audio Representation**: `gammatone8_modeq4_8_qmatch` (`28` ERB Gammatone channels `50–5000 Hz` grouped into `8` bands, `4–8 Hz` smooth cosine-tapered modulation equalization -> per-band `qmatch`). Audio-only probe: `0.2600` (`<= 0.2800` gate).
- **Training Objective**: `L3` (trial-aware contrastive + null hinges + anti-collapse + spatial aux + adversary + `lambda_nce=0.3`), `seed=42`, official 5-fold within-subject split (`1,600` trials, `8,000` 10s windows, `5s` hop).

## 2. Verified Progression & Frozen Benchmark Results
| Experiment | Audio Representation | Distillation | Pooled 10s 4-Class Acc |
|---|---|---|---:|
| `Exp A` (`L1`) | Broadband | No | `38.04%` |
| `Exp D` (`L3`) | Broadband | No | `39.12%` |
| `Exp F` (`L3 + Distill`) | Broadband | 32ch→6ch OOF | `40.32%` |
| **`Exp H1b` (Frozen EEG-Only)** | **`gammatone8_modeq4_8_qmatch`** | **No** | **`42.44%`** |

### Frozen `Exp H1b` Per-Fold & Probabilistic Metrics (Exported via `--export-logits-only`)
- **Pooled `outer_test` (`n=8,000`)**: `accuracy = 0.4244`, `ce_bits = 1.8739` (`skill = +0.1261 bits`), `brier_score = 0.7002`.
- **Pooled `calibration` (`n=6,400`)**: `accuracy = 0.4213`, `ce_bits = 1.8905` (`skill = +0.1095 bits`), `brier_score = 0.7067`.
- **Per-fold `outer_test` / `calibration`**:
  - Fold `00`: `te=0.4537` (`ce=1.8430`, `brier=0.6872`) | `cal=0.4070` (`ce=1.9279`)
  - Fold `01`: `te=0.4369` (`ce=1.8289`, `brier=0.6869`) | `cal=0.4305` (`ce=1.8632`)
  - Fold `02`: `te=0.4181` (`ce=1.8519`, `brier=0.6941`) | `cal=0.4203` (`ce=1.8567`)
  - Fold `03`: `te=0.4050` (`ce=1.8990`, `brier=0.7095`) | `cal=0.4086` (`ce=1.9257`)
  - Fold `04`: `te=0.4081` (`ce=1.9466`, `brier=0.7234`) | `cal=0.4398` (`ce=1.8786`)

## 3. Exact Reproduction Command
```bash
python3 scripts/24_train_ref_c.py \
  --norm-mode group \
  --n-segments 5 \
  --lambda-nce 0.3 \
  --loss-mode L3 \
  --audio-feature-type gammatone8_modeq4_8_qmatch \
  --audio-n-bands 8 \
  --cache-version v2_repaired \
  --align-mode legacy \
  --bad-ch-policy keep \
  --montage temporal_6ch_fc_cp \
  --ref-mode good_subset_car \
  --seed 42
```

## 4. Test Suite Status at Freeze
- `python -m pytest tests -q`: **`218 passed, 2 warnings`** (verified on `8cfb16f`, parent of this freeze commit).
