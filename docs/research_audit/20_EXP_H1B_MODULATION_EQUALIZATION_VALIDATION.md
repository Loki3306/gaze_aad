# Exp H1b: Validation of `4–8 Hz` Modulation Equalization & Production Integration

Executed via [validate_h1b_calibration.py](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/scripts/validate_h1b_calibration.py) on the full MAESTRO `v2_repaired + legacy` + `gammatone8` cache (`1,600` trials, `8,000` windows, `100` unique `content_tid`s, `16` subjects, `seed=42`).

---

## 1. Permutation Estimator Calibration (`100` Shared Permutations)
Compared `sklearn.linear_model.LogisticRegression(C=1.0, max_iter=2000)` against `_gpu_batched_logreg_shard` on identical fixed `GroupKFold(5)` splits and identical `100` grouped label permutations (`X_all` shape `[32000, 64]`, `cuda:0`):

| Estimator | `null_mean` | `null_std` | `null_p95` | `mean_abs_prob_diff` | `pred_agreement` | `mean_abs_acc_diff` | `max_abs_acc_diff` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`sklearn` LogisticRegression** | `0.2475` | `0.0348` | `0.3100` | — | — | — | — |
| **GPU Adam (`160` steps)** | `0.2474` | `0.0356` | — | `0.002975` | `99.19%` | `0.002020` | `0.006875` |
| **GPU Adam (`400` steps)** | `0.2477` | `0.0351` | — | `0.000826` | `99.60%` | `0.001215` | `0.005625` |
| **GPU Adam (`800` steps)** | `0.2477` | `0.0350` | — | `0.000874` | `99.59%` | `0.001253` | `0.005875` |

- **Conclusion**: Convergence is achieved by `400` steps (`99.60%` prediction agreement, `mean_abs_prob_diff = 8.26e-4`, `mean_abs_acc_diff = 0.0012`); even `160` steps matches `sklearn` null mean within `0.00011` (`0.2474` vs `0.2475`).

---

## 2. Processing-Order Comparison (Same `8,000`-Window `gammatone8` Cache)

| Metric | A: Original `gammatone8` (`qmatch`) | B: `qmatch -> mod_eq4_8` | C: `mod_eq4_8 -> qmatch` |
|---|---:|---:|---:|
| **Combined `all_features` probe** | `0.2839` | `0.2863` (FAIL) | **`0.2600`** (PASS) |
| **`dist_only` probe** | `0.2539` | **`0.2825`** (broken) | **`0.2490`** |
| **`mod_only` probe** | `0.2799` | `0.2266` | **`0.2539`** |
| **`mod_4_8_only` probe** | `0.2981` | `0.2625` | **`0.2694`** |
| **`mod_0.5_4_only` / `mod_8_20_only`** | `0.2536 / 0.1980` | `0.2260 / 0.2018` | `0.2126 / 0.1960` |
| **`max_sorted_val_diff` (marginal)** | `1.43e-6` | `1.4693` (broken) | **`1.43e-6`** |
| **`max_std_diff` / `max_hist_l1`** | `2.04e-7 / 0.0` | `0.2238 / 0.2219` | **`2.02e-7 / 0.0`** |

- **Final `qmatch` & modulation diagnostics for Order C**: Marginal distributions remain matched to floating-point precision (`max_sorted_val_diff = 1.43e-6`, `max_hist_l1_dist = 0.0`). Because `qmatch` is a nonlinear rank transform applied *after* FFT magnitude equalization, `4–8 Hz` modulation spread is reduced rather than strictly zeroed (`mod_4_8_only = 0.2694`, down `-2.88 pp` from `0.2981`).

---

## 3. Order C (`gammatone8_modeq4_8_qmatch`): `5,000`-Perm & `2,000`-Boot Validation
> **Post-selection caveat**: The `4–8 Hz` target band was chosen after inspecting these same `100` content groups; therefore the `0.2600` probe result is **exploratory and post-selection**, not an independent confirmatory estimate.

| Feature Set | Observed Acc | Fold Accs (`std`) | Cluster Bootstrap 95% CI | `5,000`-Perm Null (`p`) |
|---|---:|---|---|---|
| **`all_features`** | **`0.2600`** | `[0.24, 0.27, 0.28, 0.23, 0.28]` (`0.0210`) | `[0.2140, 0.3100]` | `0.2501 ± 0.0323` (`p = 0.3775`) |
| **`mod_4_8_only`** | `0.2694` | `[0.32, 0.2606, 0.2588, 0.28, 0.2275]` (`0.0304`) | `[0.2354, 0.3079]` | `0.2501 ± 0.0220` (`p = 0.1926`) |
| **`dist_only`** | `0.2490` | `[0.2488, 0.2494, 0.24, 0.2588, 0.2481]` (`0.0060`) | `[0.2385, 0.2594]` | `0.2500 ± 0.0072` (`p = 0.5587`) |
| **`mod_only`** | `0.2539` | `[0.24, 0.24, 0.2894, 0.24, 0.26]` (`0.0194`) | `[0.2080, 0.2999]` | `0.2503 ± 0.0321` (`p = 0.4527`) |

---

## 4. Production Integration (`gammatone8_modeq4_8_qmatch`)
- [multiband_audio.py](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/preprocessing/multiband_audio.py): Added `smooth_band_mask()`, `equalize_modulation_4_8_hz()`, and `equalize_mod_4_8: bool = False` in `make_multiband_candidate_bank()`.
- [maestro_builder.py](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/data/maestro_builder.py): Added `"gammatone8_modeq4_8_qmatch"` routing directly to the existing `gammatone8` cache without regenerating Gammatone features.
- [24_train_ref_c.py](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/scripts/24_train_ref_c.py): Added `--audio-feature-type gammatone8_modeq4_8_qmatch` so both `audio_only_probe_multiband` and `Ref-C` training/evaluation share the exact same transformed candidate bank and record `"gammatone8_modeq4_8_qmatch"` in metadata.
- Original `gammatone8` and `broadband` configurations remain **100% unchanged**.

---

## 5. Integration Tests
- [test_h1b_integration.py](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/tests/test_h1b_integration.py), [test_multiband_audio.py](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/tests/test_multiband_audio.py), [test_h1_modulation_audit.py](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/tests/test_h1_modulation_audit.py):
- `python -m pytest tests -q`: **`213 passed, 2 warnings in 156.76s`**.

---

## 6. Exact Kaggle Command for **Exp H1b** (No Distillation)
```python
%cd /kaggle/working/gaze_aad
!git pull origin exp-h-multiband-audio
!python3 scripts/24_train_ref_c.py \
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
  --cache-dir /kaggle/working/maestro_cache \
  --seed 42
```

## 7. Remaining Limitations
- Passing the `<= 0.28` audio-only `shape_features` probe does not prove absence of all possible nonlinear audio shortcuts; all Ref-C negative controls (`zero_eeg`, `shuffled_eeg`, `ssdt`, `tshift`, `mismatched_audio`, `zero_brain_emb`) remain mandatory.
- Because `4–8 Hz` is the core syllabic tracking band, H1b will test whether equalizing `4–8 Hz` magnitude across candidates preserves enough phase/temporal structure to improve `Ref-C` beyond `Exp D (0.3912)` and `Exp F (0.4032)`.
