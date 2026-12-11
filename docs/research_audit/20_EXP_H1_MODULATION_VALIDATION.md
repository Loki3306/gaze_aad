# Exp H1: Grouped Permutation Validation & `4–8 Hz` Modulation Equalization Report

Executed via [audit_h1_modulation_validation.py](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/scripts/audit_h1_modulation_validation.py) on the full MAESTRO `v2_repaired + legacy` + `gammatone8` dataset (`1,600` trials, `8,000` windows, `100` content groups, `16` subjects, `n_perm=1000`, `n_boot=2000`, `seed=42`). Zero production code or caches were modified.

---

## 1. Permutation Implementation Correction
- **Defect fixed**: [audit_h1_audio_probe.py](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/scripts/audit_h1_audio_probe.py) previously used `oof_probs[te][:, sh] = fut.result()`, where `oof_probs[te]` returned a NumPy copy, leaving `oof_probs` zeros when split across `cuda:0` and `cuda:1`. Fixed to `oof_probs[np.ix_(te, sh)] = fut.result()` and verified in [test_h1_modulation_audit.py](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/tests/test_h1_modulation_audit.py).
- **Grouping structure verified**: `att_constant_per_content_group = true` across all `100` `content_tid`s (`80` windows each = `16` subjects × `5` windows/trial). Each permutation shuffles the `100` content-to-attended-class assignments while preserving exact class balance (`25` content trials per class `0..3`) and keeping all `80` windows of each `content_tid` together under identical `GroupKFold(5)` splits.

---

## 2. Corrected Grouped Permutation Results (`n_perm = 1,000`, `2× T4 GPUs`)

| Probe | Observed Acc | Null Mean ± Std | Null p95 / p99 | Empirical `p` |
|---|---:|---:|---:|---:|
| **Combined 8-band (`gammatone8`)** | `0.2839` | `0.2491 ± 0.0325` | `0.3020 / 0.3260` | **`0.1349`** |
| **`4–8 Hz` modulation-only (8 bands)** | `0.2981` | `0.2490 ± 0.0318` | `0.3000 / 0.3280` | **`0.0589`** |
| **Broadband (`v2_repaired`)** | `0.2600` | `0.2504 ± 0.0345` | `0.3060 / 0.3280` | **`0.4106`** |

- **Multiple-comparison correction across `8 × 3 = 24` `(band, mod_range)` tests**:
  - `maxstat_null_p95 = 0.3360`, `maxstat_null_p99 = 0.3503`.
  - **0 / 24** individual `(band, mod_range)` cells are significant after FWER correction: strongest cells (`band 7 mod_0.5_4 = 0.2840`, `p_raw=0.1728`, `p_maxstat=0.9311`; `band 3 mod_4_8 = 0.2801`, `p_raw=0.1828`, `p_maxstat=0.9570`; all `p_holm = 1.0`).
- **Conclusion**: With `100` independent content trials (`null_std ≈ 0.0325`), the `0.2839` probe is **not** statistically distinguishable from chance (`p = 0.1349`).

---

## 3. Paired Broadband vs Gammatone8 Bootstrap (`n_boot = 2,000`, `n_groups = 100`)
- `gammatone8` (`0.2839`) vs `broadband` (`0.2600`) on identical `100` content groups:
  - **Mean paired difference**: `+0.0238` (`+2.39 pp`)
  - **95% paired bootstrap CI**: **`[-0.0380, +0.0859]`**
  - **Fraction `gammatone8 > broadband`**: `76.2%`
- **Conclusion**: The `+2.39 pp` difference is **not** statistically robust (`95% CI` spans zero).

---

## 4. Offline `4–8 Hz` Modulation Equalization & Transformation Order Comparison
Implementation: Smooth raised-cosine Fourier magnitude equalization across the 4 candidates per window & band (`[4.0, 8.0] Hz` passband, `1.0 Hz` cosine taper on `[3, 4]` and `[8, 9]` Hz, `w[DC] = 0`, preserving each candidate's original Fourier phase).

| Metric | Baseline `qmatch` | Order A: `qmatch -> mod_eq` | Order B: `mod_eq -> qmatch` |
|---|---:|---:|---:|
| **Combined `all_features` probe** | `0.2839` | `0.2863` (FAIL) | **`0.2600`** (PASS) |
| **`dist_only` probe** | `0.2539` | **`0.2825`** (re-leaked!) | **`0.2490`** (at chance) |
| **`mod_only` probe** | `0.2799` | `0.2266` | **`0.2539`** (at chance) |
| **`mod_4_8_only` probe** | `0.2981` | `0.2625` | **`0.2694`** (`-2.88 pp`) |
| **`mod_0.5_4_only` / `mod_8_20_only`** | `0.2536 / 0.1980` | `0.2260 / 0.2018` | `0.2126 / 0.1960` |
| **`max_std_diff` (marginal)** | `2.04e-7` | `0.2238` (broken) | **`2.02e-7`** (exact) |
| **`max_kurtosis_diff` (marginal)** | `3.34e-6` | `2.805` (broken) | **`2.29e-6`** (exact) |
| **`max_hist_l1_dist` (marginal)** | `0.0` | `0.2219` (broken) | **`0.0`** (exact) |

- **Order A (`qmatch -> mod_eq`)**: Suppresses `mod_only` (`0.2266`), but destroys `qmatch` marginal equality (`max_std_diff = 0.2238`, `max_kurtosis_diff = 2.805`) and re-introduces a distribution shortcut (`dist_only = 0.2825`). **Rejected.**
- **Order B (`mod_eq -> qmatch`)**: Passes every acceptance criterion cleanly — brings the combined probe down to **`0.2600`** (exact match to Broadband), keeps `dist_only = 0.2490` and `mod_only = 0.2539` at chance, creates no new shortcut in `0.5–4` or `8–20 Hz`, and preserves exact `qmatch` marginal equality (`max_hist_l1_dist = 0.0`).

---

## 5. Final Diagnosis & Recommendation
1. **Is `28.39%` statistically above chance?** **No** (`p = 0.1349`, `null_std = 0.0325` at `n_groups = 100`). Even `4–8 Hz` (`0.2981`, `p = 0.0589`) is borderline and `0/24` `(band × mod_range)` cells survive max-stat FWER correction.
2. **Is `Order B (mod_eq -> qmatch)` justified?** **Yes, as an opt-in pre-`qmatch` normalization for H1** so the existing `<= 0.2800` gate is satisfied cleanly (`0.2600`, identical to Broadband) without relaxing the gate or distorting marginal distributions.
3. **Recommended next step**: Run **Exp H1** (`gammatone8` with `Order B: 4–8 Hz mod_eq -> qmatch`, `lambda_distill = 0.0`) as a clean, controlled experiment against `Exp D (0.3912)` — and verify that equalizing `4–8 Hz` modulation magnitudes across candidates does not hurt EEG-audio coupling.
