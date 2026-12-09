# MAESTRO AAD: Pooled vs. Personalized Classical Baseline Results (`v2_repaired` + `abs_time_pad`)

> **Important Scope Note**: `fit_mode=per_subject` is **personalized within-subject** decoding (same listeners in train and test), **not** subject-independent (LOSO) generalization.

---

## 1. Exact Experimental Configuration
- **Git commit**: `c8b4b1d`
- **Dataset / Cache**: `v2_repaired`, `align_mode=abs_time_pad`, `bad_ch_policy=keep`, `montage=temporal_6ch_fc_cp`, `ref_mode=good_subset_car`, `1–40 Hz` bandpass + `60 Hz` notch, `64 Hz` (`10s` window, `5s` hop, `1,600` trials, `8,000` windows, `att_dist={0: 400, 1: 400, 2: 400, 3: 400}`).
- **Folds & Seeds**: Official 5 within-subject folds (`fold_0..fold_4`), `seed=42`, `DEFAULT_BASIL_LAGS = (0, 2, 4, 6, 8, 10, 12, 14, 16)` (`0–250 ms`).
- **Audio-only probe**: Passed (`<= 0.28`).
- **Runtime (CPU, including `v2_repaired` `keep` cache build)**:
  - `pooled` run (`18:08:20`–`18:24:47`, including 1,600-trial preprocessing): `~16m 27s` total (`~2m 54s` for all 3 decoders after dataset build: Ridge `38s`, Forward TRF `55s`, CCA `81s`).
  - `per_subject` run (`18:24:51`–`18:27:22`, reading cached `v2_repaired` `.npz`): `~2m 31s` total (`~5s` load, Ridge `32s`, Forward TRF `36s`, CCA `78s`).

---

## 2. Pooled vs. Personalized (`per_subject`) Summary Table

| Method | Fit Mode | Real Acc | Real Bal Acc | Zero Acc (Bal) | Shuffled Acc | Mismatched Acc | Trial-Clustered `Δ` vs Shuffled [95% CI] | Trial-Clustered `Δ` vs Mismatched [95% CI] |
|---|---|---:|---:|---:|---:|---:|---|---|
| Ridge | `pooled` | `0.2522` | `0.2522` | `0.2381` (`0.2500`) | `0.2411` | `0.2471` | `+0.0111` `[-0.0040, +0.0263]` | `+0.0051` `[-0.0115, +0.0189]` |
| Forward TRF | `pooled` | `0.2537` | `0.2534` | `0.2381` (`0.2500`) | `0.2477` | `0.2449` | `+0.0060` `[-0.0081, +0.0218]` | `+0.0089` `[-0.0073, +0.0254]` |
| CCA | `pooled` | `0.2527` | `0.2530` | `0.2381` (`0.2500`) | `0.2427` | `0.2545` | `+0.0100` `[-0.0032, +0.0238]` | `-0.0018` `[-0.0150, +0.0122]` |
| Ridge | `per_subject` | `0.2560` | `0.2558` | `0.2381` (`0.2500`) | `0.2434` | `0.2551` | `+0.0126` `[-0.0007, +0.0290]` | `+0.0009` `[-0.0144, +0.0161]` |
| Forward TRF | `per_subject` | **`0.2649`** | **`0.2648`** | `0.2381` (`0.2500`) | `0.2405` | `0.2565` | **`+0.0244`** `[+0.0102, +0.0398]` | `+0.0084` `[-0.0084, +0.0255]` |
| CCA | `per_subject` | `0.2561` | `0.2562` | `0.2381` (`0.2500`) | `0.2449` | `0.2472` | `+0.0113` `[-0.0049, +0.0273]` | `+0.0089` `[-0.0055, +0.0259]` |

- **Zero-EEG prediction distribution**: `{'0': 8000, '1': 0, '2': 0, '3': 0}` (100% slot-0 tie-breaking; `balanced_accuracy = 0.2500`).
- **Real prediction distributions** (uniform across all 4 slots):
  - `pooled`: Ridge `{0:1944, 1:2004, 2:2001, 3:2051}`, TRF `{0:1932, 1:2070, 2:1961, 3:2037}`, CCA `{0:2002, 1:1982, 2:2046, 3:1970}`.
  - `per_subject`: Ridge `{0:1938, 1:2031, 2:2020, 3:2011}`, TRF `{0:1962, 1:2041, 2:1968, 3:2029}`, CCA `{0:1962, 1:1986, 2:2044, 3:2008}`.

---

## 3. Per-Fold Accuracy & Selected Regularization (`pooled`)
- **Ridge**: Folds `00–04` = `0.2800` (`alpha=1e4`), `0.2537` (`1e7`), `0.2356` (`1e7`), `0.2288` (`1e2`), `0.2631` (`1e4`). Fold 0 inner-val curve: `{1e2: 0.2516, 1e3: 0.2516, 1e4: 0.2523, 1e5: 0.2469, 1e6: 0.2484, 1e7: 0.2375}`.
- **Forward TRF**: Folds `00–04` = `0.2787` (`alpha=1e7`), `0.2437` (`1e6`), `0.2444` (`1e1`), `0.2581` (`1e1`), `0.2437` (`1e7`). Fold 0 inner-val curve: `{1e1..1e3: 0.2336, 1e4..1e5: 0.2344, 1e6: 0.2359, 1e7: 0.2367}`.
- **CCA**: Folds `00–04` = `0.2725` (`reg=0.01`), `0.2531` (`1.0`), `0.2350` (`0.01`), `0.2394` (`0.1`), `0.2637` (`0.01`). Fold 0 inner-val curve: `{0.01: 0.2398, 0.1: 0.2398, 1.0: 0.2328, 10.0: 0.2211}`.

---

## 4. Per-Listener Accuracy Range (`per_subject`)
- **Ridge**: `[0.2200 (S12), 0.3000 (S02)]`; `S08 = 0.2800` (`Δ vs zero = +0.0700`).
- **Forward TRF**: `[0.2260 (S12), 0.3240 (S02)]`; `S14 = 0.3000`, `S08 = 0.2940` (`Δ vs zero = +0.0840`).
- **CCA**: `[0.2220 (S04/S16), 0.3080 (S10)]`; `S13 = 0.2980`, `S03 = 0.2780`, `S02 = 0.2760`.

---

## 5. EEG Signal Quality (`v2_repaired`, `keep`)
- `ch_mean`: `[-0.00012, +0.00013]`
- `ch_std` / `ch_rms`: `[0.9016, 0.9304]` across all 6 channels (`FC5, T7, CP5, FC6, T8, CP6`).
- `ch_exact_zero_frac`: `0.0` on all 6 channels.
- `bad_channel_trial_counts`: `[6 (FC5), 121 (T7), 1 (CP5), 22 (FC6), 52 (T8), 1 (CP6)]` out of 1,600 trials.

---

## 6. Interpretation & Next Step
1. **Both `pooled` (`25.22%`–`25.37%`) and `per_subject` (`25.60%`–`26.49%`) remain near `25%` chance.**
   - Expanding `alpha` to `1e7` yielded only `+1.0 pp` on pooled Ridge (`24.21% -> 25.22%`), and inner-validation curves are essentially flat (`~23.4%–25.2%`).
   - Personalized (`per_subject`) Forward TRF reached `26.49%` (`+2.44 pp` vs shuffled, 95% CI `[+0.0102, +0.0398]`), but its `95%` CI vs mismatched audio (`[-0.0084, +0.0255]`) still crosses zero.
2. **Critical Open Question**: We still have **not** tested whether `Ref-C` itself (nonlinear Dilated TCN + Pearson coupling) decodes `~39%` on this exact `v2_repaired` + `abs_time_pad` dataset, or whether `1–40 Hz` linear Ridge/TRF/CCA fails solely because `1–40 Hz` broadband EEG + 9 sparse taps cannot isolate `1–8 Hz` envelope tracking without a learned temporal filter.
3. **Recommended Next Diagnostic (1-fold, ~2 min)**:
   - Run **Fold 0 only** of `Ref-C` (`--folds 0`) on `v2_repaired` + `abs_time_pad` (`bad_ch_policy=keep`) to immediately determine whether `v2_repaired` reproduces `Ref-C`'s `~35–40%` decoding or drops to `25%`.
