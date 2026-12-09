# 03. Historical Results Validation

## 1. Metric Separation Rules
- **Principal metric**: 4-class **10-second pooled window accuracy** on the official 5-fold trial-content-disjoint within-subject split (`1,600` trials, `8,000` windows, chance = `25.00%`).
- **30-second trial-aggregated accuracy**: Sums predictions across 5 overlapping 10s windows per trial (`Ref-C seg1` reached `49.50%` fused / `50.50%` coupling at 30s vs `38.86%` at 10s). **Never** compare 30s trial-aggregated accuracy against 10s window accuracy.
- **LOSO vs Within-Subject**: Official MAESTRO within-subject splits share listeners across train/test (content-disjoint). LOSO holds out entire subjects.

---

## 2. Historical Figures Verification

| Historical Claim | Verified in Repo? | Exact Fold Values & Source | Critical Caveat / Audit Finding |
|---|---|---|---|
| **32ch Official 10s**: `50.09% ± 3.12%` | Yes | Folds 00–04: `0.5350, 0.5300, 0.4556, 0.4737, 0.5100`; `perm_null=0.2996`, `contrib=+0.2013` (`docs/BASELINE_FREEZE_v1.md:L14`, `docs/27:L35-42`) | Exceeds published `0.4757 ± 0.0408` ref; **used uncropped `DilatedEncoder` + `GroupNorm` (`RF=63`) before `CONF-002/003` discovered boundary artifact!** |
| **E0 6ch Official**: `43.44% ± 4.06%` | Yes | Folds 00–04: `0.4612, 0.4894, 0.3706, 0.4137, 0.4369`; `perm_null=0.3592`, `contrib=+0.0751` (`docs/E0_E5_REGRESSION_ANALYSIS.md:L9-33`) | **MAJOR CAVEAT**: Permutation null is `35.92%` (`+10.92 pp` above 25% chance!), leaving only **`+7.51 pp` real-minus-null**. Likely inflated by uncropped `GroupNorm` boundary artifact (`CONF-003`) + `SpatialHead` (`subset_car`, `v1_legacy`). `zero_eeg` was not measured for E0! |
| **E1–E5**: `34.86%, 34.14%, 35.61%, 28.82%, 32.04%` | Yes | All in `docs/E0_E5_REGRESSION_ANALYSIS.md:L14-18,59-66` | All **rejected** (`contrib` only `+0.57 pp` to `+1.62 pp` over permutation null). |
| **E6a/b/c**: `43.62%, 42.75%, 43.11%` | Yes | `docs/32_EXPERIMENTAL_RESULTS_50_PERCENT_ROADMAP.md:L19-22` | Built on uncropped `E0` (`perm_null=35.35%–35.92%`). `E6a` only `+0.18 pp` over E0 (`gb=0` in 4/5 folds). |
| **Ref-B (Wave1)**: `48.80%` | Yes | `docs/CONF_001:L4`, `docs/CONF_002:L4`, `scripts/23:L507` | **INVALIDATED**: `zero_eeg = 44.60%` (coupling `44.80%`), `contrib = +4.20 pp`. Proved in `CONF-003` to come from uncropped `DilatedEncoder` `GroupNorm` boundary padding + `CouplingHead` centering artifact. |
| **Ref-C seg1 (`v1_legacy`)**: `38.86%` | Yes | Folds 00–04: `0.3506, 0.3956, 0.4013, 0.3812, 0.4144`; `zero=0.2500`, `shuf=0.2497`, `mis=0.2435`, `ssdt=0.2461`, `tshift=0.2549` (`registry.json:L18-66`) | Cleanest validated baseline (`16/16` subjects > zero, `+13.86 pp` real-minus-zero). 30s trial-agg: `0.4950` fused / `0.5050` couple. |
| **Ref-C seg5 (`v1_legacy`)**: `39.45%` | Yes | Folds 00–04: `0.3937, 0.3794, 0.3931, 0.3956, 0.4106` (`std=0.0099`); `zero=0.2500`, `shuf=0.2452`, `mis=0.2422` (`registry.json:L69-113`) | Current clean 5-fold best (`+14.45 pp` real-minus-zero, `16/16` subjects). |
| **Ref-C `v2_repaired + legacy` (F0)**: `38.81%` | Partial | Fold 00 only: `0.3881`, `zero=0.2500`, `shuf=0.2512`, `ssdt=0.2469`, `tshift=0.2544`, `mis=0.2625`, `16/16` subjects | Proves `v2_repaired` subject-specific audio preserves Fold 00 performance under `legacy` alignment; Folds 01–04 still needed. |

## 3. Why `E0` (`43.44%`) Cannot Be Compared Directly Against `Ref-C` (`39.45%`) Without Controls
1. **Uncropped Boundary Artifact**: `E0` uses `AADModel` (`src/models/maestro_classification.py`) without cropping `bw=31` boundary samples. In `Ref-B`, this inflated accuracy to `48.80%` while `zero_eeg` jumped to `44.60%`!
2. **Spatial Head + Null Inflation**: `E0` had `perm_null = 35.92%` (`+10.92 pp` above chance), leaving only **`+7.51 pp` real-minus-null**, whereas `Ref-C seg5` has `zero_eeg = 25.00%` / `shuf = 24.52%`, giving **`+14.45 pp` real-minus-null** — nearly **2× the true signal contribution** of E0!
3. **Different Reference & Cache**: `E0` used `subset_car` + `v1_legacy`, whereas `Ref-C` uses `good_subset_car`.
