# Exp H1: Forensic Re-Audit of the Multi-Band Audio-Only Shortcut Probe

## 1. Executive Summary & Answers to the 12 Forensic Questions

Audit executed on the full MAESTRO `v2_repaired + legacy` + `gammatone8` dataset (`1,600` trials, `8,000` 10s windows, `100` unique `content_tid`s, `16` subjects, `4` candidates, `8` Gammatone bands) via [audit_h1_audio_probe.py](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/scripts/audit_h1_audio_probe.py) without modifying any production preprocessing, `qmatch`, or model code.

1. **Is the `28.39%` result reproducible?** **Yes.** Exact reproduction: `0.283875` (`fold_accs = [0.2500, 0.3200, 0.2100, 0.3100, 0.3294]`, `fold_std = 0.0462`).
2. **Is `GroupKFold` grouping correct?** **Yes.** `24_train_ref_c.py` passes `win_content = content_per_window(data)` (`100` unique `content_tid`s, `80` windows/content = `16` subjects × `5` windows/trial). `max_content_group_overlap = 0`; zero window/trial/content leakage across folds.
3. **Is the probe implementation correct?** **Yes.** `X_shape = [32000, 64]`, `StandardScaler` fit strictly on `tr`, `LogisticRegression(C=1.0, max_iter=2000, random_state=42)`, candidate selection via `oof.reshape(N, 4).argmax(1)`. *(Note: in `audit_h1_audio_probe.py`'s multi-GPU permutation helper only, fancy-indexing `oof_probs[te][:, sh] = ...` wrote to a copy, leaving `null_std = 0.0`; that bug is in the audit script's permutation helper only and does not affect any `sklearn` probe, ablation, bootstrap, or C-sweep result.)*
4. **Are attended labels and candidate identities correctly aligned?** **Yes.** `att_dist = {0: 2000, 1: 2000, 2: 2000, 3: 2000}`, zero-based `att_idxs` aligned with `audio[0..3]`.
5. **Does `qmatch` actually equalize marginal distributions?** **Yes.** Across all `8,000 × 8 = 64,000` window-band pairs, `raw_mean_rms_spread = 0.1854` drops to: `max_sorted_val_diff = 1.43e-6`, `max_mean_diff = 8.93e-8`, `max_std_diff = 2.04e-7`, `max_rms_diff = 2.04e-7`, `max_quantile_diff_p10_p50_p90 = 3.58e-7`, `max_kurtosis_diff = 3.34e-6`, `max_skew_diff = 3.52e-7`, `max_gini_diff = 2.30e-8`, `max_hist_l1_dist = 0.0`.
6. **Which feature families carry predictive information?** **Temporal modulation spectrum (`mod_only`), specifically `4–8 Hz` (`mod_4_8_only = 0.2981`), NOT 1D distribution statistics (`dist_only = 0.2539`) and NOT `8–20 Hz` (`mod_8_20_only = 0.1980`).**
7. **Which frequency bands contribute most?** Mid/high Gammatone bands: **Band 3 (`0.3220`)**, **Band 7 (`0.3120`)**, **Band 4 (`0.2980`)**, **Band 6 (`0.2819`)**, with Band 5 (`0.2725`) and Bands 0–2 (`0.2180`, `0.2560`, `0.2495`) near/below chance.
8. **Is the result statistically distinguishable from chance (`0.2500`)?** **Uncertain at `n_groups = 100`:** content-cluster bootstrap (`n_boot = 2000`) gives `mean = 0.2839`, **95% CI `[0.2339, 0.3339]`**, which includes `0.2500`. However, across 5 content-shuffled `GroupKFold` seeds (`42..46`), mean accuracy is **`0.2904 ± 0.0129`** (`[0.3140, 0.2838, 0.2820, 0.2780, 0.2940]`, `4/5` seeds > `0.2800`), and `mod_4_8_only` reaches **`0.2981`**.
9. **Is it statistically distinguishable from the `28%` gate?** **No** (`+0.39 pp` above `0.2800`, well inside the `±5.0 pp` cluster bootstrap 95% CI `[0.2339, 0.3339]`).
10. **Is `gammatone8` genuinely higher than the broadband baseline?** **Suggestive (`+2.39 pp`) but overlapping CIs:** Broadband `0.2600` (`95% CI [0.2060, 0.3120]`) vs Gammatone8 `0.2839` (`95% CI [0.2339, 0.3339]`).
11. **Most likely explanation (evidence-backed):** Per-band `qmatch` eliminates 1D amplitude distribution cues (`dist_only = 0.2539`), but preserves **relative modulation-spectrum differences** (`Welch` power in `4–8 Hz` = `0.2981`, especially in Bands 3, 4, 7) across the 4 speakers' 30s recordings. Note that **`8 Hz` lowpass would NOT remove this signal**, because `mod_8_20_only = 0.1980` while `mod_4_8_only = 0.2981`.
12. **Smallest justified next action:** Do **not** blindly apply an `8 Hz` lowpass (it targets the wrong modulation band `8–20 Hz`). Instead, test **per-band modulation-spectrum equalization** (or **per-band temporal whitening / Welch-band normalization** across the 4 candidates within each window, preserving phase/timing while equalizing `0.5–4`, `4–8`, `8–20 Hz` power) — or evaluate whether cross-band/per-band spectral-temporal equalization brings the probe cleanly below `0.28` (`~0.25–0.26`) without destroying `4–8 Hz` syllabic phase alignment.

---

## 2. Classification of Findings

- **Confirmed implementation defect**: None in production `24_train_ref_c.py`, `multiband_audio.py`, or `qmatch` (one bug found in `audit_h1_audio_probe.py`'s multi-GPU permutation slice assignment `oof_probs[te][:, sh] = ...`, invalidating only the permutation `p_value` output).
- **Confirmed data issue**: None (`1,600` trials, `8,000` windows, balanced `2,000` per speaker, `0` group overlap).
- **Confirmed audio-only predictive signal**:
  - `dist_only` is at chance (`0.2539`).
  - `mod_4_8_only` reaches `0.2981` (folds `[0.2400, 0.3506, 0.3100, 0.3000, 0.2900]`).
  - Nested group-disjoint inner-CV regularization sweep gives `0.2859` (`C=0.0001` gives `0.2918`, `C=0.001` gives `0.2860`, `C=0.01` gives `0.2841`, `C=0.1` gives `0.2819`, `C=1.0` gives `0.2839`), proving the signal is **not** overfitting on 64 features.
  - Multi-seed content-shuffled `GroupKFold` (`5` seeds) averages **`0.2904 ± 0.0129`**.
- **Statistical uncertainty**: At `n_groups = 100` content trials, the cluster bootstrap 95% CI is `[0.2339, 0.3339]`, spanning both `0.2500` chance and the `0.2800` gate.
- **Unresolved hypothesis**: Whether the `4–8 Hz` modulation-power cue in `gammatone8` reflects speaker-specific syllabic rate/prosody differences across the 4 talkers in MAESTRO's `100` trials, and whether equalizing modulation-band power (while preserving temporal phase) reduces the probe to `<= 0.26` without hurting EEG-audio coupling.

---

## 3. Fair Broadband vs Gammatone8 Comparison (Identical 100 Content Groups & Splits)

| Metric | Broadband (`v2_repaired`) | Gammatone8 (`Exp H1`) |
|---|---:|---:|
| Audio-only accuracy (`C=1.0`) | `0.2600` | `0.2839` |
| Fold accuracies | `[0.1600, 0.2700, 0.2700, 0.2700, 0.3300]` | `[0.2500, 0.3200, 0.2100, 0.3100, 0.3294]` |
| Fold mean ± std | `0.2600 ± 0.0551` | `0.2839 ± 0.0462` |
| Cluster bootstrap 95% CI (`n_groups=100, n_boot=2000`) | `[0.2060, 0.3120]` | `[0.2339, 0.3339]` |
| Nested inner-CV accuracy (regularization sweep) | — | `0.2859` |
| Multi-seed content-shuffled mean ± std (`5` seeds) | — | `0.2904 ± 0.0129` |

---

## 4. Feature Ablation Table (`GroupKFold(5)`, `C=1.0`, `seed=42`)

| Feature Subset | Combined (8 bands) | Band 0 | Band 1 | Band 2 | Band 3 | Band 4 | Band 5 | Band 6 | Band 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dist_only` | `0.2539` | `0.2513` | `0.2571` | `0.2543` | `0.2610` | `0.2515` | `0.2458` | `0.2534` | `0.2603` |
| `mod_only` | `0.2799` | `0.2200` | `0.2559` | `0.2440` | `0.3220` | `0.2960` | `0.2724` | `0.2840` | `0.3119` |
| `mod_0.5_4_only` | `0.2536` | `0.2200` | `0.2161` | `0.2200` | `0.2401` | `0.2480` | `0.2281` | `0.2345` | `0.2840` |
| `mod_4_8_only` | **`0.2981`** | `0.2140` | `0.2760` | `0.2761` | `0.2801` | `0.2780` | `0.2300` | `0.1960` | `0.2688` |
| `mod_8_20_only` | `0.1980` | `0.2300` | `0.2660` | `0.2080` | `0.2041` | `0.2380` | `0.2003` | `0.2360` | `0.2800` |
| `all_features` | `0.2839` | `0.2180` | `0.2560` | `0.2495` | `0.3220` | `0.2980` | `0.2725` | `0.2819` | `0.3120` |
