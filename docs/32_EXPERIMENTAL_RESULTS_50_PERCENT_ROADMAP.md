# Experimental Results & Staged Execution Ledger: 50% 6-Channel Roadmap

> **Montage Disclaimer**: All 6-channel results below use `temporal_6ch_fc_cp` (`FC5, T7, CP5 | FC6, T8, CP6`), a retrospective MAESTRO lateral-temporal proxy (`FT7, TP7, FT8, TP8` are absent in MAESTRO). They do **not** directly establish physical C-shaped ear hardware performance.

---

## 1. Completed & Verified Experimental Baseline Ledger (`w=10s, h=5s`, Within-Subject, `seed=42`)

| Exp ID | Montage (`C`) | Architecture / Change | Params | Mean Acc ± Std | Mean Null | Mean Contrib | Paired Δ vs `E0` | Status / Verdict |
| :--- | :-: | :--- | :-: | :-: | :-: | :-: | :-: | :--- |
| `Official-32ch` | 32 | Official `AADModel` (`MNE` ref/interp) | 9,886 | `50.09% ± 3.12%` | `29.96%` | `+20.13 pp` | `+6.65 pp` | Reference upper bound (published: `47.57% ± 4.08%`) |
| **`E0` (Control)** | **6** | **Frozen `AADModel` (`subset_car`)** | **9,678** | **`43.44% ± 4.06%`** | **`35.92%`** | **`+7.51 pp`** | **—** | **Immutable 6ch baseline (`73.5%` retention)** |
| `E1` | 6 | Replaced backbone w/ Multi-Scale TCN | 12,574 | `34.86% ± 5.49%` | `33.53%` | `+1.34 pp` | `-8.58 pp` | Regressed — do not replace `DilatedEncoder` |
| `E2` | 6 | `E1` + 4-band Spectral (concat) | 15,142 | `34.14% ± 8.61%` | `33.56%` | `+0.57 pp` | `-9.30 pp` | Regressed |
| `E3` | 6 | `E1` + Bilateral Spatial (concat) | 14,270 | `35.61% ± 6.06%` | `33.99%` | `+1.62 pp` | `-7.83 pp` | Best among `E1–E5`, still below `E0` |
| `E4` | 6 | `E1` + Spectral + Bilateral (concat) | 16,566 | `28.82% ± 3.66%` | `28.20%` | `+0.62 pp` | `-14.62 pp` | Regressed |
| `E5` | 6 | `E1` + Spectral + Bilateral (gated) | 17,385 | `32.04% ± 4.84%` | `31.26%` | `+0.78 pp` | `-11.40 pp` | Regressed (`contrib` collapsed) |
| `E6a-frozen` | 6 | Pretrained `E0` + Bilateral residual (`frozen`) | 11,119 | `43.62% ± 4.24%` | `35.92%` | `+7.70 pp` | `+0.18 pp` | Non-regressing, small gain on Fold 01 (`+0.75 pp`) |
| `E6a-finetune` | 6 | Pretrained `E0` + Bilateral residual (`finetune`) | 11,119 | `43.62% ± 4.09%` | `35.92%` | `+7.70 pp` | `+0.18 pp` | Only Fold 04 moved (`+0.93 pp`); inconclusive |
| `E6b-frozen` | 6 | Pretrained `E0` + 1–8 Hz FIR residual (`frozen`) | 11,403 | `42.75% ± 5.80%` | `35.35%` | `+7.40 pp` | `-0.69 pp` | Overfit Fold 02 (`-4.56 pp`) |
| `E6c-frozen` | 6 | Pretrained `E0` + Both residuals (`frozen`) | 12,844 | `43.11% ± 4.70%` | `35.56%` | `+7.55 pp` | `-0.33 pp` | Inconclusive |

---

## 2. Recommended Staged Execution Order (Highest Expected Signal-to-Compute Ratio First)

> **Rule**: Implement and run **one stage at a time**. Only carry forward changes that beat `E0` (`43.44%`) on inner-validation contribution and show positive paired fold-level improvements while passing all EEG/audio shortcut controls.

1. **Wave 1 (Fast Diagnostics & Training Objective — Zero New Dataset Downloads, ~25 min total on T4)**:
   - **`Ref-Diag` + `Ref-B/C`**: Signal-level audit of `subset_car` vs. `good_subset_car` vs. `robust_median_car` (`< 2 min`), plus 5-fold `E0` check on the cleanest hardware-faithful reference.
   - **`A3-diag` + `A3b`**: Lag sweep (`0..400 ms`) on frozen `E0` inner-val (`< 2 min`), followed by 5-tap causal multi-lag `CouplingHead` (`+64` params).
   - **`A2b–A2d`**: Within-window `couple_logits` InfoNCE + hard-negative margin ranking (targets the exact Fold 02/03 `contrib` collapse where `E0` lost `~10 pp` vs. Folds 00/01/04!).
   - **`A1a`**: `Envelope + Half-Wave Rectified Acoustic Onset` (computed directly from cached 64 Hz envelopes — zero FLAC downloads, strict per-dim `qmatch` + `audio_only_probe`).
2. **Wave 2 (Multi-Band EEG & Bilateral Interaction — Zero Downloads, ~25 min on T4)**:
   - **`E7a–E7d`**: Trial-level zero-phase SOS sub-band residual (`Delta/Theta/Alpha/Beta`, with band-envelope option for Alpha/Beta) on top of `E0`.
   - **`E8a–E8c` & `E9a–E9c`**: Compact bilateral interaction & symmetric spatial pre-filtering.
3. **Wave 3 (Rich Acoustic/Phonetic Views — Requires 1-Time Download of 400 Stimulus FLACs, ~350 MB)**:
   - **`A1b–A1d`**: 8-band ERB Gammatone sub-envelopes + cached `wavlm-base` features (with strict train-fold PCA `768 -> 16`, per-dimension across-candidate `qmatch`, and `audio_only_probe <= 28%` gate) + exact `audio_t0` device start-offset padding check.
4. **Wave 4 (Validated Combination + Full 7-Control Battery + Multi-Seed Confirmation)**:
   - Combine **only** independently validated winners from Waves 1–3; run all 7 negative controls (`real`, `zero`, `shuffled_time`, `mismatch`, `wrong_labels`, `slot_perm`, `time_shift`) and seeds `42, 43, 44`.
