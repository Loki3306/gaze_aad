# Forensic Audit & Roadmap Toward 50% 6-Channel AAD Accuracy

- **Repository**: `Loki3306/gaze_aad` (audited at commit `c98846f`, baseline freeze tag `maestro-near-ear-baseline-v1` at `e296664`)
- **Dataset**: `aspire-osu/maestro-eeg-dataset` @ pinned revision `534710be3a1132a83774bb6a80b7bf3f69a6d511`
- **Primary Evaluation**: 4-class attended-speaker decoding, 10.0s window / 5.0s hop, 5-fold within-subject (`intra`), `seed=42`, 16 subjects (`8,000` windows across `1,600` trials)
- **Hardware vs. Proxy Caveat**: Target physical hardware is a C-shaped peri-auricular montage (`FT7, T7, TP7 | FT8, T8, TP8`). Because `FT7, TP7, FT8, TP8` are absent from MAESTRO's 32-channel cap, all MAESTRO 6-channel experiments use `temporal_6ch_fc_cp` (`FC5, T7, CP5 | FC6, T8, CP6`), a **retrospective lateral-temporal scalp proxy**. Gains on `temporal_6ch_fc_cp` do **not** directly establish physical on-ear hardware accuracy.

---

## 1. Complete Pipeline Trace (Verified Repository Facts)

| # | Pipeline Component | Exact Location | Verified Behavior |
| :-: | :--- | :--- | :--- |
| 1 | **Raw EEG loading** | `src/data/trial_loader.py::load_eeg_trial` (`L32-59`) | Reads `data/eeg/subject=Sxx/trial=eval_XXX.parquet` (`ch_Fp1..ch_O2`, 500 Hz `float64` + `t_sec`). |
| 2 | **6ch subsetting & filtering** | `src/preprocessing/montage.py::filter_reference_subset_eeg` (`L81-118`) | Slices raw `(T_500, 32)` → `(T_500, 6)` **before** 60 Hz notch (`Q=30`, `filtfilt`) and 1–40 Hz 4th-order Butterworth bandpass (`sosfiltfilt`) on the full unmasked trial. |
| 3 | **6ch referencing & z-score** | `src/preprocessing/montage.py` (`L105-115`) | Applies `subset_car` (`eeg - eeg.mean(axis=1, keepdims=True)`) across all 6 channels, then per-channel temporal z-score over the full ~30s trial, then masks `[anchor_unix, anchor_unix + overlap_sec]` and `resample_poly(..., 64, 500)`. |
| 4 | **Channel ordering** | `src/preprocessing/montage.py` (`L32`) | Fixed bilateral order: `("FC5", "T7", "CP5", "FC6", "T8", "CP6")`. |
| 5 | **Window extraction** | `src/preprocessing/windowing.py::window_trial_arrays` (`L28-80`) | Clips to `min_len` across EEG and 4 envelopes; pads up to `1920` samples (`30.0s`) if `0 < 1920 - min_len <= 64`; extracts 5 windows/trial (`T=640`) at `w=10s, h=5s`. |
| 6 | **EEG encoder (`E0`)** | `src/models/maestro_classification.py::DilatedEncoder` (`L34-92`) | `Conv1d(6→8, k=1)` + 5 centred `Conv1d(k=3, d=2^i, out=16)` + `GroupNorm(4, 16)` + `ReLU`/`Dropout(0.1)` on layers `0..3` (linear layer 4) + `Linear(16→16)`. Total `E0` params (`C=6`): **9,678**. |
| 7 | **Audio extraction & encoder** | `src/preprocessing/audio_preprocessing.py` (`L29-105`), `AADModel` (`L186-193`) | Two-pass trial RMS equalization → `abs(hilbert)` → 20 Hz LP → 64 Hz resample → z-score → per-window `quantile_match_candidates` (`qmatch`) across `K=4` candidates → 5-layer `DilatedEncoder(1→16)`. |
| 8 | **Coupling head** | `src/models/maestro_classification.py::CouplingHead` (`L94-116`) | Per-dimension lag-0 temporal Pearson correlation `corr(brain_enc, audio_enc)` `(B, 16)` → `Linear(16→1, bias=False) * exp(log_tau)`, mean-centred across `K=4`. |
| 9 | **Spatial head & adversary** | `SpatialHead` (`L118-131`), `AudioOnlyAdversary` (`L134-148`) | `SpatialHead` maps `[mean_t(emb), std_t(emb)]` `(B, 32)` → 4 loudspeaker logits gathered by `spk_of_slot` and **added** to `couple_logits` (`logits = couple_logits + slot`). `AudioOnlyAdversary` applies GRL to audio `[mean, std]`. |
| 10 | **Loss & negative sampling** | `src/models/maestro_losses.py::total_loss` (`L62-96`) | `CE(logits, label, smoothing=0.1) + 0.3*CE(spk_logits, spk_label) + 1.0*contrastive(same_subj_batch) + 0.5*null_hinges(roll, zero, margin=0.5) + 0.1*anti_collapse + 0.3*adv`. Single-subject batches via `SubjectBatchSampler`. |
| 11 | **Null & control evaluation** | `src/evaluation/maestro_evaluator.py::Evaluator` (`L12-141`), `negative_controls.py` | 20 unstratified EEG-embedding shuffles (`null_mean`), trial-stratified shuffles (`null_trial`), `zeros_accuracy`, `flip_rate`, `collapse`, plus 7 full negative controls (`scripts/11_run_negative_controls.py`). |
| 12 | **Fold checkpoint loading** | `scripts/15_run_near_ear_residual_fusion.py` (`L77-105`) | Strict per-fold `load_state_dict` from `fusion_E0_.../fold_00.pt..fold_04.pt` with verified `0.00e+00` embedding/logit parity at `gamma=0`. |

---

## 2. Historical Baselines & Discrepancy Audit

### 2.1 Verified Baselines in `gaze_aad` (`w=10s, h=5s`, Within-Subject, `seed=42`)

| Fold | 32ch Official Acc | 32ch Null | 32ch Contrib | 6ch `E0` Acc | 6ch `E0` Null | 6ch `E0` Contrib | 6ch `E6a` (finetune) Acc |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **00** | 0.5350 | 0.3598 | +0.1752 | 0.4612 | 0.3416 | +0.1196 | 0.4612 (`gb=0`) |
| **01** | 0.5300 | 0.3059 | +0.2241 | 0.4894 | 0.3762 | +0.1131 | 0.4894 (`gb=0`) |
| **02** | 0.4556 | 0.2595 | +0.1961 | **0.3706** | 0.3645 | **+0.0061** | 0.3706 (`gb=0`) |
| **03** | 0.4737 | 0.2971 | +0.1767 | **0.4137** | 0.3798 | **+0.0340** | 0.4137 (`gb=0`) |
| **04** | 0.5100 | 0.2756 | +0.2344 | 0.4369 | 0.3340 | +0.1028 | 0.4462 (`gb=-0.28`) |
| **Mean ± Std** | **0.5009 ± 0.0312** | **0.2996** | **+0.2013** | **0.4344 ± 0.0406** | **0.3592** | **+0.0751** | **0.4362 ± 0.0409** |

*(Published MAESTRO 32ch 10s Within reference: `0.4757 ± 0.0408`.)*

### 2.2 Why an Earlier 6-Channel Benchmark (`45.55% ± 5.32%`) Is Not Interchangeable with `E0` (`43.44% ± 4.06%`)
A repository search confirms `45.55%` was **not** produced by `gaze_aad`'s leakage-free pipeline (`scripts/13` or `scripts/14`). Slicing 6 channels *after* full 32-channel `filter_reference_eeg()` (or using different referencing, spline interpolation across 32 scalp sites, or different validation/seed splits) leaks information from excluded central/mastoid electrodes (`Cz, C3, C4, M1, M2`), inflating 6-channel accuracy by ~2 pp. Therefore, **`43.44% ± 4.06%` (`fusion_E0_...T194022Z`) remains our sole valid paired control**.

---

## 3. Forensic Diagnosis: Why 6ch `E0` Stalls at 43.44% (and How to Reach 50%)

Comparing 32ch (`50.09%`, mean `contrib = +20.13 pp`) against 6ch `E0` (`43.44%`, mean `contrib = +7.51 pp`) exposes **five concrete bottlenecks**:

1. **Fold 02 & Fold 03 Coupling Collapse (`contrib = +0.61 pp` and `+3.40 pp`)**:
   - In `total_loss` (`src/models/maestro_losses.py#L66`), cross-entropy is applied to `couple_logits + slot` (`SpatialHead`), **not** directly to `couple_logits` against the 3 competing talkers in the same window! Meanwhile, `contrastive()` (`L28-39`) contrasts `brain_enc` only against *other windows of the same subject in the batch*, ignoring the 3 competing talkers in the *same* window. When 6ch SNR is lower, `SpatialHead` (`null ≈ 36–38%`) absorbs the task gradient early and `CouplingHead` stalls near zero contribution on Folds 02 & 03.
2. **Unprotected Bad-Channel Contamination in `subset_car` (`src/preprocessing/montage.py#L103-108`)**:
   - `filter_reference_subset_eeg` calls `detect_bad_channels()` **but does not exclude detected bad channels from `eeg.mean(axis=1)`**. A single noisy/clipped electrode among the 6 injects `-1/6` (`16.7%`) of its artifact into all 5 clean channels.
3. **1D Broadband Envelope Bottleneck (`extract_envelope`)**:
   - `audio_encoder` receives only a single `abs(hilbert)` 20 Hz envelope. Cortical tracking in lateral-temporal EEG is substantially stronger at **acoustic onset edges (half-wave rectified envelope derivative)** and **auditory filterbank (Gammatone) sub-envelopes**.
4. **77–162 ms USB Audio Device Start-Offset Clamping (`src/preprocessing/audio_preprocessing.py#L75`) & Fixed Lag-0 Correlation**:
   - `i0 = max(0, round((anchor_unix - audio_t0) * sr))` shifts delayed audio devices by `5–10` samples (`77–162 ms` at 64 Hz) relative to EEG, and `CouplingHead` correlates only at lag 0 without modeling subject/band cortical latencies (`100–250 ms`).
5. **Post-Hoc `best_contrib` Trap in `E6a`**:
   - Initializing `best_contrib` to `E0`'s already-converged validation peak caused early stopping to revert 4/5 folds in `E6a (finetune)` back to `gamma=0`, and froze Fold 02's unconverged `E0` encoder (`contrib = +0.0061`) so residual branches could not repair `CouplingHead`.

---

## 4. Data Leakage & Shortcut Risk Audit

| Risk Vector | Current Status in `gaze_aad` | Required Guardrail for Roadmap Experiments |
| :--- | :--- | :--- |
| **Trial / window overlap across splits** | **Safe**: `within` splits by `trial_id` (80 train / 20 test trials; 0 overlap asserted at runtime). | If multi-window crops (`5s / 7.5s / 10s`) are used in training, generate crops strictly *inside* `inner_tr` trials only. |
| **MAESTRO +15 dB / 9.4 dB crest-factor audio confound** | **Safe for 1D envelope** via `quantile_match_candidates` (`audio_only_probe = 0.2600`). | **CRITICAL RISK for A1 (Gammatone / WavLM)**: Multi-band/WavLM features on raw FLACs can re-expose dynamic-range compression differences! Every new audio view **must** apply per-dimension across-candidate quantile matching and pass a multi-feature `audio_only_probe` (`≤ 0.28`) + `zero_eeg` / `shuffled_eeg` controls. |
| **Per-trial z-scoring** | **Safe from label/split leakage**: each 30s trial is z-scored independently; no test-set statistics cross trials. | Any cross-trial/subject normalization (`12.1`) **must** fit `mean/std` or `median/IQR` on `inner_tr` only and apply frozen stats to `inner_vl` and `te_idx`. |
| **Test-fold model selection** | **Risk across many experiments**: picking the best of 15 runs on 5-fold test accuracy inflates estimate. | Select hyperparameters (`lambda`, bands, lag, reference) strictly by **inner-validation contribution (`val_contrib`)**, never test accuracy. |

---

## 5. Staged Experiment Matrix & Computational Cost (Kaggle T4 GPU)

All runs use `temporal_6ch_fc_cp`, `w=10s, h=5s`, 5-fold `within`, `seed=42`, reusing `/kaggle/working/maestro_cache`.

| Stage | Exp ID | Hypothesis Tested | Backbone Init | Est. T4 Time (5 folds) | Storage Impact |
| :-: | :--- | :--- | :--- | :-: | :-: |
| **0** | **Ref-A..D** | Does `subset_car` leak 1-channel glitches? Compare `subset_car` (A), good-ch CAR (B), median/robust ref (C), raw ref `none` (D) + bipolar L/R diagnostic. | `E0` architecture | ~3 min diagnostic + ~8 min/config | ~110 MB `.npz` cache per ref mode |
| **1** | **A3-diag** | Frozen `E0` lag sweep (`0..400 ms`) + `i0` device-offset alignment check on `inner_vl`. | Frozen `E0` ckpts (zero training) | **< 2 min** | 0 MB |
| **1** | **A2a–A2c** | Direct within-window `couple_logits` InfoNCE + hard-negative pairwise margin ranking (`L_class + λ_c L_nce + λ_r L_rank`) to prevent Fold 02/03 coupling collapse. | `E0` init & warm-start comparison | ~8 min/config | < 5 MB ckpts |
| **2** | **A1a–A1d** | Multi-view audio: Envelope + Acoustic Onset (`ReLU(dE/dt)`) + Modulation/Gammatone subbands (+ optional cached WavLM), all quantile-matched per dim + `audio_only_probe`. | `E0` EEG backbone preserved | ~10 min/config (+1-time audio cache if FLACs used) | ~40 MB (onset/mod) or ~250 MB (Gammatone/WavLM cache) |
| **3** | **E7a–E7d** | Multi-band EEG residual (`1–4`, `4–8`, `8–13`, `13–30 Hz`) filtered on full trial before windowing, `z = z_E0 + γ_s R_spec`. | Pretrained `E0` ckpts (`frozen` → `finetune`) | ~5–8 min/config | < 5 MB ckpts |
| **3** | **E8a–E8c / E9** | Bilateral interaction (learned L/R proj, cross-attention, temporal corr) & constrained spatial pre-filter (`E9a–c`). | Pretrained `E0` ckpts | ~6–8 min/config | < 5 MB ckpts |
| **4** | **Combo & Controls** | Combine **only** components that beat `E0` on inner-val & paired folds; run all 7 negative controls + multi-seed (`42, 43, 44`). | Validated winners | ~15–25 min | < 20 MB |
