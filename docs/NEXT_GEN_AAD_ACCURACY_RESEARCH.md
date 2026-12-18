# Next-Generation Causal AAD Accuracy Roadmap (2024–2026 Literature Synthesis)

This document records the research findings and controlled experimental roadmap designed to push our 6-channel causal EEG + Gaze + IMU AAD system beyond its current baseline (`LOTO 50.91% / LOSO 47.70% / DD-LOSO 45.31%` 4-way 10 s; `72.16% / 71.06% / 67.37%` 2-way 10 s).

---

## 1. Current Bottlenecks Diagnosed

| Regime | EEG-only 4w 10s | Multimodal (`eeg+imu+gaze`) 4w 10s | Multimodal 2w 10s | Primary Bottleneck |
| :--- | :---: | :---: | :---: | :--- |
| **LOTO** | `41.44%` | `50.91%` | `72.16%` | Audio representation (8-band Gammatone only) + coarse 5-seg correlation |
| **LOSO** | `37.97%` | `47.70%` | `71.06%` | Cross-subject 6-ch EEG spatial covariance shift (`-3.5%` drop) |
| **DD-LOSO** | `34.50%` | `45.31%` | `67.37%` | Unseen subject + unseen story generalization (`-6.9%` drop vs LOTO) |

---

## 2. Literature-Backed Upgrades (2024–2026)

1. **Experiment A — Causal Online Euclidean / Riemannian Alignment (`scripts/87_causal_ea_ablation.py`, `src/preprocessing/causal_ea.py`) — [TESTED: NEGATIVE ON 6-CH MONTAGE, DO NOT REPEAT]:**
   - *Basis:* ICASSP 2026 EEG-AAD Challenge cross-subject/cross-session solutions (Euclidean Alignment / Riemannian Tangent-Space).
   - *Method:* Per-subject chronological causal EMA spatial covariance whitening $\tilde{C}_i^{-1/2} X_i$ (`ema_alpha=0.08`, `shrinkage=0.05`).
   - *Observed Result (Kaggle T4 x2, full 8,000 windows, LOTO 5-fold, `470.7s`):*
     - **4-way 10 s:** `41.44%` (Baseline) $\rightarrow$ **`36.23%`** (`-5.21%` degradation)
     - **4-way 30 s:** `53.69%` (Baseline) $\rightarrow$ **`45.19%`** (`-8.50%` degradation)
     - **2-way 10 s:** `64.95%` (Baseline) $\rightarrow$ **`60.64%`** (`-4.31%` degradation)
     - **2-way 30 s:** `75.38%` (Baseline) $\rightarrow$ **`67.81%`** (`-7.57%` degradation)
   - *Mechanistic Root Cause:* Unlike 64-channel dense scalp caps (where spatial whitening removes local volume conduction), on our sparse 6-channel bilateral montage (`FC5, T7, CP5` vs `FC6, T8, CP6`), full $6 \times 6$ whitening forces inter-hemispheric and fronto-temporal covariances to $I_6$, destroying the auditory dipole projection and hemispheric lateralization cues needed by `RefCAADModel`'s spatial stem. **Conclusion: Reject full-matrix EA for sparse 6-ch EEG.**

2. **Experiment B — Warm-Anchored Bilateral + Segmented Multi-Lag Cortical `RefCAAD` with `L3` Multi-Lag CLIP (`src/models/multilag_onset_aad.py`, `scripts/88_multilag_onset_aad.py`):**
   - *Forensic Post-Mortem of Scratch TCN v1 (`25.70%`) & v2 (`26.81%`, `364.6s/fold`) — DO NOT REPEAT:*
     1. **Data alignment verified clean:** `b2_packed_8000.npz` (`audio` min `-2.17`, max `+8.40`, std `0.993`, `4–8 Hz` modulation-equalized & quantile-matched) is 100% row- and speaker-slot-aligned with `stage3_6_oof_predictions.npz['y_all']` (frozen `h1b_s100/fold_00.pt` scores `45.31%` on Fold 0 `outer_test`; note `b2_packed_8000.npz['att_idxs']` is a dummy all-zero array and must be ignored).
     2. **Missing `SubjectBatchSampler` + `L3` objective:** `H1b` (`40.34%` 1-seed `s100`, `41.44%` 3-seed `s42+s100+s2026`) requires single-subject mini-batches (`batch_size=32`) with `32x32` trial-disjoint within-subject CLIP InfoNCE (`w_clip=1.0`, `31` cortical negatives/window), trial-disjoint `null_hinges` (`w_null=0.5`), FP32 VICReg `anti_collapse` (`w_vic=0.1`), `SpatialHead` auxiliary regularization (`w_aux=0.3`, training only), and `real - perm_null` inner-val selection. Training from scratch on 4-slot random-batch `CrossEntropy` alone (`3` negatives/window) overfits `-18 dB` SNR 6-ch EEG on `train_52` and collapses to `~26%` on unseen stories.
     3. **Multi-cycle `0–375 ms` boxcar comb-filtering:** Initializing uniform weights across `0..375 ms` with a shared `w_ch` comb-filters out `>92%` of `4–8 Hz` oscillatory speech-envelope tracking right at epoch 0, and mixing un-quantile-matched `16`-band finite differences before unit-norm Pearson `corr` breaks normalization while inflating runtime 8x.
   - *v3 Architecture & Audit §3.2 Fix:*
     - Preserves exact `RefCAADModel` (`H1b`) `DilatedEncoder` (`GroupNorm`, `6->8->16`, symmetric boundary crop `640->578`) + per-band Pearson `corr` on the `8` quantile-matched bands.
     - Adds a zero-initialized (`gamma_bi=0`) shared-weight 3-ch Bilateral Hemispheric Residual branch `[h_L - h_R, h_L + h_R]` (`FC5/T7/CP5` vs `FC6/T8/CP6`).
     - Adds warm-anchored `SegmentedMultiLagCouplingHead` (`n_segments=5`, `lags=(0, 4, 8, 12)` = `0, +62.5, +125, +187.5 ms` quarter-wave quadrature basis, `lag_res_w` initialized at `0.0`) and upgrades `L3` `contrastive` + `null_hinges` to supervise all segments and cortical lags directly (`05_LOSS_AND_TRAINING_AUDIT.md` §3.2).

3. **Experiment C — Parallel Multi-Feature Dynamic-Contribution AAD (`Gammatone + CausalOnset + CausalWavLM`, `src/models/parallel_multifeature_aad.py`, `scripts/89_parallel_multifeature_wavlm_aad.py`):**
   - *v1 Observed Result (Kaggle T4 x2, 5-fold LOTO, `seed=100`, raw 0–25 Hz WavLM + shared optimizer):*
     - `Branch gammatone`: `4w_10s=0.3161` (`alpha=0.222`) — early-stopped at `ep=4..7` due to shared optimizer & `wavlm` overfitting.
     - `Branch onset_flux`: **`4w_10s=0.3598`**, `4w_30s=0.4294`, `2w_10s=0.5969`, `2w_30s=0.6644` (`alpha=0.394`).
     - `Branch wavlm (raw 0–25 Hz)`: `4w_10s=0.2586`, `2w_10s=0.5118` (`alpha=0.384`) — `<1 Hz` DC drift dominated `2s` Pearson norms while overfitting `train_52` gate confidence.
     - `DYNAMIC FUSED`: `4w_10s=0.3621`, `4w_30s=0.4556`, `2w_10s=0.6062`.
   - *v2 Observed Result (Kaggle T4 x2, 5-fold LOTO, `seed=100`, causal `4–8 Hz` WavLM + isolated per-expert `AdamW` + detached `DynamicFeatureGate`):*
     - `Branch gammatone`: **`4w_10s=0.3951`**, `4w_30s=0.5069`, `2w_10s=0.6338`, `2w_30s=0.7250` (`avg alpha=0.409`).
     - `Branch onset_flux`: **`4w_10s=0.3811`**, `4w_30s=0.4681`, `2w_10s=0.6192`, `2w_30s=0.6956` (`avg alpha=0.275`).
     - `Branch wavlm (4–8 Hz)`: **`4w_10s=0.3000`**, `4w_30s=0.3325`, `2w_10s=0.5383`, `2w_30s=0.5656` (`avg alpha=0.316`) — real above-chance cortical tracking, though weaker than Gammatone/Onset alone on 6-ch EEG.
     - `DYNAMIC FUSED (1-seed)`: **`4w_10s=0.3987`**, `4w_30s=0.5025`, `2w_10s=0.6360` (beats every individual branch on 10s LOTO; `H1b` 1-seed parity `0.3865–0.4034`, `H1b` 3-seed `0.4144`).

4. **Experiment D — Product-Ready Multi-Horizon (`2s + 5s + 10s`) `Gammatone + Causal Onset` + Multimodal Selector (`src/models/gammatone_onset_aad.py`, `scripts/90_multihorizon_gammatone_onset_aad.py`):**
   - *Design:* Drops heavy `WavLM` (`95M` params) in favor of ~20k-param `GammatoneOnsetAADNet` (`0.65 * gammatone + 0.35 * causal_onset_flux`, `zero = 0.0e+00`, iOS/real-time ready) + multi-horizon `DynamicCandidateAADNet` (`EEG + Gaze + IMU`) trained jointly across `2s`, `5s`, and `10s`.
   - *Observed 3-Seed (`42, 100, 2026`) LOTO Result (Kaggle T4 x2, 5-fold):*
     - **2 s (`128` smp):** EEG-Only `4w=0.2975, 2w=0.5509` | Multimodal (`EEG+Gaze+IMU`) **`4w=0.3736, 2w=0.6218`**
     - **5 s (`320` smp):** EEG-Only `4w=0.3516, 2w=0.5998` | Multimodal (`EEG+Gaze+IMU`) **`4w=0.4546, 2w=0.7006`**
     - **10 s (`640` smp):** EEG-Only `4w=0.4125, 2w=0.6539` (beats `H1b` 2-way `0.6495`) | Multimodal (`EEG+Gaze+IMU`) **`4w=0.4948, 2w=0.7344`** (beats `H1b 3-seed + stage2_dynamic_core` `0.4703 / 0.6905` on the same Gaze/IMU cache by **`+2.45 pp` 4-way** and **`+4.39 pp` 2-way**).

5. **Experiment E — `CrossModalDynamicAADNet v2` (`src/models/cross_modal_dynamic_aad.py`, `scripts/91_crossmodal_multimodal_upgrade.py`):**
   - *Design:* Adds dynamic `ea_reliability_gate` (`[q_gaze, q_doa, q_imu, ea_margin, ea_std, head_motion]`), full 8-ch `imu_rel_tcn` (`compute_imu_candidate_relative_sequence` with `imu_rel_yaw`), and zero-init Candidate-Equivariant Cross-Modal Self-Attention (`K` speaker tokens, `d=24`, 2 layers) trained with `CrossEntropy + 0.25 * PairwiseMarginRanking` over `GammatoneOnsetAADNet` 3-seed OOFs (`2s / 5s / 10s`).
   - *Observed 3-Seed (`42, 100, 2026`) LOTO Result (Kaggle T4 x2, 5-fold, `622.4s`):*
     - **2 s (`128` smp):** **`4w=0.4224`** (`+4.88 pp`), **`2w=0.6631`** (`+4.13 pp`) | 30s: `4w=0.5200, 2w=0.7350`
     - **5 s (`320` smp):** **`4w=0.4898`** (`+3.52 pp`), **`2w=0.7154`** (`+1.48 pp`) | 30s: `4w=0.5969, 2w=0.8006`
     - **10 s (`640` smp):** **`4w=0.5391`** (`+4.43 pp` vs `scripts/90` `0.4948`, `+4.31 pp` vs `probs_stage3_6_full` `0.4960`), **`2w=0.7514`** (`+1.70 pp` vs `0.7344`, `+4.16 pp` vs `probs_stage3_6_full` `0.7098`) | 30s: **`4w=0.6244, 2w=0.8094`**.
