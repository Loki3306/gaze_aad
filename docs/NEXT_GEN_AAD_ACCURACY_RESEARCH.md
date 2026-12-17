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

2. **Experiment B — Speech Foundation Features (`WavLM` / `HuBERT` + Spectral-Flux Onsets):**
   - *Basis:* ICASSP 2024 Auditory EEG Challenge winning teams & 2024–2026 `WavLM`/`wav2vec 2.0` match-mismatch studies.
   - *Method:* Augment 8-band Gammatone envelopes with causal/chunked intermediate-layer `WavLM` projections (16–32 dims) + half-wave rectified spectral-flux onsets.

3. **Experiment C — Causal Cross-Attention / Mamba (`SWIM`-style) + Early Saccade-Gated Fusion:**
   - *Basis:* `SWIM` (CNN + Mamba) & `VLAAI`/`Conformer` EEG-Audio decoders.
   - *Method:* Replace 5-segment scalar Pearson correlation in `RefCAADModel` with causal `0–450 ms` lag cross-attention/SSM blocks, trained on multi-horizon (`2s + 5s + 10s`) InfoNCE with early Gaze/IMU saccade-gating.
