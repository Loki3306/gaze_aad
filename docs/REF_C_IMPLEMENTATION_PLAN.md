# Ref-C Implementation Plan: Boundary-Free Centre-Cropped EEG-Only AAD

> **Status:** Design specification only (no training in `CONF-004`). Training begins only after `CONF-004` validates the centre-cropped evaluation pipeline and negative controls.

---

## 1. Objective
Train **Ref-C**, a clean EEG-only AAD baseline (`temporal_6ch_fc_cp`, `good_subset_car`, 10s window / 5s hop) where the outer boundary positions influenced by zero-padding (`bw = (receptive_field - 1) // 2 = 31` samples for `RF = 63`) are **structurally excluded from coupling and spatial classification** during training, validation, and inference.

Preserve `Ref-B` (`wave1_Ref-B_*`) checkpoints and all `CONF-001`..`CONF-004` outputs untouched; store `Ref-C` checkpoints under a distinct prefix (`outputs/ref_c_*`).

---

## 2. Primary Candidate Architecture: `Ref-C` (Centre-Cropped Coupling)

### Forward / Training / Validation / Inference Path
1. Encode `brain_enc = eeg_proj(eeg_encoder(eeg))` of shape `(B, T, D)` (`T = 640`).
2. Encode `audio_encs = [audio_encoder(a_k) for a_k in audio]` of shape `(B, T, D)` each.
3. Derive `bw = (receptive_field - 1) // 2` (`bw = 31` for `RF = 63`, asserted equal between EEG and audio encoders).
4. Crop **both** modalities identically inside `RefCAADModel.forward()`:
   ```python
   brain_center = brain_enc[:, bw:-bw, :]      # (B, 578, D)
   audio_center = [a[:, bw:-bw, :] for a in audio_encs]
   couple_logits = head(brain_center, audio_center)
   ```
5. Also pass `brain_center` (rather than uncropped `brain_enc`) to `spatial_heads["eeg"]` so boundary transients cannot leak into spatial logits either.
6. Compute `total_loss` (`task`, `aux`, `clip`, `null`, `vic`, `adv`) on `brain_center` and `audio_center` — ensuring training, inner-validation (`_fast_val_contribution`), and `Evaluator` test evaluation all use identical `578`-sample centre-cropped representations.
7. Use numerically stable Pearson normalization (`norm_tol = 1e-12` guard in `CouplingHead.corr` or `float64` eval check) so zero-variance embeddings yield exact `0.0` correlation without `float32` ULP amplification.

---

## 3. Separate Architectural Ablation: `Ref-C-StepNorm` (Per-Time-Step Channel Normalization)

### Motivation
In `DilatedEncoder`, `nn.GroupNorm(num_groups, D)` currently normalizes jointly over `(D // num_groups, T)`. Consequently, even after cropping `[:, 31:-31, :]` at the coupling head, boundary activations still enter the global temporal mean and variance computed by `GroupNorm` at every intermediate layer.

### Controlled Ablation Design (Separate Experiment After `Ref-C`)
- Replace temporal `GroupNorm` inside `DilatedEncoder` with **per-time-step channel normalization** (`LayerNorm(D)` applied per time step `t`, or `GroupNorm` over `D` independently at each `t` without reducing across `T`).
- Keep `[:, 31:-31, :]` centre-cropping identical to `Ref-C` so the **only** independent variable between `Ref-C` and `Ref-C-StepNorm` is temporal vs per-time-step normalization.
- Evaluate both models on the exact same 5 official `within` folds and negative controls (`zero_eeg`, `shuffled_eeg`, `mismatched_audio`).

---

## 4. Acceptance Criteria for `Ref-C` Training (Next Stage)
- `zero_eeg` accuracy: `~25%` (four-class chance) with negligible coupling logits.
- `real_eeg` accuracy: reliably above `zero_eeg` across the 16 listeners (not just pooled).
- `shuffled_eeg` and `mismatched_audio`: near `25%` chance.
- Zero parameter drift during evaluation; identical crop logic verified in training, validation, and test paths.
