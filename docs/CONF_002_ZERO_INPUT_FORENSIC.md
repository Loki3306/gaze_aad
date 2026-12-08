# CONF-002: EEG-Only Zero-Input and Confidence Forensic Investigation

## Objective
Diagnose why the frozen `Ref-B` (`good_subset_car`, `temporal_6ch_fc_cp`, 48.80%) model achieves 44.60% 4-class accuracy under `zero_eeg` and why `MSP ≈ 0.58` fails to separate genuine EEG from corrupted inputs.

## Forensic Design
1. **Phase 1 — Pathway Decomposition**:
   - Evaluates identical outer-test windows under `real_eeg`, `zero_eeg`, `shuffled_eeg`, and `mismatched_audio`.
   - Extracts `couple_logits`, `spatial_slot_logits` (gathered by `spk_of_slot`), and `fused_logits`, verifying `fused == couple + spatial_slot` (`<= 1e-6`).
   - Separately tests **Zero EEG input** (`eeg = 0` through `DilatedEncoder`) vs **Explicit Zero Brain Embedding** (`brain_override = 0` directly into `CouplingHead`).
2. **Phase 2 — Temporal Boundary-Transient Analysis**:
   - Reads the exact encoder `receptive_field` from `model.e0_base.encoders["eeg"].receptive_field`.
   - Compares overall RMS, temporal std, first/last edge RMS, central-region RMS, and boundary-to-center ratio on `brain_enc` for `real_eeg`, `zero_eeg`, and `shuffled_eeg`.
3. **Phase 3 & 4 — Paired Confidence & Fold-Specific Thresholds**:
   - Computes Real-vs-Corrupted AUROC (positive=real EEG, negative=corrupted) for `MSP`, `margin`, and `neg_entropy` with content-group (`tid`) bootstrap 95% CIs, separately from Real-EEG correct-vs-incorrect AUROC.
   - Evaluates acceptance rates using exact fold-specific thresholds (from `--conf001-dir/method_thresholds.json` or identical inner-val splits), never cross-fold averaged thresholds.
4. **Phase 5 — Candidate-Slot & Audio Invariance**:
   - Verifies `spk_of_slot` and candidate audio tensors remain identical (`max_abs_diff == 0.0`) across `real_eeg` and `zero_eeg`.
