# 10. Novelty & Prior Art Analysis

Every candidate direction is classified below against existing code and historical runs in `gaze_aad`:

1. **Already Completed**:
   - `Ref-C` GroupNorm `seg1` (`38.86%`) & `seg5` (`39.45%`) on `v1_legacy` (`configs/aad_backbone_comparison_registry.json`).
   - `Ref-C` StepNorm `seg5` on `v1_legacy` (`39.20%`, user Kaggle log).
   - Classical baselines (`Ridge`, `Forward TRF`, `CCA`) `pooled` & `per_subject` on `v2_repaired + abs_time_pad` (`25.22%–26.49%`, `docs/AAD_POOLED_VS_PERSONALIZED_BASELINE_RESULTS.md`).
2. **Already Tested and Rejected**:
   - `E1` Multi-Scale TCN (`34.86%`), `E2` Spectral+TCN (`34.14%`), `E3` Bilateral+TCN (`35.61%`), `E4` (`28.82%`), `E5` Gated (`32.04%`), `E6b` 1–8 Hz FIR (`42.75%`, overfit).
   - `Ref-C + MSR-TCN` (`29.44%`), `Ref-C + EEGNet-TCN` (`27.95%`), `Ref-C + EEG-Conformer` (`27.16%`), `Ref-C + Graph-TCN (GroupNorm)` (`26.19%`).
   - `Ref-C + multilag` (`39.06%`, below `39.45%` `seg5`).
3. **Partially Implemented / Partial Runs**:
   - `Ref-C` `v2_repaired + legacy` `seg5` (Fold 00 = `38.81%`, `16/16` subjects; Folds 01–04 pending).
   - `Ref-C` `v2_repaired + abs_time_pad` `seg5` (Fold 00 = `30.31%`; `-8.50 pp` anomaly needs `.npz`/position audit before any further `abs_time_pad` runs).
4. **Implemented in Repo, Not Yet Evaluated**:
   - `Ref-C` `--loss-mode L2 / L3 / L4` (trial-aware `contrastive` & `null_hinges`).
   - `Ref-C` `--use-bilateral` (shared L/R encoder with `[h_L - h_R, h_L + h_R]`).
   - `Ref-C` `--use-e7` (4-band SOS residual) & `--use-onset` (multi-view onset audio).
   - `Ref-C` `run_ref_c_lag_diagnostic()` (`--lag-sweep-only` on frozen checkpoints).
   - `E7 / E8 / E7_E8` (`scripts/17`), `G1 / G2 / G1_G2` (`scripts/18`), `TA2` (`scripts/19`) on `AADModel`.
   - `Graph-TCN` with `--norm-mode step_layer` (`B0_graph_tcn_step_layer` vs `group`).
5. **Genuinely New (Not Yet in `gaze_aad`)**:
   - **32ch Teacher → 6ch Student Cross-Fitted Knowledge Distillation** (leveraging `32ch = 50.09%` privileged information).
   - **XAGnet-style Left↔Right Cross-Ear Attention** (as a residual over `Ref-C` rather than replacing the backbone).
   - **VLAAI-style EEG→Attended-Envelope Reconstruction Auxiliary Objective** (`--lambda-recon`).
   - **Multi-band Mel / Gammatone (`exporl`-style) `qmatch` Audio Representations** (replacing single Hilbert envelope while passing `<= 0.28` audio-only probe).
   - **GCANet-style EEG–Audio Cross-Attention Head** (boundary-cropped, zero-EEG invariant).
