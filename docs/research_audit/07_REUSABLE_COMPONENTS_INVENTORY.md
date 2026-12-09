# 07. Reusable Components Inventory

Existing, tested, ready-to-reuse components in `src/` and `scripts/` (do **not** re-implement):

| Component | File & Lines | Status | Reuse Notes |
|---|---|---|---|
| **Leakage-free subset & v2 cache builder** | `src/data/maestro_builder.py:L244-460` | Verified | Supports `v2_repaired`, `(sid, tid, align_mode)` cache key, `good_subset_car`, `bad_ch_policy`, all montages. |
| **Official splits & content-disjoint inner val** | `src/splits/official_split_loader.py:L12-37`, `src/preprocessing/windowing.py:L94-160` | Verified | `load_within_splits`, `load_loso_splits`, `carve_inner_val_content`. |
| **Boundary-free `RefCAADModel`** | `src/models/ref_c_aad.py:L336-664` | Verified | `CroppedAudioEncoder` (`640->578`), `StableCouplingHead`, `SegmentedCouplingHead`, `StepNormDilatedEncoder`, `use_bilateral`, `use_multilag`, `use_e7`, `use_onset_audio`, `eeg_backbone`. |
| **Trial-aware Wave 1 losses (`L0`–`L4`)** | `src/training/wave1_losses.py:L37-80`, `src/models/maestro_losses.py:L28-164` | Verified | `L2`, `L3`, `L4` already wire `trial_id` into `contrastive` & `null_hinges`. |
| **Lag sweep diagnostic (`run_ref_c_lag_diagnostic`)** | `scripts/24_train_ref_c.py:L478+` | Implemented | Zero-training lag sweep `0..400 ms` on frozen checkpoints using `inner_vl` only. |
| **Error-distribution & window-position audits** | `src/evaluation/error_audit.py:L1-215`, `src/evaluation/temporal_position_analysis.py:L1-465` | Verified | `--error-audit-only` & `--position-analysis-only` in `scripts/24_train_ref_c.py:L1311-1312`. |
| **7-control anti-cheating suite & audio probe** | `src/evaluation/negative_controls.py:L143-293`, `src/preprocessing/audio_preprocessing.py` | Verified | Mandatory on every experiment (`<= 0.28` audio probe, `zero/shuf/ssdt/tshift/mis/wrong_labels`). |
| **Multiband EEG SOS (`E7`) & 6-node GAT (`E8`)** | `src/models/multiband_eeg_residual.py:L1-146`, `src/models/bilateral_graph_residual.py:L1-155`, `src/models/e7_e8_residual_model.py:L1-287` | Implemented (unrun) | Ready for controlled residual experiments; must keep boundary crop if used with `Ref-C`. |
| **Channel & Temporal Gating (`G1/G2`) & `TA2`** | `src/models/channel_temporal_gating.py:L1-81`, `src/models/ta2_weighted_coupling.py:L1-293` | Implemented (unrun) | Built on `AADModel`; would need `CroppedAudioEncoder`/crop parity if adapted to `Ref-C`. |
| **Classical decoders (`Ridge`, `ForwardTRF`, `CCA`)** | `src/models/classical_baselines.py:L1-301`, `scripts/25_run_classical_baselines.py` | Verified | `pooled` and `per_subject` modes with `val_curve` and cluster bootstrap. |
