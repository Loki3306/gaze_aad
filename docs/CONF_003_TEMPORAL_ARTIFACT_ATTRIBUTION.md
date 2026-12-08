# CONF-003: EEG Zero-Input Temporal Artifact Attribution and Coupling Analysis

## Objective
`CONF-003` determines which temporal structures in the frozen `Ref-B` (`good_subset_car`, `temporal_6ch_fc_cp`, 10s window, 5s hop) EEG and audio `DilatedEncoder` representations create the `44.80%` zero-EEG coupling accuracy observed in `CONF-002`, without modifying or training any model parameters.

## Experimental Phases
1. **Phase A (Temporal Mean-Centering Analysis):** Measures raw vs temporally mean-centred (`Zc = Z - Z.mean(dim=1, keepdim=True)`) overall, boundary, and central RMS and energy fractions against the nominal boundary share (`2 * bw / T`, `62 / 640 = 9.69%` for `RF = 63, bw = 31`).
2. **Phase B (Layer-by-Layer Zero-Input Investigation):** Non-intrusively records pre-norm convolution, post-GroupNorm (verifying joint `(C // G, T)` population reduction), post-activation, `1x1` spatial conv, and final projection statistics under zero and real inputs for both EEG and audio encoders.
3. **Phase C (Controlled Temporal-Region Ablations):** Evaluates 7 temporal-region interventions (`original`, `constant_eeg`, `eeg_edge_suppressed`, `center_only_cropped`, `eeg_edge_only`, `audio_edge_suppressed`, `both_edge_suppressed`) on both `zero_eeg` and `real_eeg` embeddings using the frozen `CouplingHead`.
4. **Phase D (Coupling-Correlation Contribution Analysis):** Decomposes the unnormalized Pearson numerator (`N_full = N_edge + N_center`) and full-denominator projected coupling margins into exact boundary and central contributions.
5. **Phase E (Extended-Context Boundary Diagnostic):** Extends inputs by `bw` samples on both sides, runs the frozen encoders, crops back to the central `640` time steps, and quantifies `GroupNorm`'s global temporal statistic coupling.
6. **Phase F (Paired Statistical & Subject Analysis):** Reports per-fold deltas, content-group (`tid`) bootstrap 95% CIs, and exploratory per-subject effects across the 5 within-subject folds.

## Usage
```bash
python scripts/22_run_conf003_temporal_artifact.py \
  --base-dir "/path/to/wave1_Ref-B_checkpoints" \
  --montage temporal_6ch_fc_cp \
  --ref-mode good_subset_car \
  --split-mode within \
  --window-sec 10 \
  --hop-sec 5 \
  --seed 42
```

## Outputs
Written under `outputs/conf003_temporal_artifact_<config>_<timestamp>/`:
- `temporal_embedding_statistics.csv`, `temporal_embedding_profiles.csv`
- `layerwise_zero_input_activations.csv`
- `temporal_ablation_metrics.csv`
- `correlation_region_contributions.csv`
- `extended_context_metrics.csv`
- `paired_fold_comparisons.csv`, `subject_effects.csv`
- `experiment_metadata.json`, `forensic_summary.json`, `CONF_003_TEMPORAL_ARTIFACT_REPORT.md`
- Figures: `raw_vs_centered_embedding_profiles.png`, `layerwise_eeg_zero_input_profiles.png`, `layerwise_audio_boundary_profiles.png`, `zero_eeg_temporal_ablation_accuracy.png`, `correlation_edge_vs_centre_contributions.png`, `original_vs_extended_context_profiles.png`
