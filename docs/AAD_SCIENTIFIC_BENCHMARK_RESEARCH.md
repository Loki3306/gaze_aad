# Scientific Benchmark & Literature Context for MAESTRO 6-Channel AAD

## 1. Benchmark Context: MAESTRO 4-Class vs Classical 2-Class AAD
Direct comparison between published AAD accuracies and our setup requires normalizing for **class count**, **channel count**, **evaluation split**, and **window length**:

| Benchmark / Setup | Classes | Chance | EEG Channels | Split Type | Window | Reported Accuracy |
|---|---|---|---|---|---|---|
| Typical Cocktail-Party AAD (KUL / DTU) | 2 | `50.0%` | 64 | Within-subject | 10s–60s | ~75%–90% |
| Official MAESTRO EEG-only Benchmark | 4 | `25.0%` | 32 | Within-subject | 10s | `47.57%` |
| Historical 6-ch `E0` (in-repo baseline) | 4 | `25.0%` | 6 (`temporal_6ch_fc_cp`) | Within-subject | 10s | `43.44%` |
| `Ref-C` `seg5` GroupNorm (`v1_legacy`) | 4 | `25.0%` | 6 (`temporal_6ch_fc_cp`) | Within-subject | 10s | `39.45%` (`50.5%`–`51.0%` at 30s trial level) |

Key scientific takeaways:
1. **4-class (`25%` chance) is substantially harder than 2-class (`50%` chance)**: A 4-class model at `39.45%` (`+14.45 pp` above chance) corresponds to a strong information gain over random guessing, and aggregates to `~50%` at 30s trial duration.
2. **Spatial channel reduction (`32ch -> 6ch`)**: The 6-channel lateral-temporal montage (`FC5, T7, CP5, FC6, T8, CP6`) captures auditory-cortex dipole projections while omitting fronto-central vertex (`Cz/Fz`) and parieto-occipital channels present in the `47.57%` 32-channel MAESTRO benchmark.
3. **Why classical linear decoders (`Ridge`, `Forward TRF`, `CCA`) are essential controls**:
   - In 2-class and 4-class AAD, linear Stimulus Reconstruction (Backward Ridge) and Regularized CCA are standard non-overfitting baselines that directly measure linear envelope-tracking SNR in the 6-channel montage.
   - Comparing `Ref-C` against `BackwardRidgeDecoder`, `ForwardTRFDecoder`, and `RegularizedCCADecoder` on the exact same `v2_repaired` + `abs_time_pad` 5-fold splits tells us immediately how much of the `39.45%` ceiling is linear envelope tracking vs nonlinear temporal modeling—and whether the `v1_legacy` cross-subject `audio_env_mem` collision suppressed both linear and neural decoding.

## 2. Error-Distribution & Temporal-Position Evidence (From `Ref-C` `seg5` Audit)
- **Within-trial window position effect (`n=1,600` windows per position)**:
  - Window `0` (`0–10s`): `33.62%`
  - Window `1` (`5–15s`): `38.50%`
  - Window `2` (`10–20s`): `40.44%`
  - Window `3` (`15–25s`): `42.38%`
  - Window `4` (`20–30s`): `42.31%`
  - **Gap**: `+8.76 pp` between Window `0` and Window `3`.
  - **Forensic hypothesis**: With `audio_env_mem` fixed and `abs_time_pad` enabled, any trial-start offset discrepancy (where streams start after `anchor_unix` or suffer initial misalignment) disproportionately degrades Window `0`. Re-measuring position-0 accuracy under `v2_repaired` + `abs_time_pad` will directly test how much of the `8.76 pp` drop was alignment artifact vs attention onset dynamics.
- **Listener heterogeneity**: Per-listener accuracy spanned `[28.80%, 51.20%]` (`mean=39.45%`, `std=5.99%`), with `16/16` listeners beating `zero_eeg` (`25.00%`).

## 3. Statistical Inference Standard
- Because 5 windows per 30s trial overlap by `50%` and share trial-level noise/content, windows are **not** independent observations.
- All comparisons in `scripts/24_train_ref_c.py` and `scripts/25_run_classical_baselines.py` must use trial-clustered / listener-clustered inference (`paired_delta_group_bootstrap` over trials/groups) alongside per-listener paired accuracy deltas and mandatory negative controls (`zero_eeg`, `shuffled_eeg`, `mismatched_audio`).
