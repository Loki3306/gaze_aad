# 11. Proposed EEG-Only Experiments (Roadmap to 50%+)

All experiments target **4-class 10s pooled window accuracy** on `temporal_6ch_fc_cp`, official 5-fold within-subject split, `seed=42`, with mandatory negative controls (`zero_eeg`, `shuffled_eeg`, `ssdt`, `tshift`, `mismatched_audio`, `audio_probe <= 0.28`) and inner-validation checkpoint selection.

## Pre-Experiment Gate: Resolve `abs_time_pad` `-8.50 pp` Drop
Before running 5-fold training on `abs_time_pad`, run the 10-second `.npz` lag/integrity diff and `--error-audit-only` on Fold 00 `v2_repaired + legacy` (`0.3881`) vs `v2_repaired + abs_time_pad` (`0.3031`) to determine why `abs_time_pad` lost `8.50 pp`.

## Experiment A: Complete Repaired-Cache Baseline (`Ref-C v2_repaired + legacy`)
- **Hypothesis**: Completing Folds 00–04 on `v2_repaired + legacy` establishes the true leak-free 6ch baseline after fixing the `S02..S16` audio cache collision (`Fold 00 = 0.3881`).
- **Reuse**: `scripts/24_train_ref_c.py` (`--norm-mode group --n-segments 5 --lambda-nce 0.3 --loss-mode L1 --cache-version v2_repaired --align-mode legacy --bad-ch-policy keep`).
- **Code changes**: None.
- **Accept/Reject**: Becomes the authoritative 5-fold baseline if all 5 folds pass negative controls (`zero ≈ 0.25`, `16/16` subjects > zero).

## Experiment B: Reconcile `E0` Under Repaired Cache & Negative Controls
- **Hypothesis**: `E0`'s historical `43.44%` (`perm_null=35.92%`) may shrink once `zero_eeg` and `v2_repaired` are audited; conversely, if `AADModel` legitimately beats `Ref-C` on `real - zero_eeg`, we must know why (`SpatialHead` vs uncropped `GroupNorm`).
- **Reuse**: `scripts/14_run_6ch_fusion_ablation.py` / `scripts/11_run_negative_controls.py` (matched `good_subset_car` + `v2_repaired` + `zero_eeg` audit).
- **Code changes**: Minimal wiring to pass `--cache-version v2_repaired` and log `zero_eeg` for `E0`.
- **Accept/Reject**: Keep `E0` as a reference only if `real - zero_eeg` exceeds `Ref-C` (`+14.45 pp`); otherwise confirm `Ref-C` as sole clean baseline.

## Experiment C: Frozen-Checkpoint Inner-Val Lag Diagnostic
- **Hypothesis**: Inspecting `0..400 ms` lags on `inner_vl` of Exp A checkpoints reveals whether optimal lag differs by fold/listener/segment.
- **Reuse**: `scripts/24_train_ref_c.py --lag-sweep-only` (`run_ref_c_lag_diagnostic`).
- **Code changes**: None.
- **Accept/Reject**: Only revisit lag-aware coupling if `inner_vl` shows consistent non-zero lag gain across folds.

## Experiment D: Trial-Aware Contrastive Loss (`L3` vs `L1`)
- **Hypothesis**: `L1` treats overlapping 10s windows from the same 30s trial as contrastive negatives; switching to `L3` (already implemented) passes `trial_id` to `contrastive` and `null_hinges`, reducing false-negative repulsion.
- **Reuse**: `scripts/24_train_ref_c.py --loss-mode L3` (`src/training/wave1_losses.py:L37-80`).
- **Code changes**: None.
- **Accept/Reject**: Accept if 5-fold mean accuracy improves over Exp A with `16/16` subjects > `zero_eeg` and paired listener CI > 0.

## Experiment E: Bilateral Representation (`Ref-C --use-bilateral` → `XAGnet` Cross-Ear Attention)
- **Hypothesis**: Left (`FC5,T7,CP5`) and Right (`FC6,T8,CP6`) hemispheric asymmetry (`h_L - h_R`, `h_L + h_R`) preserves directional/hemispheric cues lost by a 1x1 spatial mix.
- **Reuse**: First run existing `scripts/24_train_ref_c.py --use-bilateral` (`src/models/ref_c_aad.py:L405-417`). Only if promising, add a lightweight `XAGnet`-inspired L↔R cross-attention residual.
- **Accept/Reject**: Accept if 5-fold mean improves over best prior step without inflating `zero_eeg` or `shuf`.

## Experiment F: 32-Channel Teacher → 6-Channel Student Distillation (Highest-Upside New Method)
- **Hypothesis**: 32ch `AADModel` reaches `~50.09%` (or a boundary-clean 32ch `Ref-C` teacher) because full-scalp spatial filtering suppresses noise. Cross-fitted out-of-fold distillation transfers spatial-temporal representations into a 6ch student without needing 32 channels at inference.
- **Strict Leakage Control**: For each outer fold `f`, train 32ch teacher on `outer_train(f)` (using inner CV / out-of-fold teacher logits so no sample's teacher target is memorized, and **never** touching `outer_test(f)`).
- **Code changes**: Train 32ch `Ref-C` teacher on `v2_repaired`, export out-of-fold `outer_train` soft logits/embeddings, add `--teacher-dir` + `--lambda-distill` to `scripts/24_train_ref_c.py`.
- **Accept/Reject**: Accept if 6ch student achieves >= +2.0 pp over Exp A/D across 5 folds with `zero_eeg = 25%` and multi-seed (`42, 43, 44`) verification.

## Experiment G: Richer `qmatch` Audio Representations (`exporl`-style Mel / Gammatone) & Reconstruction Aux Loss
- **Hypothesis**: A single 1D Hilbert amplitude envelope discards spectral speech tracking (formants/onsets). Multi-band Gammatone/Mel envelopes (with per-window `qmatch` + `audio_probe <= 0.28`) or a `VLAAI`-style EEG→envelope reconstruction auxiliary loss (`--lambda-recon`) provides richer supervision.
- **Reuse**: `src/models/wave1_aad.py` (`--use-onset` / multi-view bank); add `exporl`-style 4–8 band Gammatone/Mel `qmatch` extractor or `--lambda-recon` linear/conv head on `brain_enc`.
- **Accept/Reject**: Must pass `audio_only_probe <= 0.28` and beat Exp A/D on 5 folds.

## Experiment H: Leakage-Free Ensembling of Complementary 6ch Models
- **Hypothesis**: Combining validated, control-passing 6ch models (`Ref-C` + `Bilateral` + `Distilled` + `Multi-band Audio`) via out-of-fold inner-val logit averaging reduces variance.
- **Rule**: Only combine models that independently achieve `zero_eeg ≈ 0.25` and `shuf ≈ 0.25`.
