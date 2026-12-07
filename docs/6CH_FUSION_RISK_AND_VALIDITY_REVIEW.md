# 6-Channel Fusion Risk and Validity Review

## 1. Scientific & Hardware Validity Risks
1. **Retrospective Proxy vs. Physical Hardware**: `temporal_6ch_fc_cp` (`FC5, T7, CP5, FC6, T8, CP6`) sits ~3–4 cm higher than behind-the-ear / C-shaped electrodes (`FT7, T7, TP7, FT8, T8, TP8`). Improvements on MAESTRO validate algorithmic signal extraction on 6 temporal channels, **not** physical on-ear hardware performance.
2. **Small Cohort Size ($N=16$ subjects; $N=8$ clean mastoid)**: With 5 Within folds and 16 LOSO subjects, small accuracy deltas ($\pm 1\text{–}2\%$) have wide confidence intervals. Report 95% bootstrap CIs and paired $p$-values without overclaiming significance.

## 2. Shortcut & Leakage Risks
1. **Audio-Shortcut Leakage**: Since `CouplingHead` scores EEG against 4 candidate audio envelopes, a model could exploit audio statistics or speaker priors.
   - *Mitigation*: Keep `AudioOnlyAdversary` (`w_adv=0.3`), quantile-matched candidate construction (`qmatch`), `null_hinges`, and `Evaluator` permutation + zeros controls mandatory on every run.
2. **Preprocessing / Cache Contamination**: Never overwrite `preprocessed_64hz/` or `preprocessed_64hz_temporal_6ch_fc_cp/` with modified filterbanks. Learnable spectral filters live inside the PyTorch model (`SpectralFilterbankBranch`), operating on the exact frozen 64 Hz `subset_car` input.
3. **Hyperparameter Overfitting to Test Folds**: Loss weights (`lambda_1`, `lambda_2`) and early stopping must rely exclusively on inner validation (`val_contrib`), never test folds.

## 3. Baseline Integrity Guarantee
- Tag `maestro-near-ear-baseline-v1` (`e296664`) freezes `scripts/12_run_official_benchmark.py`, `scripts/13_run_near_ear_benchmark.py`, and `src/models/maestro_classification.py`.
- All fusion code lives in `src/models/near_ear_fusion.py` and `scripts/14_run_6ch_fusion_ablation.py`.
