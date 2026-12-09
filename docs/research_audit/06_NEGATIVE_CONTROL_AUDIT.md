# 06. Negative Control Audit

## 1. Implemented Negative Control Suite
Across `src/evaluation/negative_controls.py` (`L143-293`), `src/evaluation/maestro_evaluator.py` (`L97-141`), `src/evaluation/boundary_free_coupling.py` (`L106-143`), and `scripts/24_train_ref_c.py`:
1. **`zero_eeg`**: Sets EEG input to exact `0.0`. Must yield `25.00%` (balanced) and `couple_logits <= 1e-6` (`StableCouplingHead`, `src/models/ref_c_aad.py:L54-79`).
2. **`shuffled_eeg`** (`shuffle_eeg_time_per_window`, `L55-63`): Permutes EEG samples across time within each window. Tests temporal-lock dependence.
3. **`same_subj_diff_trial` (`ssdt`)** (`build_subject_trial_disjoint_mismatch`, `L66-110`): Pairs EEG with audio from the same listener but a different `trial_id` & `content_tid`.
4. **`time_shift` (`tshift`)** (`shift_eeg_temporal`, `L35-52`): Deterministic non-zero temporal shift of EEG.
5. **`mismatched_audio` (`mis`)**: Pairs EEG with audio from a different trial/subject.
6. **`wrong_labels`**: Balanced permutation of attended speaker labels (`L113-117`).
7. **`zero_brain_emb`**: Zeroes brain embedding before `CouplingHead`.
8. **`candidate_audio_permutation`**: Permutes the 4 candidate slots and checks inverse-mapped agreement (`L220-260`).
9. **`audio_only_probe`**: 5-fold `GroupKFold` LogisticRegression on candidate audio shape statistics (`<= 0.28` gate, `scripts/24_train_ref_c.py:L472-473`).

## 2. Why `zero_eeg` vs `Evaluator` Permutation Null Differed in `E0` vs `Ref-B` vs `Ref-C`
- **`Ref-B` (`48.80%`)**: `zero_eeg = 44.60%` (`CONF-002`, `CONF-003`). Cause: uncropped `DilatedEncoder` `GroupNorm(4, 16)` on zero-padded Conv1d boundaries produced non-constant edge transients (`bw=31`), allowing `CouplingHead` + `AudioEncoder` to match audio-envelope edge energy without any EEG signal.
- **`Ref-C` (`39.45%` `seg5` / `38.81%` `v2_repaired F0`)**: Cropping `bw=31` samples (`640 -> 578`) + `StableCouplingHead` (`norm_tol=1e-4`) eliminated the artifact completely: `zero_eeg = 0.2500`, `shuf = 0.2452–0.2512`, `mis = 0.2422–0.2625`, `ssdt = 0.2469`, `tshift = 0.2544`, `audio_probe = 0.2600`.
- **`E0` (`43.44%`)**: Reported `Evaluator` permutation null = `35.92%` (`docs/E0_E5_REGRESSION_ANALYSIS.md:L11`), giving `real - perm_null = +7.51 pp` (vs `+14.45 pp` for `Ref-C seg5`). **Crucially, `E0` was never tested with `zero_eeg`, `shuffled_eeg`, `ssdt`, or `time_shift`, and used the uncropped `AADModel`**, so its `43.44%` headline likely mixes genuine signal with the `GroupNorm` boundary / `SpatialHead` artifact.
- **Classical Baselines (`scripts/25`)**: `zero_eeg` raw accuracy = `23.81%` (`argmax([0,0,0,0]) -> 0`, slot 0 prevalence in test folds), balanced accuracy = `25.00%` (`docs/AAD_CHANCE_LEVEL_BASELINE_FORENSIC_INVESTIGATION.md`).
