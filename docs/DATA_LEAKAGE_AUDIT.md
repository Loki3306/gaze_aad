# Data Leakage Audit Protocol (`gaze_aad`)

## Official Split Semantics

1. **LOSO (`splits/loso/fold_00.json`..`fold_15.json`):**
   - 16 folds; each fold holds out 1 subject (`test_subjects`) and trains on the remaining 15 (`train_subjects`).
   - **Subject-disjoint:** Yes (verified by `scripts/06_audit_splits.py`).
   - **Stimulus-disjoint:** **NO.** All 16 subjects listen to the same 100 main audio trials (`eval_001`..`eval_100`). LOSO measures cross-subject generalization on shared stimuli, **not** generalization to unseen audio stimuli.
2. **Within-Subject (`splits/within/fold_0.json`..`fold_4.json`):**
   - `setting = "intra"`, `split_by = "trial"`.
   - 5 folds; each fold holds out 20 `eval_*` trials (`test_trials`) and trains on 80 `eval_*` trials (`train_trials`), pooled across subjects.
   - `training_001`..`training_005` are excluded from all eval folds.

## Audited Leakage Vectors

Run `python scripts/07_audit_leakage.py` to generate `outputs/leakage_audit.json`. Checks that depend on Stage 2 training code (inner-validation carving, candidate slot permutation, window-boundary assertions) are explicitly marked `PENDING_STAGE2_DATASET_TEST` or `UNKNOWN` until Stage 2 tests execute.
