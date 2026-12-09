# 15. Exp F: Cross-Fitted 32-Channel Teacher → 6-Channel Student Distillation

> **Status**: Implementation & 14-point local unit tests **COMPLETE** (`python -m pytest tests -q`). Kaggle 25-teacher + 5-student execution **PENDING** (awaiting git push + Kaggle run).

---

## 1. Implementation Design & Teacher/Student Compatibility Audit
- See [14_EXP_F_DISTILLATION_DESIGN.md](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/docs/research_audit/14_EXP_F_DISTILLATION_DESIGN.md).
- Both 32ch teacher (`full_32ch`) and 6ch student (`temporal_6ch_fc_cp`) use `RefCAADModel` (`norm_mode="group"`, `n_segments=5`, `CroppedAudioEncoder` `640 → 578`, `L3`).
- Distillation transfers **canonical `couple_logits`** (zero-mean-centered pre-softmax EEG–audio matching scores) aligned to each student batch's random permutation `perm` via `torch.gather(teacher_canonical_couple_logits[b], 1, perm)` (`src/training/crossfit_distill.py:L218-227`).

## 2. Exact Nested Fold Construction & Leakage Evidence
- For each official outer fold `f ∈ {0..4}`:
  - `outer_test(f)` (`20` content IDs = `1,600` windows) is completely isolated.
  - `inner_vl(f)` (`16` content IDs = `1,280` windows) is carved via `carve_inner_val_content` and **excluded from all teacher training**.
  - `inner_tr(f)` (`64` content IDs = `5,120` windows) is partitioned by `content_tid` into `5` inner folds via `build_content_disjoint_inner_folds` (`src/training/crossfit_distill.py:L51-116`).
  - Each inner teacher `(f, j)` trains on `4/5` of `inner_tr(f)` (further split 80/20 by `content_tid` for teacher early stopping) and predicts canonical `couple_logits` on the held-out `1/5` OOF fold `C_j`.
  - Hard assertions in `run_oof_teacher_generation` (`scripts/24_train_ref_c.py:L1383-1391`) verify zero overlap across window indices and `trial_ids` between `teacher_pool`, `oof`, `inner_vl`, and `outer_test`.
  - `load_and_verify_oof_teacher_targets` enforces exact `config_fingerprint`, `outer_fold`, `gidx`, `subject_ids`, `trial_ids`, and `content_tids` matching.

## 3. Unit-Test Verification (`tests/test_crossfit_distill.py`)
All 14 Phase 4 checks passed in `tests/test_crossfit_distill.py` (`3 passed`):
- `test_crossfit_inner_folds_strict_isolation_and_completeness` (Checks 1–5)
- `test_oof_save_load_catches_missing_duplicate_nonfinite_and_config_mismatch` (Checks 6, 7, 9, 14)
- `test_distillation_permutation_equivariance_gradients_and_6ch_inference` (Checks 8, 10–13)

## 4. Compute & Storage Estimates (Kaggle T4)
- **32ch `v2_repaired` cache**: Already built on `/kaggle/working/maestro_cache` (~10s load).
- **Stage 1 (OOF Teacher Generation)**: `5 outer × 5 inner = 25` 32ch `Ref-C` fits (`~3–3.8 min/fit` = **~75–95 min** total, resumable per outer fold). Disk: `~1.5 MB` checkpoints + `~450 KB` OOF `.npz`/manifests.
- **Stage 2 (6ch Student Distillation)**: `5` 6ch `Ref-C` fits (`~2.5 min/fit` = **~12–15 min**). Disk: `~25 MB`.
- **Peak GPU Memory**: `< 1.5 GB` VRAM.

## 5. Exact Configurations & Reproduction Commands
- **Student Baseline (Exp D)**: `0.3912` (`16/16` subjects > zero, `zero=0.2500`, `shuf=0.2551`, `mis=0.2489`).
- **32ch Teacher Reference**: `0.4601` (`16/16` subjects > zero, `zero=0.2500`, `shuf=0.2462`, `mis=0.2446`).

```python
# Step 1: Generate strict OOF 32ch teacher targets (~75-95 min, resumable per outer fold)
%cd /kaggle/working/gaze_aad
!git pull
!python3 scripts/24_train_ref_c.py \
  --generate-oof-teacher \
  --n-inner-folds 5 \
  --norm-mode group \
  --n-segments 5 \
  --lambda-nce 0.3 \
  --loss-mode L3 \
  --cache-version v2_repaired \
  --align-mode legacy \
  --bad-ch-policy keep \
  --montage full_32ch \
  --ref-mode good_subset_car \
  --seed 42 \
  --cache-dir /kaggle/working/maestro_cache \
  --out-dir /kaggle/working/gaze_aad/outputs/exp_f_oof_teacher_32ch_L3_s42

# Step 2: Train 6ch Ref-C student with cross-fitted distillation (~12-15 min)
!python3 scripts/24_train_ref_c.py \
  --norm-mode group \
  --n-segments 5 \
  --lambda-nce 0.3 \
  --loss-mode L3 \
  --cache-version v2_repaired \
  --align-mode legacy \
  --bad-ch-policy keep \
  --montage temporal_6ch_fc_cp \
  --ref-mode good_subset_car \
  --teacher-oof-dir /kaggle/working/gaze_aad/outputs/exp_f_oof_teacher_32ch_L3_s42 \
  --teacher-montage full_32ch \
  --lambda-distill 0.5 \
  --distill-temperature 2.0 \
  --seed 42 \
  --cache-dir /kaggle/working/maestro_cache
```

---

## 6. Experimental Results (PENDING KAGGLE EXECUTION)
- **Pooled 10s 4-class accuracy**: `PENDING` (vs `0.3912` baseline)
- **Per-fold results (F00–F04)**: `PENDING`
- **Per-subject results (S01–S16)**: `PENDING`
- **Negative controls (`zero`, `shuf`, `ssdt`, `tshift`, `mis`, `wrong_labels`, `zero_brain_emb`, `audio_probe`)**: `PENDING`
- **30s trial-aggregated accuracy (separate metric)**: `PENDING`
