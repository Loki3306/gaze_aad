# 15. Exp F: Cross-Fitted 32-Channel Teacher → 6-Channel Student Distillation

> **Status**: **COMPLETED** on Kaggle T4 (25 cross-fitted 32ch inner teachers + 5 distilled 6ch student folds). Per-fold & pooled results + all negative controls verified from Kaggle run logs (`2026-12-09T23:38:08Z`); per-subject breakdown table (`16/16 > zero` confirmed in log) and per-epoch CSVs were not dumped before Kaggle session refresh.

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

## 6. Experimental Results (`2026-12-09T23:15:16Z` → `23:38:08Z`)

### 6.1 Stage 1: Cross-Fitted 32-Channel OOF Teacher Accuracies
| Outer Fold | `in00` (ep) | `in01` (ep) | `in02` (ep) | `in03` (ep) | `in04` (ep) | Combined OOF Acc (`n=5,120`) |
|---|---:|---:|---:|---:|---:|---:|
| `00` | `0.4548` (`09`) | `0.4356` (`09`) | `0.4212` (`11`) | `0.4471` (`11`) | `0.4583` (`16`) | **`0.4432`** |
| `01` | `0.4673` (`12`) | `0.4115` (`15`) | `0.4269` (`19`) | `0.4413` (`25`) | `0.4458` (`08`) | **`0.4385`** |
| `02` | `0.4106` (`06`) | `0.4567` (`23`) | `0.4452` (`27`) | `0.4529` (`15`) | `0.4302` (`09`) | **`0.4393`** |
| `03` | `0.3990` (`17`) | `0.4154` (`15`) | `0.4712` (`14`) | `0.3923` (`13`) | `0.4219` (`15`) | **`0.4199`** |
| `04` | `0.4462` (`14`) | `0.4231` (`22`) | `0.4423` (`23`) | `0.4596` (`19`) | `0.4365` (`13`) | **`0.4416`** |

### 6.2 Stage 2: Distilled 6-Channel Student (`lambda_distill=0.5, T=2.0`) vs Baselines
- **Pooled 10s 4-class accuracy**: **`0.4032`** (`+1.20 pp` vs `Exp D L3 = 0.3912`, `+2.28 pp` vs `Exp A L1 = 0.3804`)
- **Fold mean ± std**: **`0.4032 ± 0.0072`** (variance cut by >2× vs `Exp D` `0.3912 ± 0.0196`)
- **Audio-only probe**: `0.2600` (passes `<= 0.2800` gate)
- **Pooled negative controls**: `zero_eeg = 0.2500`, `shuffled_eeg = 0.2501`, `mismatched_audio = 0.2435`
- **Listeners beating `zero_eeg`**: **`16/16`**

| Fold | Best Ep | `Exp D` (`L3`) | **`Exp F` (`L3 + Distill`)** | Delta | Couple | Spatial | Zero | Shuf | SSDT | TShift | Mis |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `00` | 19 | `0.4087` | `0.3906` | `-0.0181` | `0.3856` | `0.2500` | `0.2500` | `0.2619` | `0.2556` | `0.2706` | `0.2569` |
| `01` | 11 | `0.4200` | `0.4031` | `-0.0169` | `0.4044` | `0.2500` | `0.2500` | `0.2544` | `0.2531` | `0.2437` | `0.2525` |
| `02` | 28 | `0.3700` | `0.4025` | **`+0.0325`** | `0.4037` | `0.2494` | `0.2500` | `0.2481` | `0.2313` | `0.2581` | `0.2288` |
| `03` | 11 | `0.3738` | `0.4125` | **`+0.0387`** | `0.4044` | `0.2500` | `0.2500` | `0.2419` | `0.2469` | `0.2637` | `0.2313` |
| `04` | 10 | `0.3837` | `0.4075` | **`+0.0238`** | `0.4069` | `0.2500` | `0.2500` | `0.2444` | `0.2537` | `0.2475` | `0.2481` |

### 6.3 Scientific Interpretation & Limitations
- Cross-fitted 32ch→6ch distillation yielded a **meaningful improvement (`+1.20 pp`)** on 6 channels (`0.3912 → 0.4032`), beating `Exp D` on 3/5 folds (`F02–F04` by `+2.38` to `+3.87 pp`) with all controls at chance and `16/16` subjects beating `zero_eeg`.
- **Limitations**: (1) `lambda_distill=0.5, T=2.0` was the initial untuned setting; (2) per-subject table (`S01..S16`), 30s trial-aggregated accuracy, and per-epoch `loss_distill` CSVs were not exported before Kaggle session reset.
- **Next Steps Toward 50%+**: Even 32ch `Ref-C` (`0.4601`) is limited by using a single 1D Hilbert envelope and no reconstruction/cross-attention supervision. Next highest-leverage direction is **Exp G**: `VLAAI`-style EEG→envelope reconstruction auxiliary loss (`--lambda-recon`) and/or multi-band Gammatone/Mel `qmatch` audio representations.
