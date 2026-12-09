# 14. Exp F Design Document: Strict Cross-Fitted 32-Channel Teacher → 6-Channel Student Distillation

## 1. Phase 1 Code & Semantics Audit

### 1.1 Teacher & Student Forward-Pass Compatibility
Both the 32-channel teacher (`montage=full_32ch`) and 6-channel student (`montage=temporal_6ch_fc_cp`) use `RefCAADModel` (`src/models/ref_c_aad.py:L336-664`) with identical `norm_mode="group"`, `n_segments=5`, `CroppedAudioEncoder` (`640 → 578`, `RF=63`), `SegmentedCouplingHead`, `SpatialHead`, `AudioOnlyAdversary`, and `loss_mode="L3"`.
- In `RefCAADModel.forward` (`src/models/ref_c_aad.py:L652-660`):
  - `out["couple_logits"]` (`(B, 4)`) are **zero-mean-centered pre-softmax matching scores** from `SegmentedCouplingHead` (`w(corr) * exp(log_tau)` minus mean over `K=4` candidates).
  - `out["logits"]` adds `gather(spk_logits["eeg"], 1, spk_of_slot)` (spatial head, which scores `~0.2500` chance in `Ref-C`).
- **Distillation target**: Use **`couple_logits`** (pure EEG-to-audio matching scores), **not** `logits`, so distillation transfers purely auditory-attention coupling knowledge without spatial-slot noise.

### 1.2 Candidate Ordering & Permutation Alignment
- In `MultiViewGPUSplitTensors` (`scripts/16_run_wave1_experiments.py:L93`), `tr_gpu.A` (`(N, 4, 640, 1)`) is stored in **canonical candidate order `(0, 1, 2, 3)`**, and `tr_gpu.pos` is the canonical true index.
- During OOF prediction, the teacher evaluates `A` in canonical order `[A[:, 0], A[:, 1], A[:, 2], A[:, 3]]`, producing `teacher_couple_logits` of shape `(N_train, 4)` in **canonical order**.
- During student training (`scripts/24_train_ref_c.py:L190-193`), each batch draws a random slot permutation `perm` (`(B, 4)`), gathers `cands = gather(A[b], 1, idx_exp)`, and computes `label`. We apply the **exact same `perm`** to the cached OOF teacher logits:
  ```python
  teacher_slot_logits = torch.gather(tr_teacher_logits[b], 1, perm)
  ```
  This guarantees exact 1-to-1 candidate correspondence between `student_couple_logits[:, s]` and `teacher_slot_logits[:, s]` for every slot `s ∈ {0, 1, 2, 3}`.

---

## 2. Phase 2: Strict Nested Out-of-Fold Cross-Fitting

For each official outer fold `f ∈ {0, 1, 2, 3, 4}`:
1. `tr_idx, te_idx = get_official_split_windows(data, fold_info)` (`te_idx` = `outer_test(f)` = `20` content IDs = `1,600` windows, **completely isolated**).
2. `inner_tr, inner_vl = carve_inner_val_content(data, tr_idx, val_frac=0.2, seed=seed + f)` (`inner_tr` = `64` content IDs = `1,024` trials = `5,120` windows; `inner_vl` = `16` content IDs = `1,280` windows, **kept outside all teacher training**).
3. Partition `inner_tr` into `n_inner_folds = 5` deterministic content-disjoint inner folds **`C_0, ..., C_4`** grouped by `content_tid` (stratified by `trial_meta_att_idx` where possible).
   - Grouping by `content_tid` guarantees: (a) all 5 overlapping windows of every `(subject_id, trial_id)` stay in the same inner fold, and (b) no shared stimulus content crosses teacher train/OOF boundaries.
4. For each inner fold `j ∈ {0, ..., 4}`:
   - `oof_target_idx = C_j` (`~13` content IDs, `~1,024` windows).
   - `teacher_pool_idx = inner_tr \ C_j` (`~51` content IDs, `~4,096` windows).
   - Carve `teacher_tr_idx, teacher_es_idx = carve_inner_val_content(data, teacher_pool_idx, val_frac=0.2, seed=seed + 100 * f + j)` for teacher early stopping (**never** touching `C_j`, `inner_vl`, or `outer_test(f)`).
   - Train 32ch `Ref-C` (`L3`) on `teacher_tr_idx`, select best checkpoint on `teacher_es_idx` (`val_metric=coupling`), and predict canonical `couple_logits` on `oof_target_idx`.
5. Concatenate all 5 OOF chunks and verify:
   - Every window in `inner_tr` has **exact 1** OOF prediction (0 missing, 0 duplicates, exact `(subject_id, trial_id, content_tid, window_idx)` alignment).
   - Save per-outer-fold `oof_fold_{f:02d}.npz` + `oof_fold_{f:02d}_manifest.json` containing `config_fingerprint`, `teacher_ckpt_ids`, `content_tids`, `trial_ids`, `gidx`, and `timestamp`.
   - Student training asserts exact fingerprint & index match before loading OOF targets.

---

## 3. Phase 3: Distillation Objective

Preserving all L3 supervised losses (`task`, `aux`, `clip` with `trial_id`, `null` with `trial_id`, `vic`, `adv`, `within_nce`):
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{L3} + \lambda_{\text{distill}} \cdot T^2 \cdot \operatorname{KL}\!\left(\operatorname{softmax}\!\left(\frac{\text{teacher\_slot\_logits}}{T}\right) \,\middle\|\, \operatorname{softmax}\!\left(\frac{\text{student\_couple\_logits}}{T}\right)\right)$$
- `teacher_slot_logits` is detached (`torch.no_grad()`, cached float32).
- `L_distill` is logged independently in epoch metrics (`loss_distill`) alongside `loss_total`, `loss_task`, `loss_clip`, `loss_within_nce`, etc.
- **Scale & Hyperparameter Justification**: At `T = 2.0`, `KL` on 4-class zero-mean-centered `couple_logits` has typical magnitude `~0.05–0.25`, comparable to `within_nce` (`lambda_nce = 0.3`). Default: `lambda_distill = 0.5`, `distill_temperature = 2.0` (with optional inner-validation-only sweep over `{0.25, 0.5, 1.0}` on Fold 00 `inner_vl` if needed).
- **Inference**: Teacher is **never** loaded or called during student validation, outer-test evaluation, or inference (`6ch` EEG only).

---

## 4. Phase 5: Compute & Storage Estimates (Kaggle T4)

| Item | Quantity | Est. Runtime (T4) | Est. Disk Usage |
|---|---:|---:|---:|
| **32ch `v2_repaired` cache** | Already built | `0 min` (~10s load) | Already on disk |
| **Inner 32ch teacher fits** | `5 outer × 5 inner = 25` fits | **~75–95 min** (`~3–3.8 min/fit`) | `25 × ~60 KB ≈ 1.5 MB` (resumable per `(f, j)`) |
| **OOF teacher target `.npz` + manifests** | `5` outer folds (`5,120` win/fold) | Included above | **`~450 KB`** total |
| **6ch Student fits (`L3 + distill`)** | `5` outer folds | **~12–15 min** (`~2.5 min/fold`) | `~25 MB` (ckpts + audit CSVs/JSONs) |
| **Total Exp F (End-to-End)** | `25` teacher + `5` student | **~90–110 min** (resumable per fold) | **`< 30 MB` new** |
