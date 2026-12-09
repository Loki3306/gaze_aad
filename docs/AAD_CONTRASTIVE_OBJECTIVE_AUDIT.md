# MAESTRO Contrastive & Auxiliary Objective Audit

## 1. Identified Objective Defects

### 1.1 Same-Trial Overlapping Windows Treated as Negatives in `contrastive()`
In `src/models/maestro_losses.py`:
- Windowing uses 10s windows with 5s hop (`50%` overlap), producing 5 windows per 30s trial (`trial_id` shared across those 5 windows).
- Previously, `contrastive(head, brain_enc, audio_pos, subject)` formed an all-pairs similarity matrix `S` for each sample `i` and masked only `same_subj & ~diag` as invalid? Actually, `mask = same_subj | diag` kept only *same-subject* pairs, and `~diag` masked only the diagonal `i == j`—meaning other windows `j != i` from the **exact same trial** (`trial_id[i] == trial_id[j]`) were left in the denominator as **negatives**!
- Because adjacent 50%-overlapping windows share 5 seconds of identical EEG and speech envelope, pushing same-trial windows apart directly destabilizes within-trial representation consistency.

### 1.2 Same-Trial Negative Sampling in `null_hinges()`
- `null_hinges()` previously used `torch.roll(torch.arange(B), 1)` to pick negative pairs, which could pair window `t` with window `t-1` of the same trial.

### 1.3 Missing Loss Ablations & Unlogged Loss/Gradient Diagnostics
- `scripts/24_train_ref_c.py` did not expose `--w-adv`, `--loss-mode`, or save per-epoch `loss_*` and `grad_norm_*` trajectories, making it impossible to diagnose whether gradient conflict or auxiliary head collapse caused the backbone regressions.

## 2. Implemented Fixes

### 2.1 Trial-Aware `contrastive()` and `null_hinges()`
- `contrastive(head, brain_enc, audio_pos, subject, trial_id=None)` now constructs:
  - When `trial_id` is provided: `valid = diag | ((subject[:, None] == subject[None, :]) & (trial_id[:, None] != trial_id[None, :]))`, applied symmetrically in both row and column (`S.t()`) directions.
  - Rows/columns with fewer than 2 valid entries (`valid.sum(dim=1) < 2`) are safely excluded; if none exist, returns `brain_enc.sum() * 0.0` (finite zero, no `NaN`).
- `select_trial_aware_negative_indices(subject, trial_id, batch_size, device, seed=0)` selects same-subject, different-trial negatives for `null_hinges()`. When no different-trial negative exists in a degenerate batch, `perm_term` safely evaluates to `0.0` while `zero_term` remains active.
- `scripts/16_run_wave1_experiments.py` (`MultiViewGPUSplitTensors`) now stores `self.trial_id` on GPU/CPU split tensors so `scripts/24_train_ref_c.py` passes `trial_id` into `wave1_total_loss()`.

### 2.2 Loss Ablation Modes (`L0`–`L4`) in `src/training/wave1_losses.py`
Added `--loss-mode {L0,L1,L2,L3,L4}`:
- `L0`: Task-only baseline (`lambda_nce_eff = 0.0`, no trial-aware masking).
- `L1`: Official `total_loss` + `within_nce` without `trial_id` masking (historical Ref-C behavior).
- `L2`: `total_loss` with `trial_id`-aware `contrastive()` and `null_hinges()`, `within_nce` disabled.
- `L3`: Full `trial_id`-aware `total_loss` + `within_nce` (recommended repaired objective).
- `L4`: `trial_id`-aware `null_hinges` + `within_nce` with `w_clip = 0.0` (isolates cross-window CLIP).

### 2.3 Per-Epoch Loss & Subsystem Gradient Logging (`scripts/24_train_ref_c.py`)
- `_run_ref_c_epoch()` now records `loss_total`, `loss_task`, `loss_aux`, `loss_clip`, `loss_null`, `loss_vic`, `loss_adv`, `loss_within_nce`, `loss_hard_rank`, plus L2 gradient norms (`grad_norm_total`, `grad_norm_eeg_encoder`, `grad_norm_audio_encoder`, `grad_norm_coupling_head`, `grad_norm_spatial_head`, `grad_norm_adversary`).
- Saved per fold to `ref_c_fold_XX_history.csv` and aggregated to `ref_c_training_histories.json`.

## 3. Verification
- Verified in `tests/test_audit_repairs.py`:
  - `select_trial_aware_negative_indices()` never selects same-trial negatives.
  - Degenerate single-trial batches produce finite `0.0` contrastive loss (no `NaN`).
  - All `L0`–`L4` modes and `_run_ref_c_epoch()` gradient-norm / CSV logging run cleanly on CPU.
