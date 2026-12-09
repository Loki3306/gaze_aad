# 05. Loss and Training Audit

## 1. Base Objective (`src/models/maestro_losses.py:L8-164`)
`total_loss(out, label, subject, head, cfg=None, spk_label=None, trial_id=None)` (`L122-164`) combines 6 terms:
1. **`task`** (`L134`): `F.cross_entropy(out["logits"], label, label_smoothing=0.1)` where `logits = couple_logits + gather(spk_logits["eeg"], 1, spk_of_slot)`.
2. **`aux`** (`L137-143`): `0.3 * F.cross_entropy(spk_logits["eeg"], spk_label, label_smoothing=0.1)` (speaker-slot identity auxiliary head).
3. **`clip`** (`L147-149`): `1.0 * contrastive(head, brain_enc, audio_pos, subject, trial_id=trial_id)` (`L28-52`).
   - Computes all-pairs `(B, B)` lag-0 Pearson correlation via `pairwise_scores(head, brain_enc, audio_enc)` (`L19-25`).
   - **Trial-aware masking (`L40-47`)**: When `trial_id is not None`, `valid = diag | ((subject[:, None] == subject[None, :]) & (trial_id[:, None] != trial_id[None, :]))`. Invalid pairs (different subject or same-trial overlapping windows) are masked to `-inf`; rows/cols with `<2` valid entries are excluded (`usable_row`, `usable_col`).
4. **`null`** (`L151-153`): `0.5 * null_hinges(head, brain_enc, audio_pos, margin=0.5, subject=subject, trial_id=trial_id)` (`L83-108`).
   - `zero_term = F.softplus(s_zero - s_real + margin).mean()`
   - `perm_term`: `select_trial_aware_negative_indices` (`L55-80`) picks a negative from `(subject[j] == subject[i]) & (trial_id[j] != trial_id[i])` when `trial_id is not None`, else `torch.roll(..., 1)`. Only `has_valid` samples contribute.
5. **`vic`** (`L155-157`): `0.1 * anti_collapse(brain_enc, gamma=0.5, l_var=1.0, l_cov=0.04)` (`L111-119`, VICReg std hinge + covariance penalty).
6. **`adv`** (`L159-161`): `0.3 * F.cross_entropy(adv_logits, label)` (Gradient Reversal `AudioOnlyAdversary`, `lam=1.0`, discourages audio-only class predictability).

## 2. Wave 1 / Ref-C Loss Modes `L0`–`L4` (`src/training/wave1_losses.py:L13-80`)
`wave1_total_loss` (`L37-80`) wraps `total_loss` and adds:
- `within_nce = within_window_contrastive_loss(out["couple_logits"], label, tau=nce_tau)` (`L13-20`, `label_smoothing=0.05`).
- `hard_rank = hard_negative_ranking_loss(out["couple_logits"], label, margin=rank_margin)` (`L23-34`, `softplus(margin - (pos - max_neg))`).

| Mode | `trial_id` passed to `total_loss` (`contrastive` & `null_hinges`)? | `w_clip` (cross-window) | `lambda_nce` (within-window) | Status in `Ref-C` |
|---|---|---|---|---|
| **`L0`** | **No** (`trial_eff = None`) | `1.0` | `0.0` | Official E0/Ref-B default |
| **`L1`** | **No** (`trial_eff = None`) | `1.0` | `args.lambda_nce` (`0.3`) | **Current Ref-C default** (`39.45%`) — **still has same-trial false negatives in `contrastive` and `null_hinges`!** |
| **`L2`** | **Yes** (`trial_eff = trial_id`) | `1.0` | `0.0` | Implemented, **not evaluated on Ref-C** |
| **`L3`** | **Yes** (`trial_eff = trial_id`) | `1.0` | `args.lambda_nce` (`0.3`) | Implemented, **not evaluated on Ref-C** |
| **`L4`** | **Yes** (`trial_eff = trial_id`) | `0.0` | `args.lambda_nce` (`0.3`) | Implemented, **not evaluated on Ref-C** |

## 3. Critical Loss Findings
1. **L1 vs L3**: Our best Ref-C baseline (`L1`, `39.45%`) does **not** pass `trial_id` to `contrastive` or `null_hinges`, so overlapping 10s windows from the same 30s trial (sharing 5s of identical EEG & attended speech!) are pushed apart as negative pairs in `clip` and `null`. `L3` fixes this cleanly and is already implemented (`scripts/24_train_ref_c.py:L1306`).
2. **Multi-lag & Segmented Head Interaction**: In `StableMultiLagCouplingHead` (`src/models/ref_c_aad.py:L82-126`) and `SegmentedCouplingHead` (`L129-160`), `score_from_corr` inherited from `StableCouplingHead` still scores lag-0 / unsegmented `self.w` inside `maestro_losses.contrastive` and `null_hinges` (only `couple_logits` uses `lag_w` / `seg_w`).
3. **Fusion Loss Gap**: `fusion_total_loss` (`src/models/near_ear_fusion.py:L411-435`) used for `E1–E5` did **not** pass `trial_id` to `total_loss`.
4. **`valid_mask` Gap**: Neither `total_loss` nor `wave1_total_loss` accepts an audio `valid_mask` for `abs_time_pad`.
