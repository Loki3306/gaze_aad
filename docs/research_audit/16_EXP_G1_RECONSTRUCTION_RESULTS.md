# 16. Exp G1: EEG-to-Speech-Envelope Reconstruction Auxiliary Learning

> **Status**: Implementation & 16-point unit tests + 1-fold CLI smoke test **COMPLETE** (`python -m pytest tests -q`). Kaggle 5-fold `delta_pcc` run **PENDING**.

---

## 1. Model Architecture Changes & Reconstruction Head
- **Head**: `EnvelopeReconstructionHead` (`src/training/recon_aux.py:L11-32`), enabled only when `--lambda-recon > 0` (`use_recon_head=True` in `RefCAADModel`, `src/models/ref_c_aad.py`).
  - `Conv1d(16 → 16, k=5, pad=2) → LayerNorm(16) → GELU → Conv1d(16 → 1, k=1)` (`1,345` params).
  - Takes **only** `brain_enc` (`(B, 578, 16)`); never receives audio, candidate ordering, speaker identity, or attended labels.
  - Inference & evaluation (`model.eval()`) do not run `recon_head` unless `return_recon=True` is explicitly passed for diagnostics; `couple_logits` and `logits` are bit-identical with or without `recon_head`.

## 2. Temporal Alignment Validation
- `RefCAADModel` crops `bw = (RF - 1) // 2 = 31` samples from `[0..640)`, producing `brain_enc` at `64 Hz` over `[31 : 609]` (`578` samples).
- Because `DilatedEncoder` has `stride = 1` at every layer, the exact aligned candidate speech envelopes are `cands[:, :, 31:-31, 0]` (`(B, 4, 578)`), with zero resampling or temporal offset.

## 3. Reconstruction Loss Definitions (`src/training/recon_aux.py:L35-113`)
- **`attended_pcc`**: $L_{\mathrm{PCC}} = 1 - \rho_a$
- **`delta_pcc`** (primary Exp G1): $L_{\Delta\mathrm{PCC}} = -\rho_a + \frac{1}{3}\sum_{j=1}^3 \rho_{u,j}$
- Safe per-sample Pearson correlation (`safe_pearson_corr_candidates`) clamps `[-1, 1]`, maps near-constant sequences (`norm <= 1e-4`) to `0.0`, rejects non-finite inputs, and supports temporal masks.

## 4. Lambda Selection & Gradient Analysis
Measured on a `B=32, T=640, C=6, K=4` batch (`RefCAADModel`, `L3`, `lambda_nce=0.3`):
- **`L_L3`**: `5.8155` (`task=1.4390`, `clip=2.1215`, `null=1.9723`, `within_nce=1.4078`), shared EEG encoder gradient norm **`||∇_eeg L_L3|| = 4.5506`**.
- **Unweighted `delta_pcc`**: `L_recon = 0.0076`, **`||∇_eeg L_recon|| = 0.3723`** (`ratio = 12.22`).
- **Unweighted `attended_pcc`**: `L_recon = 1.0082`, **`||∇_eeg L_recon|| = 0.3269`** (`ratio = 13.92`).
- **Selected fixed weight**: **`--lambda-recon 3.0`** (places reconstruction gradient at `~25%` of `||∇_eeg L_L3||`, strong enough to shape `brain_enc` without overwhelming the 4-class contrastive/coupling objective).

## 5. Unit & Integration Test Results (`tests/test_recon_aux.py`)
- `test_recon_head_eeg_only_shape_alignment_and_label_invariance` (Checks 1–3, 14–16 + label/candidate invariance)
- `test_pcc_math_constant_safe_masks_and_unattended_selection` (Checks 4–10)
- `test_recon_gradients_isolated_from_targets_and_lambda_zero_parity` (Checks 11–13)
- `test_end_to_end_one_fold_recon_integration` (1-outer-fold CLI smoke test via `24_train_ref_c.main()`)

## 6. Exact Kaggle Execution Command (`exp-g-reconstruction`)
```python
%cd /kaggle/working/gaze_aad
!git fetch origin
!git checkout -B exp-g-reconstruction origin/exp-g-reconstruction

!python3 scripts/24_train_ref_c.py \
  --norm-mode group \
  --n-segments 5 \
  --lambda-nce 0.3 \
  --loss-mode L3 \
  --lambda-recon 3.0 \
  --recon-loss-mode delta_pcc \
  --cache-version v2_repaired \
  --align-mode legacy \
  --bad-ch-policy keep \
  --montage temporal_6ch_fc_cp \
  --ref-mode good_subset_car \
  --seed 42 \
  --cache-dir /kaggle/working/maestro_cache
```
- **Estimated Runtime**: `~13 min` to rebuild 6ch `v2_repaired + legacy` cache (since Kaggle session refreshed) + `~12–15 min` for 5-fold training = **`~25–28 min`** total.

---

## 7. Experimental Results (`2026-12-10`)
- **Output dir**: `/kaggle/working/gaze_aad/outputs/ref_c_groupnorm_nce0.3_rank0_seg5_v2_repaired_L3_recon3_delta_pcc_temporal_6ch_fc_cp_good_subset_car_within_w10_h5_s42_20261210T065234Z`
- **Pooled 10s 4-class accuracy**: **`0.3771`** (`-1.41 pp` vs `Exp D = 0.3912`, `-2.61 pp` vs `Exp F = 0.4032`)
- **Negative controls**: `zero=0.2500`, `shuf=0.2427`, `mis=0.2480`, `subjects>zero=15/16` (down from `16/16` in `Exp D` and `Exp F`)
- **Per-fold breakdown**:
  - Fold 00 (`ep=14`): `real=0.3812` (`couple=0.3762, spatial=0.2500`) | `zero=0.2500, shuf=0.2544, ssdt=0.2362, tshift=0.2581, mis=0.2556` | Recon: `rho_att=0.0080, rho_unatt=-0.0017, delta=0.0096, rank_acc=0.2731`
  - Fold 01 (`ep=19`): `real=0.3775` (`couple=0.3794, spatial=0.2500`) | `zero=0.2500, shuf=0.2531, ssdt=0.2431, tshift=0.2650, mis=0.2625` | Recon: `rho_att=0.0040, rho_unatt=-0.0028, delta=0.0068, rank_acc=0.2725`
  - Fold 02 (`ep=22`): `real=0.3719` (`couple=0.3719, spatial=0.2719`) | `zero=0.2500, shuf=0.2275, ssdt=0.2700, tshift=0.2537, mis=0.2437` | Recon: `rho_att=0.0042, rho_unatt=0.0004, delta=0.0038, rank_acc=0.2556`
  - Fold 03 (`ep=11`): `real=0.3744` (`couple=0.3731, spatial=0.2500`) | `zero=0.2500, shuf=0.2381, ssdt=0.2356, tshift=0.2687, mis=0.2362` | Recon: `rho_att=0.0080, rho_unatt=-0.0053, delta=0.0134, rank_acc=0.2800`
  - Fold 04 (`ep=14`): `real=0.3806` (`couple=0.3812, spatial=0.2462`) | `zero=0.2500, shuf=0.2406, ssdt=0.2375, tshift=0.2494, mis=0.2419` | Recon: `rho_att=0.0137, rho_unatt=0.0034, delta=0.0102, rank_acc=0.2544`
- **Diagnosis & Decision**: **Rejected (`Exp G1` did not beat `Exp D`)**. Across all 5 folds, `rho_att` remained near zero (`0.0040–0.0137`) and `rank_acc` (`0.2544–0.2800`) was barely above `0.25` chance, while the auxiliary gradient (`--lambda-recon 3.0`) degraded main 4-class decoding by `-1.41 pp` (`0.3771` vs `0.3912`) and dropped subject consistency from `16/16` to `15/16`. Forcing the 16-dim `Ref-C` EEG latent to reconstruct a single 1D broadband envelope via `delta_pcc` competes with the L3 contrastive objective without yielding usable envelope reconstruction.
