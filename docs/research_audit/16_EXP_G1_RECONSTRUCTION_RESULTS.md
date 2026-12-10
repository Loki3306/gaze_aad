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

## 7. Experimental Results (PENDING KAGGLE EXECUTION)
- **Pooled 10s 4-class accuracy**: `PENDING` (vs `Exp D = 0.3912`, `Exp F = 0.4032` with teacher distillation)
- **Per-fold / Per-subject / Negative controls / Reconstruction diagnostics**: `PENDING`
