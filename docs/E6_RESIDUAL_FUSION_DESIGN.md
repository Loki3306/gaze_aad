# E6: Backbone-Preserving Residual Fusion Design

## 1. Motivation & Frozen E0 Preservation
From `E0`–`E5` (`temporal_6ch_fc_cp`, 10s Within), replacing `AADModel`'s `DilatedEncoder` caused a `-8.58 pp` regression right at `E1`, while `E3` (bilateral spatial) showed the least damaging behavior among added branches.

Rather than replacing the `E0` encoder, `E6` **loads each fold's pretrained `E0` checkpoint (`fold_00.pt`..`fold_04.pt`)** and adds zero-initialized residual refinements:
$$z_{\text{EEG}} = z_{E0} + \gamma_b R_{\text{bilateral}}(x) + \gamma_s R_{\text{spectral}}(x)$$
with $\gamma_b = 0, \gamma_s = 0$ at initialization, preserving `E0`'s `DilatedEncoder`, `projs["eeg"]`, `audio_encoder`, `CouplingHead`, `SpatialHead`, and `AudioOnlyAdversary`.

---

## 2. Architecture & Configurations (`src/models/near_ear_residual_fusion.py`)

| Exp ID | Residual Branches | `gamma` Init | Output Dropout | Channel Order Validation |
| :---: | :--- | :---: | :---: | :--- |
| **E6a** | `BilateralResidualBranch` (`L`, `R`, `L−R`, `L+R`) | `gamma_b = 0` | None on final `(B, T, 16)` | `FC5, T7, CP5 | FC6, T8, CP6` |
| **E6b** | `Spectral1to8HzResidualBranch` (`1–4 Hz`, `4–8 Hz`) | `gamma_s = 0` | None on final `(B, T, 16)` | Same |
| **E6c** | Both `Bilateral` + `Spectral (1–8 Hz)` | `gamma_b = 0, gamma_s = 0` | None on final `(B, T, 16)` | Same |

---

## 3. Training Modes & Diagnostics (`scripts/15_run_near_ear_residual_fusion.py`)

1. **Pretrained Initialization Verification**: Before training each fold, `verify_initial_e0_equivalence()` loads `e0_dir / fold_XX.pt`, asserts `max_abs_diff <= 1e-6` on both EEG embeddings and coupling logits vs `E0`, and logs `init_e0_test_acc`.
2. **Mode A (`frozen_backbone`, default)**: Freezes `e0_model` (`requires_grad=False`, `e0_model.eval()`) and trains only residual branches + `gamma` scalars.
3. **Mode B (`finetune`)**: Unfreezes `e0_model` with differential LR (`lr * backbone_lr_scale`, default `0.1 × 1e-3 = 1e-4`) vs residual `lr = 1e-3`.
4. **Logged Diagnostics (`e6_summary.json`)**:
   - `init_e0_test_acc`, `init_emb_max_diff`, `init_logit_max_diff`
   - Per-epoch `history`: `train_loss`, `val_contrib`, `gamma_b`, `gamma_s`, `bilateral_grad_norm`, `spectral_grad_norm`, `res_to_e0_norm_ratio_b`, `res_to_e0_norm_ratio_s`
   - `accuracy`, `null_mean`, `null_trial`, `contribution`, `contribution_trial`, `zeros_accuracy`, `p_permutation`, `flip_rate`, `collapse`, `classification_metrics`, `per_subject_accuracy`, and `paired_vs_e0`.

---

## 4. Kaggle Checkpoint Requirement & Execution Commands

`E6` requires the trained `E0` fold checkpoints (`fold_00.pt`..`fold_04.pt`):
- **Already saved on Kaggle from your `E0` run**: `/kaggle/working/gaze_aad_outputs/fusion_E0_temporal_6ch_fc_cp_all_within_w10_h5_s42_20261207T194022Z`
- If that directory was lost on a session refresh, regenerate `E0` first using `scripts/14_run_6ch_fusion_ablation.py --exp E0 ...` (which saves `fold_00.pt`..`fold_04.pt` + `fusion_summary.json`).

**Recommended Kaggle order (`E6a` first, then `E6b`, then `E6c`):**
```python
%cd /kaggle/working/gaze_aad
!git pull origin main

E0_DIR = "/kaggle/working/gaze_aad_outputs/fusion_E0_temporal_6ch_fc_cp_all_within_w10_h5_s42_20261207T194022Z"
!python scripts/15_run_near_ear_residual_fusion.py --exp E6a --e0-dir {E0_DIR} --backbone-mode frozen_backbone --split-setting within --window-sec 10 --hop-sec 5 --cache-dir /kaggle/working/maestro_cache --output-dir /kaggle/working/gaze_aad_outputs
!python scripts/15_run_near_ear_residual_fusion.py --exp E6b --e0-dir {E0_DIR} --backbone-mode frozen_backbone --split-setting within --window-sec 10 --hop-sec 5 --cache-dir /kaggle/working/maestro_cache --output-dir /kaggle/working/gaze_aad_outputs
!python scripts/15_run_near_ear_residual_fusion.py --exp E6c --e0-dir {E0_DIR} --backbone-mode frozen_backbone --split-setting within --window-sec 10 --hop-sec 5 --cache-dir /kaggle/working/maestro_cache --output-dir /kaggle/working/gaze_aad_outputs
```
