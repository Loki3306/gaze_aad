# E1–E4 Ablation Recommendation

> **Core Principle**: Do **not** blame `AdaptiveGatedFusion` or launch `E6`/`E7` until `E1`–`E4` isolate which branch(es) help or harm `CouplingHead` alignment relative to `E0` (`0.4344 ± 0.0406`).

---

## 1. Recommended Execution Order (`temporal_6ch_fc_cp`, `within`, `w=10s, h=5s`, `seed=42`)

| Priority | Exp ID | Config (`EXP_CONFIGS`) | Params | What It Isolates |
| :---: | :---: | :--- | :---: | :--- |
| 1 | **E1** | `MultiScaleTemporalBranch` only | 12,574 | Whether replacing `DilatedEncoder` with parallel multi-scale TCN helps or hurts `CouplingHead` |
| 2 | **E2** | Temporal + `SpectralFilterbankBranch` (concat) | 15,142 | Whether adding 1–30 Hz filterbank features helps or injects high-frequency noise into envelope correlation |
| 3 | **E3** | Temporal + `BilateralSpatialBranch` (concat) | 14,270 | Whether explicit L/R + homologous `L−R`/`L+R` spatial structure improves over `E1` |
| 4 | **E4** | Temporal + Spectral + Bilateral (concat) | 16,566 | Whether 3-branch concatenation beats `E5` (gated fusion), isolating gating vs. representation complexity |

---

## 2. Decision Rules After `E1`–`E4`

1. **If `E1` < `E0` (`contrib` drops like `E5`)**: The `MultiScaleTemporalBranch` structure itself is mismatched with `DilatedEncoder`-based `audio_encoder` (e.g., depth/phase/output normalization). Keep `DilatedEncoder` as the core temporal backbone and test residual/parallel additions on top of it instead of replacing it.
2. **If `E1` ≥ `E0` and `E2` < `E1`**: `SpectralFilterbankBranch` (specifically 8–30 Hz alpha/beta bands or `k=33` phase) degrades sample-wise envelope correlation in `CouplingHead`. Restrict spectral features to 1–8 Hz (delta/theta) or route higher bands only to `SpatialHead`.
3. **If `E4` > `E5` while `E4` ≥ `E0`**: `AdaptiveGatedFusion` caused optimization/gating degradation; use fixed/concatenation fusion or residual gating initialized near equal/temporal weights.
4. **Only after** a clear `E1`–`E4` winner beats `E0` with higher `contribution` (`acc - null_mean`), proceed to `E6` (attended/unattended contrastive loss) and `5s` + `LOSO` validation.

---

## 3. Ready-to-Run Kaggle Commands (Reuses Cached 6ch Data, Zero Downloads)

Run sequentially or 1 per GPU (`CUDA_VISIBLE_DEVICES=0` and `1`):

```python
%cd /kaggle/working/gaze_aad
!python scripts/14_run_6ch_fusion_ablation.py --exp E1 --split-setting within --window-sec 10 --hop-sec 5 --cache-dir /kaggle/working/maestro_cache --output-dir /kaggle/working/gaze_aad_outputs
!python scripts/14_run_6ch_fusion_ablation.py --exp E2 --split-setting within --window-sec 10 --hop-sec 5 --cache-dir /kaggle/working/maestro_cache --output-dir /kaggle/working/gaze_aad_outputs
!python scripts/14_run_6ch_fusion_ablation.py --exp E3 --split-setting within --window-sec 10 --hop-sec 5 --cache-dir /kaggle/working/maestro_cache --output-dir /kaggle/working/gaze_aad_outputs
!python scripts/14_run_6ch_fusion_ablation.py --exp E4 --split-setting within --window-sec 10 --hop-sec 5 --cache-dir /kaggle/working/maestro_cache --output-dir /kaggle/working/gaze_aad_outputs
```
