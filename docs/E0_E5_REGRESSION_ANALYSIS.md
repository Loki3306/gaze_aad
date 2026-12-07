# E0 vs. E5 Regression Analysis (6-Channel `temporal_6ch_fc_cp`, 10s Within-Subject)

> **Preservation & Scope Note**: E0 and E5 results, checkpoints, configs, and logs on Kaggle are preserved untouched. On this local workstation, Kaggle checkpoint files (`fold_*.pt`) and `fusion_summary.json` are not present locally; all statistics below cite **only** directly observed logs, user-reported `mean_gate_weights`, and verified repository code. Missing per-epoch training histories and checkpoint-level window distributions are explicitly marked as **not yet extracted locally**.

---

## 1. Observed Fold-by-Fold Results (`within`, `w=10s`, `h=5s`, `N=16`, `seed=42`)

| Fold | E0 Acc | E0 Null | E0 Contrib | E0 Macro-F1 | E5 Acc | E5 Null | E5 Contrib | E5 Macro-F1 | Δ Acc (`E5 − E0`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **00** | 0.4612 | 0.3416 | +0.1196 | 0.4613 | 0.3356 | 0.3132 | +0.0224 | 0.3357 | -12.56 pp |
| **01** | 0.4894 | 0.3762 | +0.1131 | 0.4890 | 0.2531 | 0.2516 | +0.0015 | 0.2531 | -23.63 pp |
| **02** | 0.3706 | 0.3645 | +0.0061 | 0.3695 | 0.3994 | 0.3947 | +0.0047 | 0.3994 | +2.88 pp |
| **03** | 0.4137 | 0.3798 | +0.0340 | 0.4135 | 0.3200 | 0.3188 | +0.0012 | 0.3201 | -9.37 pp |
| **04** | 0.4369 | 0.3340 | +0.1028 | 0.4369 | 0.2937 | 0.2846 | +0.0092 | 0.2939 | -14.32 pp |
| **Mean ± Std** | **0.4344 ± 0.0406** | — | — | — | **0.3204 ± 0.0484** | — | — | — | **-11.40 pp** |

- **E0 6ch retention vs. 32ch (`0.5009 ± 0.0312`)**: $\frac{0.4344 - 0.25}{0.5009 - 0.25} \times 100 = \mathbf{73.5\%}$.
- **Key observation**: E5 loses in 4 of 5 folds, and its EEG `contribution` (`acc - null_mean`) collapses to `+0.0012`–`+0.0224` across all 5 folds, meaning almost all of E5's above-25% accuracy survives EEG permutation (`null_mean`).

---

## 2. Observed E5 Gate Behavior

From the saved Kaggle `fusion_summary.json` (`mean_gate_weights` for `[Temporal, Spectral, Bilateral]`):

| Fold | `alpha_T` (Temporal) | `alpha_F` (Spectral) | `alpha_S` (Bilateral) | E5 Accuracy | E5 Contribution |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **00** | 0.6410 | 0.2222 | 0.1367 | 0.3356 | +0.0224 |
| **01** | 0.4999 | 0.2168 | 0.2833 | 0.2531 | +0.0015 |
| **02** | 0.5159 | 0.2637 | 0.2204 | 0.3994 | +0.0047 |
| **03** | 0.5793 | 0.2465 | 0.1742 | 0.3200 | +0.0012 |
| **04** | 0.6011 | 0.2590 | 0.1398 | 0.2937 | +0.0092 |

- **What this proves**: The gate did **not** hard-collapse to `0`/`1` (`alpha_T ≈ 0.50–0.64`, `alpha_F ≈ 0.22–0.26`, `alpha_S ≈ 0.14–0.28`). Yet even with Temporal receiving the largest weight, EEG-audio coupling collapsed (`contrib ≤ +0.0224`).
- **Not yet observed locally (requires running the Kaggle checkpoint diagnostic in Section 6)**: Per-window gate weight standard deviation, per-subject gate weights, branch embedding norms/variances, and cosine similarities across branches.

---

## 3. Audit of `Evaluator.battery()` (`src/evaluation/maestro_evaluator.py`)

| Field | Exact Computation | What It Measures | What It Does **Not** Establish |
| :--- | :--- | :--- | :--- |
| `accuracy` | `(real_lg.argmax(1) == labels).mean()` | Overall 4-class decoding accuracy (`CouplingHead + SpatialHead` slot logits) | Cannot separate genuine EEG-audio tracking from spatial/speaker/audio priors |
| `null_mean` | Mean accuracy over `n_shuffle=20` unstratified permutations of `embs["eeg"]` (`L97-111`) | Performance when EEG-trial pairing is destroyed while preserving `audio`, `perms`, and `labels` | Is **not** nominal 0.25 chance; remains >0.25 if `SpatialHead` or audio biases carry signal |
| `contribution` | `accuracy - null_mean` | Net accuracy gain attributable to matched EEG-trial alignment | Does not isolate which EEG channel/branch drove the gain |
| `null_trial` / `contribution_trial` | Permutations restricted within `strata={"trial": trial_ids}` (`L87-95`, `134-136`) | Sensitivity to within-trial temporal/window alignment | Only meaningful when >1 window exists per trial |
| `zeros_accuracy` | `accuracy(logits(zero=True))` using `encode({eeg: 0})` (`L37, 128`) | Accuracy when EEG input is identically zero | Cannot detect biases learned only when EEG variance is non-zero |
| `p_permutation` | `(sum(nulls >= real) + 1) / (n_shuffle + 1)` (`L127`) | Empirical permutation p-value (`min = 1/21 ≈ 0.0476` for `n_shuffle=20`) | Coarse granularity at `n_shuffle=20` |
| `flip_rate` | Mean fraction of predictions that change under EEG permutation (`L107, 129`) | How strongly predictions depend on which EEG window is paired | High flip rate alone does not guarantee correctness |
| `collapse` | Mean off-diagonal cosine similarity of centred normalized `embs["eeg"]` (`L115-120`) | Representation collapse across windows (`→ 1.0` = all windows embed identically) | Low collapse does not guarantee task-relevant signal |

---

## 4. Model Complexity & Optimization Comparison (`E0` vs. `E5`)

Measured directly from `scripts/14_run_6ch_fusion_ablation.py` (`n_eeg_ch=6`):

| Exp ID | Architecture | Trainable Params | Observed Runtime (`within`, 10s, T4) |
| :---: | :--- | :---: | :--- |
| **E0** | Frozen `AADModel` (`DilatedEncoder`) | **9,678** | `19:56`–`20:06` (~10 min after cache build) |
| **E1** | `MultiScaleTemporalBranch` only | **12,574** | Not yet run |
| **E2** | Temporal + Spectral (concat) | **15,142** | Not yet run |
| **E3** | Temporal + Bilateral (concat) | **14,270** | Not yet run |
| **E4** | Temporal + Spectral + Bilateral (concat) | **16,566** | Not yet run |
| **E5** | Temporal + Spectral + Bilateral (gated) | **17,385** | `20:06:36`–`20:20:38` (~14 min) |

**Missing evidence**: `scripts/14_run_6ch_fusion_ablation.py` does not save per-epoch `train_loss` or `val_contrib` curves to `fusion_summary.json`, so convergence speed and train/val divergence cannot be inferred from saved artifacts.

---

## 5. Experiment Matrix Verification (`src/models/near_ear_fusion.py`)

Verified `EXP_CONFIGS` in `src/models/near_ear_fusion.py`:
- `E1`: `use_temporal=True, use_spectral=False, use_bilateral=False, fusion_mode="concat"`
- `E2`: `use_temporal=True, use_spectral=True, use_bilateral=False, fusion_mode="concat"`
- `E3`: `use_temporal=True, use_spectral=False, use_bilateral=True, fusion_mode="concat"`
- `E4`: `use_temporal=True, use_spectral=True, use_bilateral=True, fusion_mode="concat"`
- `E5`: `use_temporal=True, use_spectral=True, use_bilateral=True, fusion_mode="gated"`

All five match the experiment matrix definitions (`lambda_att_unatt=0.0`, `lambda_div=0.0`).

---

## 6. Read-Only Kaggle Checkpoint Diagnostic (Optional, Zero Training)

Run on Kaggle to inspect saved `E5` checkpoints (`fold_00..04.pt`) for per-window gate std, branch norms/variances, cosine similarities, and `null_trial`/`zeros_accuracy`/`flip_rate`/`collapse`:

```python
import json, glob
s = json.load(open(sorted(glob.glob("/kaggle/working/gaze_aad_outputs/fusion_E5_*_w10_h5_*/fusion_summary.json"))[-1]))
for k, v in s["folds"].items():
    print(
        f"Fold {k}: acc={v['accuracy']:.4f} null={v['null_mean']:.4f} null_trial={v.get('null_trial', float('nan')):.4f} "
        f"zeros={v['zeros_accuracy']:.4f} p={v['p_permutation']:.4f} flip={v['flip_rate']:.4f} collapse={v['collapse']:.4f}"
    )
```
