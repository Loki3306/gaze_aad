# 6-Channel Fusion Experiment Matrix

All experiments run on `temporal_6ch_fc_cp` (`FC5, T7, CP5, FC6, T8, CP6`) using identical preprocessing (`subset_car`, 64 Hz), splits (5-fold Within-Subject & 16-fold LOSO), content holdout, candidate bank (`qmatch`), seed (`42`), and evaluator metrics.

## Ablation Ladder (`E0` – `E7`)

| Exp ID | Configuration | Temporal Branch | Spectral Branch | Bilateral Spatial | Fusion Mode | Contrastive (`att_unatt`) | Diversity Reg | Primary Question Answered |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **E0** | Frozen `AADModel` baseline | Single-scale `DilatedEncoder` | No | No | None | Existing `clip` only | No | Reference 6ch baseline |
| **E1** | Multi-scale temporal only | Multi-scale TCN | No | No | None | Existing `clip` only | No | Does multi-scale temporal extraction help? |
| **E2** | Temporal + Spectral | Multi-scale TCN | Filterbank (4 bands) | No | Concat | Existing `clip` only | No | Does explicit spectral filtering add value? |
| **E3** | Temporal + Bilateral Spatial | Multi-scale TCN | No | Left/Right + Homologous | Concat | Existing `clip` only | No | Does explicit left/right structure help? |
| **E4** | 3-Branch Concatenation | Multi-scale TCN | Filterbank | Left/Right + Homologous | Concat | Existing `clip` only | No | Does combining all 3 domains help? |
| **E5** | 3-Branch Adaptive Gated | Multi-scale TCN | Filterbank | Left/Right + Homologous | Adaptive Gate | Existing `clip` only | No | Does per-window dynamic gating beat concat? |
| **E6** | `E5` + Attended/Unattended Contrastive | Multi-scale TCN | Filterbank | Left/Right + Homologous | Adaptive Gate | **Yes** (`lambda_1`) | No | Does within-trial att/unatt contrast help? |
| **E7** | `E6` + Branch Diversity | Multi-scale TCN | Filterbank | Left/Right + Homologous | Adaptive Gate | **Yes** (`lambda_1`) | **Yes** (`lambda_2`) | Does branch decorrelation help or hurt? |

## Mandatory Controls (Run on `E0` and Best Configuration `E*`)

1. **EEG Shuffle**: Permute EEG across windows while preserving labels → must collapse to ~0.25 (`null_mean`).
2. **Label Permutation**: Train with permuted labels → must not recover decoding above chance.
3. **Audio-Only Probe**: Verify `audio_only_probe(qmatch)` remains ~0.25.
4. **Channel & Pair Ablation**: Drop individual channels and homologous pairs (`FC5/FC6`, `T7/T8`, `CP5/CP6`) to verify genuine spatial reliance.
5. **Temporal Perturbation**: Evaluate time-reversed/shifted EEG to verify sensitivity to temporal alignment.
6. **LOSO Subject-Held-Out**: Evaluate cross-subject generalization (`16` folds).
7. **Content-Disjoint Evaluation**: Preserve strict stimulus separation in both Within and LOSO.

## Paired Reporting Metrics
- Accuracy (mean ± std), Macro-F1, Per-Class Accuracy, Confusion Matrix, Null Accuracy, EEG Contribution (`acc - null_mean`), Per-Subject Accuracy.
- Paired difference vs `E0` (`ΔAcc`, 95% bootstrap CI, paired $t$-test, Wilcoxon signed-rank) and Above-Chance Retention relative to `full_32ch`.
