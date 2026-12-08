# CONF-001: EEG-Only Confidence-Aware AAD and Comparative Study

## Overview
CONF-001 evaluates post-hoc confidence estimation, probability calibration, and grouped conformal prediction on top of the frozen **`Ref-B` (`good_subset_car`, `temporal_6ch_fc_cp`, 48.80%)** 4-class AAD system without introducing non-EEG sensing modalities or modifying the primary fused 4-class logits.

## Comparative Methods
- **A. Full-Coverage Baseline**: Standard `argmax` over fused 4-class candidate-slot logits (`100%` coverage).
- **B. Maximum Softmax Probability (MSP)**: $\max_k p_k$.
- **C. Top-Two Margin**: $p_{(1)} - p_{(2)}$.
- **D. Negative Predictive Entropy**: $\sum_k p_k \log(p_k + \epsilon)$.
- **E. MaxLogit-pNorm** ($p \in \{1, 2, 4, 8\}$): Ranking score $\frac{\max_k (z_k - \bar z)}{\|z - \bar z\|_p + \epsilon}$ (not a calibrated probability).
- **F. Scalar Temperature Scaling**: $T > 0$ fitted on validation NLL (`scipy.optimize.minimize_scalar`), preserving `argmax`.
- **G/H/I. Grouped Conformal Prediction (THR/LAC, Deterministic APS, Canonical RAPS)**:
  - Deterministic tie-breaking: smallest candidate-slot index breaks ties in descending probability order (`np.lexsort`).
  - Overlapping-window correction: aggregates $S_g = \max_{w \in g} s(x_{g,w}, y_{g,w})$ per stimulus content ID (`tid`) before finite-sample quantile calibration $\lceil (n_g + 1)(1 - \alpha) \rceil$.
  - Decision policy: accept iff $|\Gamma_\alpha(x)| = 1$ (abstain on empty or multi-class sets).

## Two Mandatory Protocols
1. **Protocol A (`--protocol exploratory`)**: Uses existing frozen `Ref-B` checkpoints with inner-validation tuning/calibration (`formal_conformal_guarantee = false`).
2. **Protocol B (`--protocol independent`)**: Partitions non-test content groups into `56` model-fitting, `8` model-selection, and `16` strictly independent conformal-calibration groups (`formal_conformal_guarantee = true` under content-group exchangeability).
