# Near-Ear Montage Investigation: Experimental Design

## 1. Objective & Hypotheses

Quantify how much EEG-only Auditory Attention Decoding (AAD) accuracy is retained when moving from MAESTRO's full 32-channel scalp montage to reduced lateral-temporal / peri-auricular channel subsets, while keeping preprocessing strictly leakage-free.

- **H1 (Information retention in 6ch lateral-temporal proxy)**: A 6-channel lateral-temporal subset (`temporal_6ch_fc_cp`: `FC5, T7, CP5, FC6, T8, CP6`) retains statistically significant above-chance AAD accuracy (> 0.25) across 5s and 10s windows under both Within-Subject and LOSO splits, with a measurable drop relative to the 32ch baseline.
- **H2 (8ch lateral-temporal + mastoid upper-bound)**: Adding `M1, M2` (`temporal_8ch_ring_proxy`: `FC5, T7, CP5, M1, FC6, T8, CP6, M2`) yields limited or noisy gains over `temporal_6ch_fc_cp` because `M1/M2` are flagged bad in 8/16 MAESTRO subjects.
- **H3 (Strict 4ch peri-auricular floor)**: `peri_auricular_4ch` (`T7, M1, T8, M2`) suffers substantial degradation due to low spatial coverage (only 4 channels, 3 DoF after average ref) and mastoid channel quality issues.

---

## 2. Experimental Configurations

All experiments reuse the official `AADModel(mode="eeg", n_eeg_ch=C)` architecture, 4-speaker quantile-matched setup, audio-only adversary, and training hyperparameters from the 32ch benchmark—varying **only** the EEG channel subset and `n_eeg_ch`:

| Config ID | Channels (`C`) | Channel List | Role |
| :--- | :---: | :--- | :--- |
| `full_32ch` | 32 | All 32 MAESTRO channels | Official reference baseline (already running; do not modify) |
| `temporal_6ch_fc_cp` | 6 | `FC5, T7, CP5, FC6, T8, CP6` | Primary 6ch retrospective lateral-temporal proxy |
| `temporal_6ch_1020` | 6 | `F7, T7, P7, F8, T8, P8` | Secondary 10-20 lateral-chain proxy (note: includes frontal/parietal sites) |
| `temporal_8ch_ring_proxy` | 8 | `FC5, T7, CP5, M1, FC6, T8, CP6, M2` | 8ch lateral-temporal + mastoid proxy (NOT pure C-shaped hardware) |
| `peri_auricular_4ch` | 4 | `T7, M1, T8, M2` | Strictly peri-auricular subset available in MAESTRO |

---

## 3. Leakage-Free Preprocessing Rules

1. **Raw-first subsetting**: Slice `(T, 32)` raw 500 Hz EEG to `(T, C)` **before** notch filtering, bandpass filtering, bad-channel handling, and referencing (`src/preprocessing/montage.py`).
2. **Subset-local referencing**: Apply common average referencing strictly across the `C` selected channels (`eeg - eeg.mean(axis=1, keepdims=True)`), never referencing against excluded scalp channels or mastoids outside the subset.
3. **No zero-padding or channel duplication**: Instantiate `AADModel(mode="eeg", n_eeg_ch=C)` directly with `C` input channels so `SpatialHead` and `DilatedEncoder` match the reduced montage natively.
4. **No spherical-spline interpolation across excluded channels**: Only channels inside the selected subset exist during preprocessing.

---

## 4. Splits, Window Sizes, and Controls

- **Window / Hop regimes**:
  - `w=10.0s, hop=5.0s` (matches primary short-window benchmark)
  - `w=5.0s, hop=2.5s` (matches fast hardware-latency target)
- **Validation splits**:
  - **Within-Subject (5-fold CV)** across all 16 subjects (`S01`–`S16`)
  - **LOSO (16-fold Leave-One-Subject-Out)** for cross-subject generalization
- **Mandatory integrity controls (per run)**:
  1. Audio-only baseline probe (must remain near 0.25 chance).
  2. Null EEG control (`eeg=0`, `null_acc` ~ 0.25) and EEG contribution (`acc - null_acc`).
  3. Candidate permutation invariance check.

---

## 5. Evaluation Metrics & Paired Statistical Comparison

- **Primary metrics**: Fold-wise mean ± std accuracy, macro-F1, and EEG contribution (`acc - null_acc`).
- **Paired comparison against `full_32ch`** (matched fold/subject pairs, same seed=42):
  - Mean paired difference: $\Delta\text{Acc} = \text{Acc}_{\text{subset}} - \text{Acc}_{32\text{ch}}$
  - Paired $t$-test (Within-Subject 5 folds; LOSO 16 subjects) and Wilcoxon signed-rank test (LOSO $N=16$)
  - 95% paired bootstrap confidence interval (10,000 resamples over folds/subjects)
  - Retention ratio: $\text{Acc}_{\text{subset}} / \text{Acc}_{32\text{ch}}$ and $(\text{Acc}_{\text{subset}} - 0.25) / (\text{Acc}_{32\text{ch}} - 0.25)$ (above-chance retention).

---

## 6. Known Limitations

1. **Missing `FT7/TP7/FT8/TP8`**: MAESTRO lacks the exact 6-channel C-shaped arc; results on `temporal_6ch_fc_cp` measure lateral-temporal scalp decoding, not on-ear cEEGrid decoding.
2. **8-channel impossibility**: Pure 8ch peri-auricular geometry cannot be tested on MAESTRO without physical hardware data collection.
3. **Mastoid (`M1/M2`) noise**: Half of MAESTRO subjects have bad mastoid flags, which limits `peri_auricular_4ch` and `temporal_8ch_ring_proxy`.

---

## 7. Proposed Kaggle Execution Commands (Do Not Run Until 32ch Benchmark Completes)

Once the active 32-channel benchmark finishes and a dedicated reduced-channel runner is wired to `src/preprocessing/montage.py` + `AADModel(n_eeg_ch=C)`, run paired comparisons on Kaggle using the same cached raw dataset and `seed=42`:

```bash
# Example (proposed; do not launch while 32ch benchmark is running):
# 1. 6ch primary proxy (FC5, T7, CP5, FC6, T8, CP6) - Within & LOSO at 10s and 5s
# 2. 8ch proxy (FC5, T7, CP5, M1, FC6, T8, CP6, M2) - Within & LOSO at 10s and 5s
# 3. 4ch strictly peri-auricular (T7, M1, T8, M2) - Within & LOSO at 10s and 5s
```
