# EEG Referencing and Preprocessing Forensic Audit (6-Channel Near-Ear Proxy)

> **Hardware Caveat**: Target physical device uses 6 peri-auricular electrodes (`FT7, T7, TP7 | FT8, T8, TP8`). On MAESTRO, we audit `temporal_6ch_fc_cp` (`FC5, T7, CP5 | FC6, T8, CP6`), a retrospective lateral-temporal proxy.

---

## 1. Exact Signal Trace: Does Current 6-Channel Preprocessing Use Excluded Electrodes?

**Verified Fact (`src/preprocessing/montage.py` & `src/data/maestro_builder.py`)**:
1. **Cache separation**: `build_eeg_subset_dataset("temporal_6ch_fc_cp")` (`src/data/maestro_builder.py#L193-269`) does **not** read EEG from `preprocessed_64hz/*.npz` (which used 32-channel MNE mastoid/average referencing + spherical-spline interpolation). It reads only audio envelopes `aud_0..3` from `preprocessed_64hz/` and loads raw 500 Hz Parquet EEG via `load_eeg_trial()`.
2. **Raw-first slicing**: `filter_reference_subset_eeg()` (`src/preprocessing/montage.py#L81-118`) calls `select_eeg_channels()` on **line 93** — *before* notch filtering (`L97`), bandpass filtering (`L100`), bad-channel detection (`L103`), referencing (`L106`), and z-scoring (`L115`).
3. **Zero computational leakage from excluded 26 channels**: Proven by unit test `tests/test_montage.py::test_subset_preprocessing_has_zero_excluded_channel_leakage`, which corrupts all 26 excluded channels (including `M1, M2, Cz, Fp1, O1`) with `1e6` noise and verifies **bitwise-identical (`np.array_equal`)** 6-channel output.

### Subtle Physical Caveat: Original Online Recording Reference (`ref_mode="none"`)
- Raw EEG values in MAESTRO's Parquet files were recorded on a 32-channel cap relative to the amplifier's **online hardware reference electrode** (standard ANT Neuro eego scalp reference, e.g., `CPz`).
- **Mathematical consequence**:
  - Under **`subset_car`** (`eeg - eeg.mean(axis=1, keepdims=True)`), the unknown online reference $v_{\text{ref}}(t)$ **cancels out algebraically and completely**:
    $$(v_i(t) - v_{\text{ref}}(t)) - \frac{1}{6}\sum_{j=1}^{6}(v_j(t) - v_{\text{ref}}(t)) = v_i(t) - \frac{1}{6}\sum_{j=1}^{6}v_j(t)$$
    Thus, **`subset_car` (and any median/trimmed/bipolar linear combination whose weights sum to zero) is 100% invariant to MAESTRO's scalp recording reference** and depends *exclusively* on potentials at the 6 selected electrodes!
  - Conversely, **`ref_mode="none"` (`Comparison D`)** retains $v_i(t) - v_{\text{ref}}(t)$, which implicitly uses the cap's central scalp online reference $v_{\text{ref}}(t)$ — something a standalone 6-electrode ear device **would not have** (a real 6-electrode device must reference within its own 6+ref ear electrodes!). We must still test `D` as a diagnostic, while noting it is **not** hardware-faithful unless re-referenced within the 6 channels.

---

## 2. Vulnerability Discovered in Current `subset_car` (`Comparison A`)

In `src/preprocessing/montage.py` (`L103-108`):
```python
bads = detect_bad_channels(eeg, selected_channels)
if ref_mode == "subset_car":
    if eeg.shape[1] > 1:
        eeg = eeg - eeg.mean(axis=1, keepdims=True)
```
- **Bug / Weakness**: `bads` (flat `std < 1e-9`, clipped `>= 0.0839`, or `> 5 MAD` log-std outliers) is detected **and ignored** when computing the 6-channel mean!
- With $C = 6$, a high-amplitude pop or muscle/contact artifact $a(t)$ on 1 channel contaminates **all 5 clean channels** with $-\frac{1}{6}a(t)$ (`16.7%` crosstalk, vs `3.1%` in 32-channel CAR), directly degrading `CouplingHead` temporal correlation and altering inter-hemispheric correlation.

---

## 3. Controlled Preprocessing Comparison Protocol (`Ref-A` through `Ref-D`)

All variants preserve `E0`'s frozen baseline (`subset_car`) untouched in its own cache directory (`preprocessed_64hz_temporal_6ch_fc_cp/`), storing new reference caches in separate namespaces (`preprocessed_64hz_temporal_6ch_fc_cp_<ref_mode>/`).

| Config | Reference Formula (on 1–40 Hz filtered 6ch EEG) | Online Cap Ref Cancelled? | Artifact Crosstalk Resistance | Hardware Faithfulness (6ch Device) |
| :---: | :--- | :---: | :--- | :--- |
| **A (`subset_car`)** | $x_i(t) - \frac{1}{6}\sum_{j=1}^6 x_j(t)$ (current `E0` baseline) | **Yes** (exact) | Low (`16.7%` leak from 1 bad ch) | High (software CAR on 6ch) |
| **B (`good_subset_car`)** | $x_i(t) - \frac{1}{|G|}\sum_{j \in G} x_j(t)$, where $G$ = channels not flagged by `detect_bad_channels` (fallback to all 6 if $|G| < 2$); optional zeroing of flat/saturated bad ch after ref | **Yes** (exact) | Medium-High (excludes trial-bad ch) | High |
| **C (`robust_median_car`)** | $x_i(t) - \operatorname{median}_{j \in \{1..6\}} x_j(t)$ per time sample (or Huber/trimmed mean dropping min & max channel at each sample $t$) | **Yes** (exact, translation-equivariant) | **Very High** (immune to transient 1–2 ch spikes at any sample $t$) | High |
| **D (`none` — diagnostic)** | $x_i(t)$ (no offline re-referencing; retains dataset online hardware ref) | **No** (retains cap online ref) | No cross-channel mixing | **Low** (diagnostic upper-bound for central-ref contribution only) |

### Required Metrics to Report Across `Ref-A..D`
1. **Signal-level diagnostics** (no training required, `< 2 min` on cached trials):
   - Pre-zscore RMS amplitude & kurtosis per channel.
   - Mean pairwise $6 \times 6$ channel correlation matrix (within-ear vs. cross-ear homologous correlation).
   - Relative Welch PSD band power (`1–4, 4–8, 8–13, 13–30 Hz`).
   - Direct zero-lag & lagged (`0–300 ms`) Pearson correlation between single-channel EEG and attended vs. unattended speech envelopes.
2. **Model-level evaluation** (`E0` architecture, 5-fold `within`, `w=10s, h=5s`, `seed=42`):
   - Mean ± std accuracy, Macro-F1, balanced accuracy, `null_mean`, `contribution`, per-subject variance, and paired fold differences vs. `Ref-A` (`43.44%`).

### Effective Passband Verification for Downstream Multi-Band (`E7`)
- Current preprocessing applies **60 Hz notch (`Q=30`)** + **1–40 Hz 4th-order zero-phase Butterworth (`sosfiltfilt`)** at 500 Hz, followed by anti-aliased polyphase resampling (`resample_poly`, Nyquist = `32 Hz`).
- Therefore, **all four target `E7` bands — Delta (`1–4 Hz`), Theta (`4–8 Hz`), Alpha (`8–13 Hz`), and Beta (`13–30 Hz`) — lie strictly inside the preserved `1–32 Hz` passband** (`-3 dB` corners at `1.0 Hz` and `40.0 Hz`, below `32 Hz` Nyquist). Frequencies `< 1 Hz` and `> 32 Hz` cannot and will not be claimed.
