# Experiment E7 (Multi-Band EEG Residual) & E8/E9 Spatial Designs

> **Montage Caveat**: Evaluates `temporal_6ch_fc_cp` (`FC5, T7, CP5 | FC6, T8, CP6`), a retrospective MAESTRO lateral-temporal proxy, not the physical C-shaped `FT7, T7, TP7 | FT8, T8, TP8` hardware montage.

---

## 1. Passband & Window-Boundary Filtering Analysis

- **Verified upstream passband**: `filter_reference_subset_eeg` applies `1.0–40.0 Hz` 4th-order Butterworth (`sosfiltfilt`) at 500 Hz before resampling to `64 Hz` (Nyquist `32 Hz`). All 4 candidate bands lie inside the active passband:
  - **Delta**: `1–4 Hz` (syllabic prosody / phrase-rate cortical tracking)
  - **Theta**: `4–8 Hz` (syllable-rate acoustic envelope tracking)
  - **Alpha**: `8–13 Hz` (attentional lateralization / suppression of unattended hemifield)
  - **Beta**: `13–30 Hz` (top-down predictive / motor-auditory coupling)
- **Why `E6b` (`k=33` FIR inside 10s window) struggled on Fold 02**:
  1. Filtering *inside* a 10s (`640`-sample) window with a `1–4 Hz` narrowband filter has an impulse-response time constant of `~0.5–1.0 s` (`32–64` samples), creating boundary transients at both ends of every 10s window when zero-padded!
  2. In `E6b`, both `1–4 Hz` and `4–8 Hz` were summed immediately via a single `1x1` conv without **band-specific temporal encoding** or **band-wise gating/weighting**, and Alpha (`8–13 Hz` lateralized power!) was omitted completely.
- **Design Fix — Trial-Level Zero-Phase IIR/SOS Sub-Band Decomposition vs. Reflective-Padded FIR**:
  - **Option 1 (Trial-level SOS pre-windowing — zero boundary artifacts)**: Apply `butter(2, [f_lo, f_hi], btype='band', output='sos')` + `sosfiltfilt` on the **full 30s unmasked/aligned 64 Hz trial** (`T ≈ 1920`) *before* `window_trial_arrays()`, per-band z-scoring within each trial, yielding `(N, T, C, B_bands)`. Zero edge transients on internal 10s windows and zero extra GPU conv cost!
  - **Option 2 (In-model reflect-padded linear-phase FIR)**: Odd-length (`k=65`, `1.0 s` at 64 Hz) Hamming-windowed sinc FIR with `padding_mode="reflect"` (eliminating zero-pad step discontinuities at window edges), optionally frozen or constrained FIR weights.
  - Both filter modes will be configurable (`filter_type="sos_trial" | "fir_reflect"`) and unit-tested for frequency response (`> -3 dB` in-band, `< -15 dB` stopband), numerical stability (`0` NaNs/Infs), and finite gradients.

---

## 2. E7 Architecture (`src/models/multiband_eeg_residual.py` — Proposed)

```text
Input per band b in {1..B}: x_b of shape (Batch, 6, T)
  │
  ├──► Band-specific compact encoder f_b(x_b):
  │      Spatial Conv1d(6 -> width, k=1)  [width=6 or 8]
  │      3-layer Dilated TCN (k=3, d=[1, 2, 4], GroupNorm, ReLU, internal Dropout=0.1)
  │      Linear/Conv1d(width -> D_common=16, k=1)  [NO output dropout]
  │      ─► u_b (Batch, T, 16)
  │      (Note: For Alpha/Beta, optional instantaneous Hilbert/squared-power envelope
  │       branch so 8-30 Hz amplitude modulation aligns with 1-8 Hz speech envelope!)
  │
  ├──► Learned band weighting:
  │      w = softmax(band_logits)  # scalar per band (or per-window summary gate)
  │      R_spectral = sum_{b=1}^B w_b * u_b   # (Batch, T, 16), NO final dropout
  │
  └──► Residual addition onto pretrained E0:
         z_EEG = z_E0 + gamma_s * R_spectral   (gamma_s initialized to 0.0)
```

### Ablation Matrix (`E7a` – `E7d`)
- **`E7a`**: Delta (`1–4 Hz`) + Theta (`4–8 Hz`) — direct low-frequency phase-locked speech tracking.
- **`E7b`**: Theta (`4–8 Hz`) + Alpha (`8–13 Hz` power/wave) — tests syllabic tracking + attentional alpha modulation.
- **`E7c`**: Delta + Theta + Alpha (`1–4, 4–8, 8–13 Hz`).
- **`E7d`**: Delta + Theta + Alpha + Beta (`1–4, 4–8, 8–13, 13–30 Hz`).

---

## 3. Companion Spatial Experiments (`E8` & `E9` — Proposed)

To keep EEG spatial hypotheses modular and low-parameter (`< 4,000` extra params for 16 subjects):
1. **`E8` Bilateral Cross-Channel Interaction (`src/models/bilateral_interaction.py`)**:
   - Left (`FC5, T7, CP5`) and Right (`FC6, T8, CP6`) share or have symmetric compact temporal encoders $E_L, E_R \in \mathbb{R}^{B \times T \times d}$ (`d=8`), followed by:
     - **`E8a`**: Learned bilateral projections `[E_L, E_R, E_L - E_R, 0.5*(E_L + E_R)]` + channel-reliability sigmoid gate (`(B, 6, 1)` from channel RMS/kurtosis) → `(B, T, 16)`.
     - **`E8b`**: Single-head cross-hemisphere attention ($Q=E_L, K,V=E_R$ and vice versa, scaled dot-product over compact temporal tokens or channel-time blocks, `d=8`) → `(B, T, 16)`.
     - **`E8c`**: Sliding short-window (`0.5s`) cross-hemisphere correlation features between homologous pairs (`FC5–FC6`, `T7–T8`, `CP5–CP6`) → `(B, T, 16)`.
2. **`E9` Learnable Spatial Pre-Filtering (`src/models/learnable_spatial_filter.py`)**:
   - **`E9a`**: Learnable per-channel affine gain/scale (`1 + delta_scale`, `delta_scale=0` init) + depthwise temporal conv before spatial mixing.
   - **`E9b`**: Constrained antisymmetric/symmetric $6 \times 6$ spatial filter bank (enforcing homologous L/R weight tying so parameter count is 9 instead of 36).
   - **`E9c`**: Squeeze-and-excitation channel attention (`6 -> 3 -> 6`, residual around identity) feeding a residual encoder.
