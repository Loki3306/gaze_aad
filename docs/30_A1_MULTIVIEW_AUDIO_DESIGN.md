# Experiment A1: Multi-Representation Audio Encoder Design & Shortcut Defense

> **Priority**: VERY HIGH.  
> **Critical Forensic Warning**: In MAESTRO (`docs/DATASET_DOCUMENTATION.md#L37-40`), the attended speaker's raw audio was prepared with ~15 dB higher level and a **9.4 dB crest-factor difference** relative to competing talkers (`audio_only_probe = 55.97%` on raw z-scored envelopes vs. `26.00%` after `quantile_match_candidates`). **Any multi-dimensional audio feature (Gammatone or WavLM) extracted from raw FLACs without per-dimension across-candidate quantile matching will re-expose this acoustic preparation artifact and create a fake audio-only shortcut.**

---

## 1. Available Audio Assets & Kaggle Budget Analysis

1. **Already cached in `/kaggle/input/.../preprocessed_64hz/` (`0` extra downloads)**:
   - `aud_0..aud_3`: 64 Hz Hilbert amplitude envelopes (`(T, 1)`) for the 4 attendable speakers across all 1,600 trials.
2. **Raw 16 kHz `.flac` files on Hugging Face (`media/audio/<trial_id>/*.flac`)**:
   - Note: All 16 subjects share the **exact same 100 stimulus `trial_id`s** (`eval_001`..`eval_100` × 4 attendable speakers = **only 400 `.flac` files total**, NOT `1,600 × 4`!).
   - Downloading 400 `.flac` files (~30s @ 16 kHz mono ≈ 350–400 MB total) and caching extracted `(T_64, F)` features for the 100 unique `trial_id`s requires **< 150 MB disk** and **~3–5 minutes one-time extraction** on Kaggle!
3. **Dependencies**:
   - Envelope, Acoustic Onset (`ReLU(dE/dt)`), and Gammatone / ERB Cochlear Filterbank (`scipy.signal` / Slaney ERB IIR cascade) require **zero external model downloads** (`numpy` + `scipy` + `soundfile` only).
   - **WavLM (`microsoft/wavlm-base`, ~380 MB)** is optional and only loaded offline/once to extract & cache 64 Hz aligned hidden states for the **100 unique `trial_id`s** (`400` audio clips total ≈ **2 minutes on a T4 GPU**!), after which the WavLM model is unloaded from VRAM completely before AAD training starts.

---

## 2. Candidate Audio Views (All Aligned to 64 Hz, Causal/Centred Documented, Zero Future Leakage)

| View ID | Representation | Extraction Pipeline (at `T_64`) | Neuroscience Rationale | Requires Raw FLACs? |
| :--- | :--- | :--- | :--- | :---: |
| **V1 (`env`)** | Broadband Hilbert Envelope | Official `abs(hilbert)` → 20 Hz LP → 64 Hz (`F=1`) | Baseline slow amplitude tracking (`E0`) | No (cached) |
| **V2 (`onset`)** | Half-Wave Rectified Acoustic Onset | $\operatorname{ReLU}(E[t] - E[t-1])$ + 10 Hz smoothing (`F=1` or multi-scale `F=2`) | Superior temporal gyrus (STG) & Heschl's gyrus strongly phase-lock to **acoustic onset edges** rather than steady-state vowel energy | No (from `env` or Gammatone) |
| **V3 (`gammatone`)** | 8-Band ERB Gammatone Sub-Envelopes | 16 kHz → 8 ERB Gammatone bands (`100–4000 Hz`) → `|x|^0.6` power-law cochlear compression → 20 Hz LP → 64 Hz (`F=8`) + sub-band onsets (`F=8`, optional) | Preserves pitch/formant-band specific envelope modulations that cancel out in broadband envelope | Yes (100 unique trials = 400 FLACs) |
| **V4 (`wavlm`)** | WavLM Acoustic-Phonetic Features | `wavlm-base` layers 6–9 average (`50 Hz` frame rate → linear/polyphase interp to `64 Hz`) → PCA / train-fold linear compression (`768 -> 16`, fitted **strictly on `train_trials` per fold**) | Captures phonetic/voicing distinctions separating overlapping talkers | Yes (400 FLACs, 1-time 2-min GPU cache) |

---

## 3. Mandatory Multi-Dimensional Shortcut Defense Protocol

Before **any** `A1` model is trained on EEG:
1. **Per-Feature Quantile Matching Across Candidates (`quantile_match_multidim`)**:
   - For every window $n \in \{1..N\}$ and every audio feature channel $f \in \{1..F\}$, apply `quantile_match_candidates(A[:, :, :, f])` across the $K = 4$ candidates so all 4 candidates have **identical marginal empirical distributions** in every feature channel $f$!
2. **Multi-View `audio_only_probe` Gate**:
   - Compute window-level summary + spectral-modulation features per candidate and run `GroupKFold(5)` (`groups = trial_content_id`) LogisticRegression & shallow MLP **using audio candidates alone (no EEG)**.
   - **Hard Gate**: Any audio representation whose `audio_only_probe` exceeds **28.0%** (vs. 25% chance; baseline `env` = 26.0%) is **rejected** before EEG training until the offending leak statistic is equalized!
3. **Six Post-Training Shortcut Controls (Mandatory on Every `A1` Run)**:
   - `real_eeg`, `shuffled_eeg_time`, `zero_eeg`, `eeg_audio_mismatch` (subject- & trial-disjoint), `candidate_audio_permutation` (exact slot invariance), and `audio_only_probe`. High `zero_eeg` or `shuffled_eeg` accuracy flags a shortcut failure, **not** an AAD improvement.

---

## 4. Multi-View Audio Architecture (`src/models/multiview_audio_encoder.py` — Proposed)

For each candidate speaker $k \in \{1..4\}$:
- View-specific compact `DilatedEncoder` branches:
  - $a_k^{(\text{env})} = \text{Enc}_{\text{env}}(x_k^{(\text{env})}) \in \mathbb{R}^{B \times T \times 16}$ (**initialized directly from `E0`'s pretrained `audio_encoder`!**)
  - $a_k^{(v)} = \text{Enc}_{v}(x_k^{(v)}) \in \mathbb{R}^{B \times T \times 16}$ for active views $v \in \{\text{onset}, \text{gammatone}, \text{wavlm}\}$
- Zero-initialized residual audio fusion:
  $$a_k = a_k^{(\text{env})} + \sum_{v} \beta_v \, a_k^{(v)}, \qquad \beta_v(0) = 0$$
- Fed directly into the existing `CouplingHead(brain_enc, [a_1, a_2, a_3, a_4])` + `AudioOnlyAdversary([a_1..a_4])`!
  - Because $\beta_v(0) = 0$ and $\text{Enc}_{\text{env}}$ loads `E0`'s weights, **`A1` starts at exact `E0` parity (`43.44%`)** and remained 100% compatible with `Evaluator`!

### Staged `A1` Ablations
- **`A1a`**: `Envelope + Onset` (zero downloads, tests edge-tracking immediately).
- **`A1b`**: `Gammatone (8-band + sub-band onset)` only vs. `Envelope + Gammatone`.
- **`A1c`**: `WavLM` only vs. `Envelope + WavLM` (train-fold PCA `768 -> 16` + per-dim `qmatch`).
- **`A1d`**: `Envelope + Gammatone + WavLM` (only views passing the `≤ 28%` `audio_only_probe` gate).
