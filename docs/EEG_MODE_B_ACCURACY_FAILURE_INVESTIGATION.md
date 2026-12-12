# Deep Forensic Investigation: Mode A (42.44%) vs Mode B (~28.4%) Accuracy Collapse

**Branch:** `realtime-h1b-deployment` (HEAD `cd69f00`)  
**Frozen Model:** `RefCAADModel` (`ref_c`, `temporal_6ch_fc_cp`, `FC5, T7, CP5, FC6, T8, CP6`, `good_subset_car`, `seg5`, `gammatone8_modeq4_8_qmatch`, `64 Hz`, 10s window / 5s hop)  
**Scope:** Read-only code & DSP forensic audit + isolated diagnostic script (`scripts/32_forensic_mode_b_audit.py`). Production files (`causal_dsp.py`, `streaming_runtime.py`) were **not** modified during this audit.

---

## A. Executive Diagnosis

### Proven Causes (Verified in Code + Numerical Measurements)
1. **Causal IIR EEG Phase Dispersion & Amplitude Distortion (`sosfilt` vs `sosfiltfilt`)**:
   - Mode A trains/evaluates `RefCAADModel` on **zero-phase** `filtfilt` (60 Hz notch) + `sosfiltfilt` (1–40 Hz 4th-order Butterworth = effective 8th-order `-6 dB` cutoff, `0 ms` delay at all frequencies).
   - Mode B uses **causal** `sosfilt` (4th-order `-3 dB` cutoff), which introduces severe frequency-dependent phase dispersion across the 1–20 Hz EEG bands:
     - `1.0 Hz`: zero-lag correlation **`-0.9939`** (nearly 180° inverted, `1.427×` amplitude).
     - `2.0 Hz`: zero-lag correlation **`+0.5038`** (`-78.12 ms` phase lead relative to Mode A).
     - `4.0 Hz`: zero-lag correlation **`+0.9998`** (`0.0 ms` lag).
     - `8.0 Hz`: zero-lag correlation **`+0.5222`** (`+15.62 ms` lag).
     - `20.0 Hz`: zero-lag correlation **`-0.9870`**.
   - Because `RefCAADModel`'s `brain_enc` is a 5-layer dilated TCN (`RF = 63` samples ≈ 1 s) trained on zero-phase waveform morphology, scrambling the relative phase between delta (1–2 Hz), theta (4–8 Hz), and alpha/beta (10–20 Hz) directly degrades the learned temporal representation.
2. **Uncompensated EEG-vs-Audio Differential Group Delay (`+109–125 ms` at 2 Hz, `+31–47 ms` at 4 Hz)**:
   - Mode B matched only the **polyphase resampler** group delays (`31–32 ms` each), leaving the **EEG 1 Hz causal HPF phase lead (`-78 ms` at 2 Hz)** and the **Audio 20 Hz causal LPF + Gammatone IIR lag (`+31–47 ms`)** uncompensated.
   - Measured through the **complete end-to-end pipeline** (including `apply_causal_car`, `CausalOnlineNormalizer`, `equalize_modulation_4_8_hz`, and `quantile_match_multiband_candidates`), audio lags EEG by **`+109.38` to `+125.00 ms` (7–8 samples at 64 Hz)** at `2.0 Hz` and **`+31.25` to `+46.88 ms` (2–3 samples)** at `4.0 Hz`, whereas Mode A has **`0.0 ms`** differential delay on bands 1–7 (`15.62 ms` on band 0).
3. **Queue Overflow in Earlier 950-Trial Run**:
   - In the earlier 950-trial run (`4,135` windows instead of `4,750`), `--queue-maxsize 8 --overflow-policy drop_oldest` silently dropped `615` (`12.95%`) windows under 4-worker fast replay. Passing `--queue-maxsize 64 --overflow-policy block` eliminates queue drops (verified at 250–2,000 milestones in the current run; final `queue_summary.json` must still confirm `dropped == 0` and `processed == 8000`).

### Likely Contributing Causes (Requires A0–A7 Kaggle Run to Quantify)
4. **Training/Inference Normalization Mismatch (`rolling_30s` vs Full-Trial Z-Score)**:
   - Mode A normalizes EEG (`zscore_channels`) and audio (`zscore_channels`) across the full 30s trial, and applies two-pass raw RMS equalization across the 4 speakers before Gammatone.
   - Mode B's `CausalOnlineNormalizer(mode="rolling_30s")` normalizes Window 0 (`[0, 10s]`) using `[0, 10s]` stats, Window 1 using `[0, 15s]` stats, ..., and only reaches 30s stats at Window 4 (`[20, 30s]`).
5. **Alignment Mismatch (`abs_time_pad` vs `legacy`)**:
   - Frozen H1b was trained and evaluated in Mode A with `align_mode="legacy"` (`0.4244`), whereas Mode B R2 was run with `--align-mode abs_time_pad` (which shifts ~50% of audio streams with `audio_t0 > anchor_unix` by ~5–11 samples at 64 Hz relative to `legacy`).
6. **0.5 s Pre-Anchor Warm-Up Transient on 1 Hz EEG HPF**:
   - `31_validate_mode_b_dsp.py` shows audio settles completely by `0.5 s` (`5.08e-14` RMS diff), whereas EEG first-2s RMS diff is `0.0574` at `0.5 s` (vs `0.0209` at `1.0 s`, `0.0013` at `2.0 s`), affecting Window 0.

---

## B. Pipeline Audit (Mode A vs Mode B)

| Component | Mode A (`src/deployment/h1b_runtime.py`, `src/preprocessing/`) | Mode B (`src/deployment/causal_dsp.py`, `streaming_runtime.py`, `streaming_simulator.py`) | Status |
|---|---|---|---|
| **Channel selection** | `FROZEN_H1B_CHANNELS` (`FC5, T7, CP5, FC6, T8, CP6`) (`montage.py`, `h1b_runtime.py:305`) | Same 6 channels (`causal_dsp.py:424`) | **Matched** |
| **EEG filtering** | Zero-phase `filtfilt` 60 Hz notch + `sosfiltfilt` 1–40 Hz (`eeg_preprocessing.py:86-91`) | Causal `sosfilt` 60 Hz notch + `sosfilt` 1–40 Hz (`causal_dsp.py:471-472`) | **Major phase/amp mismatch** |
| **EEG CAR & bad ch** | Full-trial `detect_bad_channels` + `good_subset_car` | Rolling 10s causal bad-channel tracker + `apply_causal_car` (`causal_dsp.py:481-502`) | Minor (10s vs 30s stats) |
| **EEG resampling** | `resample_signal` (`resample_poly`, 0 ms delay) (`h1b_runtime.py:314`) | `StatefulPolyphaseResampler` (`span=0.064s`, `+15.62 ms` vs `resample_poly`, chunk-invariant `0.0` diff) (`causal_dsp.py:99-135`) | **Matched between streams** |
| **Audio Gammatone** | Causal 28-ch Gammatone `sosfilt` + `power=0.6` + 8 groups + **zero-phase `sosfiltfilt` 20 Hz LP** (`multiband_audio.py:183-209`) | Causal 28-ch Gammatone `sosfilt` + `power=0.6` + 8 groups + **causal `sosfilt` 20 Hz LP** (`causal_dsp.py:718-734`) | **20 Hz LP causal lag** |
| **Audio RMS & norm** | Two-pass `trial_target_rms` + full-trial `zscore_channels` (`h1b_runtime.py:297,325`) | `CausalOnlineNormalizer(mode="rolling_30s")` (`causal_dsp.py:200-256,746-759`) | **Window-position drift** |
| **Alignment** | `legacy` (`raw_i0 = round((anchor - audio_t0)*sr)`, `i0 = max(0, raw_i0)`) (`h1b_runtime.py:290-294`) | `abs_time_pad` in R2 command (`streaming_simulator.py:119-129`) | **5–11 sample shift on ~50% streams** |
| **Windowing & perms** | `[0,10]..[20,30]`, `640` samples, `320` hop, `default_rng(g_win_idx).permutation(4)` | Identical (`streaming_runtime.py:1095-1154`) | **Matched** |
| **Model & checkpoints** | `RefCAADModel`, `fold_lookup`, `eval()` | Identical (`streaming_runtime.py:480-542`) | **Matched** |

---

## C. Quantitative Evidence (Measured Locally via `scripts/32_forensic_mode_b_audit.py`)

### 1. Resampler Audit (`StatefulPolyphaseResampler` vs `resample_poly`)
- Chunk-size invariance (`25`-sample chunks vs full `5000`-sample block): **`0.0`** max absolute difference.
- Lag vs `resample_poly`: **`+15.62 ms`** (1 sample at 64 Hz), shifted Pearson correlation **`0.9967`**.

### 2. EEG Filter Frequency Audit (`Mode B` vs `Mode A` at 64 Hz, steady-state `[3s..9s]`)
| Freq (Hz) | Zero-Lag Corr (`r`) | Lag (`B - A`, ms) | Shifted Corr (`r`) | Amp Ratio (`B / A`) |
|---:|---:|---:|---:|---:|
| 1.0 | **`-0.9939`** | `-453.12` | `0.9001` | `1.4273` |
| 2.0 | **`+0.5038`** | `-78.12` | `0.9923` | `1.0008` |
| 4.0 | `+0.9998` | `0.00` | `0.9998` | `0.9926` |
| 6.0 | `+0.8417` | `+15.62` | `0.9983` | `0.9841` |
| 8.0 | **`+0.5222`** | `+15.62` | `0.9692` | `0.9696` |
| 10.0 | **`+0.1415`** | `-78.12` (wrapped) | `0.9878` | `0.9501` |
| 20.0 | **`-0.9870`** | `-125.00` | `0.9664` | `0.7580` |

### 3. Complete-Path Differential Delay (`Audio_band - EEG` after CAR + Norm + ModEq + QMatch)
| Mod Freq | Mode A (`ms`, Bands 0..7) | Mode B (`ms`, Bands 0..7) |
|---:|---|---|
| **2.0 Hz** | `[15.62, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]` | **`[125.0, 125.0, 125.0, 125.0, 125.0, 109.38, 109.38, 109.38]`** |
| **4.0 Hz** | `[15.62, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]` | **`[46.88, 46.88, 46.88, 46.88, 46.88, 31.25, 31.25, 31.25]`** |

### 4. Controlled Ablation Matrix (To Run on Kaggle via `scripts/32_forensic_mode_b_audit.py --run-ablations`)
```python
%cd /kaggle/working/gaze_aad
import glob
ckpt = glob.glob("/kaggle/input/**/*165817Z", recursive=True)[0]
!python scripts/32_forensic_mode_b_audit.py \
  --run-ablations \
  --ckpt-dir "{ckpt}" \
  --tier R1 \
  --device cuda \
  --cache-dir /kaggle/working/maestro_cache \
  --out-json /kaggle/working/mode_b_ablation_R1.json
```
*(Change `--tier R1` to `--tier R2` for full 8,000-window quantification of `A0..A7` and `DC_decision_causal`.)*

---

## D. Ranked Root Causes

1. **Rank 1 — Causal IIR EEG Phase Dispersion + Differential EEG/Audio Delay (`+109–125 ms` at 2 Hz)**  
   - *Evidence*: Direct numerical proof (`r = -0.994` at 1 Hz, `r = +0.504` at 2 Hz, `+109–125 ms` audio-vs-EEG lag).  
   - *Expected effect*: Very high (scrambles both TCN temporal features and coupling-head zero-lag alignment).  
   - *Verification*: `A1_causal_eeg` and `A5_causal_eeg_aud` in `32_forensic_mode_b_audit.py`.  
   - *Fix difficulty*: Medium (requires either Decision-Causal `sosfiltfilt` on `[0, T]` or causal-DSP retraining / phase-matched FIR).
2. **Rank 2 — Queue Overflow (`--queue-maxsize 8 --overflow-policy drop_oldest`)**  
   - *Evidence*: Proven in earlier 950-trial log (`4,135 / 4,750` windows).  
   - *Fix difficulty*: Trivial (`--queue-maxsize 64 --overflow-policy block`).
3. **Rank 3 — `abs_time_pad` vs `legacy` Audio Alignment Mismatch**  
   - *Evidence*: Proven in `maestro_builder.py` / `h1b_runtime.py` (`legacy` used in training & Mode A `0.4244`; `abs_time_pad` shifts ~50% of streams by 5–11 samples).  
   - *Verification*: `A4_abs_time_pad` vs `A0_mode_a` and `A6_causal_all_legacy` vs `A7_mode_b`.
4. **Rank 4 — Causal `rolling_30s` Normalization vs Full-Trial Z-Score**  
   - *Evidence*: Window 0 uses 10s stats, Window 4 uses 30s stats.  
   - *Verification*: `A3_causal_norm` vs `A0_mode_a`.
5. **Rank 5 — 0.5 s Pre-Anchor EEG HPF Transient**  
   - *Evidence*: `0.0574` RMS diff in first 2s (`31_validate_mode_b_dsp.py`).  
   - *Verification*: `warmup_by_window_position.csv` (Position 0 vs Positions 1–4).

---

## E. Recommended Corrective Actions

1. **Run `32_forensic_mode_b_audit.py --run-ablations` on Kaggle** to isolate exact accuracy drops for `A1`–`A7` and test `DC_decision_causal` (`[0, T]` prefix `sosfiltfilt` + `resample_poly` + prefix z-score, strictly using `<= T` samples).
   - *Falsification*: If `DC_decision_causal` fails to recover near-42% accuracy, the issue is prefix length (`10s` vs `30s` normalization/filtering); if `A1_causal_eeg` drops sharply while `A2`/`A3`/`A4` stay near 42%, causal EEG IIR phase dispersion is confirmed as the dominant cause.
2. **If `DC_decision_causal` recovers accuracy and meets latency (< 5,000 ms hop)**: adopt Decision-Causal `[0, T]` prefix processing as the immediate zero-retraining deployment path (valid causal inference because no sample `> T` is ever accessed).
3. **If strict samplewise-causal streaming is required**: retrain H1b **end-to-end on Mode B causal DSP features** (with `abs_time_pad` + causal `sosfilt` + `rolling_30s` normalization) so the TCN kernels and coupling head learn the exact causal phase/group-delay structure natively.

---

## F. Recommended Deployment Architecture

- **Short-term (No Retraining)**: **Decision-Causal (`[0, T]` prefix)** sliding/growing buffer up to 30 s, running `sosfiltfilt` + `resample_poly` + prefix z-score on `[max(0, T-30s), T]` at each 5 s hop (zero future leakage, zero phase dispersion).
- **Long-term (True Samplewise Streaming)**: Retrain `RefCAADModel` on the exact `StatefulCausalEEGPreprocessor` + `StatefulCausalGammatonePreprocessor` outputs, and deploy with `--checkpoint-policy ensemble_mean_logits` (or a dedicated full-data deployment checkpoint) so no trial/fold metadata is needed at runtime.

---

## G. Decision

1. **Can the current H1b model be deployed with a modified causal inference pipeline?**  
   - Not with the current causal `sosfilt` IIR filters without either retraining or switching to Decision-Causal (`[0, T]` prefix) preprocessing, because `sosfilt` introduces `-0.994` to `+0.504` phase dispersion in 1–2 Hz EEG and `+109–125 ms` differential delay vs audio.
2. **Does it require retraining with causal preprocessing?**  
   - **Yes** for strict samplewise-causal IIR streaming (`Mode B`), unless Decision-Causal (`[0, T]` prefix) is used.
3. **Is decision-causal processing a better intermediate deployment option?**  
   - **Yes**, if `DC_decision_causal` in `32_forensic_mode_b_audit.py` recovers ~40–42% accuracy within the 5,000 ms hop budget, because it preserves zero-phase training compatibility with zero future sample leakage.
4. **Is the problem primarily DSP, synchronization, normalization, subject variability, or model generalization?**  
   - **Primarily DSP phase dispersion + differential filter group delay** (plus queue overflow in the earlier 950-trial run, and secondary alignment/normalization shifts). It is **not** a model generalization failure (Mode A already proved `42.44%` across all 16/16 subjects).
5. **What should be implemented next?**  
   - Run `32_forensic_mode_b_audit.py --run-ablations` on Kaggle (using the cached MAESTRO data) to get the exact `A0..A7 + DC` numbers, then either deploy `DC` (if it recovers ~40%+) or retrain H1b on Mode B causal features before moving to the IMU sensor phase.
