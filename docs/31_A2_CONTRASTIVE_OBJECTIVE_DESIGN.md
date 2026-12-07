# Experiment A2 (Contrastive & Ranking Objectives) and A3 (Temporal Lag Alignment)

> **Priority**: VERY HIGH (`A2`) & HIGH (`A3`).  
> **Task Constraint**: Official evaluation remains strictly **4-class attended-speaker classification** (`K=4` attendable speakers).

---

## 1. Forensic Finding Behind `A2`: Why `E0`'s `CouplingHead` Stalled on Folds 02 & 03

Inspecting `src/models/maestro_classification.py` (`L247-251`) and `src/models/maestro_losses.py` (`L28-39, L66-95`):
1. `out["logits"] = out["couple_logits"] + slot` (where `slot` is `SpatialHead(brain_enc)` gathered by loudspeaker azimuth).
2. `total_loss` applies cross-entropy to `out["logits"]` (`L66`), **never directly to `out["couple_logits"]` alone**!
3. Meanwhile, `contrastive()` (`L28-39`) computes InfoNCE between `brain_enc[i]` and `audio_pos[j]` **across different batch windows $j$ of the same subject** — it never contrasts `brain_enc[i]` against the **3 competing unattended talkers $k \neq y_i$ playing simultaneously in the same window $i$**!
4. **Result**: On noisy folds (`Fold 02: contrib = +0.0061`, `Fold 03: contrib = +0.0340`), `SpatialHead` (`null ≈ 0.36–0.38`) satisfies much of the combined logit gradient early, leaving `couple_logits` under-driven against the 3 simultaneous competing speakers.

---

## 2. Experiment A2: Within-Window Contrastive + Hard-Negative Pairwise Ranking

Preserve the exact 4-class `E0` architecture (`9,678` params!), varying **only** the training objective on `s = out["couple_logits"]` $\in \mathbb{R}^{B \times 4}$ (the pure EEG-audio correlation scores):

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{E0}} + \lambda_{\text{nce}} \, \mathcal{L}_{\text{within\_nce}} + \lambda_{\text{rank}} \, \mathcal{L}_{\text{hard\_rank}}$$

1. **Within-Window Attended-vs-Competing InfoNCE ($\mathcal{L}_{\text{within\_nce}}$)**:
   $$\mathcal{L}_{\text{within\_nce}} = -\frac{1}{B}\sum_{i=1}^{B} \log \frac{\exp(s_{i, y_i} / \tau_c)}{\sum_{k=1}^{4} \exp(s_{i, k} / \tau_c)}$$
   Forces pure EEG-audio temporal correlation `couple_logits` (without `SpatialHead` crutch!) to separate the attended stream $y_i$ from the 3 simultaneous competing streams $k \neq y_i$.
2. **Pairwise Margin Ranking Against Competing Hard Negatives ($\mathcal{L}_{\text{hard\_rank}}$)**:
   $$\mathcal{L}_{\text{hard\_rank}} = \frac{1}{3B}\sum_{i=1}^{B} \sum_{k \neq y_i} \operatorname{softplus}\!\left(\frac{m - (c_{i, y_i} - c_{i, k})}{\beta}\right)$$
   where $c_{i, k} = w^\top \operatorname{corr}(b_i, a_{i,k})$ is the unscaled weighted correlation score and $m \in \{0.05, 0.10\}$ is a correlation margin. Directly penalizes the hardest competing speaker in every window with bounded smooth gradients (`softplus` avoids dead hinge gradients).
3. *(Optional diagnostic only — strictly training-time)*: Distractor streams `5–6` from `audio_layout.json` are `attendable=False`; to avoid altering `quantile_match_candidates` across the 4 official candidates or risking 4-vs-2 distribution mismatch, primary `A2` experiments keep $K=4$ strictly.

### Controlled `A2` Ablations (Hyperparameters Selected by Inner-Val `val_contrib` Only)
- **`A2a`**: `E0` objective only (control = `43.44%`).
- **`A2b`**: `E0` + $\lambda_{\text{nce}} \mathcal{L}_{\text{within\_nce}}$ ($\lambda_{\text{nce}} \in \{0.3, 0.5\}$).
- **`A2c`**: `E0` + $\lambda_{\text{rank}} \mathcal{L}_{\text{hard\_rank}}$ ($\lambda_{\text{rank}} \in \{0.3, 0.5\}$).
- **`A2d`**: `E0` + $\lambda_{\text{nce}} \mathcal{L}_{\text{within\_nce}} + \lambda_{\text{rank}} \mathcal{L}_{\text{hard\_rank}}$.

*(Note: Test both from scratch `seed=42` — so Fold 02/03 encoders don't get stuck in `E0`'s collapsed basin — AND warm-started from `E0` checkpoints!)*

---

## 3. Experiment A3: EEG-Audio Temporal Lag & Device-Offset Alignment

### 3.1 Two Distinct Timing Phenomena Identified in Audit
1. **Cortical TRF Latency (`+50 ms` to `+300 ms`, EEG lagging audio)**:
   - Neural envelope tracking in auditory cortex peaks ~`100–250 ms` *after* acoustic onset (`6–16` samples at 64 Hz). While `DilatedEncoder` has a `±31`-sample (`±484 ms`) receptive field, shifting audio back (or EEG forward) centers the peak cortical response at the zero-dilation center tap of every conv layer.
2. **USB Audio Device Playback Start Offset (`77–162 ms` in `timing.json`, `docs/SYNCHRONIZATION_ANALYSIS.md#L19-25`)**:
   - In `extract_trial_attendable_envelopes` (`src/preprocessing/audio_preprocessing.py#L75`), `i0 = max(0, int(round((anchor_unix - audio_t0) * sr)))` clamped negative `i0` to `0` whenever a USB audio device started `77–162 ms` *after* `anchor_unix`, shifting that device's speakers `5–10` samples early relative to EEG!

### 3.2 Two-Step `A3` Protocol
- **Step 1 — Zero-Training Diagnostic Lag Sweep (`A3-diag`, `< 2 min` on Kaggle)**:
  - Using frozen `E0` checkpoints (`fold_00..04.pt`), evaluate `CouplingHead` correlation and validation accuracy (`inner_vl` only!) across lags $\Delta \in \{0, 50, 100, 150, 200, 250, 300, 400\}\text{ ms}$ (`0, 3, 6, 10, 13, 16, 19, 26` samples at 64 Hz), overall and per subject!
  - Separately test raw-envelope cross-correlation before and after exact start-padding (`pad_left = round((audio_t0 - anchor_unix) * sr)` when `audio_t0 > anchor_unix`).
- **Step 2 — Multi-Lag `CouplingHead` (`A3b`, only if `A3-diag` shows lag sensitivity on `inner_vl`)**:
  - Instead of correlating `brain_enc` and `audio_enc` at lag `0` only, compute correlation across $L = 5$ fixed causal cortical lag taps (`[0, 64, 125, 188, 250] ms` = `[0, 4, 8, 12, 16]` samples at 64 Hz) → `Linear(16 * 5 -> 1)` (only **64 extra parameters**!), allowing subject- and band-varying cortical latencies without overfitting.
