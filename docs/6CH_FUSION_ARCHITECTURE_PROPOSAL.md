# 6-Channel EEG-Only Fusion Architecture Proposal

> **Target Montage**: `temporal_6ch_fc_cp` (`[FC5, T7, CP5, FC6, T8, CP6]`, $C = 6$, $f_s = 64\text{ Hz}$, $T = 320$ for 5s / $T = 640$ for 10s).  
> **Design Principle**: Preserve temporal resolution $(B, T, D)$ through all three branches prior to `CouplingHead` and `SpatialHead`. Compact capacity (~15k–45k EEG-branch parameters) suited for MAESTRO's 16-subject cohort.

---

## 1. Candidate Architectures

### Candidate A: Multi-Scale Temporal + Spectral Fusion (`E1` + `E2`)
Combines parallel multi-scale temporal convolutions with an explicit learnable/band-initialized filterbank branch.

```text
eeg (B, T, 6)
  ├──► Branch A (Multi-Scale TCN):
  │      Spatial mix Conv1d(6 -> 8, k=1)
  │      ├── Short path  (k=3, d=[1,2,4])   ─► (B, T, 16)
  │      ├── Medium path (k=5, d=[1,2,4])   ─► (B, T, 16)
  │      └── Long path   (k=7, d=[1,2,4,8]) ─► (B, T, 16)
  │      Concat + 1x1 Proj ─► z_t (B, T, D_common=16)
  │
  └──► Branch B (Spectral Filterbank):
         Depthwise temporal filterbank (4 bands x 6 ch -> 24, init at 1-4, 4-8, 8-13, 13-30 Hz)
         Band-spatial Conv1d(24 -> 16, k=1) + GroupNorm + ReLU + Conv1d(16 -> 16, k=3)
         ─► z_f (B, T, D_common=16)
  │
  ▼ Fusion (Concatenation or Adaptive Gate) ─► z_fused (B, T, 16) ─► CouplingHead + SpatialHead
```

### Candidate B: Temporal + Spectral + Bilateral Spatial Fusion (`E3` / `E4` / `E5` — Primary Candidate)
Adds **Branch C (Bilateral Spatial)** to explicitly exploit left/right ear-region geometry (`[L0=FC5, L1=T7, L2=CP5]` vs `[R0=FC6, R1=T8, R2=CP6]`).

```text
eeg (B, T, 6)  [FC5, T7, CP5 | FC6, T8, CP6]
  ├──► Branch A (Multi-Scale Temporal) ────────────────► z_t (B, T, 16)
  ├──► Branch B (Spectral Filterbank) ─────────────────► z_f (B, T, 16)
  └──► Branch C (Bilateral Spatial):
         1) Left-ear local Conv1d(3 -> 8, k=1)  ─► (B, T, 8)
         2) Right-ear local Conv1d(3 -> 8, k=1) ─► (B, T, 8)
         3) Homologous diffs (L - R: FC5-FC6, T7-T8, CP5-CP6) ─► (B, T, 3)
         4) Homologous sums  (L + R: FC5+FC6, T7+T8, CP5+CP6) ─► (B, T, 3)
         Concat (8+8+3+3 = 22) -> Conv1d(22 -> 16, k=3) + GroupNorm + ReLU -> z_s (B, T, 16)
  │
  ▼ Adaptive Gated Fusion (per-window weights from temporal summary [mean, std]):
      [alpha_t, alpha_f, alpha_s] = softmax(GateMLP([mean_t(z_t), mean_t(z_f), mean_t(z_s)]))  # (B, 3)
      z_fused = alpha_t * z_t + alpha_f * z_f + alpha_s * z_s                                 # (B, T, 16)
  │
  ▼ Task Heads:
      - CouplingHead(z_fused, audio_encs)  -> couple_logits (B, 4)
      - SpatialHead(z_fused)               -> spk_logits (B, 4)
```

### Candidate C: Candidate B + Attended-vs-Unattended Contrastive + Diversity Objectives (`E6` / `E7`)
Uses the exact Candidate B architecture, adding:
1. **Within-trial Attended-vs-Unattended Contrastive Loss ($\mathcal{L}_{\text{att\_unatt}}$)**: InfoNCE over the 4 candidate audio streams in each trial (`tau=0.07` / learned temperature on temporal-averaged correlation cosine similarity), directly sharpening attended-speaker alignment vs. the 3 competing talkers in the same window.
2. **Branch Diversity Loss ($\mathcal{L}_{\text{div}}$)**: Squared cosine similarity penalty between pairs $(z_t, z_f)$, $(z_t, z_s)$, $(z_f, z_s)$ averaged over batch and time, tested separately in `E7` to verify whether decorrelation helps or removes useful shared signal.

---

## 2. Parameter Count & Computational Cost Estimates ($C=6$, $D_{\text{common}}=16$)

| Component | Frozen `E0` (`AADModel`) | Candidate A (`E1+E2`) | Candidate B (`E5` Gated) | Candidate C (`E6/E7`) |
| :--- | :---: | :---: | :---: | :---: |
| EEG Encoder Params | ~3,500 | ~16,500 | ~19,500 | ~19,500 |
| Shared Audio + Heads + Adv | ~4,600 | ~4,600 | ~4,600 | ~4,600 |
| **Total Trainable Params** | **~8,100** | **~21,100** | **~24,100** | **~24,100** |
| Inference Input | EEG + candidate audio envelopes (or `SpatialHead` EEG-only) | Same | Same | Same |
| Relative T4 GPU Step Time | 1.0× | ~1.4× | ~1.6× | ~1.6× |

---

## 3. Expected Failure Modes & Mitigations

1. **Overfitting to 16 subjects / 8 clean-mastoid subjects**: Keep `D_common=16`, `dropout=0.1–0.2`, `weight_decay=1e-4`, and validate every addition against `E0` via paired folds/subjects.
2. **Gate collapse (`alpha` saturating to one branch)**: Log mean gate weights `(alpha_t, alpha_f, alpha_s)` per fold and compare `E5` (gated) directly against `E4` (concatenation).
3. **Diversity loss harming accuracy**: Keep `E7` (`use_diversity=True`) strictly separate from `E6` so any degradation is isolated immediately.
