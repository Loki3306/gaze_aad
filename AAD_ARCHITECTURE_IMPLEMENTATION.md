# MAESTRO AAD: Architecture Implementation Reference

## 1. Common Interface & Alignment Invariants

Every EEG backbone in `src/models/ref_c_aad.py` and `src/models/eeg_backbones.py` conforms to the exact `RefCAADModel` contract:

- **Raw Input:** `eeg` of shape `(B, 640, 6)` at `64 Hz` (`10.0 s` window, montage `FC5, T7, CP5, FC6, T8, CP6`).
- **Common Cropped Latent Space:** `encode({"eeg": eeg})["eeg"]` of shape `(B, 578, 16)`, temporally aligned 1-to-1 with the `K = 4` centre-cropped candidate speech representations `encode_audio(audio)[k]` of shape `(B, 578, 16)` (`common_receptive_field = 63`, symmetric crop width `bw = 31` samples `= 484.375 ms` on each side, cropped duration `9.03125 s`).
- **Independent Coupling Head (`--n-segments {1,3,5}`):**
  - `n_segments = 1`: `StableCouplingHead(16)` (`17` trainable params: `16` linear weights + `log_tau`).
  - `n_segments = 5`: `SegmentedCouplingHead(16, n_segments=5)` (`97` trainable params: `16` base weights + `80` `seg_w` weights initialized to `w / 5` + `log_tau`), splitting `578` samples into `[116, 116, 116, 115, 115]` samples (`~1.81 s` each) with per-segment mean-centering and `norm_tol = 1e-4` zero-EEG guard.

---

## 2. Exact Parameter Breakdown Across All Five Backbones

Measured directly from `RefCAADModel(n_eeg_ch=6, eeg_backbone=..., n_segments=...).parameter_breakdown()`:

| Backbone (`--eeg-backbone`) | EEG Encoder | EEG Proj (`16->16`) | Audio Encoder | Coupling (`seg1 / seg5`) | Spatial Head | Adversary | Total (`seg1 / seg5`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ref_c` *(default)* | `3,752` | `272` | `3,360` | `17 / 97` | `1,188` | `1,089` | `9,678 / 9,758` |
| `msr_tcn` *(preserved)* | `11,064` | `272` | `3,360` | `17 / 97` | `1,188` | `1,089` | `16,990 / 17,070` |
| **`eegnet_tcn`** | **`11,020`** | `272` | `3,360` | `17 / 97` | `1,188` | `1,089` | **`16,946 / 17,026`** |
| **`eeg_conformer`** | **`21,560`** | `272` | `3,360` | `17 / 97` | `1,188` | `1,089` | **`27,486 / 27,566`** |
| **`graph_tcn`** | **`10,408`** | `272` | `3,360` | `17 / 97` | `1,188` | `1,089` | **`16,334 / 16,414`** |

---

## 3. Layer-by-Layer Specifications, Receptive Fields, and Boundary Proofs

### A. `EEGNetTCNEncoder` (`--eeg-backbone eegnet_tcn`) — `src/models/eeg_backbones.py`

| Stage | Operation | Tensor Shape | Kernel / Dilation | Cumulative RF |
|---|---|---|---|---:|
| Input | Reshape `(B, 640, 6) -> (B, 1, 6, 640)` | `(B, 1, 6, 640)` | — | `1` |
| Shared Temporal FIR | `Conv2d(1 -> 8, k=(1, 9), pad=(0, 4), bias=False)` | `(B, 8, 6, 640)` | `k=9, d=1` | `9` |
| Depthwise Spatial | `Conv2d(8 -> 16, k=(6, 1), groups=8, bias=False)` + `StepLayerNorm1d(16)` + `ELU` + `Dropout(0.15)` | `(B, 16, 640)` | `spatial 6->1` | `9` |
| Separable Refinement | `Conv1d(16->16, k=7, pad=3, groups=16)` + `Conv1d(16->20, k=1)` + `StepLayerNorm1d(20)` + `ELU` + `Dropout(0.15)` | `(B, 20, 640)` | `k=7, d=1` | `15` |
| TCN Residual Block 1 | `x + Drop(StepLN(Conv1x1(Drop(ELU(StepLN(Conv1d(20->20, k=7, d=1, pad=3)))))))` | `(B, 20, 640)` | `k=7, d=1` | `21` |
| TCN Residual Block 2 | Same with `d=2, pad=6` | `(B, 20, 640)` | `k=7, d=2` | `33` |
| TCN Residual Block 3 | Same with `d=4, pad=12` | `(B, 20, 640)` | `k=7, d=4` | **`57`** |
| Signed Readout + Crop | `StepLayerNorm1d(Conv1d(20->16, k=1))` -> `projs["eeg"]` -> crop `[:, 31:-31, :]` | **`(B, 578, 16)`** | `k=1` | **`57 <= 63`** |

- **Boundary-Independence Proof:** `RF_eeg = 57` (`half-width = 28 <= 31`), and `StepLayerNorm1d` normalizes over the channel axis independently at each time step `t`. Cropped outputs `[31:609]` depend strictly on raw EEG indices `[3:637]`; raw samples `0:3` and `637:640` have **exact `0.0` computational path** to the output.
- **Zero-EEG Invariance:** When `eeg == 0`, interior positions `[28:612]` have identical constant activations across time; after cropping `[31:609]`, temporal mean-centering in `StableCouplingHead.corr()` yields exact `0.0`.

---

### B. `EEGConformerEncoder` (`--eeg-backbone eeg_conformer`) — `src/models/eeg_backbones.py`

| Stage | Operation | Tensor Shape | Kernel / Window | Pre-Crop RF |
|---|---|---|---|---:|
| Input | Transpose `(B, 640, 6) -> (B, 6, 640)` | `(B, 6, 640)` | — | `1` |
| Stem Layer 1 | `Conv1d(6 -> 24, k=7, pad=3)` + `StepLayerNorm1d(24)` + `GELU` + `Dropout(0.1)` | `(B, 24, 640)` | `k=7, d=1` | `7` |
| Stem Layer 2 | `Conv1d(24->24, k=7, d=2, pad=6, groups=24)` + `Conv1d(24->24, k=1)` + `StepLN(24)` + `GELU` | `(B, 24, 640)` | `k=7, d=2` | **`19`** |
| **Pre-Attention Crop** | **`h = h[:, 31:-31, :]` (`crop_receptive_field = 63`, `outputs_cropped = True`)** | **`(B, 578, 24)`** | `crop bw=31` | **`19 <= 63`** |
| Conformer Block 1 | `0.5*MacaronFFN(24->48->24)` + `LocalRelPosMHSA(H=4, R=32)` + `ConvMod(k=7, replicate)` + `0.5*FFN` + `LN` | `(B, 578, 24)` | `attn ±32, k=7` | *(post-crop)* |
| Conformer Block 2 | Same (`H=4` heads, `head_dim=6`, relative bias table `(4, 65)`) | `(B, 578, 24)` | `attn ±32, k=7` | *(post-crop)* |
| Signed Readout | `Linear(24 -> 16)` -> `projs["eeg"](16 -> 16)` *(no second crop in `encode()`)* | **`(B, 578, 16)`** | `1×1` | — |

- **Pre-Attention Boundary-Safety Proof:** Stem `RF = 19` (`half-width = 9`). Cropping `[:, 31:-31, :]` **before** Conformer Block 1 discards `[0:31]` and `[609:640]`. The retained `578` stem tokens depend exclusively on raw EEG indices `[31 - 9 : 609 + 9] = [22 : 618]`. Therefore, raw boundary samples `0:22` and `618:640` have **zero mathematical path** into self-attention, and `RefCAADModel.encode()` checks `getattr(enc, "outputs_cropped", False)` to guarantee the sequence is **not cropped twice**.
- **Zero-EEG Invariance Proof:** When `eeg == 0`, all `578` pre-cropped stem tokens equal a constant vector $c$. Inside each Conformer block: (1) per-token `LayerNorm` and `FFN` preserve constancy; (2) row-normalized softmax attention ($\sum_j A_{ij} = 1$) maps constant values $V = \mathbf{1} v_0^\top$ to $A V = \mathbf{1} v_0^\top$ regardless of local windowing or relative positional biases; (3) `padding_mode="replicate"` in `_ConformerConvModule` pads `[c, c, c]` at both ends of the `578` sequence, mapping constant inputs to constant outputs. Hence all `578` final tokens remain identical and `couple_logits == 0.0`.

---

### C. `GraphTCNEncoder` (`--eeg-backbone graph_tcn`) — `src/models/eeg_backbones.py`

- **Anatomical 6-Node Topology (`FC5=0, T7=1, CP5=2, FC6=3, T8=4, CP6=5`):**
  - Left sagittal chain: `(0, 1), (1, 2)` (`FC5 <-> T7 <-> CP5`)
  - Right sagittal chain: `(3, 4), (4, 5)` (`FC6 <-> T8 <-> CP6`)
  - Homologous contralateral pairs: `(0, 3), (1, 4), (2, 5)` (`FC5 <-> FC6`, `T7 <-> T8`, `CP5 <-> CP6`)
  - Self-loops: `(i, i)` for `i = 0..5` -> **`20` nonzero directed mask entries**, **`16` strictly masked zeros**.
  - Effective GCN operator: $A_{\text{eff}} = D^{-1/2} A D^{-1/2} + 0.5 \tanh(\Delta A) \odot M_A$, allowing signed contralateral subtraction while strictly preventing non-anatomical edges.

| Stage | Operation | Tensor Shape | Kernel / Dilation | Cumulative RF |
|---|---|---|---|---:|
| Per-Node Stem | `Conv2d(1 -> 12, k=(1, 5), pad=(0, 2))` + `LayerNorm(12)` + `GELU` | `(B, 640, 6, 12)` | `k=5, d=1` | `5` |
| Graph-TCN Block 1 | Per-node `Conv2d(12->12, k=(1,7), d=1)` + Instantaneous Masked Signed GCN & 2-Head GAT + Node FFN | `(B, 640, 6, 12)` | `k=7, d=1` | `11` |
| Graph-TCN Block 2 | Same with `d=2, pad=6` | `(B, 640, 6, 12)` | `k=7, d=2` | `23` |
| Graph-TCN Block 3 | Same with `d=4, pad=12` | `(B, 640, 6, 12)` | `k=7, d=4` | **`47`** |
| Spatial-Temporal Readout | Flatten `(B, 640, 72) -> Linear(72->32) -> GELU -> Linear(32->16) -> LayerNorm(16)` -> crop `[:, 31:-31, :]` | **`(B, 578, 16)`** | `1×1` | **`47 <= 63`** |

---

## 4. Machine-Readable Metadata & Comparison Schema

- **Per-Run Metadata (`ref_c_experiment_metadata.json`):** Automatically records `eeg_backbone`, `n_segments`, `norm_mode`, `parameter_breakdown`, `eeg_receptive_field`, `common_receptive_field`, `eeg_norm_type`, `audio_norm_type`, `eeg_norm_groups`, `temporal_mixing_type`, `attention_config`, `graph_adjacency`, `kernel_sizes`, `dilations`, `pre_cropped_in_encoder`, `folds_evaluated`, `preprocessing`, `checkpoint_sha256`, `elapsed_sec`, and `inference_latency_ms_per_window`.
- **Comparison Schema & Registry:**
  - JSON Schema: `configs/aad_backbone_comparison_schema.json`
  - Registry Instance: `configs/aad_backbone_comparison_registry.json`
