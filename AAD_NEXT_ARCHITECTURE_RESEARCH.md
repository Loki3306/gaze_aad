# MAESTRO AAD: Next-Generation EEG Backbone Research & Design Synthesis

## 1. Critical Distinction: Envelope-Correlation AAD vs. Epoch-Classification BCI

A major pitfall in EEG deep learning is copying architectures verbatim from **Motor Imagery (MI)** or **Emotion Recognition** benchmarks into **Auditory Attention Decoding (AAD)**:

1. **Sequence-to-Sequence Alignment vs. Sequence-to-Label Pooling:**
   - Standard MI/BCI encoders — such as original **EEGNet** (Lawhern et al., *J. Neural Eng.* 2018) and **EEG Conformer** (Song et al., *IEEE TNSRE* 2022) — apply aggressive temporal average pooling (`÷4` then `÷8`, i.e., `32×` downsampling) to collapse an entire trial into a static class vector.
   - In contrast, stimulus-coupled AAD (`Ref-C`, and continuous envelope decoders such as **VLAAI**, Accou et al., *Sci. Rep.* 2023; Vandecappelle et al., *EURASIP JASP* 2021) requires **sample-aligned 64 Hz temporal trajectories** `(B, 578, 16)` whose instantaneous phase and amplitude co-vary with the attended talker's speech envelope across delta (`1–4 Hz`) and theta (`4–8 Hz`) bands. Any uncompensated pooling or phase-destroying rectification degrades Pearson correlation in `StableCouplingHead` / `SegmentedCouplingHead`.

2. **Why `MSR-E` (`msr_tcn`, `29.44%`) Regressed Against `Ref-C` (`38.86%` `seg1`, `39.45%` `seg5`):**
   - **Rectified output & unscaled residual drift:** `DilatedEncoder` (`Ref-C`) omits `ReLU` on its final layer (`if i < n_layers - 1: x = drop(relu(x))`), preserving signed positive/negative cortical fluctuations prior to `Linear(16 -> 16)`. `MSR-E` applied `ReLU` after its spatial stem and on every branch and residual output, biasing latent trajectories toward non-negative excursions.
   - **Unconstrained `6 -> 16 -> 36 -> 16` spatial-temporal mixing (`11,064` params):** Without spatial-temporal factorization, `36`-channel multi-kernel concatenation overfit the `16`-listener within-subject training folds rapidly (early-stopping at epochs `6–14` vs `13–34` in `Ref-C`).
   - **Global `GroupNorm(1, 16)` across `(C, T)`:** Coupled high-amplitude onset transients across all channels and the entire `640`-sample window.

---

## 2. Literature & Architectural Analysis of the Three Implemented Candidates

### Candidate A: EEGNet-TCNet Hybrid (`--eeg-backbone eegnet_tcn`) — **Priority 1**
- **Primary Literature:**
  - Lawhern et al. (2018), *"EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces"*, *J. Neural Eng.* 15(5):056013.
  - Ingolfsson et al. (2020), *"EEG-TCNet: An Accurate Temporal Convolutional Network for Embedded Motor-Imagery Brain–Machine Interfaces"*, *IEEE SMC*, pp. 2958–2965.
  - Accou et al. (2023), *"Decoding of the speech envelope from EEG using the VLAAI deep neural network"*, *Scientific Reports* 13:812.
- **AAD Adaptation & Hypothesis:**
  - Replaces `Ref-C`'s unconstrained `1×1` spatial projection (`6 -> 8`) with **Lawhern Block 1 factorization at full 64 Hz resolution (zero temporal pooling)**:
    1. **Shared per-electrode FIR temporal filter bank** (`Conv2d(1 -> F1=8, kernel=(1, 9))`, `~140 ms` window) learns identical bandpass/phase filters on every electrode first.
    2. **Depthwise spatial projection** (`Conv2d(F1=8 -> F2=16, kernel=(6, 1), groups=8)`) learns `D=2` orthogonal spatial topographies (e.g., bilateral sum and lateralized dipole) *specific to each frequency band*.
    3. **Depthwise-separable temporal refinement + 3 dilated TCN residual blocks** (`d ∈ {1, 2, 4}`, `k=7`, `hid=20`, `RF = 57 <= 63`) with **per-time-step `LayerNorm`** and a **signed linear+LayerNorm final readout**.
  - **Measured Capacity:** `11,020` EEG encoder parameters (`17,026` total with `seg5`), matching `MSR-E` (`11,064`) within `0.4%` and `RF=57` exactly — isolating **spatial-temporal factorization + per-step LayerNorm + signed readout** from raw parameter count!
- **Risks:** Moderate (`11.0k` params vs `3.75k` in `Ref-C`); mitigated by depthwise parameter sharing and `dropout=0.15`.

### Candidate B: Compact Boundary-Safe EEG Conformer (`--eeg-backbone eeg_conformer`) — **Priority 2**
- **Primary Literature:**
  - Gulati et al. (2020), *"Conformer: Convolution-augmented Transformer for Speech Recognition"*, *Interspeech*, pp. 5036–5040.
  - Song et al. (2022), *"EEG Conformer: Convolutional Transformer for EEG Decoding and Visualization"*, *IEEE TNSRE* 31:710–719.
- **AAD Adaptation & Strict Boundary Safety:**
  - Full `578 × 578` global attention over `9.03 s` on `1,600` trials risks memorizing trial-specific noise and mixing boundary artifacts.
  - Our implementation introduces two structural safeguards:
    1. **Pre-Attention Symmetric Boundary Crop (`outputs_cropped = True`):** A compact `RF_stem = 19` (`<= 63`) local conv stem processes `(B, 640, 6)`, and **immediately crops `[:, 31:-31, :]` (`640 -> 578`) before Block 1**. Outer raw samples `0:22` and `618:640` are physically removed before any attention operation executes, and `RefCAADModel.encode()` skips cropping a second time.
    2. **Windowed Relative-Positional MHSA (`window_radius = 32`, `~1.01 s` local context per block, `~2.0 s` across 2 blocks):** Models cortical TRF dynamics and dynamic syllabic/phrasal reweighting using learnable relative offset biases `[-32..+32]` (`4` heads by default, configurable via `--conformer-heads {2,4}` and `--conformer-dim`), paired with Macaron half-step FFNs and **`replicate`-padded depthwise Conformer conv modules** (preserving exact constant-to-constant `zero_eeg` behavior).
  - **Measured Capacity:** `21,560` EEG encoder parameters (`27,566` total with `seg5`), centered inside `[10k, 30k]`.
- **Risks:** Highest overfitting potential among the three candidates (`21.6k` EEG params on `16` listeners); must be evaluated strictly on trial-disjoint test folds and all negative controls.

### Candidate C: Anatomical Graph-Temporal EEG Network (`--eeg-backbone graph_tcn`) — **Priority 3**
- **Primary Literature:**
  - Klepl et al. / Cai et al. / **GCANet** (2025/2026) & **TraGCNN** (2024): Electrode-topology graph convolution and graph attention for selective auditory attention decoding.
  - International 10–20 anatomical geometry of `temporal_6ch_fc_cp`: Left (`FC5, T7, CP5`) and Right (`FC6, T8, CP6`) frontocentral-temporal-centroparietal chains surrounding auditory cortex (`T7/T8`).
- **AAD Adaptation & Justified 6-Node Adjacency:**
  - Uses the exact anatomical 6-node adjacency (`20` directed entries: `6` self-loops, `4` left sagittal chain `FC5<->T7<->CP5`, `4` right sagittal chain `FC6<->T8<->CP6`, `6` cross-hemisphere homologous pairs `FC5<->FC6, T7<->T8, CP5<->CP6`).
  - Interleaves **per-electrode weight-shared dilated temporal convolutions** (`RF = 47 <= 63`) with **instantaneous (`t`-local) spatial graph aggregation** combining:
    1. **Topology-masked signed GCN** (`A_eff = A_norm + 0.5 * tanh(edge_delta) * A_mask`, strictly `0` off-mask) — enabling learned **negative homologous weights** (contralateral dipole subtraction $E_L - E_R$ to cancel symmetric N1/P2 mixture-onset artifacts!) alongside positive sagittal smoothing.
    2. **2-head topology-masked GAT** for dynamic per-time-step electrode weighting (e.g., downweighting a transiently noisy electrode).
  - **Measured Capacity:** `10,408` EEG encoder parameters (`16,414` total with `seg5`), closely matched to `eegnet_tcn` (`11,020`).

---

## 3. State-Space Models (S4D / Mamba) Investigation & Recommendation

### Literature Reviewed
- **S4 / S4D:** Gu et al. (*ICLR* 2022; *NeurIPS* 2022, *"On the Parameterization and Initialization of Diagonal State Space Models"*).
- **Mamba:** Gu & Dao (2023, *"Mamba: Linear-Time Sequence Modeling with Selective State Spaces"*); recent AAD explorations such as **SWIM** (Short-Window CNN + Mamba on KUL) and **RAMamba-Net**.

### Technical Assessment for MAESTRO Ref-C (`T = 640` at `64 Hz`, 6 channels)
1. **Sequence Length & Frequency Regime (`L = 640` / `578`):**
   - Mamba and S4D were designed to solve `O(L^2)` memory bottlenecks at `L = 4,096 – 65,536+`. At `L = 578` (`9.03 s` at `64 Hz`), our local relative-positional Conformer (`window_radius = 32`) computes only `578 × 65 = 37,570` attention pairs per head — fast in pure PyTorch on a Kaggle T4 without custom CUDA kernels.
2. **Boundary Independence Hazard (Critical Constraint #5):**
   - Standard causal or bidirectional IIR state-space recurrences ($x_t = \bar{A} x_{t-1} + \bar{B} u_t$) have an **infinite impulse response (`RF = T`)**: any perturbation at raw boundary sample `t = 0` propagates exponentially across the entire 10s window (`t = 31..608`), **violating strict boundary independence** unless pre-cropped to `578` *and* carefully initialized so initial state transients at `t = 31` do not re-create a virtual boundary artifact!
   - Furthermore, selective Mamba (`A(u_t), B(u_t), C(u_t)`) with nonzero bias terms can produce **non-constant initial-state decay transients on `zero_eeg` (`u_t = 0` for `t >= 0` starting from $x_{-1} = 0$)**, breaking the exact `zero_eeg -> couple_logits == 0` anti-cheating invariant unless zero-input state equilibrium is analytically enforced!
3. **Kaggle Dependency Fragility:**
   - `mamba-ssm` and `causal-conv1d` frequently fail wheel compilation against Kaggle's rolling Python 3.13 / CUDA / PyTorch images, whereas pure-PyTorch sequential scans run `10–25×` slower.

### Verdict on SSMs
**Do NOT add an SSM as a fourth architecture in this wave.** `eegnet_tcn` (factorized local CNN), `eeg_conformer` (pre-cropped local relative-positional attention), and `graph_tcn` (anatomical electrode graph + TCN) cleanly span the spatial, spectral, and contextual inductive biases without CUDA fragility or infinite-horizon boundary/transient leakage. An S4D/SSD block (pre-cropped to `578` with analytically zeroed steady-state bias) should only be considered in Wave 2 *if* `eeg_conformer` demonstrates that >1s contextual mixing outperforms local `RF=57–63` TCNs.

---

## 4. Candidate Comparison Matrix

| Backbone CLI | Inductive Bias | EEG Params | Total Params (`seg5`) | EEG RF | EEG Norm | Strict EEG Boundary Independence | Primary Risk |
|---|---|---:|---:|---:|---|---|---|
| `ref_c` *(baseline)* | `1×1` spatial + 5-layer dilated CNN | `3,752` | `9,758` | `63` | `group (4)` or `step_layer` | Only in `step_layer` | Single spatial projection; limited scale diversity |
| `msr_tcn` *(rejected)* | `1×1` spatial + parallel `k={3,7,15}` | `11,064` | `17,070` | `57` | `group (1)` | Only in `step_layer` | **Regressed to `29.44%`** (over-rectified / unfactorized) |
| **`eegnet_tcn`** | Shared per-ch FIR + depthwise spatial + TCN | **`11,020`** | **`17,026`** | **`57`** | **`step_layer`** | **Yes (proven)** | `2.9×` `ref_c` EEG params (matched to `msr_tcn`) |
| **`eeg_conformer`** | Pre-cropped stem + Macaron RelPos Conformer | **`21,560`** | **`27,566`** | **`19` *(pre-crop)*** | **`step_layer`** | **Yes (pre-cropped)** | Highest capacity (`21.6k`); monitor val->test gap |
| **`graph_tcn`** | Per-node TCN + 6-electrode signed GCN & GAT | **`10,408`** | **`16,414`** | **`47`** | **`step_layer`** | **Yes (proven)** | Relies on 6-electrode topology informativeness |
