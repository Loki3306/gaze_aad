# Dynamic Candidate-Conditioned Multimodal AAD — Final Product Architecture

**Status:** Canonical Architecture Specification (Part IV)  
**Scope:** End-to-end causal, location-independent, permutation-equivariant, arbitrary-$K_t$ Attentive Audio Decoding (AAD) and real-time audio steering system for a 6-channel wearable EEG + Tobii Pro Glasses (eye-tracking + 6-axis IMU) + multi-source audio front-end.

---

## 1. System Overview & End-to-End Dataflow

The architecture decouples **spatial/candidate identity tracking** from **neural attention decoding** and **real-time audio rendering**. No neural head is permitted to hardcode fixed room speaker slots (`S1..S4`) or world-frame yaw shortcuts.

```
[Raw Sensors: EEG 500Hz, Audio 16kHz x K_t, Gaze ~50Hz, IMU ~120.6Hz, Optional DOA]
       │
       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ Module A: Sensor Input & Synchronization (Unix/Anchor Alignment, Monotonic)  │
└──────────────────────────────────────────────────────────────────────────────┘
       │
       ├──► Module B: Causal Preprocessing (EEG 64Hz, Gammatone 8-band 64Hz,
       │              Gaze 16ch 64Hz + freshness, IMU 6D VQF-style 64Hz)
       │
       ├──► Module C: AudioSourceManager (source_id, track_id, stream_id,
       │              candidate_index, cand_mask, Hungarian/Bayesian tracking)
       │
       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ Module D: Pure EEG-Audio Candidate Scorer (RefCAADModel couple_logits,       │
│           masked centering over cand_mask, zero SpatialHead)                 │
└──────────────────────────────────────────────────────────────────────────────┘
       │  s_ea: (B, K_max)
       ├──────────────────────────┐
       ▼                          ▼
┌───────────────────────────┐  ┌───────────────────────────────────────────────┐
│ Module E: Headset-Frame   │  │ Module F: Multimodal Selector                 │
│ Candidate-Relative Encoder│─►│ s_k = s_ea_k + α_G*s_G_k + α_M*s_M_k          │
│ (SO(3)-inv, axis-verified)│  │ Masked Softmax(s / T) over cand_mask          │
└───────────────────────────┘  └───────────────────────────────────────────────┘
                                  │  p_t: (B, K_max), active source_ids
                                  ▼
                       ┌───────────────────────────────────────────────────────┐
                       │ Module G: Causal Temporal Attention Estimator         │
                       │ (Time-Aware EMA vs Causal Bayesian/HMM + Latency Comp)│
                       └───────────────────────────────────────────────────────┘
                                  │  π_t(source_id)
                                  ▼
                       ┌───────────────────────────────────────────────────────┐
                       │ Module H: Audio Controllers                           │
                       │ A: Confidence-Aware | B: Heintz 2024 | C: Hybrid      │
                       └───────────────────────────────────────────────────────┘
                                  │  target_gains_lin[source_id]
                                  ▼
                       ┌───────────────────────────────────────────────────────┐
                       │ Module I: Topology-Dependent Audio Renderers          │
                       │ Top-A: Stream Mixer | Top-B: MVDR/LCMV | Top-C: Mono  │
                       └───────────────────────────────────────────────────────┘
                                  │
                                  ▼
                       ┌───────────────────────────────────────────────────────┐
                       │ Module J: Runtime Telemetry (MELTCollector Extension)   │
                       └───────────────────────────────────────────────────────┘
```

### Global Tensor & Shape Conventions
- $B$: Batch size (`B = 1` in live streaming; `B >= 1` in batched training/eval).
- $K_{\max}$: Maximum padded candidate capacity in a batch (e.g., `K_max = 8`).
- $K_t \in \{1, \dots, K_{\max}\}$: Active candidate count at step $t$, defined by `cand_mask: BoolTensor (B, K_max)`.
- $T = 640$: Context window length at $f_s = 64\text{ Hz}$ ($10.0\text{ s}$), or configurable $T \in \{256, 320, 640\}$ ($4\text{ s}, 5\text{ s}, 10\text{ s}$).
- $M = 8$: ERB Gammatone audio envelope bands.

---

## 2. Module-by-Module Specification

### Module A: Sensor Input & Synchronization
**Code Anchor:** `src/synchronization/clock_alignment.py`, `src/deployment/stage3_6_streaming_runtime.py`

- **Inputs:**
  - `eeg_raw`: `float64 (N_eeg, C_raw)` at $500\text{ Hz}$, subsetted to `FROZEN_H1B_CHANNELS = ("FC5", "T7", "CP5", "FC6", "T8", "CP6")`.
  - `audio_streams`: `dict[stream_id, np.ndarray]` at $16000\text{ Hz}$, each `(N_aud,)`.
  - `gaze_raw`: Tobii packets `t, gaze2d (2), gaze3d (3), L_pupil, R_pupil` (~$50\text{ Hz}$).
  - `imu_raw`: Tobii IMU packets `["t", "ax", "ay", "az", "gx", "gy", "gz"]` (~$120.612\text{ Hz}$).
  - `doa_obs` *(optional)*: List of `(stream_id, dir_head[3], doa_conf)` at camera/array rate.
- **Interface:**
```python
@dataclass
class SyncedSensorPacket:
    t_rel_sec: float                  # Seconds relative to session anchor_unix
    eeg_500hz: np.ndarray | None      # (N_e, 6) float64
    audio_16khz: dict[str, np.ndarray]# stream_id -> (N_a,) float64
    gaze_packets: np.ndarray | None   # (N_g, 8) float64
    imu_packets: np.ndarray | None    # (N_i, 7) float64
    doa_obs: list[DOAObservation]     # Optional headset-frame DOA observations
```
- **Contract:** Strict monotonic `t_rel_sec` enforcement (`out_of_order_policy="drop_late"` or `"raise"`), NaN/placeholder row filtering, pre-anchor warmup `t_rel >= -0.5 s`, and **zero ground-truth label access**.

---

### Module B: Causal Preprocessing + Causal 6D VQF-Style Short-Horizon Orientation
**Code Anchor:** `src/deployment/causal_dsp.py`, `src/deployment/imu_streaming_preprocessor.py`, `src/preprocessing/gaze_preprocessing.py`

1. **EEG (`StatefulCausalEEGPreprocessor`):**
   - $60\text{ Hz}$ IIR notch ($Q=30$) $\to$ $1\text{–}40\text{ Hz}$ 4th-order Butterworth bandpass (`sosfilt`, persistent `zi`) $\to$ causal polyphase FIR resampling $500 \to 64\text{ Hz}$ (`span_sec=0.064`, $32\text{ ms}$ group delay) $\to$ causal 10s bad-channel `good_subset_car` $\to$ `CausalOnlineNormalizer("rolling_30s")`.
   - Output: `eeg_w: (B, T, 6)` `float32`.

2. **Audio (`StatefulCausalGammatonePreprocessor`):**
   - 28-ch Gammatone filterbank $\to$ 8 ERB groups (half-wave rectification + `power=0.6`) $\to$ $20\text{ Hz}$ 4th-order LP (`sosfilt` with `zi`) $\to$ $16000 \to 64\text{ Hz}$ `StatefulPolyphaseResampler` $\to$ `CausalOnlineNormalizer("rolling_30s")`.
   - At window readiness (active candidates only, `cand_mask == True`): `equalize_modulation_4_8_hz` and `quantile_match_multiband_candidates`.
   - Output: `audio_cands: (B, K_max, T, 8)` `float32` (zero-padded where `~cand_mask`).

3. **Gaze (`preprocess_gaze_causal`):**
   - Produces 16 channels (`CAUSAL_GAZE_CHANNELS`) at $64\text{ Hz}$ via past-only ZOH (`max_hold_sec=0.5`), gap-aware segment-wise $10\text{ Hz}$ Butterworth LP (`_causal_sosfilt_init`), and per-channel sample-age tracking (`gaze2d_gap_sec`, `gaze3d_gap_sec`, `L_pupil_gap_sec`, `R_pupil_gap_sec`).
   - Freshness mask: `gaze3d_fresh = (gaze3d_valid > 0.5) & (gaze3d_gap_sec <= 0.06)`.
   - Output: `gaze_dir_head: (B, T, 3)`, `gaze_valid: (B, T)`.

4. **IMU + Causal 6D VQF-Style Short-Horizon Orientation:**
   - **Upgrade over naive Euler integration:** Implements a causal 6D quaternion complementary filter (VQF-style; Laidig & Seel 2022, DOI `10.1016/j.inffus.2022.10.014`):
     1. **Bias tracking:** Quiet-only median initialization ($\|\boldsymbol{\omega}_{\text{raw}}\| \le 6.0^\circ/\text{s}$, $N \ge 12$) + dual-gate EWMA ($\alpha = 0.005$ when $\|\boldsymbol{\omega}_{\text{raw}}\| \le 6.0^\circ/\text{s}$ and $\|\boldsymbol{\omega}_{\text{raw}} - \hat{\mathbf{b}}\| \le 2.0^\circ/\text{s}$).
     2. **Gyro quaternion strapdown:** $\mathbf{q}_{\text{gyr}}[n] = \mathbf{q}_{\text{gyr}}[n-1] \otimes \exp\!\left(\frac{\Delta t}{2}[0, \boldsymbol{\omega}_{\text{corr}}[n]]\right)$, where $\boldsymbol{\omega}_{\text{corr}} = \text{rad}(\boldsymbol{\omega}_{\text{raw}} - \hat{\mathbf{b}})$.
     3. **Accelerometer inclination correction:** Low-pass filter accelerometer in the gyro-predicted frame ($\tau_{\text{acc}} \approx 1.5\text{ s}$, motion-gated by $\|\|\mathbf{a}\| - g\|$) to obtain gravity vector $\hat{\mathbf{g}}_{\text{in}}$ and minimal-angle inclination correction quaternion $\mathbf{q}_{\text{inc}}[n]$:
        $$\mathbf{q}_{6\text{D}}[n] = \mathbf{q}_{\text{inc}}[n] \otimes \mathbf{q}_{\text{gyr}}[n]$$
     4. **6-Axis Yaw Drift Boundary:** Because no magnetometer is present, absolute world heading around $\hat{\mathbf{g}}$ is unobservable and drifts as $\int \delta b_z\, dt$. Therefore, $\mathbf{q}_{6\text{D}}[n]$ provides **drift-free tilt (pitch/roll) and gravity vector $\hat{\mathbf{g}}_{\text{head}}[n]$** plus **short-horizon relative yaw** ($\le 10\text{ s}$ window deltas) and headset-frame angular velocity $\boldsymbol{\omega}_{\text{head}}[n]$ and dynamic linear acceleration $\mathbf{a}_{\text{dyn}}[n] = \mathbf{a}[n] - g\,\hat{\mathbf{g}}_{\text{head}}[n]$.
   - Output: `imu_slow: (B, T, 9)`, `imu_fast: (B, T, 12)`, `imu_gyro_head: (B, T, 3)` (rad/s), `imu_acc_head: (B, T, 3)` ($\text{m/s}^2$), `imu_valid: (B, T)`, `has_imu: (B,)`. Missing/unhealthy IMU (`sample_valid_frac < 0.5`) outputs exact zeros and `has_imu = False`.

---

### Module C: `AudioSourceManager` (Identity Separation, Data Association & Lifecycle)
**Target File:** `src/deployment/audio_source_manager.py`

Strictly separates four identifiers that were previously conflated:

| Identifier | Type | Lifetime | Meaning |
|---|---|---|---|
| `source_id` | `str` | Persistent across track coasting & stream reorders | Canonical physical/logical speaker identity (e.g. `"src_001"`). Key for Modules G & H. |
| `track_id` | `int` | Monotonic per tracker instantiation | Internal Kalman/Bayesian DOA track index. |
| `stream_id` | `str \| int` | Per audio front-end channel | Raw audio stream / beamformer output key. |
| `candidate_index` | `int` | Ephemeral per inference step (`0..K_max-1`) | Row index inside batched tensor `(B, K_max, ...)`. |

- **Moving-Source Data Association (Hungarian + Head-Motion Prediction):**
  1. **Prediction:** Between steps $t-\Delta t$ and $t$, compensate each track's headset-frame unit direction $\hat{\mathbf{d}}_i$ for headset rotation $\Delta \mathbf{R}_{\text{head}} = \mathbf{R}(\mathbf{q}_{6\text{D}}[t])^\top \mathbf{R}(\mathbf{q}_{6\text{D}}[t-\Delta t])$:
     $$\hat{\mathbf{d}}_i(t \mid t-1) = \text{normalize}\!\left(\Delta\mathbf{R}_{\text{head}}\,\hat{\mathbf{d}}_i(t-1)\right)$$
  2. **Cost Matrix:** For track $i$ and observation $j$ (with measured unit vector $\mathbf{u}_j$, confidence $c_j$, and optional `stream_id` match):
     $$C_{i,j} = \frac{\arccos(\text{clip}(\hat{\mathbf{d}}_i \cdot \mathbf{u}_j, -1, 1))}{\theta_{\text{scale}}} + \lambda_{\text{stream}} \mathbb{I}[\text{stream}_i \neq \text{stream}_j]$$
     Gated at $\theta_{\text{gate}} = 25^\circ$ (assignments above gate are forbidden).
  3. **Assignment:** Optimal bipartite matching via `scipy.optimize.linear_sum_assignment(C)`.
  4. **Directional Filtering:** Update matched track direction via von Mises–Fisher / spherical EMA weighted by `doa_conf`.

- **Track Lifecycle State Machine:**
  - `TENTATIVE` $\xrightarrow{\ge M_{\text{init}}\text{ hits}}$ `CONFIRMED` (`cand_mask = True`) $\xrightarrow{\text{unmatched}}$ `COASTING` (retains `source_id`, `cand_mask = True` with decaying `doa_conf` up to `T_coast_sec = 2.5 s`) $\xrightarrow{\text{timeout}}$ `DELETED` (removed from `cand_mask`, Module G/H renormalize).
  - In **Topology A** (known separated streams without spatial DOA), `stream_id` maps 1:1 to `source_id` with `doa_conf = 0.0`.

- **Interface:**
```python
@dataclass
class CandidateBatch:
    source_ids: list[str]             # Length K_t active source_ids
    stream_ids: list[str | int]       # Length K_t mapped stream_ids
    cand_mask: torch.BoolTensor       # (B, K_max)
    cand_dir_head: torch.FloatTensor  # (B, K_max, 3)
    doa_conf: torch.FloatTensor       # (B, K_max) in [0, 1]
    audio_cands: torch.FloatTensor    # (B, K_max, T, 8)
```

---

### Module D: Pure EEG-Audio Candidate Scorer (`couple_logits` with `cand_mask`)
**Code Anchor:** `src/models/ref_c_aad.py`

- **Causality Scope (`GEMINI.md` §2):** `RefCAADModel` (`direction="centred"`, `GroupNorm` over time, symmetric centre crop `bw = (RF - 1) // 2`) is **window-level, non-causal within the window** (centred RF, crop `bw = (RF - 1) // 2`; a decision exists only after the full $10\text{ s}$ window completes; **NOT** causal-padded, **NOT** prefix-causal, **NOT** streaming).
- **Strict Anti-Contamination Rule:** Must call `RefCAADModel.forward_candidate_coupling(eeg, audio)` (`include_spatial_head=False`), **never** `spatial_heads["eeg"]`.
- **Masked Candidate Scoring & Centering:**
  Let $s_{b,k}^{\text{EA,raw}} = \mathbf{w}_{\text{seg}}^\top \mathbf{c}_{b,k} \cdot \exp(\log \tau)$ for `SegmentedCouplingHead` (`n_segments=5`, `audio_n_bands=8`).
  Given `cand_mask` $m_{b,k} \in \{0, 1\}$ with $K_{t,b} = \sum_k m_{b,k} \ge 1$:
  $$\mu_{b}^{\text{EA}} = \frac{\sum_{k=1}^{K_{\max}} m_{b,k}\, s_{b,k}^{\text{EA,raw}}}{\max(K_{t,b}, 1)}, \qquad s_{b,k}^{\text{EA}} = m_{b,k} \cdot \left(s_{b,k}^{\text{EA,raw}} - \mu_{b}^{\text{EA}}\right)$$
  Inactive slots ($m_{b,k} = 0$) are set to `0.0` in `s_ea` and masked with $-\infty$ before softmax.
- **Zero-EEG Invariant:** When `eeg == 0`, `StableCouplingHead.corr` enforces `norm_tol = 1e-4` $\implies s_{b,k}^{\text{EA}} \equiv 0.0$ exactly.
- **Output:** `s_ea: FloatTensor (B, K_max)`.

---

### Module E: Headset-Frame Candidate-Relative Spatial & Motion Encoder
**Code Anchor:** `src/preprocessing/candidate_relative_geometry.py`, `src/models/imu_dual_path_tcn.py`

- **Coordinate-Frame Contract (Headset Unit Coordinate System, HUCS):**
  - $+X$: User's **Right**; $+Y$: User's **Up**; $+Z$: User's **Forward** (note: `(Right, Up, Forward)` is a **left-handed** basis, $\hat{\mathbf{X}} \times \hat{\mathbf{Y}} = -\hat{\mathbf{Z}}$).
  - Candidate azimuth $\theta_k$ ($0^\circ$ = front, $+^\circ$ = right): $\mathbf{d}_k^{\text{head}} = [\sin\theta_k,\, 0,\, \cos\theta_k]^\top$.
  - 3D Gaze unit vector: $\mathbf{g}^{\text{head}} = \text{normalize}([g_{3\text{D},x},\, g_{3\text{D},y},\, g_{3\text{D},z}]^\top)$, matching $\text{atan2}(g_{3\text{D},x}, g_{3\text{D},z}) \approx \theta_{\text{az}}$.
  - **IMU-to-Headset Alignment & Sign Contract (UNVERIFIED Hypothesis Pending Stage 1):**
    1. At rest, Tobii accelerometer reads $\mathbf{a} \approx [0, +g, 0]^\top$ (`+Y = Up`).
    2. Under a standard right-handed gyroscope with `+Y = Up`, a physical head turn to the **Right** (clockwise from above, rotating $+\hat{\mathbf{Z}}$ toward $+\hat{\mathbf{X}}$) yields **negative** $\omega_y < 0$ (consistent with `scripts/40_er_aad_stage2_2_signed_yaw_vel.py` using `-gy_corr`, whereas `imu_preprocessing.py` integrates `+gc[1]`).
    3. Because `ω` is a pseudovector (a reflection with $\det = -1$ cannot be represented in $SO(3)$), we explicitly define $\boldsymbol{\omega}_{\text{head}}$ in the HUCS frame via a verified axis-sign calibration (`s_y ∈ {+1, -1}` tested empirically in Stage 1) such that a rightward turn gives `ω_toward > 0` matching $\mathbf{g} \times \mathbf{d}_k = [0, +\sin\theta_k, 0]^\top$ for $\theta_k > 0$:
       $$\boldsymbol{\omega}_{\text{head}} \cdot (\mathbf{g} \times \mathbf{d}_k) > 0 \quad \text{when turning toward candidate } k$$
       Until Stage 1 empirical verification on MAESTRO turn-onset trials completes, the exact `gy` vs `-gy` sign is treated as an **unverified hypothesis**.
- **SO(3)-Invariant Relative Features (`rel_feats: (B, K_max, 14)`):**
  - Gaze-DOA (`0..5`): `cos_align_mean`, `cos_align_last`, `cross_norm_mean`, `gaze_vel_toward_cand`, `dwell_near_cand`, `align_stability` (gated by `gaze_conf > 0 & doa_conf > 0`).
  - IMU-DOA (`6..10`):
    - `head_motion_toward_cand`, `head_motion_toward_cand_abs` ($\boldsymbol{\omega} \cdot (\mathbf{g} \times \mathbf{d}_k)$, requires `gaze_conf > 0 & imu_conf > 0 & doa_conf > 0`).
    - `head_acc_toward_cand` ($\mathbf{a}_{\text{dyn}} \cdot \mathbf{d}_k$, requires **only** `imu_conf > 0 & doa_conf > 0` — fixed from Stage 0!).
    - `imu_gyro_mag_mean`, `imu_acc_mag_mean` (requires `imu_conf > 0`).
  - Quality (`11..13`): `[gaze_conf, doa_conf, imu_conf]` $\in [0, 1]^3$.
- **Dual-Path Causal IMU Embedding:** `DualPathCausalIMUTCN.encode(imu_slow, imu_fast, has_imu)` $\to \mathbf{h}_{\text{imu}} \in \mathbb{R}^{B \times 16}$ (zero-input-preserving `bias=False`, `CausalChannelGroupNorm`).

---

### Module F: Multimodal Selector (`cand_mask`, Reliability Gates, Temperature `T`)
**Code Anchor:** `src/models/dynamic_candidate_aad.py`

- **Shared Per-Candidate Scoring (Permutation-Equivariant):**
  Applied identically to every candidate $k \in \{0, \dots, K_{\max}-1\}$:
  $$s_{b,k} = \exp(\log\lambda_{\text{EA}})\, s_{b,k}^{\text{EA}} + \alpha_{b,k}^G\, s_{b,k}^G + \alpha_{b,k}^M\, s_{b,k}^M$$
- **Continuous Reliability Gates (Fixing Binary Step Leakage):**
  $$\alpha_{b,k}^G = q_{b,k}^G \cdot q_{b,k}^D \cdot \sigma\!\left(\text{MLP}_G([q_{b,k}^G, q_{b,k}^D, q_{b,k}^M])\right)$$
  $$\alpha_{b,k}^M = q_{b,k}^M \cdot q_{b,k}^D \cdot \sigma\!\left(\text{MLP}_M([q_{b,k}^G, q_{b,k}^D, q_{b,k}^M])\right)$$
  Multiplying directly by $q^G q^D$ and $q^M q^D$ guarantees smooth degradation as sensor quality drops ($q=0.01 \to \alpha \le 0.01$) and exact $0.0$ fallback when any required modality is absent.
- **Masked Calibrated Softmax:**
  Temperature $T > 0$ is fit strictly on `calibration_16` via L-BFGS minimizing masked NLL:
  $$p_{b,k} = \frac{m_{b,k} \exp(s_{b,k} / T)}{\sum_{j=1}^{K_{\max}} m_{b,j} \exp(s_{b,j} / T)}, \qquad m_{b,k} = 0 \implies p_{b,k} = 0$$

---

### Module G: Causal Temporal Attention Estimator
**Target File:** `src/deployment/temporal_attention_filter.py`

Maintains posterior state over active `source_id`s (keyed by `source_id`, not `candidate_index`), supporting two selectable filters:

1. **Baseline — Time-Aware EMA:**
   $$\alpha_t = 1 - \exp(-\Delta t / \tau_{\text{ema}}), \qquad \tilde{\pi}_t(s) = (1 - \alpha_t)\,\pi_{t-1}(s) + \alpha_t\, p_t(s)$$
   New `source_id`s initialize at $1 / K_t$; departed `source_id`s are removed and $\tilde{\pi}_t$ is renormalized over active $S_t$.

2. **Upgrade — Causal Bayesian / HMM Switch-Aware Filter + Latency Compensation:**
   - **Continuous-time Markov transition** for active set $S_t$ ($|S_t| = K_t \ge 2$) with hazard rate $\lambda_{\text{sw}}(t)$:
     $$A_{i \to j}(\Delta t) = \begin{cases} (1 - p_{\text{sw}}(\Delta t)) + \frac{p_{\text{sw}}(\Delta t)}{K_t}, & i = j \\ \frac{p_{\text{sw}}(\Delta t)}{K_t}, & i \neq j \end{cases}, \qquad p_{\text{sw}}(\Delta t) = 1 - \exp(-\lambda_{\text{sw}}(t)\,\Delta t)$$
   - **Dynamic Birth/Death:** On arrival of $s_{\text{new}}$, $\pi_{t-1}(s_{\text{new}}) \leftarrow \rho_{\text{birth}} / K_t$ and existing states scale by $(1 - \rho_{\text{birth}}/K_t)$. On departure, drop & renormalize.
   - **Tempered Bayesian Update:** $\pi_t(j) \propto p_t(j)^\gamma \sum_{i \in S_t} A_{i \to j}(\Delta t)\, \pi_{t-1}(i)$ (where $\gamma \in (0, 1]$ corrects for overlapping-window correlation).
   - **Latency Compensation:** Modulates $\lambda_{\text{sw}}(t) = \lambda_0 + \lambda_1 \cdot \mathbb{I}[\text{turn\_or\_saccade\_onset}(t)]$ using causal head angular-rate jerk / saccade onset so switch inertia drops immediately during physical reorientation, compensating for the $10\text{ s}$ neural window lag.

---

### Module H: Audio Controllers (A, B, C)
**Code Anchor:** `src/deployment/audio_controller.py`

All three controllers key state by `source_id`, support arbitrary $K_t \ge 1$, and pass target linear gains `g_target[source_id]` to Module I:

1. **Controller A — Confidence-Aware (`ConfidenceAwareAudioController`):**
   - Evaluates margin $m = \pi_{(1)} - \pi_{(2)}$ and normalized certainty $C = 1 - H(\pi)/\log(K_t)$ (for $K_t \ge 2$).
   - Hysteresis (`hysteresis_updates`) on `active_source_id`, continuous interpolation between `(0, 0) dB` $\to$ `(+2, -3) dB` $\to$ `(+4, -6) dB`.
   - When `K_t == 1` or `C < min_norm_certainty`, commands `0.0 dB` (`1.0` linear) for all active sources.

2. **Controller B — Heintz et al. (EUSIPCO 2024) Chance-Centred Probabilistic Gain (Engineering Adaptation):**
   - Uses the chance-centred step rule of Heintz et al. (DOI `10.23919/EUSIPCO63174.2024.10715360`), where $N_{\text{step}} \ge 1$ is the number of controller update steps over the gain-integration horizon (e.g., $N_{\text{step}} = \tau_{\text{gain}} / \Delta t$):
     $$\delta_k(t) = \frac{1}{N_{\text{step}}} \left(\pi_t(k) - \frac{1}{K_t}\right)$$
   - **Engineering Adaptation:** Accumulates per-source gain in the bounded dB domain without discrete switch hysteresis:
     $$G_k^{\text{dB}}(t) = \text{clip}\!\left(G_k^{\text{dB}}(t-1) + \Delta G_{\max}\,\delta_k(t),\; G_{\min}^{\text{dB}},\; G_{\max}^{\text{dB}}\right)$$
     where $G_{\min}^{\text{dB}} = -6.0\text{ dB}$, $G_{\max}^{\text{dB}} = +4.0\text{ dB}$, $\Delta G_{\max} = G_{\max}^{\text{dB}} - G_{\min}^{\text{dB}}$, and $\frac{1}{K_t}$ adapts instantaneously to time-varying $K_t$.

3. **Controller C — Hybrid Confidence-Modulated Chance-Centred Controller:**
   - Scales the Heintz chance-centred drive by normalized certainty $C(t)$ and bounds target gains smoothly:
     $$G_k^{\text{dB}}(t) = \text{clip}\!\left(G_k^{\text{dB}}(t-1) + \Delta G_{\max}\, C(t)\, \frac{1}{N_{\text{step}}}\!\left(\pi_t(k) - \frac{1}{K_t}\right) - \beta_{\text{decay}}\, G_k^{\text{dB}}(t-1),\; G_{\min}^{\text{dB}},\; G_{\max}^{\text{dB}}\right)$$
     yielding smooth, threshold-free transitions under switches while decaying back toward $0\text{ dB}$ during sustained low certainty.

---

### Module I: Topology-Dependent Audio Renderers
**Target File:** `src/deployment/audio_renderer.py`

1. **Topology A — Independent Stream Mixer (`StreamMixerRenderer`):**
   - Inputs: `streams: dict[source_id, np.ndarray (N_frame,)]`, `target_gains_lin: dict[source_id, float]`.
   - Per-sample exponential gain ramp ($\tau_{\text{ramp}} = 0.25\text{ s}$):
     $$g_k[n] = g_k^{\text{tgt}} + (g_k[n-1] - g_k^{\text{tgt}})\exp(-1 / (\tau_{\text{ramp}} f_s))$$
   - **Loudness-Preserving Mix:** $y_{\text{mix}}[n] = \frac{1}{K_{\text{ref}}} \sum_{k \in S_t} g_k[n]\, s_k[n]$ (using fixed $K_{\text{ref}}$ or unity-normalized headroom rather than dividing by dynamic $K_t$, avoiding sudden volume jumps on source arrival/departure).
   - Soft peak limiter: $y_{\text{out}}[n] = P_{\text{safe}} \tanh\!\left(y_{\text{mix}}[n] / P_{\text{safe}}\right)$, $P_{\text{safe}} = 0.95$.

2. **Topology B — MVDR/LCMV Beamformer Adapter (`BeamformerRendererAdapter`):**
   - Inputs: Multi-channel headset microphone array `x_mic: (C_mic, N_frame)` + tracked `cand_dir_head` + `pi_t(source_id)` + `target_gains_lin`.
   - Computes frequency-domain steering vectors $\mathbf{a}(f, \mathbf{d}_k)$ from headset array geometry, solves LCMV/MVDR weights $\mathbf{w}(f)$ preserving target $\mathbf{d}_{k^*}$ at $0\text{ dB}$ while applying desired attenuation $g_j \le 1$ to interfering directions $\mathbf{d}_j$ (Aroudi & Doclo 2020, DOI `10.1109/TASLP.2020.2969779`), falling back to bypass ($0\text{ dB}$) when `doa_conf == 0` or low certainty.

3. **Topology C — Mono Extraction Interface Boundary (`MonoExtractionBoundary`):**
   - **Explicit Boundary:** AAD alone *cannot* separate overlapping speech from a single-channel mono waveform $x_{\text{mono}}[n]$.
   - Defines an abstract `CausalSourceSeparatorProtocol` (`process_frame(x_mono) -> dict[stream_id, np.ndarray]`) that any external causal speech-separation / target-speaker-extraction (TSE) front-end must satisfy before feeding Modules C, D, H, and Topology A.

---

### Module J: Runtime Telemetry
**Code Anchor:** `src/evaluation/melt_telemetry.py`

Extends `MELTCollector` with dynamic-AAD per-hop metrics and events:
- **Candidate & Tracker:** `active_k`, `track_births`, `track_deaths`, `id_switches`, `has_doa`, `mean_doa_conf`.
- **Sensor Quality & Gates:** `gaze_fresh_frac`, `imu_valid_frac`, `alpha_gaze_mean`, `alpha_imu_mean`, `calibrated_temp_T`.
- **Filter & Controller:** `filter_type` (`ema` | `hmm`), `controller_mode` (`A_conf` | `B_heintz` | `C_hybrid`), `active_source_id`, `confidence_level`, `margin`, `norm_certainty`, `target_gain_db`, `competitor_gain_db`.
- **Audio & Real-Time:** `si_sdr_db` (benchmark), `tir_db` (benchmark), `switching_latency_sec`, `safety_limiter_frac`, `clipping_rate`, `audio_callback_ms`, `deadline_missed`.
