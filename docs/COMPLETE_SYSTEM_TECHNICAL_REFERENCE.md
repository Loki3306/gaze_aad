# Complete Scientific, Mathematical, and Engineering Reference: Wearable Causal 6-Channel EEG + 6-Axis IMU Auditory Attention Decoding (`gaze_aad`)

> **Document Purpose**: Internal, ground-up learning and engineering reference reverse-engineered directly from the live codebase (`branch: imu-sensor-fusion`, frozen confirmatory code commit `705d52e2117d6a69fe1d824510c38892afa6fc68`, report commit `9f392e6f70fada61162d1ab793fdc7fa96bfcc20`).  
> **Not a submission paper**: Prioritizes complete understanding from 10th-grade intuition through exact neuroscience, physics, signal processing, mathematics, tensor shapes, parameter counts, and verified code paths.  
> **Single Source of Truth**: Every equation, parameter count, shape, file path, and experimental number is verified directly against the repository implementation and the Stage 3.6 confirmatory freeze archive (`stage3_6_confirmatory_freeze_bundle.tar.gz`). Unknown hardware specs are explicitly marked **UNKNOWN**.

---

## Table of Contents

- [0. Complete System Inventory & Status Matrix](#0-complete-system-inventory--status-matrix)
- [Part I: Scientific and Physical Foundations](#part-i-scientific-and-physical-foundations)
- [Part II: EEG, IMU, and Audio Acquisition & Hardware](#part-ii-eeg-imu-and-audio-acquisition--hardware)
- [Part III: Raw Signals and Complete Causal Signal-Processing Pipeline](#part-iii-raw-signals-and-complete-causal-signal-processing-pipeline)
- [Part IV: Feature Extraction and Representations](#part-iv-feature-extraction-and-representations)
- [Part V: Mathematical Foundations (Algebra to Optimization)](#part-v-mathematical-foundations-algebra-to-optimization)
- [Part VI: Complete Machine Learning Architectures (Exact Reconstruction)](#part-vi-complete-machine-learning-architectures-exact-reconstruction)
- [Part VII: Training Methodology & Every Loss Function](#part-vii-training-methodology--every-loss-function)
- [Part VIII: Dataset and Experimental Methodology](#part-viii-dataset-and-experimental-methodology)
- [Part IX: Evaluation Metrics, Confirmatory Results & Scientific Validity](#part-ix-evaluation-metrics-confirmatory-results--scientific-validity)
- [Part X: Real-Time Inference and Streaming Architecture](#part-x-real-time-inference-and-streaming-architecture)
- [Part XI: Complete System Architecture & Data-Flow Diagrams](#part-xi-complete-system-architecture--data-flow-diagrams)
- [Part XII: Engineering Decisions and Design Rationale](#part-xii-engineering-decisions-and-design-rationale)
- [Part XIII: Limitations, Failure Modes, and Open Problems](#part-xiii-limitations-failure-modes-and-open-problems)
- [Appendix A: Complete Formula Quick-Reference](#appendix-a-complete-formula-quick-reference)
- [Appendix B: Glossary of Technical Terminology](#appendix-b-glossary-of-technical-terminology)

---

## 0. Complete System Inventory & Status Matrix

Before diving into fundamentals, this table prevents any confusion between what is **actually active and confirmed** in our frozen system versus what is **experimental**, **abandoned**, or **only proposed**.

| Component | Exact Status | Source File / Class | Role in System |
|---|---|---|---|
| **Frozen EEG-Only Causal Core (`H1b-Causal v2`)** | **ACTIVE — Confirmatory Frozen** | [ref_c_aad.py](file:///src/models/ref_c_aad.py) (`RefCAADModel`) | 9,766-param boundary-free EEG-conditioned candidate speech-envelope matching (`FC5, T7, CP5, FC6, T8, CP6`). 3 seeds `[42, 100, 2026]` on uniform `52/12/16/20` split. |
| **Causal Mode B Streaming DSP** | **ACTIVE — Training & Real-Time Runtime** | [causal_dsp.py](file:///src/deployment/causal_dsp.py), [streaming_runtime.py](file:///src/deployment/streaming_runtime.py) | Stateful 60 Hz notch, 1–40 Hz bandpass (`sosfilt_zi`), polyphase FIR resampler (`500→64 Hz`), causal bad-ch detector, `good_subset_car`, `rolling_30s` normalizer; 28→8 ERB Gammatone audio path (`16 kHz→64 Hz`). |
| **Continuous 64 Hz Causal IMU Sequence Builder** | **ACTIVE — Training & Eval** | [imu_sequence_builder.py](file:///src/data/imu_sequence_builder.py), [imu_preprocessing.py](file:///src/preprocessing/imu_preprocessing.py) | Trial-continuous gyro bias correction, gravity separation, relative yaw, zero-order hold resampling onto 64 Hz grid (`slow=8→9 ch`, `fast=10→12 ch` with world-vertical yaw). |
| **Bilateral Spatial EEG Encoder (`BiEEG`)** | **ACTIVE — Confirmatory Frozen** | [eeg_spatial_net.py](file:///src/models/eeg_spatial_net.py) (`BilateralSpatialEEGNet`) | 5,952-param shared-weight L/R causal TCN with `[E_L+E_R, E_L−E_R, E_L*E_R]`. **Captures strong gaze-correlated ocular/EEG signals.** |
| **Dual-Path Causal IMU Encoder (`M1v2`)** | **ACTIVE — Confirmatory Frozen** | [imu_dual_path_tcn.py](file:///src/models/imu_dual_path_tcn.py) (`DualPathCausalIMUTCN`) | 22,000-param slow-orientation + fast-motion causal TCN with world-vertical yaw rate and `CausalChannelGroupNorm`. |
| **Joint Cross-Modal Network (`WarmJoint`)** | **ACTIVE — Confirmatory Frozen** | [joint_cross_modal_aad.py](file:///src/models/joint_cross_modal_aad.py) (`JointTemporalCrossModalNet`) | 33,840-param warm-started joint EEG+IMU network with 4 causal 2.5 s segments, `[h_e, h_i, h_e*h_i, h_e−h_i]` interaction, and causal self-attention. |
| **Rich Engineered EEG Features (`RichEEG96`)** | **ACTIVE — Confirmatory Frozen** | [54_stage3_6_confirmatory_audit_and_run.py](file:///scripts/54_stage3_6_confirmatory_audit_and_run.py) (`compute_rich_eeg96`) | 96-dim spectral power, asymmetry, alpha/beta ratio, and connectivity features fed to L2-regularized LogisticRegression (`C=0.02`), strictly fit on `train_52`. |
| **Factorized Late-Fusion Calibrator (`STAGE3_6_FULL_FACTORIZED`)** | **ACTIVE — Confirmatory Frozen** | [54_stage3_6_confirmatory_audit_and_run.py](file:///scripts/54_stage3_6_confirmatory_audit_and_run.py) (`fit_and_evaluate_confirmatory_system`) | Non-negative L-BFGS-B weights fit **strictly on untouched `calibration_16`** combining `H1b_3Seed`, `WarmJoint`, `BiEEG`, `M1v2`, `RichEEG96`, and factorized `(Hemi, Pos)` heads. |
| **Tobii Gaze Stream (`data/gaze`)** | **FORENSIC ONLY — Never Model Input** | [54_stage3_6_confirmatory_audit_and_run.py](file:///scripts/54_stage3_6_confirmatory_audit_and_run.py) (`_try_load_or_extract_gaze_diagnostics`) | Used strictly post-hoc to measure `BiEEG` vs `H1b` accuracy in eye-centered vs eye-eccentric strata. |
| **Live Mode B Packet Replay (`H1b-Causal v2` only)** | **ACTIVE — Implemented & Verified** | [streaming_simulator.py](file:///src/deployment/streaming_simulator.py) | Verified 8,000/8,000 windows, `0` drops, `0` deadline misses (`>5000 ms`), mean latency `901.81 ms` (P95 `1434.64 ms`). |
| **Live Streaming Replay of Full `STAGE3_6_FULL_FACTORIZED`** | **PROPOSED — Not Yet Implemented** | — | Window-level evaluation is complete; end-to-end stateful packet-by-packet replay including IMU + WarmJoint + BiEEG inside `ModeBStreamingRuntime` is future work. |
| **Stage 3.1B Logit-Space Fusion (`M2/M3/M4`)** | **ABANDONED — Superseded** | [stage3_1b_fusion.py](file:///src/models/stage3_1b_fusion.py) | Did not beat static calibration (`45.47% / 45.42% / 45.28%` vs `45.54%`). |
| **ER-AAD Oracle-DOA Late Fusion (Stages 2–2.2)** | **ABANDONED — Superseded** | `scripts/39..41_*.py` | Fixed hand-engineered static DOA fusion gave negligible 10 s gain (`+0.08 to +0.30 pp`) before the continuous 64 Hz TCN approach. |
| **`abs_time_pad` + `zi=0` Causal v1** | **ABANDONED — Bug Fixed** | `causal_dsp.py` (historical) | `zi=0` created a ~15× DC step spike crushing `pos 1–4`; `abs_time_pad` left an 80.73 ms inter-device audio offset uncancelled (`27.8%` vs `40.0%`). |
| **16-Fold LOSO Evaluation (Stages 3.2–3.6)** | **NOT RUN (User-Scoped Out)** | — | Confirmatory claims are explicitly limited to **5-fold within-subject content-disjoint generalization**. |

### High-Level Conceptual Map of Our Current System

Our frozen Stage 3.6 system combines **three distinct, complementary sources of information** to decode which of **4 competing loudspeakers** (`S1, S2, S3, S4`) a listener is attending to inside a 10-second sliding window (`640` samples at `64 Hz`):

1. **Speech-Tracking Signal (`H1b_3Seed`)**: Checks whether the listener's 6-channel temporal EEG rises and falls in sync with each candidate speaker's speech envelope (using candidate audio as input).
2. **Head-Orienting Behavioral Signal (`M1v2`)**: Reads subtle head posture and rotation trajectories from the head-mounted 6-axis IMU (`accelerometer + gyroscope`) in the fixed loudspeaker room.
3. **Gaze-Correlated Ocular/EEG Spatial Signal (`BiEEG`, `RichEEG96`, and EEG branch of `WarmJoint`)**: Reads bilateral left-vs-right voltage differences and spectral patterns across `FC5, T7, CP5` vs `FC6, T8, CP6`. Our forensic Tobii gaze stratification proves this pathway carries strong **gaze-correlated** information (`78.06%` hemisphere accuracy when eyes are turned `≥12°` off-center vs `56.61%` when head is still and eyes are centered `<8°`).

Honest scientific naming matters: **`STAGE3_6_FULL_FACTORIZED` (`49.57%` / `49.60%` 10 s)** is an **audio-backed factorized multimodal attended-speaker decoder** — *not* "pure cortical AAD."

---

## Part I: Scientific and Physical Foundations

### 1.1 Selective Auditory Attention & the "Cocktail Party Problem"

**1. Simple explanation**: Imagine standing in a crowded room where four people are talking at the exact same time. Even though all four voices crash into your ears as one messy mix of sound waves, your brain can zoom in on *one* person's voice and fade out the other three. That ability is called **selective auditory attention**.

**2. Intuition**: It is like tuning a radio dial to one station while three other stations broadcast nearby. Your ears pick up all four signals, just like an antenna picks up every station in the air, but your brain acts as a filter that amplifies the station you care about and suppresses the rest.

**3. Scientific explanation**: Inside the human inner ear (**cochlea**), incoming acoustic pressure waves are separated by frequency into mechanical vibrations along the basilar membrane. These vibrations are converted into electrical impulses traveling up the auditory nerve to the **primary auditory cortex** (Heschl's gyrus, inside the superior temporal gyrus). In multi-talker scenes ("cocktail party problem", Cherry 1953), the brain's **attentional control network** (fronto-parietal cortex) biases auditory cortical neurons so that their slow electrical rhythms (`1–8 Hz`, matching the **syllable-rate amplitude envelope** of speech) phase-lock much more strongly to the **attended speaker** than to the ignored speakers (Ding & Simon 2012; O'Sullivan et al. 2015).

**4. Mathematical formulation**: Let $s_k(t)$ be the acoustic waveform of speaker $k \in \{1, 2, 3, 4\}$, and $e_k(t)$ be its slow amplitude envelope. The acoustic signal entering the ears is the linear mixture:
$$y_{\text{ear}}(t) = \sum_{k=1}^{4} \left(h_k * s_k\right)(t) + \eta_{\text{room}}(t)$$
Under selective attention to speaker $k^*$, the cortical response $r(t)$ tracks the attended envelope more strongly than unattended envelopes:
$$r(t) \approx \left(g_{\text{att}} * e_{k^*}\right)(t) + \sum_{k \neq k^*} \left(g_{\text{unatt}} * e_k\right)(t) + \varepsilon(t), \quad \|g_{\text{att}}\| > \|g_{\text{unatt}}\|$$

**5. Variable-by-variable explanation**:
- $s_k(t)$: Speech pressure wave from speaker $k$ at continuous time $t$ (units: Pascals).
- $h_k$: Acoustic room/head-related impulse response (HRIR) from speaker $k$'s loudspeaker to the listener's ear.
- $*$ : Linear convolution operator (see Part V).
- $e_k(t)$: Slow amplitude envelope of speaker $k$ (dimensionless after normalization).
- $g_{\text{att}}, g_{\text{unatt}}$: Temporal response functions (TRFs) describing how the brain maps attended vs unattended speech envelopes to scalp voltage (typically peaking around `100–250 ms` post-stimulus).
- $\varepsilon(t)$: Background neural activity and measurement noise unrelated to speech.

**6. Worked numerical example**: Suppose speaker 2 is talking at an average syllable rate of `5 Hz` (5 syllables every second). Their speech envelope rises and falls `5` times per second. A listener focusing on speaker 2 shows a small positive correlation of roughly $r \approx 0.02\text{–}0.05$ between a single 10 s EEG window and speaker 2's envelope (after a `~60–200 ms` brain processing lag), whereas correlation with ignored speakers is smaller or near zero.

**7. Implementation mapping**: `H1b-Causal v2` ([ref_c_aad.py](file:///src/models/ref_c_aad.py)) explicitly learns nonlinear versions of $r(t)$ and $e_k(t)$ using temporal CNNs and scores their segment-wise Pearson correlation.

**8. System-level importance**: Without differential neural tracking ($\|g_{\text{att}}\| > \|g_{\text{unatt}}\|$), EEG-audio matching would fall to `25%` random chance (4 speakers).

**9. Failure analysis**: If a listener stops paying attention, zones out, or if speech envelopes are temporally misaligned by even `~80–150 ms` (as we observed with `abs_time_pad` vs `legacy` alignment in our own codebase — costing `~12.2 pp`), the correlation between $r(t)$ and $e_{k^*}(t)$ breaks down.

---

### 1.2 Neurons, Electrical Potentials, Voltage, Impedance & What EEG Measures

**1. Simple explanation**: Your brain is made of roughly 86 billion tiny cells called **neurons**. They talk to each other using tiny electrical signals. **EEG (electroencephalography)** puts small metal discs (**electrodes**) on the outside of your scalp to listen to the combined electrical whisper of millions of neurons working together underneath.

**2. Intuition**: Imagine standing outside a packed football stadium. You cannot hear a single person whispering inside, and you cannot even hear a small group chatting. You can only hear when **tens of thousands of fans cheer in unison** at the exact same moment. Scalp EEG is the microphone outside the stadium.

**3. Scientific explanation**:
- **Single-neuron signaling**: When a neuron receives chemical neurotransmitters at its **dendrites** (branches), tiny ion channels open, allowing charged ions ($\text{Na}^+, \text{K}^+, \text{Cl}^-, \text{Ca}^{2+}$) to cross the cell membrane. This creates a **postsynaptic potential (PSP)** lasting `10–100 ms`. (Fast `1 ms` action potentials/spikes are too brief and cancel out before reaching the scalp.)
- **Current dipoles & alignment**: **Pyramidal neurons** in the cerebral cortex are stacked side-by-side perpendicular to the cortical surface. When thousands fire PSPs synchronously, their microscopic currents add up into a measurable **macroscopic current dipole**.
- **Voltage, current, resistance & impedance**:
  - **Current ($I$, Amperes)** is the flow of electric charge.
  - **Resistance ($R$, Ohms)** opposes direct current (DC). **Impedance ($Z$, Ohms)** generalizes resistance to alternating current (AC), accounting for capacitive effects at the skin-electrode interface.
  - **Voltage ($V$, Volts)** is the electrical **potential difference** between two points: $V_{AB} = \phi_A - \phi_B$. EEG *never* measures absolute voltage at one electrode; it always measures the **difference** between an active electrode and a reference electrode.
- **Volume conduction**: Electrical currents generated in the cortex must pass through cerebrospinal fluid (high conductivity), skull bone (very low conductivity — **~80× lower than brain/scalp**), and skin. The skull acts as a spatial **blurring/low-pass filter**, smearing activity from one brain region across many nearby electrodes.
- **What EEG CANNOT measure**: Deep brain structures (brainstem/thalamus single events), individual neurons, or razor-sharp spatial locations (unlike fMRI/ECoG).

**4. Mathematical formulation**: Ohm's Law for AC bio-potentials (impedance) and the quasi-static volume-conduction forward model:
$$V(f) = I(f) \cdot Z(f), \qquad \mathbf{x}(t) = \mathbf{L}\,\mathbf{s}(t) + \mathbf{n}(t)$$

**5. Variable-by-variable explanation**:
- $V(f), I(f), Z(f)$: Voltage ($\text{V}$), current ($\text{A}$), and complex skin-electrode impedance ($\Omega$) at frequency $f$ ($\text{Hz}$).
- $\mathbf{x}(t) \in \mathbb{R}^{C}$: Measured scalp potential vector across $C$ electrodes (in Volts or $\mu\text{V}$).
- $\mathbf{L} \in \mathbb{R}^{C \times M}$: **Lead-field matrix** mapping $M$ cortical current dipoles to $C$ scalp sensors via head geometry and skull conductivity.
- $\mathbf{s}(t) \in \mathbb{R}^{M}$: True underlying cortical source activity.
- $\mathbf{n}(t) \in \mathbb{R}^{C}$: Non-cortical noise (muscle, eye, line noise, thermal noise).

**6. Worked numerical example**: A typical scalp EEG speech-tracking voltage has amplitude $\approx 5\text{–}20\ \mu\text{V}$ ($5 \times 10^{-6}\text{ to }20 \times 10^{-6}\ \text{V}$). By contrast, a typical eye blink generates `100–500 μV` (up to **100× larger**!), and raw DC electrode-skin offset potentials can reach `10–100 mV` (**10,000× larger**!). That huge dynamic range is why notch/bandpass filtering and steady-state filter initialization (`sosfilt_zi`) are mandatory.

**7. Implementation mapping**: The lead-field blurring explains why our 6-channel temporal montage (`FC5, T7, CP5, FC6, T8, CP6`) captures *both* auditory cortex activity **and** lateralized ocular potentials (EOG) leaking forward from the eyes across the scalp!

**8. System-level importance**: Understanding volume conduction explains our two biggest empirical findings: (a) why 6 well-placed temporal electrodes still capture `~96%` of our full-stack performance, and (b) why `BiEEG` picks up gaze-correlated corneo-retinal dipole signals (`78.06%` hemi accuracy when eyes are eccentric).

**9. Failure analysis**: Poor skin-electrode contact raises impedance $Z$, amplifying `50/60 Hz` power-line interference and thermal noise, lowering the signal-to-noise ratio (SNR), and causing flatline or clipping artifacts caught by our causal bad-channel detector.

---

### 1.3 Scientific Rationale for Our 6-Channel Temporal Montage (`FC5, T7, CP5, FC6, T8, CP6`)

**1. Simple explanation**: Instead of covering the whole head with 32 wires (which looks like a medical shower cap and is impractical for daily wear), we keep only **6 electrodes**: 3 around the **left ear/temple** and 3 around the **right ear/temple** — right where smart glasses or headphones sit.

**2. Intuition**: If you want to hear a conversation inside a room, putting microphones on the walls closest to the speakers (left and right sides) gives you almost everything you need, without wiring the ceiling and floor.

**3. Scientific explanation**: Under the standard **10–20 / 10–10 international electrode naming system**:
- **Letters denote brain region**: `F` = Frontal, `C` = Central, `T` = Temporal (above the ears, directly over auditory cortex), `P` = Parietal.
- **Odd numbers denote Left hemisphere** (`5, 7`), **even numbers denote Right hemisphere** (`6, 8`). Larger numbers sit further down toward the ears.
- Therefore, **`FC5, T7, CP5`** form a compact 3-electrode arc around the **left auditory cortex** (fronto-central, mid-temporal, centro-parietal), and **`FC6, T8, CP6`** form the exact **mirror-image arc** around the **right auditory cortex**.

**4. Mathematical formulation**: Let $\mathbf{x}(t) \in \mathbb{R}^{6}$ be ordered as:
$$\mathbf{x}(t) = \bigl[\underbrace{x_{\text{FC5}}(t),\ x_{\text{T7}}(t),\ x_{\text{CP5}}(t)}_{\text{Left Hemisphere } \mathbf{x}_L(t) \in \mathbb{R}^3},\quad \underbrace{x_{\text{FC6}}(t),\ x_{\text{T8}}(t),\ x_{\text{CP6}}(t)}_{\text{Right Hemisphere } \mathbf{x}_R(t) \in \mathbb{R}^3}\bigr]^\top$$

**5. Implementation mapping**: Frozen constant `FROZEN_H1B_CHANNELS` in [h1b_runtime.py](file:///src/deployment/h1b_runtime.py) and `LEFT_CH_IDX = (0, 1, 2)`, `RIGHT_CH_IDX = (3, 4, 5)` in [eeg_spatial_net.py](file:///src/models/eeg_spatial_net.py).

**6. System-level importance**: This symmetric layout enables (a) wearable around-the-ear hardware feasibility, (b) `BilateralSpatialEEGNet` to compare left and right hemispheres using shared weights, and (c) compact `good_subset_car` referencing.

**7. Failure analysis**: Because there are only 6 electrodes, if even 1 electrode disconnects or clips heavily, 16.7% of spatial coverage is lost; furthermore, because `FC5` and `FC6` lie relatively anterior near the temples, **lateral eye rotations** create a strong opposite-polarity corneo-retinal dipole across `x_L - x_R`.

---

## Part II: EEG, IMU, and Audio Acquisition & Hardware

### 2.1 Dataset Acquisition Pipeline & Known vs Unknown Hardware Specs

Following our strict rule against fabricating unverified specs, the table below lists **exact verified parameters** from the MAESTRO dataset (`aspire-osu/maestro-eeg-dataset`, pinned rev `534710be3a1132a83774bb6a80b7bf3f69a6d511`) and marks unverified physical amplifier internals as **UNKNOWN**.

| Parameter | Verified Value in Repository / Dataset | Source / Verification |
|---|---|---|
| **EEG Raw Sampling Rate ($f_{s,\text{eeg}}$)** | **`500 Hz`** (`Δt = 2.0 ms`) | `EEG_FS_RAW` in `src/preprocessing/eeg_preprocessing.py` |
| **EEG Channels Available / Selected** | `32` available in dataset / **`6` selected** (`FC5, T7, CP5, FC6, T8, CP6`) | `FROZEN_H1B_CHANNELS` |
| **EEG ADC Clipping Threshold** | `ADC_CLIP` constant in `eeg_preprocessing.py` (used by causal bad-channel detector) | `src/preprocessing/eeg_preprocessing.py` |
| **EEG Amplifier Bit Depth / Input-Referred Noise / Hardware Reference & Ground** | **UNKNOWN** (not serialized inside the Hugging Face Parquet metadata we audited) | Do not fabricate |
| **Power-Line Frequency ($f_{\text{line}}$)** | **`60 Hz`** (North America / Ohio State University) | Verified notch filter in [causal_dsp.py](file:///src/deployment/causal_dsp.py) |
| **IMU Device & Stream** | Tobii Pro Glasses 3 **6-axis IMU** (`ax, ay, az` in $\text{m/s}^2$; `gx, gy, gz` in $\text{deg/s}$). Hardware includes a magnetometer, **NOT present/used in `data/imu`**. | Verified Stage 0 IMU audit (`1,598/1,600` valid trials; `S02/eval_077`, `S02/eval_078` missing HTTP 404) |
| **IMU Raw Sampling Rate ($f_{s,\text{imu}}$)** | Median **`120.61 Hz`** (`p05=120.60, p95=120.63, dt_max ≥ 754 ms`, NaN rows & non-monotonic `t` present and cleaned) | Verified Stage 0 IMU audit |
| **Audio Raw Sampling Rate ($f_{s,\text{aud}}$)** | **`16,000 Hz`** (`Δt = 62.5 μs`), 6 physical loudspeakers (`1–4` attendable, `5–6` distractors) | `AUDIO_FS_RAW` + pinned `metadata/audio_layout.json` (`SHA-256: 98df993c...`) |
| **Common Model Grid Rate ($f_s$)** | **`64 Hz`** (`Δt = 15.625 ms`; 10 s = `640` samples; 30 s = `1,920` samples) | `TARGET_FS = 64` across all modules |

### 2.2 Sampling, Nyquist Theorem, Quantization & SNR

**1. Simple explanation**: A continuous brain wave is like a smooth hill. A computer cannot store infinitely many points along the hill, so it takes snapshots at regular ticks (**sampling**). Each snapshot is rounded to the nearest number the computer can store (**quantization**).

**2. Scientific explanation & formulas**:
- **Nyquist–Shannon Sampling Theorem**: To capture a wave of maximum frequency $f_{\max}$ without aliasing (false low-frequency ghosts), you must sample strictly faster than twice $f_{\max}$:
  $$f_s > 2\,f_{\max} \implies f_{\text{Nyquist}} = \frac{f_s}{2}$$
  - At raw `500 Hz`, $f_{\text{Nyquist}} = 250\ \text{Hz}$ (captures EEG + `60 Hz` line noise cleanly).
  - At model `64 Hz`, $f_{\text{Nyquist}} = 32\ \text{Hz}$ (captures delta/theta/alpha/beta speech-tracking bands `1–30 Hz`).
  - **Why anti-aliasing matters**: Before downsampling `500 → 64 Hz`, frequencies above `32 Hz` (especially `60 Hz` power line!) must be removed; otherwise `60 Hz` folds back down to $|60 - 64| = 4\ \text{Hz}$ — right on top of the **theta speech-tracking band**!
- **Signal-to-Noise Ratio (SNR)**:
  $$\text{SNR}_{\text{dB}} = 10 \log_{10}\!\left(\frac{P_{\text{signal}}}{P_{\text{noise}}}\right)$$
  For raw scalp EEG tracking speech, $\text{SNR} \ll 0\ \text{dB}$ (noise power is much larger than speech-tracking signal power), which is why multi-second correlation windows (`10 s = 640 samples`) are needed to average out random noise.

### 2.3 Pinned Speaker Spatial Layout & Multi-Device Synchronization

From the archived verbatim `metadata/audio_layout.json` (`SHA-256: 98df993caedf015b09bc5fc45ca750a8ed4a07c2edbe8ddd647528df10f86978`):

| Speaker Index (0-based) | Speaker Label | Audio Device / Channel | Azimuth (`0°` = front, `+` = right) | Attendable? | Hemisphere Factor | Position Factor |
|---:|---|---|---:|---|---|---|
| `0` | `Speaker 1` | Device 1 / L | **`-67.5°`** | Yes | Left (`0`) | Outer (`1`) |
| `1` | `Speaker 2` | Device 1 / R | **`-22.5°`** | Yes | Left (`0`) | Inner (`0`) |
| `2` | `Speaker 3` | Device 2 / L | **`+22.5°`** | Yes | Right (`1`) | Inner (`0`) |
| `3` | `Speaker 4` | Device 2 / R | **`+67.5°`** | Yes | Right (`1`) | Outer (`1`) |
| — | `Speaker 5` | Device 3 / L | `-135.0°` | No (distractor) | — | — |
| — | `Speaker 6` | Device 3 / R | `+135.0°` | No (distractor) | — | — |

**Critical discovery (`abs_time_pad` vs `legacy` alignment)**: Auditing all 1,600 trials revealed that **Device 2 (`Speakers 3 & 4`)** exhibited a median **`+80.73 ms`** timestamp offset relative to Device 1 in `94.87%` of trials. Canceling that per-trial offset (`align_mode = legacy`) lifted our 5-fold `H1b-Causal v2` training accuracy from **`27.81%`** to **`40.00%`** (`+12.19 pp`), with all 4 speakers balanced across both devices!

---

## Part III: Raw Signals and Complete Causal Signal-Processing Pipeline

Every step below is **strictly causal**: the output at time $t$ depends **only** on inputs at times $\tau \le t$. No zero-phase forward-backward filtering (`filtfilt` / `sosfiltfilt`) and no full-trial z-scoring are used anywhere in the causal pipeline.

### 3.1 EEG Causal DSP Pipeline (`500 Hz → 64 Hz`, 6 Channels)

Source: [causal_dsp.py](file:///src/deployment/causal_dsp.py) (`StatefulCausalEEGPreprocessor`).

**Execution order**:
1. **Channel Selection (`32 → 6 ch`)**: Extracts `[FC5, T7, CP5, FC6, T8, CP6]` in fixed canonical order.
2. **Stateful 60 Hz IIR Notch Filter ($Q = 30$)**:
   - **Intuition**: Removes the constant hum of wall-outlet electricity without touching neighboring brain waves.
   - **Math (Second-Order Sections, SOS)**: Each biquad section $s$ computes:
     $$y[n] = b_0 x[n] + z_1[n-1], \quad z_1[n] = b_1 x[n] - a_1 y[n] + z_2[n-1], \quad z_2[n] = b_2 x[n] - a_2 y[n]$$
   - **Steady-State Initialization (`sosfilt_zi`)**: Initializes filter memory $(z_1[-1], z_2[-1])$ assuming the input started at constant level $x[0]$ rather than `0`.
   - **Failure Analysis (Real Bug We Fixed!)**: Starting from `zi = 0` on a raw EEG channel with a DC offset created a **~15× step-response spike** (`std = 3.080` in `t = 0–1 s` vs `std ≈ 0.21` steady state). Because `rolling_30s` kept that spike in memory for the entire 30 s trial, windows `pos 1–4` were crushed to `std ≈ 0.23`. Adding strictly causal `sosfilt_zi` initialization fixed `pos 1–4` std to `0.934–0.969` and lifted accuracy by `+4.7 pp` on Fold 00!
3. **Stateful 4th-Order Butterworth Bandpass (`1–40 Hz`)**:
   - Removes slow electrode DC drift (`<1 Hz`) and high-frequency noise (`>40 Hz`, muscle/RF) before downsampling. Also initialized with causal `sosfilt_zi` from `y_notch[0]`.
   - **0.5 s Pre-Anchor Warm-Up (`emit_64hz = False`)**: Runs 250 samples @ `500 Hz` prior to $t = 0$ so filter transients settle before the first decision window emits.
4. **Causal Polyphase FIR Resampler (`500 → 64 Hz`)**:
   - Source: `StatefulPolyphaseResampler` in [causal_dsp.py](file:///src/deployment/causal_dsp.py#L43-L130).
   - **Exact Rational Ratio**: $g = \gcd(500, 64) = 4 \implies L = 64/4 = 16$ (upsample), $M = 500/4 = 125$ (downsample).
   - **Virtual Anchor**: Output sample $k$ sits at virtual index $v_k = (k + 1) M - 1$ and reads only input indices $m \le \lfloor v_k / L \rfloor$ — **zero future samples**.
   - **Parameters**: `span_sec = 0.064`, `cutoff_hz = 28.0`, Kaiser window `beta = 5.0`, `group_delay ≈ 32 ms`, exact `n_in_taps = 32` input samples per output tick.
   - **Worked example**: After `5.0 s` (`2,500` EEG samples @ `500 Hz`), exactly `320` samples @ `64 Hz` are emitted. After `10.0 s` (`5,000` samples), exactly `640` samples are emitted.
5. **Causal Rolling Bad-Channel Detector + `good_subset_car`**:
   - Tracks `ADC_CLIP`, flatline variance, and high-frequency `diff-MAD` using **only past/current samples**.
   - **Common Average Reference (CAR)** subtracts the instantaneous mean of *good* channels at time $n$:
     $$x_c^{\text{CAR}}[n] = x_c[n] - \frac{1}{|\mathcal{G}[n]|} \sum_{j \in \mathcal{G}[n]} x_j[n]$$
   - **Why**: Cancels common-mode electrical pickup shared equally across all scalp electrodes.
6. **Causal `rolling_30s` Online Z-Scoring (`CausalOnlineNormalizer`)**:
   - Maintains a rolling FIFO buffer of at most `30 s × 64 Hz = 1,920` past samples per channel:
     $$\tilde{x}_c[n] = \frac{x_c[n] - \mu_c^{\text{past}}[n]}{\max(\sigma_c^{\text{past}}[n], \varepsilon)}$$
   - **Why**: Neural networks train best on zero-mean, unit-variance inputs, and online per-channel normalization prevents subject/impedance gain drift.

### 3.2 Audio Causal Gammatone DSP Pipeline (`16 kHz → 64 Hz`, 4 Speakers × 8 Bands)

1. **28-Channel ERB Gammatone Filterbank (`50–5000 Hz`)**: Mimics the human cochlea's frequency selectivity — narrow filters at low frequencies, wider filters at high frequencies (Equivalent Rectangular Bandwidth, ERB scale).
2. **Half-Wave Rectification + Power Compression**: $\max(y, 0)^{\gamma}$ extracts the positive acoustic envelope and compresses loud-vs-quiet dynamic range (like cochlear hair cells).
3. **Grouping into 8 Subbands**: Averages adjacent Gammatone channels into `M = 8` speech-frequency subbands per speaker (`4 × 8 = 32` streams total).
4. **Causal 4th-Order 20 Hz Low-Pass (`sosfilt`)**: Strips rapid carrier oscillations, leaving smooth speech-envelope fluctuations.
5. **Causal Polyphase FIR Resampler (`16,000 → 64 Hz`)**: Matches the exact EEG `64 Hz` clock (`span_sec = 0.064`, `group_delay ≈ 32 ms`).
6. **Causal `rolling_30s` Online Z-Scoring**: Per speaker, per band.
7. **Window-Level Modulation Equalization (`4–8 Hz`) & Quantile Matching (`qmatch`)**:
   - Applied strictly inside `[T − 10 s, T]` with **zero future samples**.
   - **Why**: Forces all 4 competing speaker envelopes to share identical amplitude distributions and `4–8 Hz` modulation energy so the model **cannot cheat** by picking the loudest or most dynamic speaker!
   - **Verified Shortcut Gate**: An audio-only probe on these features achieves just **`0.2696`** (near `0.2500` chance; gate requires `≤ 0.28`).

### 3.3 Continuous 64 Hz Causal IMU Pipeline (`~120.6 Hz → 64 Hz`)

Source: [imu_sequence_builder.py](file:///src/data/imu_sequence_builder.py) + world-vertical yaw extension in [54_stage3_6_confirmatory_audit_and_run.py](file:///scripts/54_stage3_6_confirmatory_audit_and_run.py) (`compute_world_yaw`).

1. **Cleaning**: Drop non-finite timestamps/NaN rows, sort monotonically by timestamp `t` (Tobii recordings contained 38 non-monotonic jumps and ~7% NaN rows in sample trials!).
2. **Trial-Continuous Quiet-Only Gyro Bias Correction**: Estimates constant sensor drift $\mathbf{b}_g$ during the quiet initialization window (`t_rel ≤ 0.5 s`, speed `< 6.0 deg/s`, `≥ 12` samples) and updates very slowly (`bias_alpha = 0.005`) only when stationary (`< 2.0 deg/s`). State is **never reset** at overlapping window edges (`5, 10, 15, 20 s`).
3. **Causal Gravity Separation (`2nd-order Butterworth LP at 1.0 Hz`, `sosfilt_zi`)**:
   - Slow component $\mathbf{a}_{\text{grav}}[n]$ estimates Earth's gravity vector (`‖a_grav‖ ≈ 9.81 m/s²`), giving unit direction $\hat{\mathbf{u}}_g = \mathbf{a}_{\text{grav}} / \|\mathbf{a}_{\text{grav}}\|$, `pitch_rad`, and `roll_rad`.
   - Fast residual $\mathbf{a}_{\text{dyn}}[n] = \mathbf{a}[n] - \mathbf{a}_{\text{grav}}[n]$ isolates quick linear head accelerations.
4. **Gravity-Projected World-Vertical Yaw Rate (`M1v2` upgrade!)**:
   - **Why**: If a listener tilts their head forward (`pitch ≠ 0`), raw sensor-axis `gz` mixes pitch/yaw/roll. Projecting corrected angular velocity onto the estimated gravity unit vector extracts true **horizontal left/right head-turning rate**:
     $$\omega_{\text{up}}[n] = \mathbf{g}_{\text{corr}}[n] \cdot \hat{\mathbf{u}}_g[n], \qquad \psi_{\text{world}}[n] = \sum_{j=0}^{n} \omega_{\text{up}}[j]\,\Delta t$$
   - Also accumulates total angular excursion `cum_abs_yaw = ∑ |ω_up| Δt · 0.2`.
5. **Causal 20 Hz Anti-Alias Low-Pass + Fixed Physical Unit Scaling**:
   - **NO per-window z-scoring!** Z-scoring IMU would erase the difference between holding still and turning sharply! Instead, fixed constants scale gyro by `30.0 deg/s` and acceleration by `9.81 m/s²`.
6. **Causal Zero-Order Hold (ZOH) Resampling onto `64 Hz` Grid (`t_grid = [0, 1/64, …, 1919/64]`)**:
   - Selects the most recent sample with `t_src ≤ t_grid[k]` (`sample_valid = 1.0`, else `0.0`).
   - Missing trials (`S02/eval_077`, `S02/eval_078`) emit **exact zeros** with `has_imu = False` (`10` of `8,000` windows).

---

## Part IV: Feature Extraction and Representations

Every tensor entering our frozen Stage 3.6 models has exact shape and physical meaning:

| Tensor Name | Shape per Window | Physical Contents | Consumed By |
|---|---|---|---|
| **Causal EEG (`eeg_w`)** | `(640, 6)` `float32` | 10 s @ `64 Hz` of `[FC5, T7, CP5, FC6, T8, CP6]`, notch+bandpass+CAR+`rolling_30s` z-scored | `H1b_3Seed`, `BiEEG`, `WarmJoint`, `RichEEG96` |
| **Candidate Audio (`aud_w`)** | `(4, 640, 8)` `float32` | 4 candidate speakers × 10 s @ `64 Hz` × 8 ERB Gammatone subbands (`modeq4_8 + qmatch`) | `H1b_3Seed` **ONLY** |
| **IMU Slow (`sv2`)** | `(640, 9)` `float32` | `[grav_x, grav_y, grav_z, pitch_rad, roll_rad, rel_yaw_rad, bias_valid, sample_valid, world_yaw_rad]` | `M1v2`, `WarmJoint` |
| **IMU Fast (`fv2`)** | `(640, 12)` `float32` | `[gx, gy, gz, ax_dyn, ay_dyn, az_dyn, a_dyn_mag, g_mag, ang_rate_diff, sample_valid, omega_up, cum_abs_yaw]` | `M1v2`, `WarmJoint` |
| **Rich EEG Spectral (`X_rich`)** | `(96,)` `float32` | Computed per window via Hann-windowed `rfft` (4 bands: `θ 4–8, α 8–12, lβ 12–20, hβ 20–30 Hz`): log relative band power, per-pair L/R asymmetry `(P_L−P_R)/(P_L+P_R)`, global hemi asymmetry, 4 sub-segment temporal asymmetries (`2.5 s` quarters), anterior–posterior ratios (`FC−CP`), and 6×6 pairwise correlation matrix upper triangle + intra/inter-hemisphere mean correlations. | `RichEEG96` (L2 LogisticRegression) |

**Explicit Bilateral Representation (`BiEEG` & `WarmJoint`)**:
Given shared-weight causal embeddings $\mathbf{E}_L, \mathbf{E}_R \in \mathbb{R}^{12}$ for the left (`FC5, T7, CP5`) and right (`FC6, T8, CP6`) hemispheres:
$$\mathbf{E}_{\text{spatial}} = \bigl[\underbrace{\mathbf{E}_L + \mathbf{E}_R}_{\text{common activity}},\quad \underbrace{\mathbf{E}_L - \mathbf{E}_R}_{\text{hemispheric lateralization}},\quad \underbrace{\mathbf{E}_L \odot \mathbf{E}_R}_{\text{bilateral interaction}}\bigr] \in \mathbb{R}^{36}$$
This makes left-vs-right polarity differences directly readable by a linear head (`bias=False`).


---

## Part V: Mathematical Foundations (Algebra to Optimization)

Every formula used in `gaze_aad` builds on a small set of core mathematical ideas. Below, each is explained from 10th-grade intuition to the exact equation and its exact role in our code.

### 5.1 Scalars, Vectors, Matrices, and Tensors

- **Simple explanation**: A **scalar** is one number (`9.81`). A **vector** is a list of numbers (`[FC5, T7, CP5]`). A **matrix** is a grid/table of numbers (`640 rows × 6 columns`). A **tensor** is a stack of tables (`32 windows × 640 time steps × 6 channels`).
- **Analogy**: A single thermometer reading (scalar) → 6 thermometers in a room (vector) → 6 thermometers recorded every second for a minute (matrix) → the same table recorded for 32 different rooms (3D tensor).
- **In our code**: A training batch of EEG has shape `(B, T, C) = (32, 640, 6)`; candidate audio has shape `(B, K, T, M) = (32, 4, 640, 8)`.

### 5.2 Dot Product, Norms, Mean, Variance, and Pearson Correlation

**1. Simple explanation**: **Pearson correlation** measures whether two wiggly lines go up and down together (`+1`), go opposite ways (`−1`), or have nothing to do with each other (`0`).

**2. Intuition**: Two friends walking on a trampoline. If they bounce up together and down together at every second, their correlation is `+1`. If one bounces up exactly when the other drops, it is `−1`.

**3. Mathematical formulation**: Given two discrete sequences $\mathbf{b} = (b_1,\dots,b_T)$ and $\mathbf{a} = (a_1,\dots,a_T)$:
$$\bar{b} = \frac{1}{T}\sum_{t=1}^{T} b_t, \qquad \tilde{b}_t = b_t - \bar{b}, \qquad \|\tilde{\mathbf{b}}\|_2 = \sqrt{\sum_{t=1}^{T} \tilde{b}_t^2}$$
$$r(\mathbf{b}, \mathbf{a}) = \frac{\tilde{\mathbf{b}} \cdot \tilde{\mathbf{a}}}{\|\tilde{\mathbf{b}}\|_2\,\|\tilde{\mathbf{a}}\|_2 + \varepsilon} = \frac{\sum_{t=1}^{T}(b_t - \bar{b})(a_t - \bar{a})}{\sqrt{\sum_{t=1}^{T}(b_t - \bar{b})^2}\sqrt{\sum_{t=1}^{T}(a_t - \bar{a})^2} + \varepsilon}$$

**4. Worked numerical example**:
Suppose $\mathbf{b} = [1, 3, 5]$ and $\mathbf{a} = [2, 6, 10]$:
- $\bar{b} = 3 \implies \tilde{\mathbf{b}} = [-2, 0, +2]$, $\|\tilde{\mathbf{b}}\|_2 = \sqrt{4 + 0 + 4} = \sqrt{8} \approx 2.828$.
- $\bar{a} = 6 \implies \tilde{\mathbf{a}} = [-4, 0, +4]$, $\|\tilde{\mathbf{a}}\|_2 = \sqrt{16 + 0 + 16} = \sqrt{32} \approx 5.657$.
- Dot product: $(-2)(-4) + (0)(0) + (2)(4) = 8 + 0 + 8 = 16$.
- $r = 16 / (\sqrt{8}\cdot\sqrt{32}) = 16 / \sqrt{256} = 16 / 16 = \mathbf{+1.0}$.

**5. In our code**: `SegmentedCouplingHead` in [ref_c_aad.py](file:///src/models/ref_c_aad.py#L150-L170) splits the `578`-sample cropped latent EEG $\mathbf{b}$ and audio $\mathbf{a}_k$ into **`5` segments** and computes Pearson correlation across all `16` latent channels (`5 × 16 = 80` correlation numbers per candidate speaker!).

### 5.3 Convolution & Dilated Causal Convolution

**1. Simple explanation**: A **1D convolution** slides a tiny stencil (**kernel**) of weights across a time series. At each step, it multiplies the stencil by the values underneath and adds them up. A **causal** convolution only looks **backward in time** (never to the right/future). A **dilated** convolution spaces the stencil's teeth apart so it can see farther back using very few weights.

**2. Intuition**: Reading a sentence through a comb held over the page — dilation skips every few letters so a 3-tooth comb can compare words across a whole paragraph!

**3. Mathematical formulation**: For input $x[t]$, kernel weights $w[j]$ ($j = 0,\dots,k-1$), and dilation $d$:
$$y_{\text{causal}}[t] = \sum_{j=0}^{k-1} w[j]\cdot x[t - d \cdot j]$$
In PyTorch, this is implemented by **left-only padding** of `pad = d * (k - 1)` zeros and `padding=0` on `Conv1d`.

**4. Receptive field (exact formula)**: Stacking $L$ layers with kernel sizes $k_\ell$ and dilations $d_\ell$:
$$\mathrm{RF} = 1 + \sum_{\ell=1}^{L} d_\ell\,(k_\ell - 1)$$
- `RefCAADModel` (`k=3`, `d=[1,2,4,8,16]`): $\mathrm{RF} = 1 + 2(1+2+4+8+16) = \mathbf{63}$ samples (`~0.98 s @ 64 Hz`).
- `BilateralSpatialEEGNet` (`k=[5,11,21]`, `d=[1,2,4]`): $\mathrm{RF} = 1 + 1(4) + 2(10) + 4(20) = \mathbf{105}$ samples (`~1.64 s @ 64 Hz`).
- `DualPathCausalIMUTCN` slow path (`k=[7,15,31]`, `d=[1,2,4]`): $\mathrm{RF} = 1 + 1(6) + 2(14) + 4(30) = \mathbf{155}$ samples (`~2.42 s @ 64 Hz`).
- `DualPathCausalIMUTCN` fast path (`k=[3,7,15]`, `d=[1,2,4]`): $\mathrm{RF} = 1 + 1(2) + 2(6) + 4(14) = \mathbf{71}$ samples (`~1.11 s @ 64 Hz`).

### 5.4 Fourier Transform (`rfft`) & Power Spectral Density (PSD)

- **Simple explanation**: A prism splits white light into rainbow colors. The **Fourier Transform** splits a messy brain wave into how much slow wave (`4–8 Hz` theta), medium wave (`8–12 Hz` alpha), and fast wave (`12–30 Hz` beta) are inside it.
- **Discrete formula** (length-$T$ window with Hann taper $h[n]$):
  $$X[k] = \sum_{n=0}^{T-1} h[n]\,(x[n] - \bar{x})\,e^{-i 2\pi k n / T}, \qquad P[k] = |X[k]|^2$$
- **Frequency bin spacing**: $\Delta f = f_s / T = 64 / 640 = \mathbf{0.1\ \text{Hz}}$ per bin (for full 10 s windows in `compute_rich_eeg96`).

### 5.5 Softmax, Sigmoid, Cross-Entropy, and Bits

**1. Softmax** turns 4 raw score numbers (**logits**) $z_1, z_2, z_3, z_4$ into 4 probabilities that sum to `1.0` (using the `max(z)` subtraction trick for numerical stability so `exp` never overflows):
$$p_k = \frac{e^{z_k - m}}{\sum_{j=1}^{4} e^{z_j - m}}, \qquad m = \max_j z_j$$
- **Worked example**: If logits are $\mathbf{z} = [2, 1, 0, -1]$, $m = 2$, $\tilde{\mathbf{z}} = [0, -1, -2, -3]$, $e^{\tilde{\mathbf{z}}} \approx [1.000, 0.368, 0.135, 0.050]$, sum $= 1.553 \implies \mathbf{p} \approx [0.644, 0.237, 0.087, 0.032]$.

**2. Cross-Entropy (in bits)** measures how surprised the model is by the true speaker $y^*$:
$$\mathrm{CE}_{\text{bits}} = -\log_2(p_{y^*})$$
- **Uniform guessing** ($p = 0.25$): $-\log_2(0.25) = \mathbf{2.000\ \text{bits}}$.
- **Perfect certainty** ($p = 1.00$): $-\log_2(1.00) = \mathbf{0.000\ \text{bits}}$.
- **Information skill**: $\mathrm{Skill} = 2.000 - \mathrm{CE}_{\text{bits}}$ (higher is better). Our `STAGE3_6_FULL_FACTORIZED` achieves `1.65246 bits` (**`+0.34754 bits`** of skill over guessing!).

### 5.6 Derivatives, Gradients, Chain Rule & AdamW Optimization

- **Simple explanation**: Learning is like rolling a ball downhill in the dark. The **gradient** $\nabla_\theta \mathcal{L}$ tells you which direction is uphill, so you step the *opposite* way to lower the loss $\mathcal{L}$.
- **Update rule (AdamW)**: Tracks running averages of the gradient $m_t$ (momentum) and squared gradient $v_t$ (adaptive step size), plus decoupled weight decay $\lambda$:
  $$\theta_{t+1} = (1 - \eta \lambda)\,\theta_t - \eta\,\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}$$
- **Gradient clipping**: `clip_grad_norm_(params, 1.0)` prevents rare exploding gradients from destabilizing training.

---

## Part VI: Complete Machine Learning Architectures (Exact Reconstruction)

All parameter counts below were **computed directly from the live Python classes** (zero estimates).

### 6.1 `H1b-Causal v2`: `RefCAADModel` (**`9,766` trainable parameters**)

Source: [ref_c_aad.py](file:///src/models/ref_c_aad.py).

- **Input**: `eeg` `(B, 640, 6)` + `audio` list of 4 tensors each `(B, 640, 8)` + slot permutation `spk_of_slot` `(B, 4)`.
- **Symmetrical Centre Cropping**: `receptive_field = 63` $\implies$ `crop_width = 31` samples trimmed from each end $\implies$ cropped temporal length **`T_crop = 640 - 62 = 578`** samples (`~9.03 s`), completely eliminating boundary padding artifacts from the correlation!
- **Exact parameter breakdown (`9,766` total)**:

| Subsystem | Layer Details | Output Shape | Exact Params |
|---|---|---|---:|
| **`band_logits`** | Learnable softmax weights over 8 Gammatone bands | `(8,)` | **`8`** |
| **EEG `spatial_conv`** | `Conv1d(6 → 8, k=1)` | `(B, 8, 640)` | `56` |
| **EEG `convs[0..4]`** | 5× dilated `Conv1d` (`k=3`, `d=[1,2,4,8,16]`, `8→16→16→16→16→16`) + `GroupNorm(4, 16)` | `(B, 16, 640)` | `3,696` |
| **EEG `projs.eeg`** | `Linear(16 → 16)` + centre crop `578` | `(B, 578, 16)` | **`272`** |
| **Audio `audio_encoder`** | Shared across all `4 × 8 = 32` `(speaker, band)` streams: 5× dilated `Conv1d(k=3, d=[1,2,4,8,16], 1→16→…→16)` + `GroupNorm` + centre crop `578` | `(B, 4, 8, 578, 16)` | **`3,360`** |
| **Coupling `head`** | `SegmentedCouplingHead(n_segments=5, d=16)`: `log_tau` (1) + `w` (16) + `seg_w` (`80→1`) | `(B, 4)` | **`97`** |
| **Spatial `spatial_heads.eeg`** | `Linear(32→32) → ReLU → Linear(32→4)` on `[mean, std]` of `brain_enc` (gated by `zero_eeg → 25%`) | `(B, 4)` | **`1,188`** |
| **Adversary (train-only)** | Gradient-reversal MLP (`32→32→1`) preventing audio-only shortcut memorization | `(B,)` | **`1,089`** |
| **TOTAL** | **`RefCAADModel` (`H1b-Causal v2`)** | **`(B, 4)` logits** | **`9,766`** |

```mermaid
flowchart LR
    E["EEG (B, 640, 6)"] --> EC["Spatial 1x1 + 5x Dilated Conv (RF=63) + Crop"] --> BE["brain_enc (B, 578, 16)"]
    A["4×8 Audio (B, 4, 640, 8)"] --> AC["Shared Audio Conv (RF=63) + Crop"] --> AE["aud_enc (B, 4, 8, 578, 16)"]
    BE --> SH["SegmentedCouplingHead (5 segs × 16d = 80 corr)"]
    AE --> SH
    BW["band_logits (8,) softmax"] --> SH
    SH --> CL["couple_logits (B, 4)"]
    BE --> SP["spatial_heads.eeg (gathered by spk_of_slot)"]
    CL --> ADD["+ (fused logits)"]
    SP --> ADD
```

### 6.2 `CausalChannelGroupNorm` & `CausalConv1dBlock` (Zero-Leakage Building Block)

Source: [imu_dual_path_tcn.py](file:///src/models/imu_dual_path_tcn.py#L26-L77).

- **Why standard `nn.GroupNorm` leaked**: PyTorch's built-in `nn.GroupNorm` computes mean/std across the **entire time axis `T=640`**, leaking future statistics into early timesteps!
- **Our fix (`CausalChannelGroupNorm`)**: Normalizes each `(group g, timestep t)` **strictly across channels** using bias-free RMS normalization:
  $$\hat{x}_{g,c,t} = \frac{x_{g,c,t}}{\sqrt{\frac{1}{C_g}\sum_{c' \in g} x_{g,c',t}^2 + \varepsilon}}$$
- **Exact Zero-Input Neutrality**: Because **every** convolution, projection, and head in `BiEEG`, `M1v2`, and `WarmJoint` uses **`bias=False`** and `CausalChannelGroupNorm` has **zero shift**, passing all-zero input yields **exact `0.00e+00` logits** (`25.00%` uniform chance)!

### 6.3 `BilateralSpatialEEGNet` (**`5,952` trainable parameters**)

Source: [eeg_spatial_net.py](file:///src/models/eeg_spatial_net.py).

| Layer | Input Shape | Output Shape | Exact Params |
|---|---|---|---:|
| `hemi_encoder.in_proj` (`Conv1d 3→12, k=1, bias=False`) — shared L/R | `(B, 3, 640)` | `(B, 12, 640)` | `36` |
| `blocks[0..2]` (`k=[5,11,21], d=[1,2,4], C=12, bias=False`, residual + GELU) | `(B, 12, 640)` | `(B, 12, 640)` | `5,328` |
| `attn_score` (`Conv1d 12→1`) + `out_proj` (`Linear 24→12`) on `[mean, attn]` | `(B, 12, 640)` | `(B, 12)` | `300` |
| Bilateral combine `[E_L+E_R, E_L−E_R, E_L*E_R]` | `2 × (B, 12)` | `(B, 36)` | `0` |
| `hemi_head` (`36→2`), `ecc_head` (`36→2`), `spk_head` (`36→4`) (`bias=False`) | `(B, 36)` | `(B,2)/(B,2)/(B,4)` | `288` |
| **TOTAL** | **`(B, 640, 6)`** | **3 heads** | **`5,952`** |

### 6.4 `DualPathCausalIMUTCN` (`M1v2` World-Yaw, **`22,000` trainable parameters**)

Source: [imu_dual_path_tcn.py](file:///src/models/imu_dual_path_tcn.py).

- **Slow orientation path** (`slow_in_ch=9`, `k=[7,15,31]`, `d=[1,2,4]`, `hidden=16`, `RF=155` = `2.42 s`): `144 + 13,568 + 528 = 14,240` params.
- **Fast motion path** (`fast_in_ch=12`, `k=[3,7,15]`, `d=[1,2,4]`, `hidden=16`, `RF=71` = `1.11 s`): `192 + 6,400 + 528 = 7,120` params.
- **Fusion projection** (`Linear 32→16, bias=False` + `GELU`): `512` params.
- **Heads** (`spk 16→4`, `hemi 16→2`, `ecc 16→2`, all `bias=False`): `128` params.
- **Total**: **`22,000` params**.

### 6.5 `JointTemporalCrossModalNet` (`WarmJoint`, **`33,840` trainable parameters**)

Source: [joint_cross_modal_aad.py](file:///src/models/joint_cross_modal_aad.py).

1. **Encoders (warm-started from fold-local `train_52` `BiEEG` + `M1v2`)**:
   - `eeg_hemi_enc`: `5,664` params (shared L/R temporal features → mean-pooled into **4 causal 2.5 s tokens**: `[0:160], [160:320], [320:480], [480:640]`).
   - `imu_slow_enc`: `14,240` params; `imu_fast_enc`: `7,120` params (also pooled into 4 causal 2.5 s tokens, **masked by `has_imu`**).
2. **Token projections**: `eeg_tok_proj (36→24)` = `864` params; `imu_tok_proj (32→24)` = `768` params.
3. **Cross-modal interaction per 2.5 s segment $s \in \{0,1,2,3\}$**:
   $$\mathbf{h}_s^{\text{tok}} = \mathrm{GELU}\!\Bigl(\mathbf{W}_{\text{cross}}\bigl[\mathbf{h}_{e,s},\ \mathbf{h}_{i,s},\ \mathbf{h}_{e,s}\odot\mathbf{h}_{i,s},\ \mathbf{h}_{e,s}-\mathbf{h}_{i,s}\bigr]\Bigr) \in \mathbb{R}^{24}$$
   (`cross_proj`: `96 → 24` = `2,304` params).
4. **Strictly Causal Segment Self-Attention (`CausalSegmentSelfAttention`, `2,304` params)**:
   - Upper-triangular mask fills `j > i` with `-1e4`, so segment `s` attends **only** to segments `0..s` (zero future leakage!).
   - Pools `[mean_all_4_segs, final_seg]` → `48`-dim decoder vector.
5. **Factorized Spatial Decoder (`384` head params + `192` aux head params)**:
   $$\mathbf{z}_{\text{joint}} = \mathbf{z}_{\text{4spk}} + \frac{1}{2}\Bigl[(z_{h,R} - z_{h,L})\,[-0.5, -0.5, +0.5, +0.5] + (z_{e,\text{Out}} - z_{e,\text{In}})\,[+0.5, -0.5, -0.5, +0.5]\Bigr]$$
- **Total**: **`33,840` params**.

### 6.6 Stage 3.6 Factorized Late-Fusion Calibrator (`STAGE3_6_FULL_FACTORIZED`)

Fit **exclusively on the 16 mutually-untouched `calibration` contents** per fold via bounded L-BFGS-B (`w ≥ 0`, L2 penalty `2e-3`):
1. Fit binary non-negative weights $\mathbf{w}_h \in \mathbb{R}^5_{\ge 0}$ on hemisphere margins $(z_R - z_L)$ from `[H1b_3Seed, WarmJoint, BiEEG, M1v2, RichEEG96]`.
2. Fit binary non-negative weights $\mathbf{w}_e \in \mathbb{R}^5_{\ge 0}$ on position margins $(z_{\text{Out}} - z_{\text{In}})$ from the same 5 branches.
3. Reconstruct factorized 4-speaker logits $\mathbf{f}_4 = \text{fac}_4(\mathbf{w}_h^\top \mathbf{d}_h,\ \mathbf{w}_e^\top \mathbf{d}_e)$.
4. Fit final 6 non-negative 4-speaker weights $\mathbf{w}_4 \in \mathbb{R}^6_{\ge 0}$ over `[H1b_3Seed, WarmJoint, BiEEG, M1v2, RichEEG96, f_4]` minimizing multiclass cross-entropy on `calibration_16`.

---

## Part VII: Training Methodology & Every Loss Function

### 7.1 `H1b-Causal v2` Objective (`loss_mode = "L3"`, `lambda_nce = 0.3`)

Sources: [maestro_losses.py](file:///src/models/maestro_losses.py) + [wave1_losses.py](file:///src/training/wave1_losses.py).

$$\mathcal{L}_{L3} = \mathcal{L}_{\text{task}} + 0.3\,\mathcal{L}_{\text{aux}} + 1.0\,\mathcal{L}_{\text{CLIP}} + 0.5\,\mathcal{L}_{\text{null}} + 0.1\,\mathcal{L}_{\text{VIC}} + 0.3\,\mathcal{L}_{\text{adv}} + 0.3\,\mathcal{L}_{\text{within-NCE}}$$

- **$\mathcal{L}_{\text{task}}$**: Label-smoothed (`0.1`) 4-class cross-entropy on fused slot logits.
- **$\mathcal{L}_{\text{aux}}$**: Cross-entropy on the EEG spatial head (`spk_label`).
- **$\mathcal{L}_{\text{CLIP}}$ (Trial-aware symmetric contrastive loss)**: Matches each window's `brain_enc` to its own `audio_pos` against same-subject, **different-trial** negatives inside the single-listener batch (`SubjectBatchSampler`, batch size `32`).
- **$\mathcal{L}_{\text{null}}$ (Zero-EEG & permuted-EEG hinge)**: Softplus margin (`0.5`) forcing $s_{\text{real}} > s_{\text{zero}} + 0.5$ and $s_{\text{real}} > s_{\text{perm}} + 0.5$.
- **$\mathcal{L}_{\text{VIC}}$ (Anti-collapse)**: Prevents latent channels from collapsing to constant values (variance floor `0.5`) or becoming redundant (off-diagonal covariance penalty `0.04`).
- **$\mathcal{L}_{\text{adv}}$ (Adversary)**: Gradient-reversal loss punishing audio-only speaker shortcuts.
- **$\mathcal{L}_{\text{within-NCE}}$ (`lambda_nce = 0.3`, `smoothing = 0.05`)**: Direct 4-way InfoNCE strictly on `couple_logits`, forcing pure EEG–audio matching to beat the 3 competing talkers inside the same window!

### 7.2 `WarmJoint` Two-Phase Pretrain + Differential-LR Fine-Tuning

1. **Pretrain `BiEEG` (`max 22 ep`, `lr=1.2e-3`, `wd=3e-2`, early-stop patience `8` on `inner_val_12` CE)**:
   $$\mathcal{L}_{\text{BiEEG}} = \mathrm{CE}(\mathbf{z}_{\text{spk}}, y;\,0.05) + 0.2\,\mathrm{CE}(\mathbf{z}_h, y_h) + 0.2\,\mathrm{CE}(\mathbf{z}_e, y_e)$$
2. **Pretrain `M1v2` (`max 38 ep`, `lr=1.5e-3`, `wd=2e-2`, valid IMU windows only)**:
   $$\mathcal{L}_{\text{M1v2}} = \mathrm{CE}(\mathbf{z}_{\text{spk}}, y;\,0.05) + 0.15\,\mathrm{CE}(\mathbf{z}_h, y_h) + 0.15\,\mathrm{CE}(\mathbf{z}_e, y_e)$$
3. **Warm-Start `JointTemporalCrossModalNet` (`max 28 ep`, differential LRs: `lr_enc = 3e-4`, `lr_head = 1.5e-3`)**:
   - **Modality dropout** during training: `20%` drop IMU (`has_imu=0`), `15%` drop EEG (`eeg=0`) so neither branch starves the other!
   - Loss: `CE_joint (ls=0.05) + 0.25 CE_hemi + 0.35 CE_ecc + 0.15 CE_eeg_aux + 0.15 CE_imu_aux`.

### 7.3 Worked 1-Step Training Iteration Example

1. Take a batch of `B = 128` windows strictly from the `52` `train` contents (`eeg: (128, 640, 6)`, `sv2: (128, 640, 9)`, `fv2: (128, 640, 12)`).
2. Suppose window 0 has true label `y = 2` (`Speaker 3`: Right=`1`, Inner=`0`).
3. Suppose the model predicts `logits_joint = [0.2, 0.3, 0.9, 0.1]` $\implies$ softmax probabilities $\mathbf{p} \approx [0.197, 0.218, \mathbf{0.397}, 0.178]$.
4. Cross-entropy loss (without smoothing): $-\ln(0.397) \approx 0.924\ \text{nats}$ (`1.333 bits`).
5. Backpropagation computes $\partial \mathcal{L} / \partial z_k = p_k - y_k \implies [+0.197, +0.218, \mathbf{-0.603}, +0.178]$ — pushing the true speaker logit *up* and the 3 distractors *down*!
6. Optimizer steps weights via AdamW and repeats until `inner_val_12` CE stops improving for `8` consecutive epochs.


---

## Part VIII: Dataset and Experimental Methodology

### 8.1 MAESTRO Dataset Structure

- **Source**: `aspire-osu/maestro-eeg-dataset`, pinned commit `534710be3a1132a83774bb6a80b7bf3f69a6d511`.
- **Participants**: `16` listeners (`S01..S16`).
- **Trials**: `100` main 30-second trials per listener = **`1,600` trials total**, perfectly balanced (`400` trials per attended speaker `S1..S4`).
- **Windowing**: `10.0 s` windows (`640` samples @ `64 Hz`) with `5.0 s` hop (`320` samples) $\implies$ **`5` overlapping windows per trial** (`[0–10], [5–15], [10–20], [15–25], [20–30] s`) = **`8,000` windows total** (`7,990` with valid IMU; `S02/eval_077` and `S02/eval_078` missing HTTP 404).

### 8.2 What Our Uniform `52 / 12 / 16 / 20` Split Proves (and Does NOT Prove)

Saved deterministically in `split_manifest_52_12_16_20.json` (`SHA-256: 834a6878302eea59...`):
- **`train` (`52` contents / `4,160` windows)**: Trains **every** component (`H1b` ×3, `BiEEG` ×5, `M1v2` ×5, `WarmJoint` ×5, `RichEEG96`).
- **`inner_val` (`12` contents / `960` windows)**: Neural checkpoint early stopping only (`RichEEG96` excluded).
- **`calibration` (`16` contents / `1,280` windows)**: Mutually untouched by **all** model weights and checkpoint selection; fits temperatures and factorized fusion weights on the true multi-seed averages.
- **`outer_test` (`20` contents / `1,600` windows per fold; `8,000` pooled)**: Evaluated strictly once.

**Critical Generalization Distinction**:
| Evaluation Type | Held-Out Axis | Tested in Stage 3.6? |
|---|---|---|
| **Within-subject content-disjoint** | New spoken stories / audio content (same 16 listeners, same room) | **YES — Confirmed** |
| **Leave-One-Subject-Out (LOSO)** | Completely unseen human listeners | **NO** (explicitly scoped out) |
| **Cross-room / new speaker layout** | Different loudspeaker positions or room acoustics | **NO** |

---

## Part IX: Evaluation Metrics, Confirmatory Results & Scientific Validity

### 9.1 Metrics & Mathematical Definitions

- **4-Class Window Accuracy (`10 s`)**: $\mathrm{Acc}_{10\text{s}} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{I}[\arg\max_k p_{i,k} = y_i]$. **Chance = `25.00%`** (`1/4`).
- **30-Second Overlapping-Window Aggregation (`n=1,600` trials)**: Sums log-probabilities across the 5 overlapping 10 s windows inside each 30 s trial: $\hat{y}_{\text{trial}} = \arg\max_k \sum_{w=0}^{4} \log p_{w,k}$. *(Reported transparently as overlapping-window aggregation, NOT a single 30 s causal input.)*
- **Multiclass Brier Score**: $\frac{1}{N}\sum_{i=1}^{N}\sum_{k=1}^{4}(p_{i,k} - \mathbb{I}[y_i = k])^2$ (lower is better; uniform guess = `0.750`).
- **Content-Cluster Bootstrap 95% CI (`n_boot = 2,000`)**: Resamples whole **stimulus contents** with replacement (never treating 5 overlapping windows from the same trial as independent coin flips!), preventing artificially narrow confidence intervals.

### 9.2 Frozen Stage 3.6 Confirmatory Results (`SHA-256: 834a6878302eea59...`)

| System | Audio? | 10s Acc (`n=7,990`) [95% CI] | 10s Acc (`n=8,000`) | 30s Overlap-Agg (`n=1,600`) | CE (bits) | Hemi (`L/R`) | Pos (`In/Out`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `H1b_3Seed` | Yes | **`0.4108`** `[0.3945, 0.4272]` | `0.4110` | `0.5331` | `1.84595` | `0.6030` | `0.6118` |
| `AUDIO_FREE_WarmJoint` | **NO** | **`0.4096`** `[0.3897, 0.4301]` | `0.4098` | `0.4256` | `1.80857` | `0.6587` | `0.5880` |
| `AUDIO_FREE_Ens_Factorized` | **NO** | **`0.4148`** `[0.3941, 0.4355]` | `0.4151` | `0.4263` | `1.79444` | `0.6646` | `0.5970` |
| `H1b_plus_WarmJoint` | Yes | **`0.4909`** `[0.4739, 0.5078]` | `0.4911` | `0.5687` | `1.66333` | `0.7041` | `0.6561` |
| **`STAGE3_6_FULL_FACTORIZED`** | Yes | **`0.4957`** **`[0.4775, 0.5142]`** | **`0.4960`** | **`0.5719`** | **`1.65246`** | **`0.7024`** | **`0.6594`** |

- **Paired gain `STAGE3_6_FULL_FACTORIZED − H1b_3Seed`**: **`+0.0850`** (`[+0.0673, +0.1021]`).

### 9.3 Exact MAESTRO 20-Permutation Full-Stack Recording Null

| System | Setup | 10s Raw Acc (`n=8,000`) | Permuted-Recording Floor | Recording Contribution [95% CI] |
|---|---|---:|---:|---:|
| *Official MAESTRO EEG+IMU (ref)* | *32-ch EEG, non-causal offline* | *`0.5150`* | *`0.2777`* | *`+0.2373`* |
| `H1b_3Seed` | 6-ch causal EEG + audio | `0.4110` | `0.2492 ± 0.0049` | **`+0.1618`** `[+0.1465, +0.1763]` |
| `H1b_plus_WarmJoint` | 6-ch causal EEG + 6-axis IMU + audio | `0.4911` | `0.2510 ± 0.0047` | **`+0.2401`** `[+0.2244, +0.2551]` |
| **`STAGE3_6_FULL_FACTORIZED`** | 6-ch causal EEG + 6-axis IMU + audio | **`0.4960`** | **`0.2515 ± 0.0047`** | **`+0.2445`** **`[+0.2274, +0.2601]`** |

### 9.4 Full-Stack Per-Modality Negative Controls (`n=7,990`)

| Intervention | `H1b_3Seed` | `WarmJoint (AF)` | `H1b + WarmJoint` | `STAGE3_6_FULL` | What It Proves |
|---|---:|---:|---:|---:|---|
| **`real`** | **`0.4108`** | **`0.4096`** | **`0.4909`** | **`0.4957`** | Full intact system |
| `zero_both` | `0.2503` | `0.2497` | `0.2503` | `0.2503` | Exact zero-input neutrality (`max |logit| = 0.00e+00`) |
| `zero_eeg` | `0.2503` | `0.3746` | `0.3762` | `0.3377` | Standalone IMU behavioral signal |
| `zero_imu` | `0.4108` | `0.3427` | `0.4504` | `0.4507` | EEG+audio+ocular fallback when IMU is missing |
| `shuffled_eeg` | `0.2479` | `0.3443` | `0.3131` | `0.3161` | Wrong EEG actively breaks matching (`−17.96 pp`) |
| `shuffled_imu` | `0.4108` | `0.3051` | `0.4109` | `0.4143` | Wrong IMU destroys fusion gain (`−8.14 pp`) |
| `time_rev_eeg` | `0.2492` | `0.3974` | `0.3586` | `0.3686` | `H1b` requires true forward temporal speech tracking |
| `time_rev_imu` | `0.4108` | `0.4070` | `0.4892` | `0.4960` | Slow posture (`rel_yaw`) dominates over direction of motion |

### 9.5 Forensic Tobii Gaze Stratification (`BiEEG` Ocular Finding)

| Stratum | `n` | `H1b` Hemi [95% CI] | `BiEEG` Hemi [95% CI] | `BiEEG (<14 Hz)` Hemi |
|---|---:|---:|---:|---:|
| `Head_STILL & Eye_CENTERED (|gaze|<8°)` | `832` | **`0.6130`** `[0.5790, 0.6459]` | `0.5661` `[0.5101, 0.6216]` | `0.5637` |
| `Eye_ECCENTRIC (|gaze|>=12°)` | `1,235` | **`0.6211`** `[0.5883, 0.6577]` | **`0.7806`** **`[0.7476, 0.8135]`** | **`0.7522`** |

**Scientific takeaway**: `H1b` is **gaze-invariant** (`61.3%` vs `62.1%`), consistent with EEG-conditioned speech-envelope tracking. `BiEEG` jumps by **`+21.45 pp`** when eyes turn off-center (`56.6% → 78.1%`), proving that even `<14 Hz` temporal scalp EEG carries strong passive **gaze-correlated ocular (corneo-retinal dipole) / EEG spatial information** during overt listening.

---

## Part X: Real-Time Inference and Streaming Architecture

- **Implemented & Verified (`H1b-Causal v2` Mode B Runtime)**: `ModeBStreamingRuntime` ([streaming_runtime.py](file:///src/deployment/streaming_runtime.py)) processes `500 ms` packets continuously using stateful `sosfilt_zi` filters, `StatefulPolyphaseResampler`, `CausalOnlineNormalizer`, `queue_maxsize = 64`, `deadline = 5000 ms`, `0` drops, `0` deadline misses across all `8,000` windows.
  - **Measured Latency**: mean **`901.81 ms`** | P95 **`1,434.64 ms`** | max **`1,822.16 ms`** (well inside the `5,000 ms` hop budget).
  - **Compute per 10 s window**: `RefCAADModel` = `67,195,520` MACs; CPU Gammatone DSP = `546,920,043` ops.
- **Status of Full `STAGE3_6_FULL_FACTORIZED` Streaming**: Evaluated strictly causally window-by-window (all DSP, IMU state, and neural layers are 100% causal), **but** integrating `M1v2 + BiEEG + WarmJoint + RichEEG96` inside the live packet-by-packet `ModeBStreamingRuntime` loop remains **PROPOSED / future engineering**.

---

## Part XI: Complete System Architecture & Data-Flow Diagrams

```mermaid
flowchart TB
    subgraph Sensors["Raw Sensor Streams (MAESTRO)"]
        EEG_RAW["6-ch Scalp EEG @ 500 Hz<br/>FC5, T7, CP5, FC6, T8, CP6"]
        AUD_RAW["4× Candidate Speech @ 16 kHz<br/>S1(-67.5°), S2(-22.5°), S3(+22.5°), S4(+67.5°)"]
        IMU_RAW["6-axis Tobii IMU @ ~120.6 Hz<br/>ax,ay,az, gx,gy,gz (no mag used)"]
    end

    subgraph DSP["Strictly Causal DSP (→ 64 Hz Grid, 10 s = 640 samples)"]
        EEG_DSP["60 Hz Notch + 1–40 Hz BP (sosfilt_zi)<br/>Polyphase FIR + good_subset_car + rolling_30s"]
        AUD_DSP["28→8 ERB Gammatone + 20 Hz LP<br/>Polyphase FIR + modeq4_8 + qmatch"]
        IMU_DSP["Quiet Gyro Bias + 1 Hz Gravity LP<br/>World-Vertical Yaw + ZOH @ 64 Hz"]
    end

    EEG_RAW --> EEG_DSP --> EW["eeg_w (640, 6)"]
    AUD_RAW --> AUD_DSP --> AW["aud_w (4, 640, 8)"]
    IMU_RAW --> IMU_DSP --> IW["sv2 (640, 9) & fv2 (640, 12)"]

    subgraph Models["Split-Locked Confirmatory Branches (train_52 → inner_val_12)"]
        H1B["H1b_3Seed (RefCAADModel, 9,766 p)<br/>EEG-Audio Speech Matching"]
        WJ["WarmJoint 5-Seed (33,840 p)<br/>4×2.5s Causal Cross-Modal Attn"]
        BI["BiEEG 5-Seed (5,952 p)<br/>Bilateral L/R TCN"]
        M1["M1v2 5-Seed (22,000 p)<br/>Dual-Path World-Yaw IMU TCN"]
        R96["RichEEG96 (LogReg C=0.02)<br/>96-d Spectral/Asym/Conn"]
    end

    EW & AW --> H1B
    EW & IW --> WJ
    EW --> BI
    IW --> M1
    EW --> R96

    H1B & WJ & BI & M1 & R96 --> CAL["Factorized Non-Negative Calibrator<br/>(fit ONLY on untouched calibration_16)"]
    CAL --> OUT["Final 4-Speaker Probabilities<br/>49.57% / 49.60% 10s | +24.45 pp perm contrib"]
```

---

## Part XII: Engineering Decisions and Design Rationale

1. **`sosfilt_zi` steady-state initialization**: Prevented ~15× DC step spikes crushing `pos 1–4` (`+4.7 pp` on Fold 00).
2. **`legacy` timestamp alignment**: Cancelled the empirical `+80.73 ms` Device 2 inter-device offset (`27.81% → 40.00%`, `+12.19 pp`).
3. **`CausalChannelGroupNorm` + `bias=False`**: Eliminated future temporal leakage inside PyTorch `GroupNorm` and guaranteed exact `0.00e+00` zero-input logits.
4. **Fixed unit scaling on IMU (no per-window z-score)**: Preserved orientation angle and motion magnitude information.
5. **Gravity-projected world-vertical yaw (`M1v2`)**: Decoupled horizontal head turns from pitch/roll tilt (`M1` `37.52% → 38.21–39.22%`).
6. **Warm-starting `JointTemporalCrossModalNet`**: Fixed modality starvation under the strict `52`-content split (`39.17% → 40.96%` audio-free; `47.51% → 49.09%` audio-backed).
7. **Uniform `52 / 12 / 16 / 20` split manifest (`Stage 3.6`)**: Resolved every calibration-mismatch and `inner_val`-reuse finding from the independent scientific audit.

---

## Part XIII: Limitations, Failure Modes, and Open Problems

1. **Within-subject only (no LOSO)**: Same 16 listeners appear in train and test (different content). Subject-independent performance is **untested**.
2. **Fixed loudspeaker room**: IMU posture/orientation features learn speaker-to-head-angle associations in this fixed room; **new-room generalization is untested**.
3. **Ocular (EOG) contamination in temporal EEG**: `BiEEG` and `RichEEG96` exploit strong gaze-correlated potentials (`78.06%` hemi when `|gaze| ≥ 12°`). That is a genuine wearable behavioral signal, **not** pure cortical lateralization.
4. **Gyroscope drift**: Because the magnetometer stream is not used in `data/imu`, integrated yaw (`rel_yaw_rad`, `world_yaw_rad`) is relative to trial start and drifts slowly over long recordings.
5. **Candidate-audio dependency in `STAGE3_6_FULL_FACTORIZED`**: Requires 4 pre-separated clean candidate speech streams (like `H1b`); real-world acoustic separation front-end errors are not yet modeled.
6. **Overlapping 30 s aggregation**: Adjacent 10 s windows share 50% of samples; `57.19%` is valid overlap-agg accuracy, not single-shot 30 s inference.
7. **Live runtime integration**: Full `STAGE3_6_FULL_FACTORIZED` (with IMU/BiEEG/WarmJoint) has not yet been replayed packet-by-packet through `ModeBStreamingRuntime`.

---

## Appendix A: Complete Formula Quick-Reference

- **Causal dilated conv**: $y[t] = \sum_{j=0}^{k-1} w[j]\,x[t - d\cdot j]$ (`left_pad = d(k-1)`).
- **Receptive field**: $\mathrm{RF} = 1 + \sum_\ell d_\ell(k_\ell - 1)$.
- **CausalChannelGroupNorm**: $\hat{x}_{g,c,t} = x_{g,c,t} / \sqrt{\frac{1}{C_g}\sum_{c'\in g} x_{g,c',t}^2 + \varepsilon}$.
- **Pearson correlation**: $r(\mathbf{b},\mathbf{a}) = \tilde{\mathbf{b}}\cdot\tilde{\mathbf{a}} / (\|\tilde{\mathbf{b}}\|_2\|\tilde{\mathbf{a}}\|_2 + \varepsilon)$.
- **World-vertical yaw rate**: $\omega_{\text{up}}[n] = \mathbf{g}_{\text{corr}}[n]\cdot\hat{\mathbf{u}}_g[n]$.
- **Bilateral EEG spatial vector**: $\mathbf{E}_{\text{spatial}} = [\mathbf{E}_L+\mathbf{E}_R,\ \mathbf{E}_L-\mathbf{E}_R,\ \mathbf{E}_L\odot\mathbf{E}_R]$.
- **Factorized 4-speaker lattice**: $\mathbf{f}_4 = \frac{1}{2}\bigl[\Delta_h[-0.5,-0.5,+0.5,+0.5] + \Delta_e[+0.5,-0.5,-0.5,+0.5]\bigr]$.
- **Cross-entropy (bits)**: $\mathrm{CE} = -\log_2(p_{y^*})$; skill $= 2.0 - \mathrm{CE}$.

---

## Appendix B: Glossary of Technical Terminology

- **AAD (Auditory Attention Decoding)**: Predicting which of several competing speakers a listener is attending to.
- **CAR (Common Average Reference)**: Subtracting the instantaneous mean across good electrodes to cancel shared noise.
- **Causal Filter / Model**: Output at time $t$ depends **only** on inputs at times $\tau \le t$ (zero future lookahead).
- **Content-Disjoint Split**: No spoken audio content/story appears in both training and test sets.
- **Corneo-Retinal Dipole / EOG**: Voltage field created by the eyeball acting like a tiny battery; rotates when gaze shifts and leaks onto frontal/temporal scalp EEG.
- **ERB Gammatone Filterbank**: Bio-inspired acoustic filterbank mimicking human cochlear frequency spacing.
- **InfoNCE**: Contrastive cross-entropy loss encouraging the true pair to score above competing negative pairs.
- **Lead-Field Matrix ($\mathbf{L}$)**: Forward physics operator mapping cortical dipoles through CSF/skull/scalp to sensor voltages.
- **LOSO (Leave-One-Subject-Out)**: Training on $N-1$ people and testing on 1 completely unseen person.
- **SOS (`sosfilt_zi`)**: Second-Order Sections IIR filter representation with steady-state initial memory eliminating startup step spikes.
- **Volume Conduction**: Spatial smearing of cortical electric fields as they travel through the resistive skull to scalp electrodes.
- **Zero-Order Hold (ZOH)**: Causal resampling that holds the most recent past sample value until a new measurement arrives.
