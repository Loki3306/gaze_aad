# Dynamic Candidate AAD — Product Research (Part II)

Owner: `researcher`. Scope: literature verification, derivations, component classification. No code changed.
Repo state inspected (read-only): `src/models/ref_c_aad.py`, `src/models/dynamic_candidate_aad.py`, `src/preprocessing/candidate_relative_geometry.py`, `src/deployment/audio_controller.py`, plus `imu_dual_path_tcn.py`, `imu_sequence_builder.py`, `imu_preprocessing.py`, `gaze_preprocessing.py` for context.

## 0. Evidence-quality legend (read first)

`search_web` returns summaries, not full text. Each fact is tagged:

| Tag | Meaning |
|---|---|
| **[V-meta]** | Title, authors, venue and DOI confirmed by web search. |
| **[V-claim]** | A specific content claim was returned by search (quote or number). |
| **[Brief]** | Taken from the coordinator brief (#28). Not independently confirmed in full text. Must be checked against the PDF before it is used in a paper or acceptance criterion. |
| **[Recall]** | My prior knowledge. Not confirmed by search in this session. |
| **[Repo]** | Read directly from this repository. |

Limitation: no full-text PDF was opened. All numeric literature values below that lack **[V-claim]** are provisional. Per `GEMINI.md` §2 (null-result discipline), "not retrieved" means unknown, not absent.

---

## 1. Executive summary

1. **Candidate-conditioned scoring is the right abstraction.** A shared per-candidate scorer `s_k = f(EEG, a_k, geometry_k)` followed by a masked softmax is permutation-equivariant by construction (§3.1–3.2). This is the same structure as a Deep Sets equivariant layer with a mean-pool context (Zaheer 2017).
2. **Two blockers in the current repo prevent real K_t support.** `RefCAADModel` centres couple logits over all K slots (`ref_c_aad.py` L85, L134, L170, L691). `DynamicCandidateAADNet.forward` takes no `cand_mask` and runs a plain `softmax` (`dynamic_candidate_aad.py` L151). Padded or inactive slots therefore bias both the centring and the normalisation.
3. **Spatial-AAD confounds are documented.** Rotaru 2024 shows that EEG decoders exploit eye gaze and trial fingerprints [V-claim]. Our gaze and IMU branch is a deliberate, explicit use of that behavioural channel. It must be reported as a multimodal system and never as EEG-only AAD (`GEMINI.md` §1).
4. **Yaw cannot be trusted over long horizons on a 6-axis IMU.** Heading drifts without a magnetometer. Only gravity-referenced inclination is absolute. Features must use the headset-frame DOA directly and short-horizon relative rotation only (§3.4).
5. **Switching is a latency/stability trade-off, not a classification problem.** Published KUL probabilistic gain control reports tens of seconds to switch [V-claim: 19 s and 13 s]. A causal HMM filter with a dwell prior, latency compensation and per-track state is the principled replacement for the repo's EMA + argmax (§3.5).
6. **Gain law choice is orthogonal to the scorer.** Heintz 2024 gives a chance-centred, zero-drift-at-chance update. The repo has a confidence-gated argmax law. A hybrid is an experimental hypothesis (§3.6).
7. **Rendering topology must be stated per result.** Stream mixing (A) needs isolated sources. Beamforming (B) needs RTFs and K ≤ M−1 microphones. Mono extraction (C) needs a separation network. These have different validity claims (§3.7).
8. **Intracranial results (Choudhari 2026) do not transfer to 6-channel scalp EEG.** They are a systems existence proof, not an accuracy or latency benchmark for our device (§2.2).

---

## 2. Literature

### 2.1 Verified sources

| # | Reference | Verification |
|---|---|---|
| 1 | O'Sullivan et al., *Attentional Selection in a Cocktail Party Environment Can Be Decoded from Single-Trial EEG*, Cereb. Cortex 25(7):1697–1706, 2015. DOI 10.1093/cercor/bht355 | [V-meta], [V-claim] single-trial EEG decoding, ~60 s trials, ~10 s windows still above chance |
| 2 | Geirnaert et al., *EEG-Based Auditory Attention Decoding: Toward Neurosteered Hearing Devices*, IEEE SPM 38(4):89–102, 2021. DOI 10.1109/MSP.2021.3075932. arXiv:2008.04569 | [V-meta] |
| 3 | Rotaru et al., *What are we really decoding? Unveiling biases in EEG-based decoding of the spatial focus of auditory attention*, J. Neural Eng. 2024. DOI 10.1088/1741-2552/ad2214 | [V-meta], [V-claim] 16 participants, gaze-congruent and incongruent conditions, CSP+LDA overfits gaze and trial fingerprints |
| 4 | Hjortkjær et al., *Real-time control of a hearing instrument with EEG-based attention decoding*, J. Neural Eng. 2025. DOI 10.1088/1741-2552/ad867c | [V-meta]. CCA stimulus-response decoder with beamforming [V-claim]. N, window and latency not retrieved |
| 5 | Aroudi & Doclo, *Cognitive-Driven Binaural Beamforming Using EEG-Based Auditory Attention Decoding*, IEEE/ACM TASLP 28:862–875, 2020. DOI 10.1109/TASLP.2020.2969779 | [V-meta]. MVDR/LCMV/MWF families [Recall]. Specific variants and window not retrieved |
| 6 | Heintz et al., *Probabilistic Gain Control in a Multi-Speaker Setting Using EEG-Based Auditory Attention Decoding*, EUSIPCO 2024, pp. 892–896. DOI 10.23919/EUSIPCO63174.2024.10715360 | [V-meta]. [V-claim] "On average 19 s for the two-speaker dataset and 13 s for the dataset with three conversations to switch, given a reasonable level of stability", least-squares AAD. Update law `δ_k=(1/N)(p_k−1/K)` is **[Brief]** and unconfirmed |
| 7 | Laidig & Seel, *VQF: Highly accurate IMU orientation estimation with bias estimation and magnetic disturbance rejection*, Information Fusion 91:187–204, 2023. DOI 10.1016/j.inffus.2022.10.014. arXiv:2203.17024 | [V-meta], [V-claim] 6D and 9D, online gyro-bias estimation, open-source (Python, C++, MATLAB) |
| 8 | Li et al., *Online Localization and Tracking of Multiple Moving Speakers in Reverberant Environments*, IEEE JSTSP 13(1):88–103, 2019. DOI 10.1109/JSTSP.2019.2903472. arXiv:1809.10936 | [V-meta], [V-claim] DP-RTF features, CGMM + exponentiated-gradient localisation, VEM Bayesian tracking, birth/sleep for intermittent speech |
| 9 | Wang et al., *SAGE: Switch-Aware EEG-Guided Soft Gating for Target Speaker Extraction with In-Trial Switching*, Interspeech 2026. DOI 10.21437/Interspeech.2026-864 | [V-meta], [V-claim] soft gating, latency-compensated alignment (differentiable soft-shift over ±D), uncertainty-driven conservative strategy, mean switching latency 2.04 s, 8.67 dB SI-SDR, 88.24% STOI. Dataset is likely a custom NJU-group set [uncertain]. Not verified |
| 10 | Choudhari et al., *Real-time brain-controlled selective hearing enhances speech perception in multi-talker environments*, Nat. Neurosci. 2026. DOI 10.1038/s41593-026-02281-5 | [V-meta]. Intracranial (sEEG/ECoG) neurosurgical patients [V-claim]. Code `naplab/Real-Time-Brain-Controlled-Hearing` [V-claim]. N and latency numbers not retrieved |
| 11 | Zaheer et al., *Deep Sets*, NeurIPS 2017. arXiv:1703.06114 | [V-meta]. Invariant `ρ(Σφ(x))` and equivariant layers [V-claim] |

### 2.2 Why intracranial ≠ our 6-channel scalp EEG (Choudhari 2026)

- **Signal quality.** sEEG/ECoG sample auditory cortex directly with high SNR and access to high-gamma activity. Scalp EEG is spatially low-pass filtered by skull and scalp. Our 6 channels give very coarse spatial sampling [Recall].
- **Accuracy and latency do not transfer.** Their decoding window and switch latency cannot serve as targets for scalp EEG with 6 channels.
- **Patient population.** They are epilepsy patients with implanted electrodes. Generalisation to healthy wearable use is untested.
- **What does transfer.** The closed-loop system design, perceptual outcome metrics (intelligibility, listening effort, preference), and the fact that attention can be tracked during self-initiated switches.
- **Confound control.** Rotaru 2024 shows scalp decoders can use gaze. Intracranial recordings are much less exposed to that confound.

### 2.3 Additional verified references (supporting)

| Reference | DOI/URL | Verification |
|---|---|---|
| Geirnaert, Francart, Bertrand, *An Interpretable Performance Metric for AAD Algorithms in a Context of Neuro-Steered Gain Control* (MESD), IEEE TNSRE 28(1):307–317, 2020 | 10.1109/TNSRE.2019.2952724 | [V-meta] Markov-chain model of gain control |
| Miran et al., *Real-Time Tracking of Selective Auditory Attention From M/EEG: A Bayesian Filtering Approach*, Front. Neurosci. 12:262, 2018 | 10.3389/fnins.2018.00262 | [V-meta] state-space/Bayesian filtering of attention |
| Pan et al., *NeuroHeed: Neuro-Steered Speaker Extraction using EEG Signals*, IEEE/ACM TASLP 32:4456–4470, 2024 | 10.1109/TASLP.2024.3451433 | [V-meta]. Topology C reference |
| Zhang et al., *BASEN*, Interspeech 2023 | arXiv:2305.09994 | [V-meta]. Topology C reference |
| Hassan et al., *MAESTRO: a Multimodal Auditory-attention Egocentric Speech-TRacking Open corpus* | arXiv id reported by search as `2609.31898`. Dataset: huggingface.co/datasets/aspire-osu/maestro-eeg-dataset. Code: github.com/ASPIRE-OSU/MAESTRO | Search-reported only. The arXiv id is **unusual and must be re-checked** before citation. Reported contents: 32-ch EEG, binocular gaze, pupil, egocentric video, IMU, 4 speakers |

### 2.4 Structured comparison

`n/r` = not retrieved. Our wearable is 6-ch scalp EEG + Tobii-style gaze + 6-axis IMU, with candidates from DOA or source tracking.

| Work | Problem | Math core | Architecture | Modalities | Causal | Window / hop | Switch latency | Dataset / N | Moving vs fixed | Arbitrary K | Code | Reusable for us | Invalid for us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O'Sullivan 2015 | Offline attended-speaker decoding | Backward stimulus reconstruction, correlation of reconstructed and true envelope | Linear decoder | 128-ch EEG [Recall] | No (offline, non-causal lags) | ~60 s trials, windows down to 10 s [V-claim] | n/a | ~40 subjects [Recall], 2 talkers | Fixed | No (2) | n/r | Foundation. Envelope-coupling logic | 128-ch assumption |
| Geirnaert 2021 | Review of AAD for neurosteered devices | Stimulus-reconstruction / encoding / CCA taxonomy; accuracy vs decision window | Survey | EEG | Discusses | Decision windows 1–60 s | Motivates MESD | Multiple public sets | Fixed | Mostly 2 | n/r | Terminology, evaluation protocol | Not a method |
| Rotaru 2024 | Which cues does Sp-AAD exploit? | CSP + LDA; within- vs cross-trial | Linear | EEG + gaze controlled | No | n/r | n/a | 16 participants [V-claim] | Fixed | 2 | n/r | Motivates gaze-confound reporting and congruent/incongruent controls | Not a method for us |
| Hjortkjær 2025 | Real-time neurosteered hearing instrument | CCA stimulus-response + beamformer | Closed loop | EEG + mics | Yes (real time) | n/r | n/r | n/r | n/r | n/r | n/r | Closed-loop system precedent | Numbers unknown |
| Aroudi & Doclo 2020 | AAD-driven binaural beamforming | MVDR/LCMV/MWF (binaural cue preserving) [Recall] | Hard-decision AAD then beamformer | EEG + binaural mics | Offline sim [Recall] | n/r | n/r | n/r | Fixed | ≈2 | n/r | Topology B maths, RTF use | Hard switch, K=2 |
| Heintz 2024 | Multi-speaker gain control | Chance-centred probabilistic gain `δ_k=(1/N)(p_k−1/K)` [Brief] | Wraps any AAD | EEG | Causal gain integrator | per-window AAD | **19 s (2-speaker), 13 s (3 conv.)** [V-claim] | KUL + 3-conversation set; N n/r | Fixed | **Yes** | n/r | Chance-centred gain law, K-generic | Accuracy of LS-AAD on 64-ch EEG |
| Laidig & Seel 2023 (VQF) | IMU orientation | Quaternion complementary filter, bias estimate | Filter | IMU (6D / 9D) | Yes | n/a | n/a | n/a | n/a | n/a | **Open source** [V-claim] | Causal 6D inclination, gyro bias | **Absolute yaw in 6D** |
| Li 2019 | Online multi-moving-speaker localisation | CGMM/DP-RTF + EG + VEM | Bayesian tracker | Mics | Yes (online) | frame-level | n/a | n/r | **Moving** | **Yes** | n/r | DOA/RTF source for candidate tracking, birth/sleep | Needs ≥2 mics. Not EEG |
| Wang 2026 SAGE | EEG-guided TSE with in-trial switching | Soft gating + soft-shift latency compensation + uncertainty | Neural TSE | EEG + mono mixture | Verify (not retrieved) | n/r | **2.04 s** (mean, own data) [V-claim] | Custom [uncertain] | Fixed | n/r | n/r | Soft gating, explicit latency alignment | Topology C. Dataset/EEG density differ |
| Choudhari 2026 | Closed-loop brain-controlled hearing | Intracranial AAD + separation | BCI | **iEEG** | Yes | n/r | n/r | Patients, N n/r | n/r | n/r | **Open source** [V-claim] | Closed-loop evaluation design | Signal quality, latency, accuracy |
| Zaheer 2017 | Set functions | `f=ρ(Σφ)`; equivariant layer | Deep Sets | n/a | n/a | n/a | n/a | n/a | n/a | **Yes** | public | Equivariance proof | n/a |
| Miran 2018 | Real-time attention tracking | State-space, adaptive filter, fixed-lag smoothing | Bayesian | M/EEG | Filtering is causal. Smoothing adds lag | n/r | n/r | n/r | Fixed | 2 | n/r | HMM/state-space precedent | n/r |

**Gap in the literature surveyed (not proof of absence).** I did not find a published system that jointly handles K_t-varying moving candidates, headset-frame gaze + IMU candidate cues, and scalp-EEG coupling. Absence in my searches is not evidence that none exists.

---

## 3. Mathematical derivations

Notation: `K` slots, `m∈{0,1}^K` active mask, `K_t=Σm_k`, `M_t={k: m_k=1}`.

### 3.1 Shared candidate coupling (matches `RefCAADModel`)

EEG encoding `b=E(x)∈R^{T×D}`. Per-candidate audio encoding `α_k=A(a_k)` with shared weights. Per-dimension time-centred Pearson correlation as in `StableCouplingHead.corr` [Repo L63–75]:

```
c_{k,d} = Σ_t b̃_{t,d} α̃_{k,t,d} / (‖b̃_d‖ ‖α̃_{k,d}‖)      (zero if either norm < tol)
z_k = τ · wᵀ c_k ,    τ = exp(log_tau)
```

The score uses only `(b, a_k)`, with no slot index. The current head subtracts the mean over **all** K (L85). The correct masked form is

```
s_k = z_k − (1/K_t) Σ_{j∈M_t} z_j .
```

Without the mask, an inactive slot with `a_j=0` gives `c_j=0, z_j=0` and shifts every active score by `−(Σ_{M}z)/K + (Σ_M z)/K_t ≠ 0`. This is a **confirmed gap in `ref_c_aad.py` L85/L134/L170/L691**. The fix belongs in a new masked wrapper. Frozen H1b weights stay untouched.

### 3.2 Permutation equivariance with masks (Deep Sets)

For a permutation matrix `P`, Zaheer et al. define an equivariant map as `f(Px)=Pf(x)`. A layer `f(x)_k = σ(λ x_k + γ·pool(x))` with symmetric `pool` is equivariant [V-claim].

**Claim.** The pipeline `z_k=φ(b,a_k,r_k)`, `s_k=z_k−mean_{M}(z)`, `ℓ_k=s_k+u_k`, `p=softmax_M(ℓ)` satisfies `p(P·inputs, P·m)=P·p(inputs, m)`.

**Proof.**
1. `φ` takes the shared EEG embedding `b` and per-candidate `(a_k, r_k)`. It has no slot index. So `z_{π(k)}(permuted)=z_k`.
2. The mean `mean_M(z)` is a symmetric pool. It is invariant under `P` when `m` is permuted alongside.
3. Subtracting a permutation-invariant scalar preserves equivariance.
4. The masked softmax `exp(ℓ_k m_k)/Σ_j m_j exp(ℓ_j)` (computed with `−∞` at masked slots) is equivariant. ∎

**Padding invariance.** Appending an inactive slot leaves `p` on active slots unchanged. This is a testable invariant and belongs in the stage tests.

**Edge cases.**
- `K_t=1` gives `s=0, p=1`.
- `K_t=0` must return an all-neutral output and a `valid=False` flag. It must never produce NaN.
- Zero-norm audio in an *active* slot is a different state (silent talker). It is not padding and must not be masked silently.

**Where the repo breaks the property.**
- `dynamic_candidate_aad.py` L151 is `F.softmax(logits, -1)` with no mask.
- L139 reads `q_vec[:,0,2]` (candidate 0) for the per-batch IMU validity. This is harmless only because `imu_conf` is expanded identically across K in `candidate_relative_geometry.py` L138. It is fragile if validity becomes per-candidate.
- The shared IMU embedding `h_imu` is broadcast to every candidate (L141). That is equivariant, but it is candidate-agnostic context, so it adds a constant to `s_imu` and cancels in the softmax only if the scorer is additive in it. The MLP is not additive, so `h_imu` can interact non-trivially with relative features. That is legitimate but should be documented.
- Zero-mean conformity of the three terms (`s_ea`, `alpha·s_gaze`, `alpha·s_imu`) is not enforced. Only `s_ea` is centred. This affects temperature calibration (§3.5).

### 3.3 Headset-frame gaze / DOA / IMU alignment

All vectors are expressed in the **headset frame H**. Let `g(t)∈S²` be the gaze direction, `d_k(t)∈S²` the candidate direction (from DOA, already head-frame, or the world direction rotated by the inverse head orientation), and `ω(t)` the head angular velocity in H.

```
cosθ_k = g·d_k ,        sinθ_k = ‖g×d_k‖
```
This is invariant under any common rotation (SO(3)) [Repo `candidate_relative_geometry.py` L108–117].

**Physical meaning of the repo's `head_motion_toward_cand`.** For a world-static source and a rigidly head-fixed gaze `g` (eye-in-head fixed):

```
ḋ_k = −ω × d_k
d/dt cosθ_k = g·ḋ_k = −g·(ω×d_k) = ω·(g×d_k)       (scalar triple product)
```

So the quantity at L149, `ω·(g×d_k)`, equals `d(cosθ_k)/dt` caused by head rotation, and equals `−sinθ_k · θ̇_k`.
- Positive means the head rotation is bringing candidate `k` towards gaze.
- It is scaled by `sinθ_k`, so it vanishes when gaze is already on the candidate.
- The unit-axis version is `θ̇_k = −ω·n̂_k` with `n̂_k=(g×d_k)/‖g×d_k‖`. Dividing by `sinθ` amplifies noise near alignment. A clamp or `sinθ` floor is required.

**Handedness caveat (added after verifier-2 #35/#36).** The identity `ḋ=−ω×d` and the sign of `ω·(g×d_k)` hold only in a **right-handed** frame with `ω` a proper pseudovector. The repo's `+X right, +Y up, +Z forward` convention is left-handed. There, `g×d_k` flips sign relative to the physical rotation axis, and a native `gy` vs `−gy_corr` choice cannot be fixed by algebra. The derived sign is therefore a hypothesis until a synthetic rotation test passes. A clean fix is either a right-handed basis (for example +X right, +Y down, +Z forward) with a proper-rotation IMU-to-head transform, or an explicit convention defining `ω_toward` as the signed yaw rate toward +azimuth.

**Assumptions that must be checked, not assumed.**
- The eye-in-head gaze `g` itself moves during saccades and smooth pursuit. The derivative then adds `ġ·d_k`. The repo's `gaze_vel_toward_cand` captures that part separately (L121–124).
- For **moving** sources, `ḋ_k = −ω×d_k + v_k`, where `v_k` is the source's own angular motion. The IMU only explains the ego-motion term. The `v_k` term needs a DOA track derivative.
- **Sign validity** depends on (i) the Tobii gyro axis and handedness convention versus the `gaze3d` axes, and (ii) the repo's azimuth convention `u=[sinφ, 0, cosφ]` (+right, 0=front; `azimuth_deg_to_head_unit_vec` L45–51). The assignment to the auditor is to verify these. This document does not assert them. A synthetic rotation test (rotate the head by a known angle towards a speaker and assert the sign) is a required unit test.
- `head_acc_toward_cand` (L158) projects raw accelerometer onto `d_k`. The accelerometer includes gravity. If it is not gravity-removed, the feature is dominated by `g·d_k` (tilt), which is a **gravity-referenced** feature and must not be labelled motion-only (`GEMINI.md` §1). Per verifier-2, `scripts/62_dynamic_candidate_aad_train.py` L468–470 already feeds gravity-removed `acc_dyn_*·9.80665` (1 Hz low-pass gravity estimate) into this feature, so the current training path is not gravity-dominated. The residual risk is that `compute_candidate_relative_features` accepts any vector and does not enforce gravity removal. Add an input contract and test.

**DOA reliability.** `doa_conf=0` zeros all DOA-dependent features (L103, L133). A `doa_conf` of 0.01 is treated the same as 1.0 in the binary `gaze_doa_ok` gate. The continuous value only enters the learned reliability gate (`gaze_reliability_gate`, L88–92), which is where the soft behaviour must come from. This is an audit item.

### 3.4 VQF 6D short-horizon orientation vs yaw drift

Let the true angular rate be `ω`, gyro measurement `ω_m = ω + b + n`, `n` white. VQF estimates bias `b̂` online (rest detection and motion-compensated estimation in the inclination subspace) [V-claim: online bias estimation, 6D/9D].

Heading error in 6D after horizon `H` since the last absolute fix:

```
δψ(H) ≈ ∫₀ᴴ (b_z − b̂_z) dt + √H · σ_ARW      ⇒    |δψ| ≲ |δb_z| H + σ_ARW √H
```

- **Roll and pitch are observable** from the gravity direction in the accelerometer. They remain bounded over time (subject to linear acceleration, which VQF down-weights) [V-claim: adaptive accelerometer handling].
- **Yaw is not observable** without a magnetometer. Residual `δb_z` produces linear drift [Recall: VQF paper states 6D yaw is unobservable]. Repo evidence: raw gyro DC bias of about ±1.5–3.6 deg/s (`imu_preprocessing.py` L10). Uncorrected, that is 15–36° over 10 s. Quiet-only bias tracking reduces it, but residuals are unknown here. Measuring that residual is a required experiment.

**VQF core equations [Recall, unverified against the paper].**
```
Strapdown:     q_{t+1} = q_t ⊗ exp( ½ (ω_m − b̂) Δt )                       (gyro quaternion integration)
Inclination:   a_I = R(q_t) a_m ;  correction axis = a_I × ẑ ;  q ← Δq(k_acc, angle(a_I, ẑ)) ⊗ q    (accel pulls roll/pitch only)
Bias:          b̂ ← b̂ + k_b (ω_m − b̂) during detected rest  (low-passed); in motion, estimated only through the inclination subspace
```
These are the standard structure of a complementary quaternion filter with online bias estimation. Gains `k_acc`, `k_b` are adaptive in VQF. Exact forms and the 6D motion-bias treatment are not confirmed here.

**SAGE forms [Recall/unverified; search gave only the verbal description].**
```
Soft shift:  ẽ(t) = Σ_{δ∈[−D,D]} softmax_δ(w_δ) · e(t−δ)          (differentiable latency alignment)
Soft gate:   y(t) = Σ_k g_k(t) ŝ_k(t),  g = softmax(f(ẽ, u)/T_g),   u = uncertainty;  large u pulls g toward uniform (conservative)
```
The equations are my reconstruction of the described mechanism, not the paper's.

**Design consequences.**
1. Use **gravity-referenced inclination** (roll, pitch, `g` unit vector) as long-horizon features.
2. Use **relative heading** `Δψ(t−H, t)` only for short `H` (a few seconds at most). Treat the bound `|δb_z|H` as a measurable uncertainty, not a guarantee.
3. Never feed trial-origin yaw. The repo's `rel_yaw_rad` (slow path channel) is relative to trial start and drifts over 30 s windows (`imu_sequence_builder.py` L20). It is a leakage and drift risk. The mitigation is an ablation that removes it.
4. Candidate directions come from **DOA in the head frame**, so absolute world yaw is not required. It is needed only to dead-reckon static candidate directions between DOA updates. For a static source: `d_k(t)=R(t)ᵀR(t₀)d_k(t₀)`, with error growing as `|δb_z|(t−t₀)`.
5. A 9D filter is **rejected** for this device (Tobii-class IMU has no magnetometer. Indoor magnetic disturbance would apply anyway).

### 3.5 Causal Bayesian/HMM switch filtering

State `z_t∈M_t` (attended track). Time step `Δt` is the decision hop.

**Transition (dwell prior).** Hazard `λ` per second, `ε=1−e^{−λΔt}`:
```
A_{jk} = (1−ε)·1[j=k] + (ε/(K_t−1))·1[j≠k]
```

**Emission.** The scorer outputs calibrated `p_t(k)=softmax(ℓ_t/T)_k`. For a discriminative classifier with uniform class prior, `p(x_t|z_t=k) ∝ p_t(k)/π_k ∝ p_t(k)`. Overlapping windows are correlated, so use a tempering exponent `β ≤ 1`:

```
α_t(k) ∝ p_t(k)^β · Σ_j A_{jk} α_{t−1}(j)
```

`T` and `β` are fit on held-out data. Using the raw logit `softmax` (T=1) is a hypothesis, not a fact. The repo carries a `temperature` field in the controller (`audio_controller.py` L49, L178), but the scorer terms are uncalibrated and not jointly centred (§3.2).

**Dynamic K_t.** State space is keyed by `track_id`, not slot index.
- *Birth:* add state with prior mass `π_b`, then renormalise.
- *Death:* drop the state and renormalise. Never let a removed track keep mass.
- *Re-use of a stale ID* must not inherit old mass. (The repo controller keeps `ema_by_id`, `current_gains_by_id` and `target_gains_by_id` indefinitely, L95–97, L208–211. Entries are never purged, so a reused id inherits stale state.)

**Latency compensation.** A window ending at `t` and of length `W` reflects attention roughly at `t−W/2−τ_neural`. Let `L` be this effective lag. Report the decision about time `t−L`, and propagate to the present by a predictive step `α_pred=α·A^{L/Δt}`. This is the HMM analogue of SAGE's soft-shift alignment [V-claim]. Do not use non-causal smoothing in the deployed path. Fixed-lag smoothing (Miran 2018) buys accuracy at the cost of exactly `L_smooth` extra delay and must be reported as such.

**Expected switch delay (Wald/CUSUM approximation).** Let `D` be the mean per-step log-likelihood ratio between the new and old attended track. The delay is approximately
```
E[delay] ≈ Δt · log((1−ε)/ε)  /  D        (heuristic, valid for large threshold)
```
So a smaller hazard `ε` (more stability) increases delay logarithmically. This is the explicit stability/latency knob that the EMA lacks. The EMA has a single `τ` (`audio_controller.py` L33, L193: `α=1−e^{−Δt/τ}`) and no notion of a switch event.

**Why EMA ≠ HMM.** EMA is linear in `p` and cannot accumulate evidence multiplicatively. It also cannot use `K_t`-aware transition structure. It is retained only as a baseline (c: experimental comparison).

### 3.6 Gain control: Heintz chance-centred vs confidence-gated vs hybrid

**(i) Heintz 2024 [Brief, formula unconfirmed].** With per-window posterior `p_k` and gain state `g_k`:
```
δ_k = (1/N)(p_k − 1/K) ,       Σ_k δ_k = (1/N)(Σp_k − 1) = 0
g_k ← g_k + δ_k   (clip/renormalise details to be confirmed in the PDF)
```
Properties:
- Total is conserved when `Σ_k p_k = 1`. The gains evolve on a simplex-like manifold.
- **Zero drift at chance:** `p_k=1/K` gives `δ_k=0`. The controller does not lean on noise.
- Drift per step toward the attended speaker is `(1/N)(E[p_att]−1/K)`. The number of steps to move a gain across its range scales like `N/(E[p_att]−1/K)`. This reproduces the long switch times (13–19 s) because moderate-accuracy decoders have a small `E[p_att]−1/K` [V-claim for the times].
- Valid for arbitrary K. Under dynamic `K_t`, use `1/K_t` on active slots and renormalise when `K_t` changes.

**(ii) Repo confidence-gated law** (`audio_controller.py`):
- Confidence `c=min(ramp(margin), ramp(norm_certainty))` with `norm_certainty=1−H(p)/log K` (L121–142).
- Target and competitor dB are piecewise-linear in `c` (L144–162), up to +4 / −6 dB.
- `top_sid=argmax(EMA)` (L231) selects the target. A flip of the argmax **discontinuously** reassigns target and competitor roles.
- `hysteresis_updates` defaults to 1 (L40), which means **no hysteresis** by default.
- Neutral if `c≤0`, which resets `active_source_id=None` (L226).
- Output mixing divides by `K` (L319): `y=(1/K)Σ_k G_k a_k`. This is a loudness normalisation, not the identity-at-chance of a simplex mix. When `K_t` changes, output level steps unless it is compensated.

**(iii) Hybrid (experimental).** Take the Heintz integrator state `ĝ` (simplex, neutral `1/K`) and gate magnitude by `c_t`:
```
s_k = (K ĝ_k − 1)/(K − 1)                      ∈ [−1/(K−1), 1]
G_k[dB] = c_t · ( G_tgt · s_k⁺ + G_cmp · (K−1) · s_k⁻ ),    G_tgt=+4, G_cmp=−6
```
At `ĝ` uniform `s_k=0` so all gains are 0 dB. There is no argmax and no discontinuity. This law has **no published support**. Treat it as hypothesis H-gain-3 and compare to (i) and (ii) with identical scorer, hop and latency (one factor at a time, `GEMINI.md` §1).

### 3.7 Rendering topologies

**Topology A — stream mixing.** Isolated source streams `a_k[n]` exist. `y[n]=Σ_k G_k[n] a_k[n]`. Repo: `process_audio_frame` with smoothed linear gains. Validity is limited to controlled studies and to products that already have separated streams. It says nothing about separation quality. Level compensation for `K_t` is required if the `1/K` factor is kept.

**Topology B — spatial filtering.** Microphone signals `x∈C^M` in STFT. RTFs `h_k` for tracked candidates (DP-RTF tracking: Li 2019).
```
MVDR (target k):   w = Σ_n⁻¹ h_k / (h_kᴴ Σ_n⁻¹ h_k)
LCMV:              min_w wᴴ Σ w   s.t.  Cᴴ w = f,   C=[h_1,…,h_K],  f=[G_1,…,G_K]ᵀ
```
With constraint responses `f_k=G_k`, LCMV realises the soft gains `G_k` physically and `K_t ≤ M−1` is needed to retain a degree of freedom for noise reduction. Aroudi & Doclo used MVDR/LCMV/MWF families with hard attended-speaker decisions [Recall]. Binaural cue preservation is a separate design constraint.

**Topology C — mono extraction.** A neural TSE network `ŝ=F(mix, e_att)`, `e_att` EEG-derived (NeuroHeed, BASEN, SAGE). Interface boundary only: `extract(mix, attention_posterior)→mono`. The EEG-driven selection signal lives outside the network. Quality metrics (SI-SDR) depend on the network, not on our selection method. SAGE's soft gating and compensation ideas apply [V-claim].

**Rule:** report a benchmark result with its topology label. A Topology A number is not evidence for B or C.

---

## 4. Component classification

(a) directly supported by existing research, (b) engineering adaptation of known methods, (c) experimental hypothesis, (d) new combination. No novelty claim is made for any individual part.

| Component | Class | Basis / caveat |
|---|---|---|
| Envelope-coupling EEG↔audio score per candidate (Ref-C head) | (a) | O'Sullivan 2015; Geirnaert 2021 |
| Shared-weight candidate scorer, masked softmax | (b) | Deep Sets equivariance (Zaheer 2017); mask handling is engineering |
| Masked centring of couple logits | (b) | Fix of §3.1. Not in published work |
| Candidate-relative gaze features (cos, dwell, stability) | (b) | Gaze-attention congruence (Rotaru 2024 shows the coupling exists). Features are ours |
| Candidate-relative IMU features (`ω·(g×d_k)`, acc projection) | (c) | Derivation in §3.3. No literature validation that head motion predicts attended speaker for a wearable |
| Reliability gates `α^G, α^M` from `(q_gaze,q_doa,q_imu)` | (b) | Standard gating. Calibration unvalidated |
| Slow/fast causal IMU TCN embedding | (b) | VQF-style features. Must drop `rel_yaw` over long horizons (§3.4) |
| 6D causal orientation (VQF) | (a) | Laidig & Seel 2023 |
| Short-horizon relative yaw only | (b) | Follows from 6D unobservability |
| DOA tracking, birth/death, DP-RTF | (a) | Li 2019 (not implemented here) |
| `AudioSourceManager` (`source_id`/`track_id`/`stream_id`/slot) | (b) | Standard multi-target tracking bookkeeping |
| Causal HMM switch filter with dwell prior | (b) | Miran 2018 (Bayesian filter), Geirnaert 2020 (Markov-chain gain model) |
| Latency-compensated predictive step | (b) | Analogous to SAGE's alignment [V-claim] |
| Per-track dynamic-K HMM | (d) | Combination of the above |
| Time-aware EMA + confidence-gated gain (current repo) | (c) | No published validation. Kept as baseline |
| Heintz chance-centred gain | (a) | Heintz 2024 [formula pending PDF check] |
| Hybrid gain (§3.6 iii) | (c) | Hypothesis H-gain-3 |
| Topology A mixer | (b) | Trivial. Valid only with isolated sources |
| Topology B LCMV with gains as constraint responses | (b) | Aroudi & Doclo; Li 2019 for RTFs. Gains-as-`f` is our mapping |
| Topology C extraction interface | (a) | NeuroHeed, SAGE, BASEN |
| EEG + gaze + IMU + DOA joint selector on 6-ch EEG | (d) | No published equivalent found. **Not a novelty claim** (see gap statement in §2.4) |

---

## 5. Methods rejected and why

| Method | Reason |
|---|---|
| Fixed-slot spatial heads (`SpatialHead`, 4-speaker hemi/ecc heads) in the dynamic path | Encodes the 4-chair layout. `RefCAADModel.forward` returns `couple_logits + slot_sp` (L747). Stage 1 must use `forward_candidate_coupling` or `include_spatial_head=False` (L755–761) |
| World-frame / trial-origin yaw features | 6D yaw drifts. Equivalent to a room-layout shortcut (`GEMINI.md` §1) |
| 9D (magnetometer) fusion | Device has no magnetometer. Indoor disturbance |
| Treating `1−H(p)/log K` as calibrated confidence | `p` is uncalibrated. Needs `T` and a calibration set |
| Argmax-driven target selection as the only control | Discontinuous and noise-sensitive. Zero hysteresis by default |
| EMA as the only temporal model | Linear, no evidence accumulation, no switch model, no K_t |
| Non-causal smoothing in the deployed path | Violates causality. Allowed only as an offline upper bound |
| Window-level McNemar as primary evidence | Overlapping windows and shared content. Use content- and subject-clustered bootstrap CIs (`GEMINI.md` §3) |
| Reporting multimodal results as EEG-only AAD | Violates modality attribution (`GEMINI.md` §1). Rotaru 2024 shows gaze is a confound for EEG |
| Importing Choudhari 2026 latency/accuracy as targets | Intracranial. Not comparable to 6-ch scalp EEG (§2.2) |
| Joint end-to-end attention + source tracking network | Cannot isolate the contribution of each factor |
| Training a separation network now | Out of scope. Topology C stays an interface |
| Synthetic-only audio as acceptance evidence | Does not test real mixtures. Boundary defined in the implementation plan |

---

## 6. Implementation-mapping notes (repo ↔ research)

| Item | Location | Finding |
|---|---|---|
| Pure coupling API | `ref_c_aad.py` L755–761 | `forward_candidate_coupling` exists and excludes the spatial head. Still centres over all K |
| H1b contamination | `ref_c_aad.py` L742–749 | `logits = couple_logits + slot_sp` when `include_spatial_head=True` |
| No candidate mask | `dynamic_candidate_aad.py` L99–163 | No `cand_mask` argument. Plain softmax over K |
| Uncentred non-EA terms | `dynamic_candidate_aad.py` L150 | `s_gaze`, `s_imu` are not zero-mean across candidates |
| Binary gates | `dynamic_candidate_aad.py` L121–122; `candidate_relative_geometry.py` L103, L133, L140–141 | `>0.0` thresholds. 0.01 is the same as 1.0 in the hard part |
| IMU needs gaze | `candidate_relative_geometry.py` L141, L152 | `head_toward` multiplies by `all_ok` that includes `gaze_conf`. `head_acc_toward` only needs IMU + DOA |
| Candidate geometry | `candidate_relative_geometry.py` L25, L45–51 | MAESTRO azimuths `(−67.5,−22.5,22.5,67.5)`, `u=[sinφ,0,cosφ]`. Used only for simulation |
| Controller state purge | `audio_controller.py` L94–97, L202–211 | No removal of departed ids |
| Hysteresis | `audio_controller.py` L40 | Default 1 |
| Output scaling | `audio_controller.py` L319 | `/k` |
| Temperature | `audio_controller.py` L49, L178 | Applies only when `logits` passed. Scorer terms are not jointly calibrated |

---

## 7. Open items for verification

1. Confirm Heintz 2024 update law, clipping and the exact conditions of the 19 s / 13 s numbers against the PDF.
2. Obtain N, windows and latency for Hjortkjær 2025, Choudhari 2026, Aroudi & Doclo 2020 and Wang 2026 from full text.
3. Re-verify the MAESTRO arXiv identifier, which search reported as `2609.31898` (unusual).
4. Verify O'Sullivan N (about 40) and 128-ch claims [Recall].
5. Verify the VQF 6D yaw-unobservability and bias-estimation-in-motion statements against §"6D" of the paper.
6. Measure the residual gyro-z bias on MAESTRO to set the allowable `H` in §3.4.
7. Verify sign conventions of Tobii gyro versus `gaze3d` versus `azimuth_deg_to_head_unit_vec` with a synthetic rotation test (auditor).

---

## 8. Bibliography

| Key | Citation | DOI / URL | Status |
|---|---|---|---|
| OSullivan2015 | O'Sullivan, Power, Mesgarani, Rajaram, Foxe, Shinn-Cunningham, Slaney, Shamma, Lalor. Cereb. Cortex 25(7):1697–1706 | https://doi.org/10.1093/cercor/bht355 | V-meta |
| Geirnaert2021 | Geirnaert, Vandecappelle, Alickovic, de Cheveigné, Lalor, Meyer, Miran, Francart, Bertrand. IEEE SPM 38(4):89–102 | https://doi.org/10.1109/MSP.2021.3075932 ; https://arxiv.org/abs/2008.04569 | V-meta |
| Rotaru2024 | Rotaru, Geirnaert, Heintz, Van de Ryck, Bertrand, Francart. J. Neural Eng. | https://doi.org/10.1088/1741-2552/ad2214 | V-meta |
| Hjortkjaer2025 | Hjortkjær et al. J. Neural Eng. | https://doi.org/10.1088/1741-2552/ad867c | V-meta |
| AroudiDoclo2020 | Aroudi, Doclo. IEEE/ACM TASLP 28:862–875 | https://doi.org/10.1109/TASLP.2020.2969779 | V-meta |
| Heintz2024 | Heintz, Geirnaert, Van de Ryck, Francart, Bertrand. EUSIPCO 2024, 892–896 | https://doi.org/10.23919/EUSIPCO63174.2024.10715360 | V-meta; V-claim (19 s / 13 s) |
| LaidigSeel2023 | Laidig, Seel. Information Fusion 91:187–204 | https://doi.org/10.1016/j.inffus.2022.10.014 ; https://arxiv.org/abs/2203.17024 | V-meta |
| Li2019 | Li, Ban, Girin, Alameda-Pineda, Horaud. IEEE JSTSP 13(1):88–103 | https://doi.org/10.1109/JSTSP.2019.2903472 ; https://arxiv.org/abs/1809.10936 | V-meta |
| Wang2026 | Wang, Chen, Ding, Li, Chen. SAGE, Interspeech 2026 | https://doi.org/10.21437/Interspeech.2026-864 | V-meta; full text not read |
| Choudhari2026 | Choudhari, Nentwich, Johnson, Herrero, Bickel, Mehta, Friedman, Flinker, Chang, Mesgarani. Nat. Neurosci. | https://doi.org/10.1038/s41593-026-02281-5 ; https://github.com/naplab/Real-Time-Brain-Controlled-Hearing | V-meta |
| Zaheer2017 | Zaheer, Kottur, Ravanbakhsh, Póczos, Salakhutdinov, Smola. Deep Sets. NeurIPS 2017 | https://arxiv.org/abs/1703.06114 | V-meta |
| Geirnaert2020 | Geirnaert, Francart, Bertrand. IEEE TNSRE 28(1):307–317 (MESD) | https://doi.org/10.1109/TNSRE.2019.2952724 | V-meta |
| Miran2018 | Miran, Akram, Sheikhattar, Simon, Zhang, Babadi. Front. Neurosci. 12:262 | https://doi.org/10.3389/fnins.2018.00262 | V-meta |
| Pan2024 | Pan et al. NeuroHeed. IEEE/ACM TASLP 32:4456–4470 | https://doi.org/10.1109/TASLP.2024.3451433 ; https://arxiv.org/abs/2307.14303 | V-meta |
| Zhang2023 | Zhang et al. BASEN. Interspeech 2023 | https://arxiv.org/abs/2305.09994 | V-meta |
| Hassan_MAESTRO | Hassan et al. MAESTRO corpus | https://huggingface.co/datasets/aspire-osu/maestro-eeg-dataset ; https://github.com/ASPIRE-OSU/MAESTRO ; arXiv id `2609.31898` (**unverified**) | Search-reported only |
