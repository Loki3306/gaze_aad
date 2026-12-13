# Final Confirmatory Freeze Report — Stage 3.6 (`imu-sensor-fusion`)

> **Branch**: `imu-sensor-fusion`  
> **Code Commit**: `705d52e2117d6a69fe1d824510c38892afa6fc68` (`scripts/54_stage3_6_confirmatory_audit_and_run.py`)  
> **Archive Bundle (Kaggle Backup)**: `stage3_6_confirmatory_freeze_bundle.tar.gz` (`36 MB`: all checkpoints, `split_manifest_52_12_16_20.json`, `stage3_6_oof_predictions.npz`, `pinned_audio_layout.json`, `stage3_6_confirmatory_summary.json`, SHA-256 hashes, and report)  
> **Dataset**: MAESTRO (`aspire-osu/maestro-eeg-dataset`, pinned rev `534710be3a1132a83774bb6a80b7bf3f69a6d511`)

---

## 1. Protocol & Scope Statement (Zero-Leakage Uniform 4-Way Split)
- **Evaluation Scope**: 5-fold **within-subject content-disjoint** generalization on MAESTRO (`16` subjects, `1,600` main 30 s trials, `8,000` overlapping 10 s windows with 5 s hop @ `64 Hz`). Does **not** claim unseen-subject (LOSO) or new-room generalization.
- **Predetermined Uniform Split (`52 / 12 / 16 / 20` contents per fold, SHA-256 `834a6878302eea59...`)**:
  - **`train` (`52` contents)**: Exclusively trains **all** components (`H1b` seeds `[42, 100, 2026]`, `BiEEG` + `M1v2` + `WarmJoint` seeds `[42, 100, 2026, 7, 123]`, and `RichEEG96` scaler/logistic heads).
  - **`inner_val` (`12` contents)**: Neural checkpoint selection only (`RichEEG96` strictly excluded).
  - **`calibration` (`16` contents)**: Mutually untouched by **every** model's weights and early stopping; used **only** to fit temperature scaling and factorized fusion weights on the true multi-seed averages.
  - **`outer_test` (`20` contents)**: Evaluated strictly once.
- **Sensor Streams**: Causal 6-ch temporal scalp EEG (`FC5, T7, CP5, FC6, T8, CP6`) + 6-axis Tobii IMU (`accelerometer + gyroscope`; **magnetometer not used** in `data/imu`) + 8-band ERB Gammatone candidate speech envelopes. Tobii gaze is used **strictly for post-hoc forensic stratification**, never as model input.
- **Exact Zero-Input Invariants**: `H1b zero_eeg` coupling max `|logit| = 0.00e+00` | Audio-free `zero_both` max `|logit| = 0.00e+00` | Multiband audio-only probe = `0.2696`.

---

## 2. Headline Confirmatory Results
| System | Scientific Interpretation | Audio? | 10s Acc (`n=7,990`) [95% CI] | 10s Acc (`n=8,000`) | 30s Overlap-Agg (`n=1,600`) [95% CI] | CE (bits) | Hemi (`L/R`) [95% CI] | Pos (`In/Out`) [95% CI] |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `H1b_3Seed` | EEG-conditioned candidate speech-envelope matching (3-seed) | Yes | **`0.4108`** `[0.3945, 0.4272]` | `0.4110` | **`0.5331`** `[0.5050, 0.5606]` | `1.84595` | `0.6030` `[0.5899, 0.6161]` | `0.6118` `[0.5962, 0.6269]` |
| `AUDIO_FREE_WarmJoint` | Causal EEG-sensor + IMU joint decoding (no audio, no gaze) | **NO** | **`0.4096`** `[0.3897, 0.4301]` | `0.4098` | **`0.4256`** `[0.4006, 0.4512]` | `1.80857` | `0.6587` `[0.6403, 0.6770]` | `0.5880` `[0.5660, 0.6099]` |
| `AUDIO_FREE_Ens_Factorized` | Causal EEG-sensor + IMU factorized ensemble (no audio) | **NO** | **`0.4148`** `[0.3941, 0.4355]` | `0.4151` | **`0.4263`** `[0.4012, 0.4500]` | `1.79444` | `0.6646` `[0.6455, 0.6825]` | `0.5970` `[0.5755, 0.6194]` |
| `H1b_plus_WarmJoint` | Audio-backed H1b + WarmJoint fusion | Yes | **`0.4909`** `[0.4739, 0.5078]` | `0.4911` | **`0.5687`** `[0.5419, 0.5944]` | `1.66333` | `0.7041` `[0.6890, 0.7198]` | `0.6561` `[0.6398, 0.6724]` |
| **`STAGE3_6_FULL_FACTORIZED`** | **Audio-backed factorized multimodal ensemble** | Yes | **`0.4957`** `[0.4775, 0.5142]` | **`0.4960`** | **`0.5719`** `[0.5444, 0.5975]` | **`1.65246`** | **`0.7024`** `[0.6867, 0.7177]` | **`0.6594`** `[0.6446, 0.6749]` |

- **Paired `STAGE3_6_FULL_FACTORIZED − H1b_3Seed` (`n=7,990`)**: **`+0.0850`** (95% content-cluster CI `[+0.0673, +0.1021]`)
- **Paired `H1b_plus_WarmJoint − H1b_3Seed` (`n=7,990`)**: **`+0.0801`** (95% content-cluster CI `[+0.0650, +0.0952]`)

---

## 3. Exact MAESTRO Full-Stack Recording-Permutation Benchmark (`n_perm = 20`)
> Candidate audio and true labels remain fixed on `outer_test`; paired `(EEG, IMU)` recordings are permuted together across test windows and passed through the **complete** frozen calibrated stack.

| System | Setup | 10s Raw Acc (`n=8,000`) | Permuted-Recording Floor (Mean ± SD) | Physiological Recording Contribution [95% Content-Cluster CI] |
|---|---|---:|---:|---:|
| *Official MAESTRO EEG+IMU (ref)* | *32-ch EEG, non-causal offline* | *`0.5150`* | *`0.2777`* | *`+0.2373`* |
| `H1b_3Seed` | 6-ch causal EEG + audio | **`0.4110`** | `0.2492 ± 0.0049` | **`+0.1618`** `[+0.1465, +0.1763]` |
| `H1b_plus_WarmJoint` | 6-ch causal EEG + 6-axis IMU + audio | **`0.4911`** | `0.2510 ± 0.0047` | **`+0.2401`** `[+0.2244, +0.2551]` |
| **`STAGE3_6_FULL_FACTORIZED`** | 6-ch causal EEG + 6-axis IMU + audio (factorized) | **`0.4960`** | `0.2515 ± 0.0047` | **`+0.2445`** `[+0.2274, +0.2601]` |

*(Note: setups differ in channel count and causality — 6-ch causal vs 32-ch non-causal offline — so this is reported as a transparent side-by-side reference rather than a direct apples-to-apples leaderboard claim.)*

---

## 4. Full-Stack Per-Modality Negative Controls (`n=7,990` Valid Windows)
| Intervention | `H1b_3Seed` | `AUDIO_FREE_WarmJoint` | `AUDIO_FREE_Ens` | `H1b + WarmJoint` | `STAGE3_6_FULL` |
|---|---:|---:|---:|---:|---:|
| **`real` (intact)** | **`0.4108`** | **`0.4096`** | **`0.4148`** | **`0.4909`** | **`0.4957`** |
| `zero_both` | `0.2503` | `0.2497` | `0.2503` | `0.2503` | `0.2503` |
| `zero_eeg` | `0.2503` | `0.3746` | `0.3424` | `0.3762` | `0.3377` |
| `zero_imu` | `0.4108` | `0.3427` | `0.3558` | `0.4504` | `0.4507` |
| `shuffled_eeg` | `0.2479` | `0.3443` | `0.3497` | `0.3131` | `0.3161` |
| `shuffled_imu` | `0.4108` | `0.3051` | `0.3151` | `0.4109` | `0.4143` |
| `time_rev_imu` | `0.4108` | `0.4070` | `0.4163` | `0.4892` | `0.4960` |
| `time_rev_eeg` | `0.2492` | `0.3974` | `0.4029` | `0.3586` | `0.3686` |

---

## 5. Individual Audio-Free Branch Spatial Performance (`n=7,990`, 95% Content-Cluster CIs)
| Branch | 4-Speaker Acc [95% CI] | Hemisphere (`L/R`) [95% CI] | Position (`In/Out`) [95% CI] |
|---|---:|---:|---:|
| `BiEEG_5Seed` | `0.3481` `[0.3295, 0.3683]` | `0.6380` `[0.6222, 0.6540]` | `0.5438` `[0.5259, 0.5619]` |
| `M1v2_5Seed` | `0.3821` `[0.3632, 0.4019]` | `0.6337` `[0.6118, 0.6558]` | `0.5886` `[0.5692, 0.6090]` |
| `RichEEG96_52tr` | `0.3423` `[0.3291, 0.3551]` | `0.6140` `[0.5986, 0.6289]` | `0.5333` `[0.5189, 0.5480]` |
| `WarmJoint_5Seed_Heads` | `0.4096` `[0.3901, 0.4306]` | `0.6584` `[0.6393, 0.6769]` | `0.5901` `[0.5674, 0.6140]` |

---

## 6. Motion & Tobii Gaze Forensic Stratification (95% Content-Cluster CIs)
| Stratum | `n` | `H1b` Hemi [95% CI] | `BiEEG` Hemi [95% CI] | `BiEEG (<14Hz)` Hemi [95% CI] | `WarmJoint (AF)` 4-spk [95% CI] | `STAGE3_6_FULL` 4-spk [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| `ALL_VALID_IMU` | `7990` | `0.6030` `[0.5897, 0.6163]` | **`0.6380`** `[0.6220, 0.6546]` | `0.6091` `[0.5917, 0.6263]` | `0.4096` `[0.3900, 0.4296]` | **`0.4957`** `[0.4786, 0.5138]` |
| `Active_Head_Moving (stat<0.70)` | `5187` | `0.5957` `[0.5819, 0.6104]` | **`0.6480`** `[0.6314, 0.6648]` | `0.6190` `[0.5982, 0.6388]` | `0.4259` `[0.4028, 0.4494]` | **`0.4968`** `[0.4758, 0.5197]` |
| `Moderate_Motion (0.70<=stat<0.95)` | `1374` | `0.6164` `[0.5875, 0.6456]` | **`0.6092`** `[0.5741, 0.6448]` | `0.5764` `[0.5464, 0.6080]` | `0.3806` `[0.3420, 0.4219]` | **`0.4796`** `[0.4481, 0.5107]` |
| `Head_STILL (stat>=0.95)` | `1429` | `0.6165` `[0.5868, 0.6454]` | **`0.6298`** `[0.5898, 0.6705]` | `0.6046` `[0.5672, 0.6421]` | `0.3786` `[0.3362, 0.4240]` | **`0.5073`** `[0.4696, 0.5470]` |
| `Head_STILL & Eye_CENTERED (|gaze|<8°)` | `832` | `0.6130` `[0.5790, 0.6459]` | **`0.5661`** `[0.5101, 0.6216]` | `0.5637` `[0.5134, 0.6131]` | `0.3233` `[0.2757, 0.3744]` | **`0.4507`** `[0.4063, 0.4977]` |
| `Eye_ECCENTRIC (|gaze|>=12°)` | `1235` | `0.6211` `[0.5883, 0.6577]` | **`0.7806`** `[0.7476, 0.8135]` | `0.7522` `[0.7233, 0.7799]` | `0.4899` `[0.4444, 0.5374]` | **`0.5806`** `[0.5454, 0.6172]` |

---

## 7. Pinned Speaker-Layout Verification (`metadata/audio_layout.json`)
- **Pinned HF Revision**: `534710be3a1132a83774bb6a80b7bf3f69a6d511`
- **`metadata/audio_layout.json` SHA-256**: `98df993caedf015b09bc5fc45ca750a8ed4a07c2edbe8ddd647528df10f86978`
- **Verified Speaker Mapping (matches model canonical indices exactly)**:
  - `Speaker 1` (`dev=1, L`): `-67.5°` — Left / Outer
  - `Speaker 2` (`dev=1, R`): `-22.5°` — Left / Inner
  - `Speaker 3` (`dev=2, L`): `+22.5°` — Right / Inner
  - `Speaker 4` (`dev=2, R`): `+67.5°` — Right / Outer
  - `Speaker 5` (`dev=3, L`): `-135.0°` — Distractor only
  - `Speaker 6` (`dev=3, R`): `+135.0°` — Distractor only
