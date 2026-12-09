# MAESTRO EEG-Only AAD Forensic Implementation Audit

## 1. Executive Summary
This audit investigated why the 6-channel EEG-only four-class Auditory Attention Decoding (AAD) model (`Ref-C`, `temporal_6ch_fc_cp`, 10s windows, 5s hop, 5 official within-subject folds) plateaued near `38.86%` (`seg1`) / `39.45%` (`seg5`) while four architectural backbone replacements (`msr_tcn`, `eegnet_tcn`, `eeg_conformer`, `graph_tcn`) regressed toward chance (`26.19%`–`29.44%`).

Inspection of the actual data pipeline, preprocessing, cache reuse, loss implementation, and training loop identified **four confirmed code-level defects** plus **missing classical linear baselines**:

1. **P0 — Cross-subject audio alignment cache collision (`src/data/maestro_builder.py`)**:
   - `_load_or_compute_trial_64hz()` and `_load_or_compute_subset_trial_64hz()` keyed `audio_env_mem` solely by `tid` (`trial_id`), even though `timing` (`TrialTimingInfo.anchor_unix`, `audio_device_t0_unix`) is listener-specific. When iterating subjects `S01..S16`, `S02..S16` could reuse `S01`'s time-aligned audio envelopes in memory, and `_load_or_compute_subset_trial_64hz()` could also read unvalidated `preprocessed_64hz/{sid}_{tid}.npz` files without verifying alignment mode, montage, bad-channel policy, or dataset revision.
2. **P0 — Audio slice boundary handling (`src/preprocessing/audio_preprocessing.py`)**:
   - `extract_trial_attendable_envelopes()` previously supported only `legacy` (`i0 = max(0, raw_i0)`) and `anchor_pad` without unified `[anchor_unix, anchor_unix + overlap_sec]` start/end zero-padding (`abs_time_pad`) when streams start after `anchor_unix` or end before `end_unix`.
3. **P1 — Contrastive false negatives & same-trial negative sampling (`src/models/maestro_losses.py`, `src/training/wave1_losses.py`)**:
   - With 10s windows and 5s hop, each 30s trial yields 5 overlapping windows (`50%` overlap). `contrastive()` previously masked only the diagonal (`diag`) as positives and treated all other same-subject windows—including overlapping windows from the **same trial**—as negatives.
   - `null_hinges()` previously used `torch.roll(..., 1)` across the batch, allowing same-trial windows to be sampled as negative pairs.
4. **P1 — Bad-channel observability & training diagnostics (`src/preprocessing/montage.py`, `src/data/maestro_builder.py`, `scripts/24_train_ref_c.py`)**:
   - `preprocess_subset_and_align_eeg()` discarded `info` in `maestro_builder.py` and offered no `mask_zero` or `exclude_trial` policy.
   - `scripts/24_train_ref_c.py` discarded `parts` from `wave1_total_loss()`, exposed no `--w-adv` or `--loss-mode` CLI flags, and saved no per-epoch loss-component or subsystem gradient-norm histories.
5. **P2 — Missing classical linear AAD baselines (`src/models/classical_baselines.py`, `scripts/25_run_classical_baselines.py`)**:
   - No leak-free Backward Ridge, Forward TRF, or Regularized CCA baseline existed on the exact same 6-channel montage, `qmatch` bank, and 5 official folds.

## 2. Severity & Impact Table
| ID | Component | Confirmed Defect | Repair Implemented |
|---|---|---|---|
| `P0-1` | `src/data/maestro_builder.py` | `audio_env_mem` keyed by `tid` only; unvalidated `.npz` reuse | Keyed by `(sid, tid, align_mode)`; added `v2_repaired` cache namespace + `_validate_v2_npz_metadata()` |
| `P0-2` | `src/preprocessing/audio_preprocessing.py` | Missing unified `abs_time_pad` start/end padding | Added `align_mode="abs_time_pad"` while preserving `legacy` and `anchor_pad` |
| `P0-3` | `src/data/alignment_audit.py`, `scripts/audit_subject_alignment.py` | No empirical cross-listener timing/cache audit tool | Added timing JSON + legacy `.npz` audit script & summarizer |
| `P1-1` | `src/models/maestro_losses.py` | Same-trial overlapping windows treated as negatives in `contrastive()` & `null_hinges()` | Added `trial_id` masking (`valid = diag \| (same & diff_trial)`) + `select_trial_aware_negative_indices()` |
| `P1-2` | `src/training/wave1_losses.py`, `scripts/24_train_ref_c.py` | No `L0`–`L4` loss ablation, no `--w-adv`, no per-epoch loss/grad CSV/JSON | Added `--loss-mode {L0,L1,L2,L3,L4}`, `--w-adv`, and `ref_c_fold_XX_history.csv` / `ref_c_training_histories.json` |
| `P1-3` | `src/preprocessing/montage.py`, `src/data/maestro_builder.py` | No bad-channel diagnostics or policies; `info` discarded | Added `compute_channel_diagnostics()`, `bad_ch_policy in ("keep","mask_zero","exclude_trial")`, and `bad_channels_mask` |
| `P2-1` | `src/models/classical_baselines.py`, `scripts/25_run_classical_baselines.py` | No classical linear AAD baselines | Added `BackwardRidgeDecoder`, `ForwardTRFDecoder`, `RegularizedCCADecoder` + 5-fold runner |

## 3. Execution Status Note (Local vs Kaggle)
- **Verified locally (synthetic + unit/smoke tests)**: All `190` pytest tests pass (`0` failed, `0` skipped) after all code repairs.
- **Not yet executed (requires Kaggle MAESTRO cache)**: The local workstation has no cached MAESTRO parquet/WAV/timing files. Therefore, running `scripts/audit_subject_alignment.py` across the real 16 listeners × 100 trials (`1,600` trials) and running GPU training with `v2_repaired` + `abs_time_pad` + `L3` remain pending Kaggle execution.
