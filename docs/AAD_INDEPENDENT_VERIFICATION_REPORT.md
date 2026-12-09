# Independent Verification Gate Report: MAESTRO AAD Repairs

> **Verification Separation Principle**: This report strictly separates (1) **implementation correctness** (verified in code), (2) **synthetic-test correctness** (`193 passed` locally), (3) **real-data pipeline correctness** (pending Kaggle timing audit), and (4) **measured model performance** (no real MAESTRO retraining has been launched yet).

---

## 1. Verified Repairs (Git Diff & Source Review)
`git diff --check` exited `0` with no whitespace or conflict-marker errors. All 7 modified tracked files and 12 new files were inspected:

| File | Original Behavior | Repaired Behavior | Compatibility Risk | Verifying Test |
|---|---|---|---|---|
| `src/data/maestro_builder.py` | `audio_env_mem` keyed by `tid` only; unvalidated `preprocessed_64hz/*.npz` reuse; `info` discarded; `build_eeg_only_dataset` lacked `align_mode`/`cache_version` | Keyed by `(sid, tid, align_mode)`; `v2_repaired` namespace (`preprocessed_64hz_v2*`) + `_validate_v2_npz_metadata()`; `bad_ch_policy` + `bad_channels_mask` + `n_excluded_bad_trials`; `full_32ch` path wired | Low (`v1_legacy` + `align_mode="legacy"` preserved) | `test_full_32ch_builder_path_and_v2_cache_isolation`, `test_subset_exclude_trial_and_mask_zero_end_to_end`, `test_v2_cache_metadata_validation_and_namespace_isolation` |
| `src/preprocessing/audio_preprocessing.py` | Only `legacy` / `anchor_pad`; zero-padding occurred *before* `extract_envelope()` | Added `extract_trial_attendable_envelopes_with_mask()`: for `anchor_pad` / `abs_time_pad`, extracts envelope strictly on recorded waveform `w` first, then maps onto 64 Hz `[anchor_unix, anchor_unix + overlap_sec]` grid while returning `valid_masks` | Low (`legacy` branch untouched) | `test_abs_time_pad_envelope_first_and_validity_mask`, `test_alignment_mode_edge_cases_and_subject_differences` |
| `src/preprocessing/montage.py` | Excluded bads from CAR mean, kept all channels, no channel diagnostics | Added `compute_channel_diagnostics()` and `bad_ch_policy in ("keep", "mask_zero")` (zeroing after `zscore_channels`) | Low (`keep` default unchanged) | `test_bad_channel_diagnostics_and_mask_zero_policy` |
| `src/models/maestro_losses.py` | `contrastive()` treated same-trial overlapping windows as negatives; `null_hinges()` rolled batch | `trial_id` masking (`diag \| (same & diff_trial)`) in `contrastive()`; `select_trial_aware_negative_indices()` in `null_hinges()`; finite `0.0` fallback | Low (`trial_id=None` preserves legacy behavior) | `test_trial_aware_contrastive_and_null_hinges_no_same_trial_negatives` |
| `src/training/wave1_losses.py` & `scripts/16_run_wave1_experiments.py` | Only single combined loss; no `trial_id` on `MultiViewGPUSplitTensors` | Added `loss_mode in ("L0","L1","L2","L3","L4")`, `parts["total"]`, and `trial_id` tensor | Low (`L1` default reproduces baseline) | `test_wave1_loss_modes_and_w_aux_w_adv` |
| `scripts/24_train_ref_c.py` | Discarded loss `parts`, no `--w-adv` / `--loss-mode`, no per-epoch history CSV/JSON | Exposed `--loss-mode`, `--w-adv`, `--cache-version`, `--rebuild-cache`, `--bad-ch-policy`; saved `ref_c_fold_XX_history.csv` & `ref_c_training_histories.json` | Low (defaults match baseline) | `test_ref_c_history_logging_and_w_adv_smoke` |
| `src/data/alignment_audit.py` & `scripts/audit_subject_alignment.py` | No timing/cache audit tool | Added per-subject timing offset & legacy `.npz` identical-array auditor | None (new read-only tool) | `test_alignment_audit_fingerprint_and_legacy_cache_detection` |
| `src/models/classical_baselines.py` & `scripts/25_run_classical_baselines.py` | No classical baselines | Added `BackwardRidgeDecoder`, `ForwardTRFDecoder`, `RegularizedCCADecoder` on 5 official folds + negative controls | None (new standalone baseline) | `test_classical_decoders_recover_synthetic_tracking_and_zero_eeg_is_chance`, `test_classical_baselines_script_smoke` |

---

## 2. Unresolved Defects & Architectural Gaps
1. **Real-data timing & classical baselines not yet run on MAESTRO**: Local machine has no cached MAESTRO dataset (`NO_LOCAL_CACHE`), so the 1,600-trial timing audit (`scripts/audit_subject_alignment.py`) and classical baseline accuracies (`scripts/25_run_classical_baselines.py`) have **not** been measured on real data yet.
2. **`bad_channels_mask` is not consumed inside `RefCAADModel`**: Under `bad_ch_policy="mask_zero"`, bad channels are zeroed in `montage.py` *after* `zscore_channels()` and stay `0.0` through `resample_signal()` and `window_trial_arrays()`, but `RefCAADModel` does not take `bad_channels_mask` as an explicit mask argument. The zeroed channel's weight column contributes `0`, while `spatial_conv` bias and channel-mixing normalization (`GroupNorm`/`LayerNorm`) still operate on the 8-channel projected representation.
3. **Same-stimulus across different `trial_id`s**: Within a single subject (`same_subj`), `eval_001..eval_100` are 100 distinct trials; `contrastive()` already restricts negatives to `same_subj`, so cross-subject repetition of `eval_001` does not create cross-subject negatives. However, if any MAESTRO trials within the same listener share overlapping stimulus audio segments under different `trial_id`s, `trial_id` alone would not filter those; this should be checked against `trials.csv` / `audio_manifest.json` on Kaggle.
4. **`audio_valid_mask` not yet passed to loss masking**: `extract_trial_attendable_envelopes_with_mask()` now computes exact `valid_masks` and keeps missing segments at exact `0.0` instead of z-score-shifted constants, but `window_trial_arrays()` and `StableCouplingHead` do not yet mask out missing-audio timesteps from correlation.

---

## 3. Cache Compatibility Evidence
- `v1_legacy` writes/reads `preprocessed_64hz*` and leaves historical caches untouched.
- `v2_repaired` writes/reads `preprocessed_64hz_v2*` and enforces `_validate_v2_npz_metadata()` checking `preproc_version == "v2"`, `subject_id`, `trial_id`, `montage`, `ref_mode`, `align_mode`, `bad_ch_policy`, `timing_fingerprint`, and `hf_revision == PINNED_REVISION`.
- `test_full_32ch_builder_path_and_v2_cache_isolation` verified that contaminating a `v2_repaired` cache file with an unversioned `.npz` (missing `preproc_version` and metadata) causes `v2_repaired` to reject and rebuild it rather than silently loading contaminated data.

---

## 4. Audio Alignment Mathematics & Boundary Behavior (`abs_time_pad`)
- **Fixed pre-Hilbert zero-padding defect**: Previously, `extract_trial_attendable_envelopes` concatenated zeros to raw audio `w` *before* calling `extract_envelope()`, which could cause Hilbert/Butterworth boundary ringing and shifted missing `0.0` regions to `-mean/std` during `zscore_channels()`.
- **Current behavior** (`src/preprocessing/audio_preprocessing.py::extract_trial_attendable_envelopes_with_mask`):
  1. Slices recorded waveform `w = wav[max(0, raw_i0) : min(len(wav), raw_i1)]`.
  2. Runs `extract_envelope(w, sr, target_rms=trial_target_rms, fs_out=fs_out)` **strictly on recorded samples `w`**.
  3. Maps `env_valid` onto the 64 Hz `[anchor_unix, anchor_unix + overlap_sec]` grid starting at `start_idx = max(0, int(round((pad_left / sr) * fs_out)))` (quantized to nearest 64 Hz sample, `<= 7.8 ms` error) and fills `valid_masks[start_idx : start_idx + n_copy] = 1`.
  4. Missing intervals remain exact `0.0` with `valid_mask = 0`.
  5. Empty overlap (`len(w) == 0`) returns exact zero envelope and zero mask of length `round(overlap_sec * fs_out)`.

---

## 5. Bad-Channel End-to-End Trace
1. `montage.py::filter_reference_subset_eeg()`: Detects bad channels via `detect_bad_channels()` (flat `std < 1e-9`, saturated `>= ADC_CLIP = 0.0839`, or `MAD > 6.0`), excludes bads from `good_subset_car` mean, applies `zscore_channels()`, and **then** zeros `out[:, bad_idx] = 0.0` when `bad_ch_policy == "mask_zero"`.
2. `montage.py::preprocess_subset_and_align_eeg()`: Slices overlap, resamples to 64 Hz (zero column stays `0.0`), computes `compute_channel_diagnostics()`, returns `bad_mask` and `detected_bads`.
3. `maestro_builder.py::build_eeg_subset_dataset()`:
   - Under `bad_ch_policy="exclude_trial"`, drops trials with `len(detected_bads) >= max_bad_channels` and records `n_excluded_bad_trials`.
   - Persists `bad_channels_mask` `(N_trials, C)`, `trial_meta_bad_channels`, `bad_ch_policy`, `n_excluded_bad_trials`.
4. `windowing.py::window_trial_arrays()`: Slices windows without re-z-scoring, preserving exact `0.0` in masked channels (verified in `test_subset_exclude_trial_and_mask_zero_end_to_end`).

---

## 6. Contrastive Objective Verification (`L0`–`L4`)
- `contrastive(head, brain_enc, audio_pos, subject, trial_id)`: Masks `valid = diag | ((subject[:, None] == subject[None, :]) & (trial_id[:, None] != trial_id[None, :]))` in both row and column softmax directions. Rows/cols with `< 2` valid entries are excluded; if none exist, returns `brain_enc.sum() * 0.0` (finite `0.0`, no `NaN`).
- `null_hinges(..., subject, trial_id, seed)`: Uses `select_trial_aware_negative_indices()` for deterministic same-subject, different-trial negatives (`perm_term = 0.0` if no valid negative exists, `zero_term` remains active).
- `L0`: Task-only (`lambda_nce=0`, `trial_id=None`).
- `L1`: Historical `total_loss` + `within_nce` (`trial_id=None`).
- `L2`: `trial_id`-aware `total_loss` without `within_nce`.
- `L3`: Full `trial_id`-aware `total_loss` + `within_nce`.
- `L4`: `trial_id`-aware `null_hinges` + `within_nce` with `w_clip=0.0`.

---

## 7. Classical Baseline Mathematical Review
- `BackwardRidgeDecoder`: Interior-valid multi-lag EEG matrix `X` (`lag >= 0`, `t + lag`) -> attended envelope `y[:, t0:t1]`; closed-form `(X^T X + alpha I)^{-1} X^T y` with `alpha` tuned strictly on inner validation (`carve_inner_val_content`); scored by Pearson correlation across 4 candidates.
- `ForwardTRFDecoder`: Interior-valid multi-lag attended envelope `A` (`lag >= 0`, `t - lag`) -> 6-channel EEG `Y[:, t0:t1, :]`; ridge fit per channel, scored by mean per-channel Pearson correlation.
- `RegularizedCCADecoder`: Solves regularized generalized eigenvalue problem `C_xy C_yy^{-1} C_yx u = rho^2 C_xx u` via `scipy.linalg.eigh` on inner-train only, selecting `(reg, n_components)` on inner validation.
- All three return exact `0.0` scores on `zero_eeg` and run the exact same 5 official folds and negative controls (`zero_eeg`, `shuffled_eeg`, `mismatched_audio`) as `Ref-C`.

---

## 8. Test Results & Warnings Summary
- **Targeted suite** (`python -m pytest tests/test_audit_repairs.py tests/test_classical_baselines.py -v`): **`19 passed, 1 warning in 6.66s`**.
- **Full suite** (`python -m pytest -q`): **`193 passed, 2 warnings in 58.58s`** (`0` failed, `0` skipped).
- **Explicit warnings (unsuppressed)**:
  1. `tests/test_audit_repairs.py::test_bad_channel_diagnostics_and_mask_zero_policy` (`src/preprocessing/montage.py:98`): `RuntimeWarning: Precision loss occurred in moment calculation due to catastrophic cancellation...` from `scipy.stats.kurtosis` on the zero-variance masked/flat channel.
  2. `tests/test_near_ear_benchmark.py::test_per_subject_retention_and_paired_stats` (`scipy/stats/_axis_nan_policy.py:423`): `RuntimeWarning: Precision loss occurred in moment calculation...` on identical synthetic paired stats.
- **CLI `--help` checks**: `scripts/audit_subject_alignment.py --help`, `scripts/24_train_ref_c.py --help`, and `scripts/25_run_classical_baselines.py --help` all exited `0`.
- **`git diff --check`**: Exited `0` (standard Windows LF->CRLF notices only).

---

## 9. Remaining Risks
1. If real MAESTRO timing JSONs show large inter-listener offsets (`> 0` ms), historical `v1_legacy` runs may have suffered audio misalignment on `S02..S16` — to be quantified immediately by Step 1 on Kaggle.
2. `abs_time_pad` quantizes pre-anchor start offsets to 64 Hz samples (`<= 7.8 ms` error).
3. `RefCAADModel` does not yet zero-mask `SpatialHead` / `GroupNorm` statistics using `bad_channels_mask` or `audio_valid_mask`.

---

## 10. Exact Next Kaggle Commands (Execution Order)
Run in a fresh Kaggle notebook session **in order** (do not skip Step 1 or Step 2 before GPU training):

1. **Setup & pull latest code**:
   - `!git pull` (once local verified changes are pushed)
2. **Step 1 — Empirical 1,600-trial timing & legacy cache audit (CPU)**:
   - `python scripts/audit_subject_alignment.py --cache-dir /kaggle/working/maestro_cache --out-dir outputs/alignment_audit`
3. **Step 2 — Classical linear baselines on repaired cache (CPU)**:
   - `python scripts/25_run_classical_baselines.py --method all --cache-version v2_repaired --align-mode abs_time_pad --bad-ch-policy mask_zero --cache-dir /kaggle/working/maestro_cache --out-dir outputs/classical_v2`
4. **Step 3 — Controlled `Ref-C` re-run (`R2`: `v2_repaired` + `abs_time_pad` + `L3`)**:
   - `python scripts/24_train_ref_c.py --norm-mode group --n-segments 5 --lambda-nce 0.3 --loss-mode L3 --cache-version v2_repaired --align-mode abs_time_pad --rebuild-cache --bad-ch-policy keep --montage temporal_6ch_fc_cp --ref-mode good_subset_car --seed 42 --cache-dir /kaggle/working/maestro_cache`
