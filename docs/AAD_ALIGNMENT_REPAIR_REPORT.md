# MAESTRO Audio Alignment & Cache Versioning Repair Report

## 1. Root Cause Confirmed in Code
In `src/data/maestro_builder.py`:
- Both `_load_or_compute_trial_64hz()` and `_load_or_compute_subset_trial_64hz()` previously cached audio envelopes in `audio_env_mem` using only `tid` (`trial_id`) as the dictionary key.
- Because `TrialTimingInfo` (`anchor_unix`, `end_unix`, `overlap_sec`, `audio_device_t0_unix`) is per-subject (`(sid, tid)`), caching by `tid` alone meant that after `S01` computed envelopes for `eval_001..eval_100`, subjects `S02..S16` could receive `S01`'s time-aligned envelopes whenever `audio_env_mem` was populated in the same dataset build.
- Additionally, `_load_or_compute_subset_trial_64hz()` read `preprocessed_64hz/{sid}_{tid}.npz` without validating `preproc_version`, `subject_id`, `trial_id`, `montage`, `ref_mode`, `align_mode`, `bad_ch_policy`, `timing_fingerprint`, or `hf_revision`.

## 2. Implemented Repairs

### 2.1 Subject-Specific In-Memory Cache Key
- `audio_env_mem` in both `_load_or_compute_trial_64hz()` and `_load_or_compute_subset_trial_64hz()` is now keyed by `(sid, tid, align_mode)`.
- `build_eeg_only_dataset()` also accepts `align_mode`, `cache_version`, and `rebuild_cache` and forwards them consistently.

### 2.2 Unified Alignment Modes (`src/preprocessing/audio_preprocessing.py`)
`extract_trial_attendable_envelopes(..., align_mode=...)` now supports three explicit modes:
1. `legacy`: Preserves the historical `i0 = max(0, raw_i0)` slice and `trial_target_rms` normalization for exact backward comparability.
2. `anchor_pad`: Prepends `max(0, -raw_i0)` zero samples when a device starts after `anchor_unix`, matching anchor time.
3. `abs_time_pad`: Enforces unified `[anchor_unix, anchor_unix + overlap_sec]` coordinates by clamping `i1 = min(len(wav), raw_i1)`, prepending `pad_left = max(0, -raw_i0)` zeros, and appending `pad_right = max(0, raw_i1 - len(wav))` zeros, with safe zero-vector fallback on empty overlap.

### 2.3 Versioned Cache Namespace (`v1_legacy` vs `v2_repaired`)
- `v1_legacy` (default for historical baseline reproduction) leaves existing `preprocessed_64hz*` caches untouched.
- `v2_repaired` writes to a separate `preprocessed_64hz_v2*` directory and embeds metadata fields checked by `_validate_v2_npz_metadata()`:
  - `preproc_version` (`PREPROC_CACHE_VERSION = "v2"`)
  - `subject_id`, `trial_id`, `montage`, `ref_mode`, `align_mode`, `bad_ch_policy`
  - `timing_fingerprint` (`compute_timing_fingerprint(tinfo)`)
  - `hf_revision` (`PINNED_REVISION`)
  - `detected_bads_json`, `bad_mask`
- `--rebuild-cache` forces recomputation even when a `.npz` file exists.

### 2.4 Empirical Timing & Cache Audit Tooling
- Added `src/data/alignment_audit.py` and `scripts/audit_subject_alignment.py` to:
  1. Compute per-listener/per-trial timing offsets relative to `S01` (`alignment_difference_ms`, `alignment_difference_samples` at 64 Hz) across all 16 listeners × 100 trials.
  2. Inspect legacy `.npz` caches (`audit_legacy_npz_cache_reuse`) to count how many listener files contain bit-identical `aud_0..3` arrays to the reference subject.

## 3. Empirical Status
- **Synthetic unit tests (`tests/test_audit_repairs.py`)**: Verified `abs_time_pad` start-padding, early-end truncation, empty-overlap safety, `(sid, tid, align_mode)` cache isolation, `_validate_v2_npz_metadata()` rejection on mismatched metadata, and `audit_legacy_npz_cache_reuse()` detection.
- **Pending Kaggle run**: Real MAESTRO 16-subject timing offset measurements must be generated on Kaggle via `python scripts/audit_subject_alignment.py`.
