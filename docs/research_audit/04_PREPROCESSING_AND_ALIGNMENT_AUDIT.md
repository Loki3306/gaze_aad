# 04. Preprocessing & Alignment Audit

## 1. P0: Cross-Subject Audio Cache Collision — **FIXED in `v2_repaired` (Verify All Paths)**
- **Root Cause**: `v1_legacy` cached audio envelopes by `trial_id` only, causing `S02..S16` to reuse `S01`'s timing-sliced audio despite listener-specific `timing.json` offsets (`15/15` non-ref subjects, `86/100` trials differed; `mean=15.56 ms`, `p95=82.74 ms`, `max=175.01 ms` via `scripts/audit_subject_alignment.py`).
- **Repair**:
  - `src/data/maestro_builder.py:L117` (`_load_or_compute_trial_64hz`) and `L294` (`_load_or_compute_subset_trial_64hz`) now key `audio_env_mem` by `(sid, tid, align_mode)`.
  - `cache_version="v2_repaired"` writes to `preprocessed_64hz_v2_<suffix>/` and validates `preproc_version`, `subject_id`, `trial_id`, `montage`, `ref_mode`, `align_mode`, `bad_ch_policy`, `timing_fingerprint`, `hf_revision` (`L44-76, L265-273, L311-325`).
  - **Verification**: `Ref-C Fold 00` on `v2_repaired + legacy` achieved `0.3881` (`16/16` subjects > zero, `zero=0.2500`, `shuf=0.2512`), confirming `v2_repaired` preserves real coupling without `S01` cache collision.

## 2. P0: Audio Device Start Offsets & `abs_time_pad` Anomaly — **UNRESOLVED SCIENTIFIC BLOCKER**
- **Observation in MAESTRO `timing.json`**:
  - `RAW_TO_LOGICAL_DEVICE = {6: 1, 5: 2, 3: 3}` (`src/synchronization/timing_parser.py:L9`).
  - In every trial, the 3 playback devices start staggered (`0 ms`, `~82–88 ms` / `~5–6` samples, `~165–173 ms` / `~11` samples after `anchor_unix`), and the lead device rotates per trial (e.g., `raw 6` in `S01 eval_001`, `raw 5` in `S01 eval_050`).
- **How `legacy` vs `abs_time_pad` behave** (`src/preprocessing/audio_preprocessing.py:L89-132`):
  - `legacy` (`L109-113`): `i0 = max(0, raw_i0)`, `pad_left = 0`. Delayed devices (`playback_start_unix > anchor_unix`) start immediately at index `0` (5–6 samples earlier than `anchor_unix`, truncated to `1915` samples when on `aud_0..1`, then end-padded to `1920` in `src/preprocessing/windowing.py:L51-53`).
  - `abs_time_pad` (`L122-131`): extracts envelope on recorded audio, then zero-pads `grid[0:start_idx]` (`5–6` samples) and sets `mask[start_idx:start_idx+n_copy] = 1`.
- **Two Critical Defects Found**:
  1. **Validity masks are discarded**: `extract_trial_attendable_envelopes` (`L135-150`) drops `masks` (`envs, _ = extract_trial_attendable_envelopes_with_mask(...)`). Neither `maestro_builder.py` nor `RefCAADModel` nor `maestro_losses.py` receives or masks out padded samples.
  2. **Empirical `-8.50 pp` drop on Kaggle Fold 00**: `Ref-C` Fold 00 scored **`0.3881`** (`16/16` subjects) with `v2_repaired + legacy`, vs **`0.3031`** (`12/16` subjects) with `v2_repaired + abs_time_pad`. **Before using `abs_time_pad` in any neural run, we must inspect the `.npz` cache & `--error-audit-only` across window positions 0–4 to determine why `abs_time_pad` lost `8.50 pp`.**

## 3. P1: EEG Referencing & Bad-Channel Policies (`src/preprocessing/montage.py:L160-192`)
- `subset_car` (`L160-163`): subtracts mean of all 6 channels (`FC5, T7, CP5, FC6, T8, CP6`). If `T7` or `T8` clips/rails (`bad_channel_trial_counts`: `T7=121, T8=52` trials in Kaggle diagnostics), `subset_car` contaminates all 6 channels.
- `good_subset_car` (`L164-174`): excludes channels flagged by `detect_bad_channels` (`ADC_CLIP = 0.0839` or flat/kurtosis) from the CAR mean (`good_idx`), falling back to all-6 CAR if `<2` good channels remain.
- `robust_median_car` (`L175-178`): subtracts per-timestep median across the 6 channels.
- `bad_ch_policy` (`L187-191`, `L204`): `keep` leaves z-scored bad channels in place; `mask_zero` zeroes them after z-scoring; `exclude_trial` (in `maestro_builder.py`) drops trials with bad channels.
- **Note**: Classical baseline diagnostics showed `mask_zero` vs `keep` had negligible difference on linear decoders (`0.2514` vs `0.2537` TRF), and `good_subset_car` is already the standard for `Ref-C`.
