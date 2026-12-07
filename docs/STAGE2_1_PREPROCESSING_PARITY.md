# Stage 2.1: Official vs Implemented Preprocessing Parity

Source of truth: `ASPIRE-OSU/MAESTRO` (`scripts/dataloader.py`).

| Component | Official Function (`dataloader.py`) | `gaze_aad` Implementation | Parity Notes |
|---|---|---|---|
| EEG filtering & ref | `filter_reference_eeg()` (L168–226) | `src/preprocessing/eeg_preprocessing.py::filter_reference_eeg()` | 60 Hz notch (`Q=30`) → 1–40 Hz 4th-order Butterworth (`sosfiltfilt`) → `_detect_bad_channels()` → MNE mastoid/avg ref + spline interp (or avg fallback) → per-channel z-score |
| EEG masking & resample | `load_trial()` (L644–651) | `preprocess_and_align_eeg()` | Filters full unmasked EEG before masking to `[anchor_unix, anchor_unix + overlap_sec]` and `resample_poly(..., 64, 500)` |
| Audio envelope | `extract_envelope()` (L241–270) | `src/preprocessing/audio_preprocessing.py::extract_envelope()` | Hilbert `abs` → 20 Hz 4th-order LP (`sosfiltfilt`) → `resample_poly(..., 64, 16000)` → z-score |
| Audio slicing | `load_trial()` (L664–699) | `extract_trial_attendable_envelopes()` | Preserves `i0 = max(0, int(round((anchor_unix - audio_t0) * sr)))` and two-pass `trial_target_rms` |
| Q-matching | `quantile_match_candidates()` (L275–321) | `quantile_match_candidates()` | Exact per-window rank-averaging across `K=4` candidates + per-candidate z-score |
| Audio-only probe | `audio_only_probe()` (L1272–1327) | `audio_only_probe()` | 8 affine-invariant shape features + `GroupKFold(5)` `LogisticRegression` |
| Windowing & padding | `load_trial()` (L780–842) | `src/preprocessing/windowing.py::window_trial_arrays()` | Clips to shortest stream, pads up to `TRIAL_SEC=30.0` (`1920` samples) if `0 < 1920 - min_len <= 64` |
| Dataset & Sampler | `AADDataset`, `SubjectBatchSampler` (L1160–1267) | `AADDataset`, `SubjectBatchSampler`, `collate_fn` | Video/Gaze/IMU set to `None` in EEG-only mode; deterministic eval slot permutation seeded by global window index |
