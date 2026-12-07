# Stage 1 EEG Quality Notes & Sign-off Qualifications

## Coverage
- Audited **80** evaluation trials (5 trials × 16 subjects) out of 1,600 total evaluation trials (`rev=534710be3a1132a83774bb6a80b7bf3f69a6d511`).
- Numerical integrity passed on all 80 sampled trials (`0` NaNs, `0` Infs, `32/32` channels, monotonic `t_sec`, `499.9999–500.0000 Hz`).

## Documented Observations
1. **Six flat-channel cases:** 6 of 80 audited trials contained at least one flat channel. Official `filter_reference_eeg()` detects flat channels (`std < 1e-9`) after filtering and interpolates them via MNE spherical splines (when MNE is installed) or excludes them from mastoid referencing.
2. **Rail-to-rail peak-to-peak (`max_ptp = 0.16777215`):** Observed in `S01` and `S06`, corresponding to full-scale `±0.0839` ADC swing (`2 × 0.08388608`), though `trials_with_any_saturation_ge_10pct = 0` across all 80 trials.
3. **Raw vs post-filter bad-channel matching (`0.2125`):** Stage 1 ran MAD outlier detection on *unfiltered* raw EEG, whereas official `dataloader.py` runs `_detect_bad_channels()` *after* 60 Hz notch + 1–40 Hz bandpass filtering (and does not read `metadata/bad_channels.csv`).
4. **Synchronization:** Official `i0 = max(0, ...)` clamping is preserved verbatim for Stage 2 baseline reproduction; corrected start-alignment is deferred to Stage 3.
