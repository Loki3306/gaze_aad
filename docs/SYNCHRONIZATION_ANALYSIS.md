# Synchronization Analysis: `gaze_aad` vs Official `ASPIRE-OSU/MAESTRO`

## 1. Line-by-Line Comparison with Official `scripts/dataloader.py`

1. **Timing JSON (`_load_sync`, lines 524–559):**
   - `anchor_unix = align["anchor_unix"]`, `end_unix = align["end_unix"]`, `trial_end_sec = align.get("overlap_sec", end_unix - anchor_unix)`.
   - `RAW_TO_LOGICAL_DEVICE = {6: 1, 5: 2, 3: 3}` maps `device_id_raw` in `timing["audio"]["devices"]` to logical device IDs (`1, 2, 3`) in `metadata/audio_layout.json`.
   - Our `src/synchronization/timing_parser.py` reproduces this mapping identically.
2. **EEG Clock Alignment (`load_trial`, lines 644–651):**
   - `eeg_unix = eeg_first_sample_unix + (t_sec - eeg_t0_internal_sec)`
   - `mask = (eeg_unix >= anchor_unix) & (eeg_unix <= anchor_unix + trial_end_sec)`
   - Filtering/referencing (`filter_reference_eeg`) runs on the **full unmasked recording** before masking, keeping filter edge transients outside `[anchor_unix, anchor_unix + trial_end_sec]`.
   - `resample_poly(x, 64, 500)` (`up=16, down=125`) yields `ceil(N_500 * 16 / 125)` samples (~`1921` for `15001` samples).
3. **Audio Clock Alignment (`load_trial`, lines 670–690):**
   - `i0 = max(0, int(round((anchor_unix - audio_t0) * sr)))`
   - `i1 = int(round((anchor_unix + trial_end_sec - audio_t0) * sr))`
   - `wav_slice = wav[i0:i1]`

## 2. Observed 77–162 ms Device Offset & `1910–1915` Sample Count

In our Iteration 2 audit (`synchronization_audit.csv`), Device 1 and Device 2 did not start simultaneously:
- One device started at `anchor_unix` (`0.0 ms` offset), while the other started `76.8–162.5 ms` **after** `anchor_unix` (`audio_t0 > anchor_unix`).
- Because `i0 = max(0, round((anchor_unix - audio_t0) * sr))` clamps negative `i0` to `0`, the slice `wav[0:i1]` spans `(30.0 - offset_sec)` seconds (~29.84–29.92 s, or `1910–1915` samples at 64 Hz) rather than `1920` samples.
- **Important distinction:** This `77–162 ms` offset is a **playback-start clock offset** recorded in `timing.json`, not physical acoustic propagation latency. Moreover, clamping `i0` to `0` places `wav[0]` of the delayed device at `t = 0` (`anchor_unix`), shifting it ~5–10 samples (at 64 Hz) relative to EEG unless padded at the start or `anchor_unix` is shifted to `max(audio_t0)`.
- **Stage 2 Protocol:** For exact benchmark reproduction, we will document and preserve the official `dataloader.py` slicing first, and evaluate aligned-start correction as a controlled Stage 3 experiment.
