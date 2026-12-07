# MAESTRO Dataset Documentation (Reference Summary)

> **Note:** Details below are compiled from the official `ASPIRE-OSU/MAESTRO` repository (`README.md` and `scripts/dataloader.py`). Items marked **[TO VERIFY]** will be confirmed against the live Hugging Face repository `aspire-osu/maestro-eeg-dataset` by `scripts/01_audit_repository.py`.

## Layout (from official `README.md`)

```text
/data/maestro/
├── splits/
│   ├── within/fold_0.json ... fold_4.json    # 5-fold content-based split, pooled across all 16 subjects
│   └── loso/fold_00.json ... fold_15.json    # 16-fold subject-based split, one held-out subject each
├── metadata/
│   ├── trials.csv              # Trial metadata (trial_id, attended_speaker, kind, snr_db, ...)
│   ├── bad_channels.csv        # Per-subject bad EEG channel list
│   ├── audio_layout.json       # Speaker-to-file mapping and azimuth angles
│   └── eeg_channels.json       # Channel names and montage
├── data/
│   ├── eeg/subject=S01/trial=eval_001.parquet    # Columns: t_sec, sample_idx, ch_Fp1, ..., ch_O2
│   ├── gaze/subject=S01/trial=eval_001.parquet   # Columns: t, gaze2d_x/y, gaze3d_x/y/z, L/R_pupil, ...
│   └── imu/subject=S01/trial=eval_001.parquet    # Columns: t, ax, ay, az, gx, gy, gz
└── media/
    ├── audio/<trial_id>/speaker{N}_dev{D}_{L|R}_spkid{ID}.flac
    ├── video/subject=S01/eval_001.mp4
    └── timing/subject=S01/trial=eval_001.json    # Unified sync timestamps
```

## Key Findings from Official `scripts/dataloader.py`

1. **Label Source:** `metadata/trials.csv` (`trial_id`, `attended_speaker`, `kind`). Main evaluation trials have `kind == "main"`. `attended_speaker` is 1-based (1..4) and converted to 0-based `att_idxs` (`attended_speaker - 1`). **[TO VERIFY: check actual `trials.csv` columns and whether `attended_speaker` varies per subject or is fixed per `trial_id`.]**
2. **Attendable Speakers:** `metadata/audio_layout.json` lists speakers with an `attendable` flag (`True` for Speakers 1–4, `False` for distractors 5–6).
3. **Synchronization (`_load_sync`):**
   - `media/timing/subject=Sxx/trial=eval_XXX.json` provides `align.anchor_unix`, `align.end_unix`, `align.overlap_sec`, `eeg.first_sample_unix`, `eeg.t0_internal_sec`, `audio.t0_unix`, `audio.devices[].playback_start_unix`, and `tobii.recording_start_unix`.
   - EEG internal `t_sec` is mapped to Unix time via:
     `eeg_unix = eeg_first_sample_unix + (t_sec - eeg_t0_internal_sec)`
   - EEG filtering (`60 Hz notch` -> `1-40 Hz bandpass` -> bad-channel detection -> mastoid/average ref -> spline interp -> z-score) is performed on the **full unmasked trial** before masking to `[anchor_unix, anchor_unix + trial_end_sec]` and resampling `500 -> 64 Hz`.
   - Audio uses `RAW_TO_LOGICAL_DEVICE = {6: 1, 5: 2, 3: 3}` to map `device_id_raw` in `timing.json` to `device` in `audio_layout.json`.
4. **Acoustic Confound & `quantile_match_candidates`:**
   - Official `dataloader.py` documents that the attended talker was prepared differently from competitors (~15 dB louder, 9.4 dB crest factor difference, lower kurtosis/skew/sparsity).
   - Because z-scoring is affine-invariant, envelope shape differences survive z-scoring (`audio_only_probe` scores `0.5597` vs `0.25` chance on `raw`).
   - Official default (`qmatch`) applies per-window histogram equalization (`quantile_match_candidates`) across the 4 candidates so all 4 share an identical multiset of values.
5. **Official Splits:**
   - `loso`: `fold["test_subjects"]` vs `fold["train_subjects"]` (strings like `"S01"`).
   - `within`: Note `dataloader.py` checks `elif setting == "intra":` and reads `fold["test_trials"]` vs `fold["train_trials"]` (`trial_meta_tid`). **[TO VERIFY: inspect actual `splits/within/fold_0.json` `setting` field on HF.]**
