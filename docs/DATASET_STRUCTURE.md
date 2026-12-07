# MAESTRO Dataset Structure (Verified Against Live HF Repo)

- **HF Repo:** `aspire-osu/maestro-eeg-dataset`
- **Verified Revision SHA:** `534710be3a1132a83774bb6a80b7bf3f69a6d511`
- **Total Files:** `9,055`

## File Categories

| Category | Count | Path Convention | Required for EEG-Only? |
|---|---:|---|---|
| `eeg` | 1,680 | `data/eeg/subject=Sxx/trial={training,eval}_XXX.parquet` | **Yes** |
| `audio` | 630 | `media/audio/<trial_id>/speaker{1..6}_dev{1..3}_{L,R}_spkid{ID}.flac` | **Yes** |
| `timing` | 1,680 | `media/timing/subject=Sxx/trial={training,eval}_XXX.json` | **Yes** |
| `metadata` | 7 | `metadata/{audio_layout.json, audio_manifest.json, bad_channels.csv, eeg_channels.json, subjects.csv, trials.csv, trials_per_subject.csv}` | **Yes** |
| `splits` | 21 | `splits/{loso/fold_00..15.json, within/fold_0..4.json}` | **Yes** |
| `gaze` | 1,678 | `data/gaze/subject=Sxx/trial=...parquet` | No (excluded in EEG-only) |
| `imu` | 1,678 | `data/imu/subject=Sxx/trial=...parquet` | No (excluded in EEG-only) |
| `video` | 1,678 | `media/video/subject=Sxx/...mp4` | No (excluded from project) |

Note: `gaze`, `imu`, and `video` each have 1,678 files (2 `eval` trials missing across the corpus), whereas `eeg` and `timing` have all 1,680 files (16 subjects × 105 trials = 1,600 `eval` + 80 `training`).

## Verified Speaker Layout (`metadata/audio_layout.json`)

| Speaker | Device | Channel | Azimuth (deg) | Attendable | Spatial Groups |
|---:|---:|:---:|---:|:---:|---|
| 1 | 1 | L | `-67.5` | Yes | Left, Outer |
| 2 | 1 | R | `-22.5` | Yes | Left, Inner |
| 3 | 2 | L | `+22.5` | Yes | Right, Inner |
| 4 | 2 | R | `+67.5` | Yes | Right, Outer |
| 5 | 3 | L | `-135.0` | No (distractor) | — |
| 6 | 3 | R | `+135.0` | No (distractor) | — |

*(Note: This corrects the preliminary handoff summary, which swapped the angles of Speakers 1/2 and 3/4.)*

## Verified Label & Metadata Representation

- **`metadata/trials.csv`**: 105 rows (100 `main`, 5 `training`), shared across all 16 subjects.
  - Attended-speaker distribution across all 105 trials: `{1: 26, 2: 26, 3: 27, 4: 26}`.
  - Columns include `trial_id`, `kind`, `attended_speaker`, `hemisphere_attended`, `inout_attended`, `snr_db`, and per-device channel powers (`device1_left_power`, etc.).
- **`metadata/bad_channels.csv`**: 16 rows (`subject_id`, `bad_channels` semicolon-delimited, e.g., `S01: M1;M2`).
- **`metadata/eeg_channels.json`**: 32 channels, `sfreq = 500.0`, `mastoids = ["M1", "M2"]`, `montage = "standard_1020"`, `units = "raw ADC (clipped +/-0.0839)"`.
- **`splits/loso/fold_00.json`**: `setting = "loso"`, `test_subjects`, `train_subjects`, `trial_disjoint = true`.
- **`splits/within/fold_0.json`**: `setting = "intra"`, `split_by = "trial"`, `test_trials`, `train_trials`, `trial_disjoint = true`.
