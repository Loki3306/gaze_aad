# Exp H: Multi-Band Speech Representation Design (`exp-h-multiband-audio`)

## 1. Phase 1: Complete Audio Pipeline Audit

Inspection of `src/preprocessing/audio_preprocessing.py`, `src/data/audio_loader.py`, `src/data/maestro_builder.py`, `src/models/ref_c_aad.py`, `src/models/maestro_losses.py`, `src/training/wave1_losses.py`, `src/models/wave1_aad.py`, and `scripts/24_train_ref_c.py` established the following facts:

1. **Current audio representation entering `Ref-C`**: A single 1D broadband amplitude envelope `(T, 1)` per candidate speaker (`N_SPEAKERS = 4`), extracted via `extract_envelope()` (`np.abs(hilbert(x))` -> 4th-order Butterworth 20 Hz lowpass `sosfiltfilt` -> `resample_signal(16000 -> 64)` -> per-trial `zscore_channels`).
2. **Existing Gammatone/Mel/WavLM features**: None exist in `gaze_aad`. `scripts/extract_gammatone_envelopes.py` does not exist in this repository, and `gammatone`, `librosa`, and `brian2hears` are not installed. `scipy` (`1.16.2`), `numpy`, `soundfile`, `torch`, and `torchaudio` are available.
3. **Broadband vs subband**: The existing extractor produces only a single broadband Hilbert envelope `(T, 1)`, discarding spectral/formant/pitch distribution across frequency bands.
4. **Audio & envelope sampling rates**: Raw MAESTRO FLAC waveforms are `16,000 Hz` (`AUDIO_FS_RAW = 16_000`). Envelopes are resampled to `64 Hz` (`TARGET_FS = 64`), matching preprocessed EEG (`640` samples per `10s` window).
5. **Two-pass RMS equalization**: `extract_trial_attendable_envelopes_with_mask()` slices each attendable speaker's waveform, computes `trial_target_rms = mean(valid_rms)` across the 4 speakers, and scales each speaker to `trial_target_rms` before envelope extraction.
6. **Legacy temporal alignment (`align_mode="legacy"`)**: Slices each speaker's 16 kHz waveform using `raw_i0 = round((anchor_unix - audio_t0) * sr)`, `raw_i1 = round((anchor_unix + overlap_sec - audio_t0) * sr)`, `i0 = max(0, raw_i0)`, `i1 = raw_i1`. This alignment is preserved unchanged.
7. **Cache layout**: Broadband `v2_repaired + legacy` caches live in `preprocessed_64hz_v2_<montage>_<ref_mode>/<sid>_<tid>.npz` with provenance keys (`preproc_version`, `subject_id`, `trial_id`, `montage`, `ref_mode`, `align_mode`, `bad_ch_policy`, `timing_fingerprint`, `hf_revision`). Memory cache `audio_env_mem` is keyed by `(sid, tid, align_mode)` so each listener receives their own timing-aligned envelopes.
8. **Candidate `qmatch`**: `quantile_match_candidates(A)` operates on `(N, K, T)` per window, replacing each candidate's sorted values with the across-candidate mean order statistics, followed by per-window z-scoring. This equalizes marginal amplitude distributions across the 4 candidates.
9. **Candidate slot randomization**: During training, `scripts/24_train_ref_c.py` samples a fresh random permutation `perm` of `{0,1,2,3}` per batch item; during evaluation, `MultiViewGPUSplitTensors` uses deterministic per-window `rng(gidx).permutation(K)`. `spk_of_slot = perm` maps slots back to canonical speaker IDs for `SpatialHead`.
10. **Shared candidate weights**: `RefCAADModel.encode_audio()` applies the same `CroppedAudioEncoder` (`DilatedEncoder(in_channels=1, dilation_filters=16, layers=5, spatial=False)`) to all 4 candidate streams.
11. **4D multi-view support**: `MultiViewGPUSplitTensors` already accepts `(N, K, T, F)` candidate banks and yields `[B, T, F]` tensors per candidate.
12. **OOF teacher target compatibility (`H2`)**: `compute_distill_config_fingerprint()` and `load_and_verify_oof_teacher_targets()` bind OOF teacher targets by `(outer_fold, gidx, subject_ids, trial_ids, content_tids, config_fingerprint)` and canonical speaker ordering `0..3`. Because `H2` preserves the exact same dataset windows, splits, canonical speaker order, and training settings as `Exp F`, `Exp F`'s 32ch OOF teacher targets can be verified and reused without bypassing any check.

---

## 2. Phase 2: Multi-Band Gammatone Feature Design

- **Filterbank**: Self-contained deterministic 28-channel 4th-order IIR Gammatone filterbank (Slaney 1993 biquad cascade in `scipy.signal` SOS form) spaced uniformly on the Glasberg & Moore (1990) ERB scale from `50.0 Hz` to `5000.0 Hz` at `fs_in = 16,000 Hz`.
- **Subband envelope extraction**:
  1. Apply the exact same `legacy` slicing and `trial_target_rms` scaling as `extract_trial_attendable_envelopes_with_mask()`.
  2. Filter each waveform through the 28 Gammatone bandpass channels (`sosfilt`).
  3. Compute subband envelopes via half-wave rectification (`np.maximum(subband, 0.0)`) + power-law compression (`** 0.6`, standard Biesmans et al. 2017 auditory compression).
  4. Group the 28 ERB-ordered channels into `K_bands = 8` contiguous frequency groups (`np.array_split(np.arange(28), 8)` -> `[4, 4, 4, 4, 3, 3, 3, 3]` channels/group) and average within each group.
  5. Apply 4th-order 20 Hz Butterworth lowpass (`sosfiltfilt`) + `resample_signal(16000 -> 64)` + per-band `zscore_channels`, producing `(T, 8)` `float32` per speaker.
- **Separate cache**: Stored in `preprocessed_64hz_mb_gammatone8{_align_tag}/<sid>_<tid>.npz` with full provenance metadata (`audio_feature_type="gammatone8"`, `n_audio_bands=8`, `band_edges_hz`, `subject_id`, `trial_id`, `align_mode`, `timing_fingerprint`, `hf_revision`). Never touches `preprocessed_64hz_v2_*` broadband caches.

---

## 3. Phase 3: Per-Band `qmatch` & Audio-Only Probe

- `quantile_match_multiband_candidates(A_mb)` applies `quantile_match_candidates()` **independently** to each band `m in 0..7` across the 4 candidates per window `(N, K, T, 8)`.
- `audio_only_probe_multiband()` runs the GroupKFold logistic probe on concatenated `shape_features` across all 8 bands (`8 * 8 = 64` features) and enforces `accuracy <= 0.28`.

---

## 4. Phase 4: Lightweight `RefCAADModel` Multi-Band Extension

- `RefCAADModel(..., audio_n_bands=8)` (default `1` preserves exact single-band behavior):
  - **Shared temporal audio encoder**: Reuses the exact `DilatedEncoder(in_channels=1, dilation_filters=16, layers=5)` wrapped in `CroppedAudioEncoder` (`RF=63`, `T_crop=578`), applied independently across the 8 bands (`(B, T, 8) -> (B*8, T, 1) -> (B, 8, T_crop, 16)`). Adds **0** parameters to the audio encoder.
  - **Per-band coupling + learnable softmax band aggregation**: Computes the existing `self.head` coupling score (preserving `n_segments=5` `SegmentedCouplingHead`!) for each band `m in 0..7`, and aggregates via `w = F.softmax(self.band_logits, dim=0)` (`8` trainable parameters).
  - **Loss & adversary compatibility**: `out["audio_encs"]` returns the band-weighted embedding `sum_m w_m * audio_enc_{k, m}` (`(B, T_crop, 16)`), keeping `total_loss` (`contrastive`, `null_hinges`, `AudioOnlyAdversary`) and `zero_eeg` invariance (`couple_logits == 0`) 100% intact.
  - **Total additional parameters**: **`8`** (`band_logits`).

---

## 5. Controlled Experiment Plan (`H1` & `H2`)

Common fixed settings: `norm-mode=group`, `n-segments=5`, `lambda-nce=0.3`, `loss-mode=L3`, `cache-version=v2_repaired`, `align-mode=legacy`, `bad-ch-policy=keep`, `montage=temporal_6ch_fc_cp`, `ref-mode=good_subset_car`, `seed=42`, official 5-fold within-subject split.

- **H1**: `audio_feature_type="gammatone8"`, `lambda_distill=0.0` (compare directly against `Exp D = 0.3912`).
- **H2**: `audio_feature_type="gammatone8"`, `lambda_distill=0.5`, `distill_temp=2.0`, reusing verified `Exp F` OOF teacher targets (compare directly against `Exp F = 0.4032`).
