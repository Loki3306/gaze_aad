# Exp H: Multi-Band Speech Representation Results (`exp-h-multiband-audio`)

## 1. Audio Pipeline & Gammatone Implementation Summary
- **Baseline (`Exp D` / `Exp F`)**: Single 1D broadband Hilbert envelope `(T, 1)` at `64 Hz` (`extract_envelope()`).
- **Exp H (`gammatone8`)**: Self-contained 28-channel 4th-order Slaney (1993) IIR Gammatone filterbank uniformly spaced on the Glasberg & Moore (1990) ERB scale (`50.0 Hz` to `5000.0 Hz` at `16,000 Hz`), half-wave rectified + `0.6` power-compressed, grouped into `8` contiguous ERB bands (`[4, 4, 4, 4, 3, 3, 3, 3]` channels/group), `20 Hz` 4th-order Butterworth lowpass (`sosfiltfilt`), resampled to `64 Hz`, and z-scored per band per trial (`src/preprocessing/multiband_audio.py`).
- **Temporal alignment & cache**: Preserves `align_mode="legacy"` and two-pass `trial_target_rms` equalization; stores multi-band audio separately in `preprocessed_64hz_mb_gammatone8/<sid>_<tid>.npz` with full provenance metadata without modifying `preprocessed_64hz_v2_*` broadband caches.
- **Per-band `qmatch` & shortcut gate**: `quantile_match_multiband_candidates()` equalizes candidate marginal distributions independently within each of the 8 bands; `audio_only_probe_multiband()` enforces `<= 0.28` across 64 shape features (`8 bands x 8 features`).

## 2. Model Modifications & Parameter Count
- `RefCAADModel(..., audio_n_bands=8)`:
  - Reuses the exact shared `DilatedEncoder(in_channels=1, dilation_filters=16, layers=5)` wrapped in `CroppedAudioEncoder` (`RF=63`, `T_crop=578`) across all 8 bands (`+0` encoder parameters).
  - Computes per-band coupling via `self.head.single_candidate_score(...)` (preserving `n_segments=5` `SegmentedCouplingHead`) and aggregates across bands via `softmax(band_logits)` (**`+8` trainable parameters** total).
  - Preserves exact `audio_n_bands=1` equivalence (`0` diff) and `zero_eeg` invariant (`couple_logits <= 1e-6`).

## 3. Unit & Integration Test Results
- `python -m pytest tests -q`: **`206 passed, 2 warnings in 117.50s`** (`7` new tests in `tests/test_multiband_audio.py` + `199` existing tests).

## 4. H1 Results: Multi-Band `gammatone8` without Distillation (`PENDING KAGGLE EXECUTION`)
- Compare against `Exp D (L3, broadband) = 0.3912`:
  - **Pooled 10s 4-class accuracy**: `PENDING`
  - **30s trial-aggregated accuracy**: `PENDING`
  - **Negative controls (`zero`, `shuf`, `ssdt`, `tshift`, `mis`, `wrong_labels`, `zero_brain_emb`, `audio_only_probe`)**: `PENDING`
  - **Per-fold & per-subject breakdown**: `PENDING`
  - **Learned band weights**: `PENDING`

## 5. H2 Results: Multi-Band `gammatone8` + Cross-Fitted Exp F Distillation (`PENDING KAGGLE EXECUTION`)
- Only execute after H1 controls pass; reuses verified `Exp F` OOF teacher targets (`--teacher-oof-dir`) with strict fingerprint & alignment verification (cross-representation distillation: 32ch broadband teacher -> 6ch `gammatone8` student).
- Compare against `Exp F (L3 + distill, broadband) = 0.4032`:
  - **Pooled 10s 4-class accuracy**: `PENDING`
  - **Negative controls & learned band weights**: `PENDING`
