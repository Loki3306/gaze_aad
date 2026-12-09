# 01. Complete Codebase Audit

**Repository**: `https://github.com/Loki3306/gaze_aad`  
**Branch / HEAD**: `main` at `c8b4b1d` (with untracked `docs/AAD_POOLED_VS_PERSONALIZED_BASELINE_RESULTS.md`)  
**Dataset Target**: `aspire-osu/maestro-eeg-dataset` (pinned revision `534710be3a1132a83774bb6a80b7bf3f69a6d511`, `configs/dataset.yaml:L1-102`)  
**Physical vs Proxy Montage**: Physical target is bilateral near-ear (`FT7, T7, TP7 | FT8, T8, TP8`). Because MAESTRO lacks `FT7/TP7/FT8/TP8`, the active experimental proxy is `temporal_6ch_fc_cp = ("FC5", "T7", "CP5", "FC6", "T8", "CP6")` (`src/preprocessing/montage.py:L35-43`).

---

## 1. Repository Module Inventory

### 1.1 Data & Synchronization (`src/data/`, `src/synchronization/`, `src/splits/`)
- `src/data/hf_streaming.py`: Pinned HF dataset access (`DEFAULT_REPO_ID = "aspire-osu/maestro-eeg-dataset"`, `PINNED_REVISION`).
- `src/data/trial_loader.py`: Loads trial EEG, timing JSON, audio manifest, metadata.
- `src/data/maestro_builder.py`:
  - `_validate_v2_npz_metadata`: validates `preproc_version`, `subject_id`, `trial_id`, `montage`, `ref_mode`, `align_mode`, `bad_ch_policy`, `timing_fingerprint`, `hf_revision`.
  - `build_eeg_only_dataset`: 32-channel official MAESTRO dataset builder.
  - `_load_or_compute_subset_trial_64hz` (`L244-327`): Leakage-free subset EEG builder; caches into `preprocessed_64hz_v2_<suffix>/` (when `cache_version="v2_repaired"`) using subject-specific `env_key = (sid, tid, align_mode)` (`L294`).
  - `build_eeg_subset_dataset` (`L329-460`): Builds `(N, T, C)` subset dataset across 16 subjects × 100 trials (`8,000` 10s/5s windows).
- `src/data/alignment_audit.py` (`L1-219`):
  - `compute_timing_fingerprint` (`L19-35`), `summarize_alignment_audit_rows` (`L38-89`), `audit_subject_timing_offsets` (`L92-219`).
- `src/synchronization/timing_parser.py` (`L1-83`):
  - `RAW_TO_LOGICAL_DEVICE = {6: 1, 5: 2, 3: 3}` (`L9`).
  - `parse_timing_json` (`L31-83`): parses `align.anchor_unix`, `align.overlap_sec`, `eeg.first_sample_unix`, `audio.t0_unix`, and per-device `playback_start_unix`.
- `src/synchronization/clock_alignment.py` (`L1-35`):
  - `map_eeg_to_unix` (`L10-12`), `get_audio_device_start_unix` (`L15-19`), `compute_audio_slice_indices` (`L22-35`).
- `src/splits/official_split_loader.py` (`L1-37`):
  - `load_loso_splits` (`L12-23`: 16 folds), `load_within_splits` (`L26-37`: 5 trial-content-disjoint within-subject folds).

### 1.2 Preprocessing (`src/preprocessing/`)
- `src/preprocessing/eeg_preprocessing.py`: `zscore_channels`, `detect_bad_channels` (`ADC_CLIP = 0.0839`), `resample_signal`, `TARGET_FS = 64`, `EEG_FS_RAW = 500`.
- `src/preprocessing/montage.py` (`L1-269`):
  - `MONTAGE_REGISTRY` (`L37-43`): `full_32ch`, `temporal_6ch_fc_cp`, `temporal_6ch_1020`, `temporal_8ch_ring_proxy`, `peri_auricular_4ch`.
  - `filter_reference_subset_eeg` (`L160-192`): supports `subset_car`, `good_subset_car`, `robust_median_car`, `none`, and `bad_ch_policy` (`keep`, `mask_zero`).
  - `preprocess_subset_and_align_eeg` (`L195-231`): aligns EEG to `[anchor_unix, anchor_unix + overlap_sec]` (`L207-208`) and resamples 500 Hz → 64 Hz (`L217`).
- `src/preprocessing/audio_preprocessing.py` (`L1-310`):
  - `extract_trial_attendable_envelopes_with_mask` (`L55-132`): extracts Hilbert envelopes on recorded audio for attendable speakers 1–4; supports `legacy`, `anchor_pad`, `abs_time_pad`.
  - `quantile_match_candidates` (`L153+`), `make_candidate_bank`, `audio_only_probe`.
- `src/preprocessing/windowing.py` (`L1-272`):
  - `window_trial_arrays` (`L26-81`): clips EEG/audio to `min_len`, pads to nominal `30s` (`1920` samples) if within `64` samples (`L51-53`), slices windows (`10s` = `640` samples, `5s` hop = `320` samples → 5 windows/trial).
  - `get_official_split_windows` (`L94-114`), `carve_inner_val`, `carve_inner_val_content`.

### 1.3 Models & Losses (`src/models/`, `src/training/`)
1. `src/models/maestro_classification.py` (`252 lines`): Official E0/Ref-B `AADModel` (`L150-252`), `DilatedEncoder` (`L34-91`, `RF=63`, `GroupNorm(4, 16)`), `CouplingHead` (`L94-115`), `SpatialHead` (`L118-131`), `AudioOnlyAdversary` (`L134-147`).
2. `src/models/ref_c_aad.py` (`664 lines`): Boundary-free `RefCAADModel` (`L336-664`), `StableCouplingHead` (`L54-79`), `StableMultiLagCouplingHead` (`L82-126`), `SegmentedCouplingHead` (`L129-160`), `CroppedAudioEncoder` (`L163-179`), `StepNormDilatedEncoder` (`L182-239`), `MSRTcnEEGEncoder` (`L288-333`).
3. `src/models/eeg_backbones.py` (`686 lines`): `EEGNetTCNEncoder` (`L97-213`, `RF=57`), `EEGConformerEncoder` (`L356-452`, `outputs_cropped=True`), `GraphTCNEncoder` (`L580-686`, `RF=47`).
4. `src/models/near_ear_fusion.py` (`435 lines`): `E0–E5` (`EXP_CONFIGS`, `L36-100`), `MultiScaleTemporalBranch` (`L114-155`), `SpectralFilterbankBranch` (`L158-199`), `BilateralSpatialBranch` (`L202-229`), `AdaptiveGatedFusion` (`L232-249`), `NearEarFusionAADModel` (`L252-395`), `fusion_total_loss` (`L411-435`).
5. `src/models/near_ear_residual_fusion.py` (`313 lines`): `E6a/b/c` (`E6_EXP_CONFIGS`, `L28-32`), `BilateralResidualBranch` (`L51-79`), `Spectral1to8HzResidualBranch` (`L82-125`), `NearEarResidualFusionAADModel` (`L128-313`).
6. `src/models/e7_e8_residual_model.py` (`287 lines`): `E7E8ResidualAADModel` (`L19-243`) wrapping `AADModel` with zero-init E7 multiband & E8 6-node GAT residuals.
7. `src/models/multiband_eeg_residual.py` (`146 lines`): `E7_BANDS_HZ` (`L12-17`), `decompose_trial_multiband_sos` (`L21-59`), `MultibandEEGResidualBranch` (`L99-146`).
8. `src/models/bilateral_graph_residual.py` (`155 lines`): `build_6ch_ear_adjacency` (`L13-31`), `SixNodeGraphAttentionLayer` (`L44-86`), `SixNodeGraphAttentionResidualBranch` (`L89-155`).
9. `src/models/wave1_aad.py` (`292 lines`): `compute_onset_envelope` (`L23-32`), `MultiLagCouplingHead` (`L94-143`), `MultiViewEnvelopeAudioEncoder` (`L146-180`), `Wave1AADModel` (`L183-292`).
10. `src/models/channel_temporal_gating.py` (`81 lines`): `ChannelReliabilityGate` (`L8-52`, G1), `TemporalAttentionGate` (`L55-81`, G2).
11. `src/models/gated_ref_b_model.py` (`227 lines`): `GatedAADModel` (`L18-197`).
12. `src/models/ta2_weighted_coupling.py` (`293 lines`): `WeightedCouplingHead` (`L16-101`), `TA2WeightedCouplingAADModel` (`L104-241`).
13. `src/models/classical_baselines.py` (`301 lines`): `BackwardRidgeDecoder` (`L62-125`), `ForwardTRFDecoder` (`L128-196`), `RegularizedCCADecoder` (`L199-291`).
14. `src/models/maestro_losses.py` (`164 lines`) & `src/training/wave1_losses.py` (`80 lines`): `contrastive` (`L28-52`), `null_hinges` (`L83-108`), `anti_collapse` (`L111-119`), `total_loss` (`L122-164`), `wave1_total_loss` (`L37-80` for `L0..L4`).

### 1.4 Evaluation & Forensics (`src/evaluation/`)
- `metrics.py` (`33L`), `maestro_evaluator.py` (`141L`), `negative_controls.py` (`293L`), `boundary_free_coupling.py` (`143L`), `temporal_artifact_analysis.py` (`841L`), `temporal_position_analysis.py` (`465L`), `error_audit.py` (`215L`), `confidence_aware.py` (`561L`), `confidence_forensics.py` (`168L`), `montage_comparison.py` (`113L`).

### 1.5 Scripts (`scripts/01`–`25` + `audit_subject_alignment.py`)
- `01..11`: Dataset/EEG/audio/sync/split/leakage/parity/negative-control audits.
- `12`: Official 32ch `AADModel` benchmark.
- `13`: Near-ear montage benchmark (`AADModel`, `subset_car`/`none`).
- `14`: `E0–E5` ablation (`NearEarFusionAADModel`).
- `15`: `E6a/b/c` residual fusion (`NearEarResidualFusionAADModel`).
- `16`: Wave 1 (`Ref-A..D`, `A2b..d`, `A3b`, `A1a`, `Wave1AADModel`, `wave1_total_loss`).
- `17`: `E7 / E8 / E7_E8` residual (`E7E8ResidualAADModel`).
- `18`: `G1 / G2 / G1_G2` gating (`GatedAADModel`).
- `19`: `TA2` weighted coupling (`TA2WeightedCouplingAADModel`).
- `20..23`: `CONF-001`..`CONF-004` confidence/zero-EEG/temporal-artifact/boundary-free audits.
- `24`: `Ref-C` training, lag sweep, error audit, position analysis (`RefCAADModel`).
- `25`: Classical baselines (`Ridge`, `Forward TRF`, `CCA`; `pooled` / `per_subject`).
- `audit_subject_alignment.py`: Subject-specific timing offset audit across `S01..S16`.
