# Stage 3.8: Kaggle Execution Guide (Ocular Modality Mechanistic Study)

This guide provides the exact commands to execute all Stage 3.8 real-data experiments on Kaggle (GPU/CPU) using the gated `aspire-osu/maestro-eeg-dataset` (pinned revision `534710be3a1132a83774bb6a80b7bf3f69a6d511`) and the frozen Stage 3.6 bundle.

---

## 1. Environment & Credentials Setup (Kaggle Notebook Cell)

Attach your Kaggle Datasets containing:
- `stage3_6_confirmatory_freeze_bundle.tar.gz` (e.g. `/kaggle/input/stage3-6-freeze/stage3_6_confirmatory_freeze_bundle.tar.gz`)
- `maestro_causal_b2_cache.tar` (e.g. `/kaggle/input/maestro-causal-b2/maestro_causal_b2_cache.tar`)

Add `HF_TOKEN` in **Kaggle Secrets** (`Add-ons -> Secrets -> HF_TOKEN`).

```bash
%%bash
set -euo pipefail

cd /kaggle/working
if [ ! -d gaze_aad ]; then
  git clone -b imu-sensor-fusion https://github.com/Loki3306/gaze_aad.git
fi
cd gaze_aad
git pull origin imu-sensor-fusion

mkdir -p /kaggle/working/stage3_6_freeze
tar -xzf /kaggle/input/stage3-6-freeze/stage3_6_confirmatory_freeze_bundle.tar.gz -C /kaggle/working/stage3_6_freeze --strip-components=1

mkdir -p /kaggle/working/b2_cache
tar -xf /kaggle/input/maestro-causal-b2/maestro_causal_b2_cache.tar -C /kaggle/working/b2_cache
```

Export `HF_TOKEN` in Python before calling the scripts (or inside a shell cell via `kaggle_secrets`):

```python
import os
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
```

---

## 2. Verify Unit & Synthetic Smoke Tests

```bash
cd /kaggle/working/gaze_aad
python -m pytest tests/test_gaze_loader.py tests/test_gaze_preprocessing.py tests/test_gaze_features.py tests/test_stage3_8_gaze_study.py -v
```

---

## 3. Phase A: Raw Ocular Dataset Forensic Audit

Downloads/audits all 1,680 timing JSONs and 1,678 gaze Parquet files into `/kaggle/working/maestro_cache`:

```bash
cd /kaggle/working/gaze_aad
python scripts/57_stage3_8_gaze_data_audit.py \
  --out-dir /kaggle/working/stage3_8_results/phase_a_audit \
  --cache-dir /kaggle/working/maestro_cache
```

Expected outputs in `phase_a_audit/`:
- `gaze_data_audit.json`, `gaze_schema.json`
- `gaze_trial_quality.csv`, `gaze_subject_quality.csv`, `gaze_missing_trials.csv`
- `gaze_coverage_by_subject.png`, `gaze_nan_and_dt_distributions.png`

---

## 4. Phase C & E: Ocular-Only Baselines (O0–O9), Spatial Shortcut Controls & Secondary LOSO

Builds and caches the aligned 8,000-window causal + offline-compat gaze dataset (`/kaggle/working/stage3_8_gaze_cache.npz`), then runs all classical, TCN, window-sweep, spatial-shortcut, and optional 16-fold LOSO experiments:

```bash
cd /kaggle/working/gaze_aad
python scripts/58_stage3_8_ocular_baselines.py \
  --out-dir /kaggle/working/stage3_8_results/phase_ce_baselines \
  --split-manifest /kaggle/working/stage3_6_freeze/split_manifest_52_12_16_20.json \
  --oof-npz /kaggle/working/stage3_6_freeze/stage3_6_oof_predictions.npz \
  --cache-npz /kaggle/working/stage3_8_gaze_cache.npz \
  --cache-dir /kaggle/working/maestro_cache \
  --tcn-epochs 20 \
  --run-loso
```

---

## 5. Phase D: Ocular Speech Tracking (Multi-Speaker Ridge TRF)

Uses `/kaggle/working/stage3_8_gaze_cache.npz` and the 4-speaker gammatone audio envelopes from `b2_cache`:

```bash
cd /kaggle/working/gaze_aad
python scripts/59_stage3_8_ocular_speech_tracking.py \
  --out-dir /kaggle/working/stage3_8_results/phase_d_speech_tracking \
  --gaze-cache-npz /kaggle/working/stage3_8_gaze_cache.npz \
  --split-manifest /kaggle/working/stage3_6_freeze/split_manifest_52_12_16_20.json \
  --audio-cache-dir /kaggle/working/b2_cache/preprocessed_64hz_causal_b2_temporal_6ch_fc_cp_good_subset_car_legacy_rolling_30s_w0.5_500ms \
  --n-perm 1000
```

---

## 6. Phase F: Incremental Multimodal Contribution (M0–M4)

Evaluates late fusion on `calibration_gidx` and tests on `outer_test_gidx` against the frozen Stage 3.6 EEG+IMU system:

```bash
cd /kaggle/working/gaze_aad
python scripts/60_stage3_8_ocular_fusion.py \
  --out-dir /kaggle/working/stage3_8_results/phase_f_fusion \
  --stage3-6-oof /kaggle/working/stage3_6_freeze/stage3_6_oof_predictions.npz \
  --ocular-oof /kaggle/working/stage3_8_results/phase_ce_baselines/stage3_8_ocular_oof_predictions.npz \
  --split-manifest /kaggle/working/stage3_6_freeze/split_manifest_52_12_16_20.json \
  --ocular-key probs_O6_causal_G1_G5__logreg
```

(Repeat with `--ocular-key probs_O7_causal_tcn` if `O7_causal_tcn` outperforms `O6_causal_G1_G5__logreg`.)

---

## 7. Bundle Results for Download

```bash
cd /kaggle/working
tar -czf stage3_8_results.tar.gz stage3_8_results/
```
