# gaze_aad

Independent Auditory Attention Decoding (AAD) research track using the **MAESTRO** dataset ([aspire-osu/maestro-eeg-dataset](https://huggingface.co/datasets/aspire-osu/maestro-eeg-dataset)).

> **Boundary Notice:** This repository is strictly independent from the DTU/KUL `eeg_testing` research repository. Do not mix checkpoints, splits, or preprocessing pipelines between the two tracks.

## Research Roadmap

1. **Stage 1: Dataset inspection and validation** *(Current)* — Remote HF structure audit, EEG/audio quality checks, timing/synchronization verification, official split & leakage auditing.
2. **Stage 2: EEG-only baseline reproduction** — Reproduce the official MAESTRO 4-class EEG-only benchmark (chance = 25%) using `quantile_match_candidates` and official LOSO / within-subject splits, plus negative controls.
3. **Stage 3: EEG-only experimental improvements**
4. **Stage 4: EEG + gaze experiments** (excluding pupillometry and video)
5. **Stage 5: EEG + gaze + head movement (IMU) experiments**

## Environment & Data Access

The full MAESTRO dataset is ~42 GB. All inspection and initial experiments are designed to run on **Kaggle** using selective Hugging Face retrieval (`HF_TOKEN` stored in Kaggle Secrets) without downloading the entire dataset.

## Quick Start (Kaggle)

1. Add `HF_TOKEN` to Kaggle Secrets (never hardcode or print tokens).
2. Open `notebooks/kaggle/maestro_initial_inspection.ipynb`.
3. Run the Iteration 1 cells to audit the Hugging Face repository structure and generate `outputs/dataset_structure_report.json`.

## Attribution

Based on the official MAESTRO benchmark and dataset by Hassan, Alavi, and Williamson (2026), [ASPIRE-OSU/MAESTRO](https://github.com/ASPIRE-OSU/MAESTRO). See [LICENSE_NOTES.md](LICENSE_NOTES.md) for license and citation details.
