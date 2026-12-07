# Project Overview: `gaze_aad`

## Mission

Establish a scientifically rigorous, reproducible Auditory Attention Decoding (AAD) research pipeline on the **MAESTRO** corpus (`aspire-osu/maestro-eeg-dataset`), starting with an EEG-only baseline before introducing gaze and head movement (IMU).

## Research Boundaries

- **Independent track:** Completely separate from the existing DTU/KUL `eeg_testing` repository.
- **Excluded modalities:** Video (25 fps) and pupillometry (`L_pupil`, `R_pupil`) are explicitly excluded from all planned models.
- **Task:** 4-class attended-speaker decoding (Speakers 1–4; Speakers 5–6 are distractors). Chance level = 25%.
- **Data access:** Selective Hugging Face retrieval / streaming via `HF_TOKEN` (no full 42 GB download).

## Staged Execution Plan

1. **Stage 1 — Dataset Inspection & Validation (Current):**
   - Iteration 1: Repo setup, remote HF access, dataset structure & metadata audit.
   - Iteration 2: EEG & audio quality audit, timing/synchronization audit, diagnostic plots.
   - Iteration 3: Official split (`within` & `loso`) and leakage audit.
   - Iteration 4: End-to-end Kaggle inspection notebook validation & reporting.
2. **Stage 2 — EEG-Only Baseline Reproduction:** Reproduce official MAESTRO EEG-only results (5s–30s windows) + negative controls.
3. **Stage 3 — EEG-Only Experimental Improvements**
4. **Stage 4 — EEG + Gaze Experiments**
5. **Stage 5 — EEG + Gaze + IMU Experiments**
