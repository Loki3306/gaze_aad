# Decisions and Assumptions Log

## Iteration 1

### Decisions
1. **Strict Separation:** `gaze_aad` is initialized as a standalone Git repository (`Loki3306/gaze_aad`) with no shared code, checkpoints, or data paths with `eeg_testing`.
2. **Selective HF Retrieval:** Rather than downloading the ~42 GB dataset, `src/data/hf_streaming.py` uses `huggingface_hub.HfApi` for file discovery and `hf_hub_download` (with configurable cache directory outside Git) for targeted file inspection.
3. **Python 3.13 / Kaggle Compatibility:** `requirements.txt` avoids legacy Python 3.7 pins from `MAESTRO_ref/requirements.txt` (e.g., `numpy==1.19.5`) and does not pin/replace Kaggle's pre-installed PyTorch/CUDA stack.

### Assumptions
1. `HF_TOKEN` is available in Kaggle Secrets (via `kaggle_secrets.UserSecretsClient`) or in the `HF_TOKEN` environment variable.
2. The Hugging Face repository `aspire-osu/maestro-eeg-dataset` matches the layout documented in `ASPIRE-OSU/MAESTRO/README.md` (to be verified by `scripts/01_audit_repository.py`).

### Unresolved Questions (to be answered by Stage 1 audits)
1. What is the exact `setting` value inside `splits/within/fold_0.json` on HF (`"intra"` vs `"within"`)?
2. Are `metadata/trials.csv` rows shared across all subjects (100 main + 5 fam = 105 rows) or per-subject (1,680 rows)?
3. Does `metadata/bad_channels.csv` exist on HF, and is it used by the official `dataloader.py` (which currently runs `_detect_bad_channels` dynamically)?
4. How do `eeg_unix`, `audio_device_t0`, and `tobii` timestamps align across multiple subjects and trials?
