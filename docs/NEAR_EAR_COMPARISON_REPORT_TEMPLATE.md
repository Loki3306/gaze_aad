# Near-Ear AAD Information Retention: Comparison Report & Kaggle Commands

> **Status**: Ready to run after active 32-channel 5s/10s benchmarks finish.  
> **Hardware caveat**: All reduced-channel MAESTRO experiments below are **retrospective scalp/mastoid subsets** (`FT7/TP7/FT8/TP8` are absent in MAESTRO). Physical C-shaped near-ear hardware validation requires a dedicated recording.

---

## 1. Cohort & Bad-Channel Policy Summary

- **All-subject cohort (`all`, $N = 16$)**: Used for primary `temporal_6ch_fc_cp` (`FC5, T7, CP5, FC6, T8, CP6`) and `full_32ch` baseline.
- **Clean-mastoid cohort (`clean_mastoid`, $N = 8$)**: Derived dynamically from `metadata/bad_channels.csv` by excluding subjects with bad `M1` or `M2` (`S01, S02, S03, S04, S11, S13, S14, S16` excluded; `S05, S06, S07, S08, S09, S10, S12, S15` retained).
- **Paired validity rule**: Compare `full_32ch`, `temporal_6ch_fc_cp`, `temporal_8ch_ring_proxy`, and `peri_auricular_4ch` on the **exact same clean-mastoid subjects**, and report `temporal_6ch_fc_cp` on `all` ($N = 16$) separately.
- **Preprocessing**: Raw `(T, 32)` EEG is sliced to `(T, C)` **before** 60 Hz notch, 1–40 Hz bandpass, and `subset_car` (subset-local common average reference). Excluded channels never influence the reduced montage.

---

## 2. Kaggle Execution Commands (Run Sequentially or One Per GPU)

> Tip: On Kaggle T4 x2, put one job on `CUDA_VISIBLE_DEVICES=0` and another on `CUDA_VISIBLE_DEVICES=1` (never two jobs on GPU 0).

### A. Primary 6-Channel Experiment (`temporal_6ch_fc_cp`, All 16 Subjects)
```bash
# 10s Within (GPU 0) & 5s Within (GPU 1) in parallel
CUDA_VISIBLE_DEVICES=0 python scripts/13_run_near_ear_benchmark.py --montage temporal_6ch_fc_cp --cohort all --split-setting within --window-sec 10 --hop-sec 5 --cache-dir /kaggle/working/maestro_cache --output-dir /kaggle/working/gaze_aad_outputs &
CUDA_VISIBLE_DEVICES=1 python scripts/13_run_near_ear_benchmark.py --montage temporal_6ch_fc_cp --cohort all --split-setting within --window-sec 5 --hop-sec 2.5 --cache-dir /kaggle/working/maestro_cache --output-dir /kaggle/working/gaze_aad_outputs &
wait

# 10s LOSO (GPU 0) & 5s LOSO (GPU 1) in parallel
CUDA_VISIBLE_DEVICES=0 python scripts/13_run_near_ear_benchmark.py --montage temporal_6ch_fc_cp --cohort all --split-setting loso --window-sec 10 --hop-sec 5 --cache-dir /kaggle/working/maestro_cache --output-dir /kaggle/working/gaze_aad_outputs &
CUDA_VISIBLE_DEVICES=1 python scripts/13_run_near_ear_benchmark.py --montage temporal_6ch_fc_cp --cohort all --split-setting loso --window-sec 5 --hop-sec 2.5 --cache-dir /kaggle/working/maestro_cache --output-dir /kaggle/working/gaze_aad_outputs &
wait
```

### B. Paired Clean-Mastoid Cohort (`clean_mastoid`, $N = 8$): `full_32ch` vs `6ch` vs `8ch` vs `4ch`
```bash
for MONTAGE in full_32ch temporal_6ch_fc_cp temporal_8ch_ring_proxy peri_auricular_4ch; do
  CUDA_VISIBLE_DEVICES=0 python scripts/13_run_near_ear_benchmark.py --montage "$MONTAGE" --cohort clean_mastoid --split-setting within --window-sec 10 --hop-sec 5 --cache-dir /kaggle/working/maestro_cache --output-dir /kaggle/working/gaze_aad_outputs &
  CUDA_VISIBLE_DEVICES=1 python scripts/13_run_near_ear_benchmark.py --montage "$MONTAGE" --cohort clean_mastoid --split-setting within --window-sec 5 --hop-sec 2.5 --cache-dir /kaggle/working/maestro_cache --output-dir /kaggle/working/gaze_aad_outputs &
  wait

  CUDA_VISIBLE_DEVICES=0 python scripts/13_run_near_ear_benchmark.py --montage "$MONTAGE" --cohort clean_mastoid --split-setting loso --window-sec 10 --hop-sec 5 --cache-dir /kaggle/working/maestro_cache --output-dir /kaggle/working/gaze_aad_outputs &
  CUDA_VISIBLE_DEVICES=1 python scripts/13_run_near_ear_benchmark.py --montage "$MONTAGE" --cohort clean_mastoid --split-setting loso --window-sec 5 --hop-sec 2.5 --cache-dir /kaggle/working/maestro_cache --output-dir /kaggle/working/gaze_aad_outputs &
  wait
done
```

---

## 3. Results Comparison Template

### Table 1: All-Subject Cohort ($N = 16$) — `full_32ch` vs `temporal_6ch_fc_cp`

| Window | Split | Montage (`C`) | Acc (mean ± std) | Macro-F1 | Null Acc | EEG Contrib | Δ vs 32ch [95% CI] | Above-Chance Retention (%) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 10s | Within | `full_32ch` (32) | | | | | — | 100.0% |
| 10s | Within | `temporal_6ch_fc_cp` (6) | | | | | | |
| 10s | LOSO | `full_32ch` (32) | | | | | — | 100.0% |
| 10s | LOSO | `temporal_6ch_fc_cp` (6) | | | | | | |
| 5s | Within | `full_32ch` (32) | | | | | — | 100.0% |
| 5s | Within | `temporal_6ch_fc_cp` (6) | | | | | | |
| 5s | LOSO | `full_32ch` (32) | | | | | — | 100.0% |
| 5s | LOSO | `temporal_6ch_fc_cp` (6) | | | | | | |

### Table 2: Clean-Mastoid Paired Cohort ($N = 8$) — `32ch` vs `6ch` vs `8ch` vs `4ch`

| Window | Split | Montage (`C`) | Acc (mean ± std) | Macro-F1 | Null Acc | EEG Contrib | Δ vs 32ch [95% CI] | Δ (8ch − 6ch) [95% CI] | Retention (%) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 10s | Within | `full_32ch` (32) | | | | | — | — | 100.0% |
| 10s | Within | `temporal_6ch_fc_cp` (6) | | | | | | — | |
| 10s | Within | `temporal_8ch_ring_proxy` (8) | | | | | | | |
| 10s | Within | `peri_auricular_4ch` (4) | | | | | | — | |
| 5s | Within | `full_32ch` (32) | | | | | — | — | 100.0% |
| 5s | Within | `temporal_6ch_fc_cp` (6) | | | | | | — | |
| 5s | Within | `temporal_8ch_ring_proxy` (8) | | | | | | | |
| 5s | Within | `peri_auricular_4ch` (4) | | | | | | — | |

*(Repeat rows for `LOSO` at 10s and 5s; include per-subject and per-class accuracy breakdowns from `near_ear_summary.json`.)*

### Statistical & Limitation Checklist
- [ ] Report paired $t$-test and Wilcoxon $p$-values alongside 95% bootstrap CIs (explicitly noting $N = 5$ folds for Within and $N = 8$ / $N = 16$ subjects for LOSO).
- [ ] Verify audio-only probe remains near 0.25 and null accuracy stays near chance.
- [ ] Explicitly note that `temporal_6ch_fc_cp` and `temporal_8ch_ring_proxy` are retrospective lateral-temporal proxies, not physical C-shaped `FT7/T7/TP7` hardware recordings.
