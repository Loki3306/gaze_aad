# 12. Execution Priority & Compute Estimates

All estimates assume Kaggle T4 GPU (16 GB VRAM) with `/kaggle/working/maestro_cache` already populated for `v2_repaired + legacy` (cache hit loads 1,600 trials in ~5–15 seconds; first-time cache build takes ~13 minutes).

| Priority | Experiment | Code Changes Needed? | Kaggle T4 Runtime | Storage Needed | Gate / Stop Condition |
|---|---|---|---|---|---|
| **0 (Immediate)** | `abs_time_pad` vs `legacy` `.npz` diff + Fold 00 `--error-audit-only` | None | **< 1 min** | 0 MB | Explains `-8.50 pp` drop before any further `abs_time_pad` runs |
| **1** | **Exp A**: Complete 5-fold `Ref-C` (`v2_repaired + legacy`, `seg5`, `L1`) | None | **~12–15 min** (5 folds × ~2.5 min) | ~25 MB (5 ckpts + JSONs) | Must pass all 7 controls (`zero=0.25`, `16/16 > zero`) |
| **2** | **Exp C**: `--lag-sweep-only` on Exp A checkpoints | None | **~1 min** | < 1 MB | Check `inner_vl` optimal lag consistency |
| **3** | **Exp D**: 5-fold `Ref-C` `--loss-mode L3` (trial-aware contrastive) | None | **~12–15 min** | ~25 MB | Compare paired listener/fold delta vs Exp A |
| **4** | **Exp B**: `E0` (`AADModel`) audit with `v2_repaired` + `zero_eeg` control | Minor (`scripts/14` `v2_repaired` + `zero_eeg` log) | **~12–15 min** | ~25 MB | Reconcile `43.44%` vs `35.92%` perm-null |
| **5** | **Exp E**: `Ref-C --use-bilateral` (5-fold) | None (flag already exists) | **~12–15 min** | ~25 MB | Test existing bilateral branch before adding `XAGnet` cross-ear attention |
| **6** | **Exp F**: 32ch `Ref-C` Teacher → 6ch Student Cross-Fitted Distillation | New (`--teacher-dir`, `--lambda-distill`, 32ch `v2_repaired` cache) | ~15 min (32ch cache) + ~15 min (teacher) + ~15 min (student) | ~1.5 GB (32ch cache) + ~50 MB | Highest-upside path toward 45–50%+ |
| **7** | **Exp G**: Reconstruction Aux Loss (`--lambda-recon`) & Multi-band `qmatch` Audio | New (`--lambda-recon` / Gammatone `qmatch`) | **~15–20 min** per 5-fold | ~50–200 MB | Must pass `audio_probe <= 0.28` |
| **8** | **Exp H**: Multi-seed (`42, 43, 44`) + Controlled Ensemble of top validated models | Eval script | **~30–45 min** (2 extra seeds) | ~50 MB | Final 50%+ validation |

## Historical Checkpoints to Retain as Baselines
1. **`B0_ref_c_group_seg5_current_best`** (`v1_legacy`, `39.45%`, `zero=25.00%`, `16/16` subjects) — historical `v1` clean 6ch reference.
2. **`Exp A` (`Ref-C v2_repaired + legacy`, `seg5`, `L1`)** (once Folds 01–04 finish; Fold 00 = `38.81%`) — authoritative `v2_repaired` clean 6ch reference.
3. **32-Channel Official `AADModel` 10s** (`50.09%`, `docs/BASELINE_FREEZE_v1.md`) — 32ch upper-bound reference (note: also needs `Ref-C` 32ch clean-control check in Exp F).
4. **Classical Baselines (`Ridge`, `Forward TRF`, `CCA` `per_subject`)** (`25.60%–26.49%`) — linear baseline reference.
5. *(Retain `E0` `43.44%` and `Ref-B` `48.80%` **only as cautionary/historical artifacts**, not clean baselines, until `E0` passes `zero_eeg`.)*
