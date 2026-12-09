# MAESTRO Next Experiment Protocol (Post-Forensic Audit)

> **Execution Policy**: Do **not** run full GPU sweeps until Step 1 (empirical alignment audit) and Step 2 (classical baselines) establish the repaired data baseline. Run each experiment in isolation on Kaggle T4 with identical 5 folds, `seed=42`, `temporal_6ch_fc_cp`, `good_subset_car`, `window_sec=10`, `hop_sec=5`.

## Step 1 — Empirical Cross-Listener Alignment & Legacy Cache Audit (CPU, Fast)
Verify on the real 1,600 MAESTRO trials (`S01..S16` × `100` trials) how much per-listener audio timing differs from `S01` and whether existing `.npz` caches on Kaggle reused `S01` envelopes:
```bash
python scripts/audit_subject_alignment.py \
  --cache-dir /kaggle/working/maestro_cache \
  --out-dir outputs/alignment_audit
```
- **Decision check**: Inspect `outputs/alignment_audit/alignment_audit_summary.json` (`n_listeners_affected`, `max_abs_diff_ms`, `n_identical_to_ref`).

## Step 2 — Classical Linear Baselines on Legacy vs Repaired Alignment (CPU)
Run Backward Ridge, Forward TRF, and Regularized CCA on the exact 5 official folds:
```bash
python scripts/25_run_classical_baselines.py \
  --method all \
  --cache-version v2_repaired \
  --align-mode abs_time_pad \
  --bad-ch-policy mask_zero \
  --cache-dir /kaggle/working/maestro_cache \
  --out-dir outputs/classical_v2
```
- **Mandatory gates**: `audio_only_probe <= 0.28`, `zero_acc ~ 0.25`, `shuffled_acc ~ 0.25`, `mismatched_acc ~ 0.25`.

## Step 3 — Controlled `Ref-C` Isolation Matrix on `v2_repaired` (Kaggle T4)
Run one variable change at a time so each repair's exact contribution is isolated:

| Run | Purpose | Key Flags (`scripts/24_train_ref_c.py`) |
|---|---|---|
| `R0` | Baseline parity check (`v1_legacy`) | `--norm-mode group --n-segments 5 --lambda-nce 0.3 --loss-mode L1 --cache-version v1_legacy --align-mode legacy` |
| `R1` | Isolate `v2_repaired` + `abs_time_pad` | `--norm-mode group --n-segments 5 --lambda-nce 0.3 --loss-mode L1 --cache-version v2_repaired --align-mode abs_time_pad --rebuild-cache` |
| `R2` | Isolate trial-aware objective (`L3`) | Same as `R1` + `--loss-mode L3` |
| `R3` | Isolate bad-channel `mask_zero` | Same as `R2` + `--bad-ch-policy mask_zero` |
| `R4` | `graph_tcn` under strict `step_layer` | `--eeg-backbone graph_tcn --norm-mode step_layer --n-segments 5 --lambda-nce 0.3 --loss-mode L3 --cache-version v2_repaired --align-mode abs_time_pad --bad-ch-policy mask_zero` |

Example command for `R2`:
```bash
python scripts/24_train_ref_c.py \
  --norm-mode group \
  --n-segments 5 \
  --lambda-nce 0.3 \
  --loss-mode L3 \
  --cache-version v2_repaired \
  --align-mode abs_time_pad \
  --bad-ch-policy keep \
  --montage temporal_6ch_fc_cp \
  --ref-mode good_subset_car \
  --seed 42 \
  --cache-dir /kaggle/working/maestro_cache
```

## Step 4 — Mandatory Diagnostics to Inspect After Each Run
1. **Negative controls**: `zero_eeg == 0.2500`, `shuffled_eeg ~ 0.25`, `same_subj_diff_trial ~ 0.25`, `time_shift ~ 0.25`, `mismatched_audio ~ 0.25`, `zero_brain_emb == 0.2500`.
2. **Per-epoch training histories**: Inspect `ref_c_fold_XX_history.csv` and `ref_c_training_histories.json` for `loss_task`, `loss_clip`, `loss_null`, `loss_within_nce`, `loss_adv`, and `grad_norm_*` balance.
3. **Temporal-position breakdown**: Compare Window `0` (`0–10s`) vs Windows `1–4` under `abs_time_pad` vs `legacy` to verify whether alignment repair closes the `8.76 pp` onset gap.
4. **Statistical reporting**: Report pooled 10s accuracy, 30s trial-aggregated accuracy, per-listener `16/16` consistency, and trial-clustered paired delta CIs (`paired_delta_group_bootstrap`).
