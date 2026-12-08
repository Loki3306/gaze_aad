# MAESTRO AAD: Controlled Backbone Comparison Protocol

## 1. Baseline Hierarchy

All new experiments are evaluated against the **four-tier baseline hierarchy** below (recorded in machine-readable form in `configs/aad_backbone_comparison_registry.json` against `configs/aad_backbone_comparison_schema.json`). **`38.86%` (`Ref-C seg1`) is no longer the sole target — `39.45%` (`Ref-C seg5`) is the current best observed configuration.**

| Tier | Experiment ID | Backbone | Coupling | `--norm-mode` | EEG Norm | EEG / Total Params | Pooled 10s Fused | Fold Std | Status |
|---|---|---|---|---|---|---:|---:|---:|---|
| **B0-hist** | `B0_ref_c_group_seg1` | `ref_c` | `seg1` | `group` | `GroupNorm(4)` | `3,752 / 9,678` | `38.86%` | `2.18 pp` | Verified historical baseline |
| **B0-best** | `B0_ref_c_group_seg5_current_best` | `ref_c` | **`seg5`** | `group` | `GroupNorm(4)` | `3,752 / 9,758` | **`39.45%`** | **`0.99 pp`** | **Current best observed model** |
| **B0-rej** | `B0_msr_tcn_group_seg1_rejected` | `msr_tcn` | `seg1` | `group` | `GroupNorm(1)` | `11,064 / 16,990` | `29.44%` | `2.23 pp` | Rejected regression (`-9.42 pp`) |
| **B0-strict** | `B0_ref_c_step_layer_seg5_strict_baseline` | `ref_c` | **`seg5`** | **`step_layer`** | `LayerNorm` | `3,752 / 9,758` | *Pending* | *Pending* | Strict boundary-independent reference |

---

## 2. Normalization & Capacity Fairness Accounting

When comparing `--eeg-backbone {eegnet_tcn,eeg_conformer,graph_tcn}` against `Ref-C seg5` (`39.45%`), two confounds must be tracked explicitly:

1. **Normalization Split (`eeg_norm_type` vs `audio_norm_type`):**
   - All three new EEG backbones (`eegnet_tcn`, `eeg_conformer`, `graph_tcn`) use **per-time-step `LayerNorm` internally** (`eeg_norm_type = "step_layer"`), guaranteeing **strict mathematical boundary independence on the EEG pathway** regardless of `--norm-mode`.
   - Passing `--norm-mode group` keeps the **candidate audio encoder identical** (`DilatedEncoder` with `GroupNorm(4)`) to `B0_ref_c_group_seg5_current_best` (`39.45%`), isolating the EEG encoder change.
   - Passing `--norm-mode step_layer` switches `aud_enc` to `StepNormDilatedEncoder` as well, matching `B0_ref_c_step_layer_seg5_strict_baseline` for **100% end-to-end (EEG + audio) strict boundary independence**.
2. **Parameter Count Recording:**
   - Every run automatically writes `parameter_breakdown` (`n_total_params`, `n_eeg_encoder_params`, `n_audio_encoder_params`, `n_coupling_head_params`, etc.), `eeg_receptive_field`, `common_receptive_field`, `elapsed_sec`, and `inference_latency_ms_per_window` into `ref_c_experiment_metadata.json`.
   - Differences between `Ref-C` (`3,752` EEG params) and `eegnet_tcn` (`11,020`), `graph_tcn` (`10,408`), or `eeg_conformer` (`21,560`) must be interpreted jointly with parameter count and normalization, never attributed blindly to a single layer motif.

---

## 3. Sequential Manual Execution Order & Exact Kaggle Commands

> **Protocol Rule:** Execute **one step at a time** on Kaggle. Inspect the full anti-cheating battery, `REF_C_ERROR_AUDIT.md`, and `TEMPORAL_POSITION_REPORT.md` after each run before proceeding to the next.

### Step 0: Zero-Retraining Temporal-Position Diagnostic on Existing `Ref-C seg5` (`39.45%`) Checkpoints
*(Runs in ~45 seconds on existing saved `seg5` checkpoints; answers Questions 1–4 & 7–12 on real MAESTRO test windows.)*
```bash
%cd /kaggle/working/gaze_aad
!git pull origin main
!python -u scripts/24_train_ref_c.py \
  --position-analysis-only \
  --norm-mode group \
  --n-segments 5 \
  --ckpt-dir /kaggle/working/gaze_aad/outputs/ref_c_groupnorm_nce0.3_rank0_seg5_temporal_6ch_fc_cp_good_subset_car_within_w10_h5_s42_20261208T221057Z
```

### Step 1: Strict Boundary-Independent Baseline (`Ref-C + step_layer + seg5`)
*(Establishes the parameter-neutral `3,752`-param `step_layer` baseline for `seg5`.)*
```bash
!python -u scripts/24_train_ref_c.py \
  --norm-mode step_layer \
  --eeg-backbone ref_c \
  --n-segments 5 \
  --lambda-nce 0.3 \
  --val-metric coupling
```

### Step 2: Candidate A — `EEGNet-TCNet + seg5` *(Primary Candidate, Very High Priority)*
*(Tests spatial-temporal factorization at `11,020` EEG params, `RF=57`, `seg5`; optionally run `--n-segments 1` afterward as secondary control if `seg5` improves.)*
```bash
!python -u scripts/24_train_ref_c.py \
  --norm-mode group \
  --eeg-backbone eegnet_tcn \
  --n-segments 5 \
  --lambda-nce 0.3 \
  --val-metric coupling
```

### Step 3: Candidate B — `Compact EEG Conformer + seg5` *(Very High Priority)*
*(Tests pre-cropped local relative-positional self-attention at `21,560` EEG params, `4` heads, `d_model=24`, `seg5`.)*
```bash
!python -u scripts/24_train_ref_c.py \
  --norm-mode group \
  --eeg-backbone eeg_conformer \
  --conformer-heads 4 \
  --conformer-dim 24 \
  --n-segments 5 \
  --lambda-nce 0.3 \
  --val-metric coupling
```

### Step 4: Candidate C — `Graph-TCN + seg5` *(High Priority)*
*(Tests 6-electrode anatomical signed GCN + 2-head GAT + per-node TCN at `10,408` EEG params, `RF=47`, `seg5`.)*
```bash
!python -u scripts/24_train_ref_c.py \
  --norm-mode group \
  --eeg-backbone graph_tcn \
  --n-segments 5 \
  --lambda-nce 0.3 \
  --val-metric coupling
```

### Step 5: Finalist Multi-Seed Confirmation (`--seeds 42 43 44`)
*(Run ONLY for `Ref-C seg5` and any candidate beating `Ref-C seg5` with all negative controls passing.)*
```bash
!python -u scripts/24_train_ref_c.py \
  --norm-mode group \
  --eeg-backbone <WINNING_BACKBONE> \
  --n-segments 5 \
  --lambda-nce 0.3 \
  --val-metric coupling \
  --seeds 42 43 44
```

---

## 4. Negative-Control Gates & Statistical Acceptance Criteria

Every run must satisfy **all** anti-cheating gates before accuracy is considered valid:

1. **Mandatory Shortcut Gates:**
   - `audio_only_probe <= 0.2800` (enforced by runtime assertion; `qmatch` is `0.2600`).
   - `zero_eeg` max absolute coupling logit `<= 1e-6` (enforced by runtime assertion) and pooled fused accuracy `≈ 0.2500`.
   - `shuffled_eeg`, `same_subj_diff_trial`, `time_shift`, `mismatched_audio`, and `zero_brain_emb` pooled accuracies within chance fluctuation around `0.2500` (no intervention `> 0.275`).
   - `frozen_eval_param_drift == 0.0`.

2. **Statistical & Generalization Acceptance Criteria:**
   - **No window pseudoreplication:** The `8,000` windows come from `1,600` 30s trials (`100` unique stimulus contents × `16` listeners) with 50% temporal overlap. All confidence intervals use **cluster bootstrap over unique `content_tid` groups (`n_groups = 100`)** via `paired_delta_group_bootstrap`, plus **paired listener-level deltas across the `16` subjects**.
   - **Breadth requirement:** A candidate is **not** promoted if its pooled gain comes from a single fold or `< 10/16` listeners beating baseline. Finalist promotion requires:
     1. Higher 3-seed mean (`seeds 42, 43, 44`) than 3-seed `Ref-C seg5`.
     2. Positive paired delta across `>= 10/16` listeners and `>= 4/5` folds.
     3. Clean `REF_C_ERROR_AUDIT.md` (no speaker-slot collapse) and `TEMPORAL_POSITION_REPORT.md` inspection.
