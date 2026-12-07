"""Stage 2.3: Run all 7 negative controls & invariance checks on frozen Fold 0 checkpoint.

Never retrains or modifies the frozen baseline checkpoint or JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.hf_streaming import DEFAULT_REPO_ID, PINNED_REVISION, get_default_cache_dir
from src.data.maestro_builder import build_eeg_only_dataset
from src.evaluation.negative_controls import compute_file_sha256, run_all_seven_controls
from src.models.maestro_classification import AADModel
from src.preprocessing.audio_preprocessing import N_SPEAKERS, make_candidate_bank
from src.preprocessing.windowing import (
    AADDataset,
    content_per_window,
    get_official_split_windows,
    subject_per_window,
)
from src.splits.official_split_loader import load_loso_splits, load_within_splits
from src.utils.logging import get_logger
from src.utils.reproducibility import collect_environment_metadata, set_seed

logger = get_logger("run_negative_controls")


def _resolve_baseline_paths(output_dir: Path, baseline_json: Path | None, checkpoint: Path | None) -> tuple[Path, Path]:
    if baseline_json is None:
        matches = sorted(output_dir.glob("smoke_within_f0_*.json"))
        if not matches:
            raise FileNotFoundError(f"No smoke_within_f0_*.json found in {output_dir}")
        baseline_json = matches[-1]
    if checkpoint is None:
        checkpoint = baseline_json.with_suffix(".pt")
    if not checkpoint.exists():
        raise FileNotFoundError(f"Frozen checkpoint not found: {checkpoint}")
    return baseline_json, checkpoint


def _format_markdown_report(rep: dict[str, Any]) -> str:
    prov = rep["baseline_provenance"]
    ctrls = rep["controls"]
    lines = [
        "# Stage 2.3 Negative Control & Invariance Report",
        "",
        "## 1. Baseline Checkpoint Provenance",
        f"- **Baseline JSON:** `{prov['baseline_json_path']}`",
        f"- **Checkpoint Path:** `{prov['checkpoint_path']}`",
        f"- **Checkpoint SHA-256:** `{prov['checkpoint_sha256']}`",
        f"- **Baseline Git Commit:** `{prov['baseline_git_commit']}`",
        f"- **Pinned HF Revision:** `{prov['hf_revision_pinned']}`",
        f"- **Selected Epoch:** `{prov['selected_epoch']}` (best `val_contribution = {prov['best_val_contribution']:+.4f}`)",
        f"- **Saved Test Accuracy:** `{prov['saved_test_accuracy']:.4f}`",
        f"- **Test Windows:** `{prov['n_test_windows']}`",
        "",
        "## 2. Clarification of Stage 2.2 `val_null` / `test_null`",
        "- `Evaluator.battery()` computes `null_mean` by **permuting EEG embeddings across test windows** while each window retains its own candidates, `spk_of_slot`, and `label`. It is **not** zero EEG and **not** label permutation.",
        "",
        "## 3. Seven-Control Results Table (Identical Held-Out Test Windows)",
        "| Condition | Accuracy | Macro-F1 | Diff vs Real | N |",
        "|---|---:|---:|---:|---:|",
    ]
    for key in ["real_eeg", "zero_eeg", "shuffled_eeg_time", "eeg_audio_mismatch", "wrong_labels", "candidate_audio_permutation"]:
        c = ctrls[key]
        lines.append(f"| `{key}` | {c['accuracy']:.4f} | {c['macro_f1']:.4f} | {c['acc_diff_from_real']:+.4f} | {c['n_windows']} |")
    for sk, c in ctrls["eeg_time_shifts"].items():
        lines.append(f"| `eeg_time_shift ({sk})` | {c['accuracy']:.4f} | {c['macro_f1']:.4f} | {c['acc_diff_from_real']:+.4f} | {c['n_windows']} |")

    inv = ctrls["candidate_audio_permutation"]["metadata"]["inverse_mapped_exact_agreement"]
    lines.extend([
        "",
        "## 4. Key Invariance & Integrity Checks",
        f"- **Real EEG reproduces saved baseline (`|diff| <= 1e-5`):** `{rep['baseline_reproduced_exactly']}`",
        f"- **Candidate permutation inverse-mapped prediction agreement:** `{inv:.4f}`",
        f"- **EEG/audio mismatch same-trial pairs:** `{ctrls['eeg_audio_mismatch']['metadata']['same_trial_pairs']}`",
        f"- **EEG/audio mismatch same-subject pairs:** `{ctrls['eeg_audio_mismatch']['metadata']['same_subject_pairs']}`",
        "",
    ])
    return "\n".join(lines)


def run_negative_controls_cli(
    output_dir: Path,
    cache_dir: str | None = None,
    baseline_json: Path | None = None,
    checkpoint: Path | None = None,
    repo_id: str = DEFAULT_REPO_ID,
) -> dict[str, Any]:
    bjson_path, ckpt_path = _resolve_baseline_paths(output_dir, baseline_json, checkpoint)
    with open(bjson_path, "r", encoding="utf-8") as fh:
        base_rep = json.load(fh)

    cfg = base_rep["config"]
    seed = int(cfg["seed"])
    set_seed(seed)
    ckpt_sha = compute_file_sha256(ckpt_path)

    hist = base_rep.get("history", [])
    best_contrib = base_rep["best_val_contribution"]
    sel_epoch = next((h["epoch"] for h in hist if abs(h["val_contribution"] - best_contrib) < 1e-12), None)

    cdir = get_default_cache_dir(cache_dir)
    subjects = [f"S{i:02d}" for i in range(1, int(cfg["n_subjects"]) + 1)]
    data = build_eeg_only_dataset(
        subjects=subjects,
        window_sec=float(cfg["window_sec"]),
        hop_sec=float(cfg["hop_sec"]),
        repo_id=repo_id,
        cache_dir=cdir,
    )
    bank = make_candidate_bank(
        data,
        construction="qmatch",
        window_sec=float(cfg["window_sec"]),
        hop_sec=float(cfg["hop_sec"]),
        seed=seed,
    )

    if cfg["split_setting"] == "loso":
        folds = load_loso_splits(repo_id=repo_id, cache_dir=cdir)
    else:
        folds = load_within_splits(repo_id=repo_id, cache_dir=cdir)
    fold_info = [f for f in folds if int(f["fold"]) == int(cfg["fold"])][0]
    _, te_idx = get_official_split_windows(data, fold_info)

    ds_te = AADDataset(data, te_idx, bank, train=False, n_cand=N_SPEAKERS)
    eeg_list, cands_list, lab_list, spk_list = [], [], [], []
    for i in range(len(ds_te)):
        eeg_i, _, _, _, cands_i, lab_i, spk_i, _, _ = ds_te[i]
        eeg_list.append(eeg_i.numpy())
        cands_list.append(cands_i.numpy())
        lab_list.append(lab_i)
        spk_list.append(spk_i.numpy())

    eeg_np = np.stack(eeg_list, axis=0)
    cands_np = np.stack(cands_list, axis=0)
    labels_np = np.array(lab_list, dtype=np.int64)
    spk_np = np.stack(spk_list, axis=0)
    subj_np = subject_per_window(data)[te_idx]
    tids_np = data["trial_ids"][te_idx]
    ctids_np = content_per_window(data)[te_idx]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AADModel(mode="eeg").to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))

    controls = run_all_seven_controls(
        model=model,
        eeg_np=eeg_np,
        cands_np=cands_np,
        labels_np=labels_np,
        spk_of_slot_np=spk_np,
        subjects_np=subj_np,
        trial_ids_np=tids_np,
        content_tids_np=ctids_np,
        device=device,
        seed=seed,
    )

    saved_acc = float(base_rep["test_results"]["accuracy"])
    real_acc = float(controls["real_eeg"]["accuracy"])
    reproduced = abs(real_acc - saved_acc) <= 1e-5
    if not reproduced:
        raise RuntimeError(f"Real EEG accuracy {real_acc:.6f} != saved baseline {saved_acc:.6f}")

    report = {
        "environment": collect_environment_metadata(str(REPO_ROOT)),
        "baseline_provenance": {
            "baseline_json_path": str(bjson_path),
            "checkpoint_path": str(ckpt_path),
            "checkpoint_sha256": ckpt_sha,
            "baseline_git_commit": base_rep["environment"].get("git_commit"),
            "hf_revision_pinned": PINNED_REVISION,
            "config": cfg,
            "selected_epoch": sel_epoch,
            "best_val_contribution": best_contrib,
            "saved_test_accuracy": saved_acc,
            "n_test_windows": int(len(te_idx)),
            "test_indices": te_idx.tolist(),
            "test_subject_trial_pairs": [[int(s), str(t)] for s, t in zip(subj_np, ctids_np)],
        },
        "baseline_reproduced_exactly": reproduced,
        "controls": controls,
    }

    jout = output_dir / "stage2_3_negative_controls.json"
    with open(jout, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    mout = output_dir / "stage2_3_negative_controls.md"
    mout.write_text(_format_markdown_report(report), encoding="utf-8")
    logger.info("Wrote Stage 2.3 negative control results to %s and %s", jout, mout)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2.3 negative controls on frozen Fold 0 checkpoint.")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--baseline-json", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    args = parser.parse_args()
    run_negative_controls_cli(
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        baseline_json=args.baseline_json,
        checkpoint=args.checkpoint,
        repo_id=args.repo_id,
    )


if __name__ == "__main__":
    main()
