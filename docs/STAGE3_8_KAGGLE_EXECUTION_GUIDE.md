# Stage 3.8: Fresh Kaggle Notebook Execution Guide (Ocular Modality Mechanistic Study)

This guide specifies the exact, reproducible, end-to-end execution workflow for Stage 3.8 (Ocular Information, Gaze-Based AAD, and Ocular Speech Tracking) starting from a **completely blank Kaggle notebook** (no cloned repository, no `/kaggle/working` files, no extracted caches, no pre-installed extra packages, and no prior outputs).

- **Target repository & branch**: `https://github.com/Loki3306/gaze_aad.git` on dedicated branch `stage3-8-ocular-study`
- **Gated HF dataset**: `aspire-osu/maestro-eeg-dataset` at pinned revision `534710be3a1132a83774bb6a80b7bf3f69a6d511`
- **Execution unit**: Copy-paste **Cells 1–14** sequentially into Python cells of a new Kaggle notebook (do **not** commit any `.ipynb` file to the repository).

---

## 1. Kaggle Notebook UI Setup (Before Running Cell 1)

### 1.1 Attached Kaggle Datasets (No Hardcoded Slugs)
Attach your private/uploaded Kaggle Datasets containing these two exact archive files (dataset folder names/slugs under `/kaggle/input` vary by account; **Cell 3** discovers both files recursively under `/kaggle/input` and fails clearly if missing or duplicated):

1. **`stage3_6_confirmatory_freeze_bundle.tar.gz`**
   - Compressed size: `37,748,172` bytes (`36.0 MB`) | Uncompressed: `41.70 MB` (`114` tar members)
   - Format: gzip-compressed tar (`\x1f\x8b\x08`), top-level directory `stage3_6_confirmatory_freeze/`
   - Required contents verified by Cell 5:
     - `split_manifest_52_12_16_20.json` (5 content-disjoint folds: `4,160` train / `960` inner-val / `1,280` calibration / `1,600` outer-test per fold; `8,000` total windows)
     - `stage3_6_oof_predictions.npz` (`y_all`, `subjects`, `trial_ids`, `content_tid`, `win_pos`, `has_imu`, `probs_stage3_6_full`, `h1b_3seed_logits`, `warmjoint_af_logits`, `m1v2_5seed_logits`, `richeeg96_logits`)
     - `stage3_6_confirmatory_summary.json` (`fold_fusion_weights`, headline metrics)
     - `worker_h1b_s{42,100,2026}.npz` (`cal_real_f0..f4`, `cal_gidx_f0..f4`)
     - `worker_joint_s{42,100,2026,7,123}.npz` (`e_cal_f{0..4}_*`, `i_cal_f{0..4}_*`, `j_cal_f{0..4}_*`)

2. **`maestro_causal_b2_cache.tar`**
   - Compressed size: `720,025,861` bytes (`686.7 MB`) | Uncompressed: `0.722 GB` (`1,601` tar members: `1` directory + `1,600` `.npz` files)
   - Format: **gzip-compressed tar** (magic bytes `\x1f\x8b\x08` despite the `.tar` extension -> extracted with `tar -xzf` or `tarfile.open(..., "r:*")`)
   - Required subdirectory verified by Cell 6 & used by Phases D and F:
     `preprocessed_64hz_causal_b2_temporal_6ch_fc_cp_good_subset_car_legacy_rolling_30s_w0.5_500ms/`
     containing `S01_eval_001.npz` .. `S16_eval_100.npz` (`1,600` files, each with `eeg_w (5, 640, 6)` and `aud_w_0..aud_w_3 (5, 640, 8)` in `float32`).

### 1.2 Kaggle Secrets (`HF_TOKEN`)
1. Accept the gated dataset terms for `aspire-osu/maestro-eeg-dataset` on Hugging Face using your HF account.
2. In the Kaggle notebook sidebar, open **Add-ons -> Secrets**, add a secret named **`HF_TOKEN`** containing your Hugging Face read token, and toggle it **ON** for the notebook.
3. **Security rule**: **NEVER** print, log, slice, echo, or serialize `HF_TOKEN` anywhere in notebook outputs, logs, or saved artifacts. Cell 4 loads it exclusively via `kaggle_secrets.UserSecretsClient().get_secret("HF_TOKEN")` into `os.environ["HF_TOKEN"]`.

### 1.3 Notebook Settings
- **Internet**: **ON** (required to clone GitHub and selectively download metadata, timing JSONs, and gaze Parquets from Hugging Face).
- **Accelerator**: **GPU T4 or P100** recommended (fast `O7`/`O8` TCN and 16-fold LOSO training). CPU fallback works cleanly for classical tabular baselines and Ridge TRF.
- **Persistence**: Optional. If **Files** persistence is enabled, Cells 2, 5, 6, 9, and 10 automatically resume from validated caches without re-downloading or re-extracting.

### 1.4 Verified Resource Budget (Disk, CPU RAM, GPU VRAM)
| Resource | Breakdown | Verified Peak | Kaggle Limit |
|---|---|---:|---:|
| **Working Disk** (`/kaggle/working`) | Cloned repo (~25 MB) + `stage3_6_freeze` (~42 MB) + `b2_cache` (~722 MB) + selective HF `maestro_cache` (`metadata/*` + 1,680 timing JSONs + 1,678 gaze Parquets, **no** EEG/audio/video: ~150–250 MB vs ~42 GB full dataset) + `stage3_8_gaze_cache.npz` (~100–150 MB) + `stage3_8_results/` & `.tar.gz` (~50–100 MB) | **~1.2–1.5 GB** (Cell 3 enforces `>= 3.0 GB` free) | `20 GB` |
| **CPU RAM** | Phase C/E: ~1.5–2.0 GB; Phase D TRF (streaming broadband + per-fold outer-test lag matrices): **~2.5 GB**; Phase F Fusion (`--b2-cache-dir` RichEEG96 `cal` parity): ~0.5–0.8 GB | **~2.5 GB** | `13–30 GB` |
| **GPU VRAM** | `CausalGazeTCN` `x_tr` `(4160, 640, 12)` float32 = 128 MB + weights/activations | **< 0.5 GB** | `16 GB` (T4/P100) |

---

## 2. Copy-Pasteable Kaggle Notebook Cells (Cells 1–14)

Run each cell in order (`Cell 1` -> `Cell 14`). Every cell fails fast on invalid state and preserves earlier phase outputs on later failure.

### Cell 1: Environment Inspection
```python
import os
import platform
import shutil
import sys
from pathlib import Path

print("Python:", sys.version.replace("\n", " "))
print("Platform:", platform.platform())
print("CPU cores (logical):", os.cpu_count())

try:
    import psutil
    vm = psutil.virtual_memory()
    print(f"CPU RAM: {vm.total / 1e9:.2f} GB total | {vm.available / 1e9:.2f} GB available")
except ImportError:
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        lines = {k.strip(): v.strip() for line in f for k, v in [line.split(":", 1)]}
    print("MemTotal:", lines.get("MemTotal"), "| MemAvailable:", lines.get("MemAvailable"))

try:
    import torch
    print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU[0]: {props.name} | VRAM: {props.total_memory / 1e9:.2f} GB")
except ImportError:
    print("PyTorch: NOT INSTALLED")

working = Path("/kaggle/working")
du = shutil.disk_usage(working)
print(f"/kaggle/working disk: {du.free / 1e9:.2f} GB free / {du.total / 1e9:.2f} GB total")

inp = Path("/kaggle/input")
print("/kaggle/input entries:", sorted(p.name for p in inp.iterdir()) if inp.exists() else "MISSING")
```

### Cell 2: Clone Repository, Checkout `stage3-8-ocular-study`, and Record Provenance
```python
from datetime import datetime, timezone
import json
import subprocess
from pathlib import Path

REPO_URL = "https://github.com/Loki3306/gaze_aad.git"
BRANCH = "stage3-8-ocular-study"
REPO_DIR = Path("/kaggle/working/gaze_aad")
RESULTS_DIR = Path("/kaggle/working/stage3_8_results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def run(cmd, cwd=None):
    print("+", " ".join(str(c) for c in cmd))
    return subprocess.run(cmd, cwd=cwd, check=True, text=True, capture_output=True)

if not REPO_DIR.exists():
    run(["git", "clone", "-b", BRANCH, REPO_URL, str(REPO_DIR)])
else:
    run(["git", "fetch", "origin", BRANCH], cwd=REPO_DIR)
    run(["git", "checkout", BRANCH], cwd=REPO_DIR)
    run(["git", "pull", "--ff-only", "origin", BRANCH], cwd=REPO_DIR)

cur_branch = run(["git", "branch", "--show-current"], cwd=REPO_DIR).stdout.strip()
assert cur_branch == BRANCH, f"Expected branch {BRANCH!r}, got {cur_branch!r}"

status_short = run(["git", "status", "--short"], cwd=REPO_DIR).stdout.strip()
assert status_short == "", f"Repository working tree is not clean:\n{status_short}"

head_sha = run(["git", "rev-parse", "HEAD"], cwd=REPO_DIR).stdout.strip()
remote_sha = run(["git", "rev-parse", f"origin/{BRANCH}"], cwd=REPO_DIR).stdout.strip()
assert head_sha == remote_sha, f"HEAD {head_sha} != origin/{BRANCH} {remote_sha}"

provenance = {
    "repo_url": REPO_URL,
    "branch": cur_branch,
    "commit_sha": head_sha,
    "pinned_hf_repo": "aspire-osu/maestro-eeg-dataset",
    "pinned_hf_revision": "534710be3a1132a83774bb6a80b7bf3f69a6d511",
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
}
prov_path = RESULTS_DIR / "provenance.json"
prov_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
print("Verified clean branch:", cur_branch, "@", head_sha)
print("Saved provenance ->", prov_path)
```

### Cell 3: Recursively Discover `/kaggle/input` Archives, Inspect Headers & Verify Disk Space
```python
import json
import os
import shutil
import tarfile
from pathlib import Path

INPUT_ROOT = Path("/kaggle/input")
WORKING_ROOT = Path("/kaggle/working")
RESULTS_DIR = WORKING_ROOT / "stage3_8_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

FREE_GB_MIN = 3.0
du = shutil.disk_usage(WORKING_ROOT)
free_gb = du.free / 1e9
print(f"/kaggle/working free space: {free_gb:.2f} GB (required >= {FREE_GB_MIN:.1f} GB)")
assert free_gb >= FREE_GB_MIN, f"Insufficient disk space in /kaggle/working: {free_gb:.2f} GB < {FREE_GB_MIN} GB"

def discover_unique_file(root: Path, filename: str) -> Path:
    matches = sorted(p for p in root.rglob(filename) if p.is_file())
    if len(matches) == 0:
        raise FileNotFoundError(
            f"Could not find {filename!r} anywhere under {root}. "
            f"Attach the Kaggle dataset containing {filename} before running."
        )
    if len(matches) > 1:
        raise RuntimeError(
            f"Ambiguous discovery for {filename!r} under {root}: found {len(matches)} matches: {matches}"
        )
    p = matches[0]
    assert os.access(p, os.R_OK), f"File is not readable: {p}"
    return p

freeze_tar = discover_unique_file(INPUT_ROOT, "stage3_6_confirmatory_freeze_bundle.tar.gz")
b2_tar = discover_unique_file(INPUT_ROOT, "maestro_causal_b2_cache.tar")

for label, p in [("freeze_bundle", freeze_tar), ("b2_cache", b2_tar)]:
    sz = p.stat().st_size
    with p.open("rb") as f:
        magic = f.read(4)
    print(f"{label}: {p} | size={sz:,} B ({sz / 1e6:.1f} MB) | magic={magic!r}")
    assert magic[:3] == b"\x1f\x8b\x08", f"Expected gzip magic bytes on {p}, got {magic!r}"

# Inspect tar headers without full extraction
with tarfile.open(freeze_tar, "r:gz") as tf:
    freeze_names = tf.getnames()
    assert any(n.endswith("split_manifest_52_12_16_20.json") for n in freeze_names), "Manifest missing in freeze bundle"
    assert any(n.endswith("stage3_6_oof_predictions.npz") for n in freeze_names), "OOF NPZ missing in freeze bundle"
    print(f"Freeze archive validated: {len(freeze_names)} members")

B2_SUBDIR = "preprocessed_64hz_causal_b2_temporal_6ch_fc_cp_good_subset_car_legacy_rolling_30s_w0.5_500ms"
with tarfile.open(b2_tar, "r:gz") as tf:
    b2_npz = [n for n in tf.getnames() if n.startswith(f"{B2_SUBDIR}/") and n.endswith(".npz")]
    assert len(b2_npz) == 1600, f"Expected 1,600 .npz files under {B2_SUBDIR}, found {len(b2_npz)}"
    print(f"B2 cache archive validated: {len(b2_npz)} trial .npz files under {B2_SUBDIR}")

archive_paths = {
    "freeze_bundle_tar": str(freeze_tar),
    "b2_cache_tar": str(b2_tar),
    "b2_subdir": B2_SUBDIR,
}
(RESULTS_DIR / "archive_paths.json").write_text(json.dumps(archive_paths, indent=2), encoding="utf-8")
print("Saved discovered archive paths ->", RESULTS_DIR / "archive_paths.json")
```

### Cell 4: Load `HF_TOKEN` Securely and Verify Gated HF Access
```python
import os
from kaggle_secrets import UserSecretsClient
from huggingface_hub import HfApi

REPO_ID = "aspire-osu/maestro-eeg-dataset"
PINNED_REVISION = "534710be3a1132a83774bb6a80b7bf3f69a6d511"

# Never print, slice, log, or serialize HF_TOKEN
_tok = UserSecretsClient().get_secret("HF_TOKEN")
assert isinstance(_tok, str) and len(_tok.strip()) > 0, "HF_TOKEN secret is empty or missing."
os.environ["HF_TOKEN"] = _tok.strip()
del _tok

api = HfApi(token=os.environ["HF_TOKEN"])
info = api.dataset_info(repo_id=REPO_ID, revision=PINNED_REVISION, token=os.environ["HF_TOKEN"])
assert getattr(info, "sha", None) == PINNED_REVISION, f"Unexpected revision SHA: {getattr(info, 'sha', None)}"
print(f"Verified gated HF dataset access: {info.id} @ {info.sha} (gated={getattr(info, 'gated', 'unknown')})")
```

### Cell 5: Extract & Validate Stage 3.6 Confirmatory Freeze Bundle
```python
import json
import subprocess
from pathlib import Path
import numpy as np

archive_paths = json.loads(Path("/kaggle/working/stage3_8_results/archive_paths.json").read_text(encoding="utf-8"))
FREEZE_TAR = Path(archive_paths["freeze_bundle_tar"])
FREEZE_DIR = Path("/kaggle/working/stage3_6_freeze")
FREEZE_DIR.mkdir(parents=True, exist_ok=True)

REQUIRED_FILES = [
    "split_manifest_52_12_16_20.json",
    "stage3_6_oof_predictions.npz",
    "stage3_6_confirmatory_summary.json",
    "worker_h1b_s42.npz",
    "worker_h1b_s100.npz",
    "worker_h1b_s2026.npz",
    "worker_joint_s42.npz",
    "worker_joint_s100.npz",
    "worker_joint_s2026.npz",
    "worker_joint_s7.npz",
    "worker_joint_s123.npz",
]

marker = FREEZE_DIR / ".validated_ok"
if marker.exists() and all((FREEZE_DIR / f).exists() for f in REQUIRED_FILES):
    print("Resumable skip: Stage 3.6 freeze bundle already extracted and validated at", FREEZE_DIR)
else:
    subprocess.run(
        ["tar", "-xzf", str(FREEZE_TAR), "-C", str(FREEZE_DIR), "--strip-components=1"],
        check=True,
    )

for f in REQUIRED_FILES:
    assert (FREEZE_DIR / f).exists(), f"Missing extracted freeze file: {FREEZE_DIR / f}"

manifest = json.loads((FREEZE_DIR / "split_manifest_52_12_16_20.json").read_text(encoding="utf-8"))
assert manifest["n_total_windows"] == 8000, f"Expected 8000 windows, got {manifest['n_total_windows']}"
assert len(manifest["folds"]) == 5, f"Expected 5 folds, got {len(manifest['folds'])}"
for f in manifest["folds"]:
    assert len(f["train_gidx"]) == 4160
    assert len(f["inner_val_gidx"]) == 960
    assert len(f["calibration_gidx"]) == 1280
    assert len(f["outer_test_gidx"]) == 1600

oof = np.load(FREEZE_DIR / "stage3_6_oof_predictions.npz", allow_pickle=False)
for k in ("y_all", "subjects", "trial_ids", "content_tid", "probs_stage3_6_full", "h1b_3seed_logits", "warmjoint_af_logits", "m1v2_5seed_logits", "richeeg96_logits"):
    assert k in oof.files, f"Missing key {k!r} in stage3_6_oof_predictions.npz"
assert oof["probs_stage3_6_full"].shape == (8000, 4)

s36_summary = json.loads((FREEZE_DIR / "stage3_6_confirmatory_summary.json").read_text(encoding="utf-8"))
assert "fold_fusion_weights" in s36_summary

marker.write_text("ok\n", encoding="utf-8")
print("Validated Stage 3.6 freeze bundle at", FREEZE_DIR)
```

### Cell 6: Extract & Validate MAESTRO Causal B2 Audio+EEG Cache
```python
import json
import subprocess
from pathlib import Path
import numpy as np

archive_paths = json.loads(Path("/kaggle/working/stage3_8_results/archive_paths.json").read_text(encoding="utf-8"))
B2_TAR = Path(archive_paths["b2_cache_tar"])
B2_SUBDIR = archive_paths["b2_subdir"]
B2_DIR = Path("/kaggle/working/b2_cache")
AUDIO_CACHE_DIR = B2_DIR / B2_SUBDIR
B2_DIR.mkdir(parents=True, exist_ok=True)

existing_npz = sorted(AUDIO_CACHE_DIR.glob("*.npz")) if AUDIO_CACHE_DIR.exists() else []
if len(existing_npz) == 1600:
    print(f"Resumable skip: {len(existing_npz)} trial .npz files already present in {AUDIO_CACHE_DIR}")
else:
    # Archive is gzip-compressed despite .tar extension -> force -xzf
    subprocess.run(["tar", "-xzf", str(B2_TAR), "-C", str(B2_DIR)], check=True)
    existing_npz = sorted(AUDIO_CACHE_DIR.glob("*.npz"))

assert len(existing_npz) == 1600, f"Expected 1600 .npz files in {AUDIO_CACHE_DIR}, found {len(existing_npz)}"
sample = np.load(AUDIO_CACHE_DIR / "S01_eval_001.npz", allow_pickle=False)
assert sample["eeg_w"].shape == (5, 640, 6), f"Unexpected eeg_w shape: {sample['eeg_w'].shape}"
for k in range(4):
    key = f"aud_w_{k}"
    assert key in sample.files and sample[key].shape == (5, 640, 8), f"Invalid {key} in sample cache"

print(f"Validated {len(existing_npz)} B2 cache trials at {AUDIO_CACHE_DIR}")
```

### Cell 7: Minimal Verified Dependency Check & Missing-Package Install (Preserving Kaggle CUDA PyTorch)
```python
import importlib
import subprocess
import sys

# Map import_name -> pip_package_name (torch is intentionally checked only, never reinstalled)
REQUIRED_PACKAGES = [
    ("numpy", "numpy>=1.26.0"),
    ("scipy", "scipy>=1.11.0"),
    ("pandas", "pandas>=2.1.0"),
    ("pyarrow", "pyarrow>=14.0.0"),
    ("sklearn", "scikit-learn>=1.3.0"),
    ("matplotlib", "matplotlib>=3.8.0"),
    ("huggingface_hub", "huggingface-hub>=0.23.0"),
    ("datasets", "datasets>=2.18.0"),
    ("soundfile", "soundfile>=0.12.1"),
    ("yaml", "pyyaml>=6.0"),
    ("pytest", "pytest>=8.0.0"),
    ("tqdm", "tqdm>=4.66.0"),
]

torch_mod = importlib.import_module("torch")
print(f"torch={torch_mod.__version__} (cuda={torch_mod.cuda.is_available()}) [kept untouched]")

missing_pip = []
for mod_name, pip_spec in REQUIRED_PACKAGES:
    try:
        importlib.import_module(mod_name)
    except ImportError:
        missing_pip.append(pip_spec)

if missing_pip:
    print("Installing missing non-torch packages:", missing_pip)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing_pip], check=True)
else:
    print("All required non-torch dependencies are already installed.")

for mod_name, _ in REQUIRED_PACKAGES:
    mod = importlib.import_module(mod_name)
    print(f"  {mod_name}: {getattr(mod, '__version__', 'ok')}")
```

### Cell 8: Run Stage 3.8 & Regression Tests (Fail-Fast)
```python
import subprocess
import sys
from pathlib import Path

REPO_DIR = Path("/kaggle/working/gaze_aad")
TEST_FILES = [
    # 4 Stage 3.8 ocular test files
    "tests/test_gaze_loader.py",
    "tests/test_gaze_preprocessing.py",
    "tests/test_gaze_features.py",
    "tests/test_stage3_8_gaze_study.py",
    # 9 core & Stage 3.6 regression test files
    "tests/test_synchronization.py",
    "tests/test_split_integrity.py",
    "tests/test_no_leakage.py",
    "tests/test_negative_controls.py",
    "tests/test_windowing.py",
    "tests/test_preprocessing_parity.py",
    "tests/test_audit_repairs.py",
    "tests/test_stage3_6_confirmatory.py",
    "tests/test_stage3_6_raw_streaming_runtime.py",
]

cmd = [sys.executable, "-m", "pytest", "-x", "-q", *TEST_FILES]
print("Running:", " ".join(cmd))
subprocess.run(cmd, cwd=REPO_DIR, check=True)
print("All Stage 3.8 + regression tests PASSED.")
```

### Cell 9: Phase A — Raw Gaze Forensic Audit
```python
import json
import subprocess
import sys
from pathlib import Path

REPO_DIR = Path("/kaggle/working/gaze_aad")
PHASE_A_DIR = Path("/kaggle/working/stage3_8_results/phase_a_audit")
CACHE_DIR = Path("/kaggle/working/maestro_cache")

cmd = [
    sys.executable,
    "scripts/57_stage3_8_gaze_data_audit.py",
    "--out-dir", str(PHASE_A_DIR),
    "--cache-dir", str(CACHE_DIR),
    "--num-workers", "8",
]
subprocess.run(cmd, cwd=REPO_DIR, check=True)

audit = json.loads((PHASE_A_DIR / "gaze_data_audit.json").read_text(encoding="utf-8"))
print(json.dumps({k: audit[k] for k in ("n_trials_expected", "n_trials_present", "n_missing", "all_monotonic_t", "native_fs_median")}, indent=2))
assert audit["n_trials_expected"] == 1680, f"Expected 1680 trials, got {audit['n_trials_expected']}"
assert audit["n_trials_present"] == 1678, f"Expected 1678 present trials, got {audit['n_trials_present']}"
assert audit["all_monotonic_t"] is True, "Expected all_monotonic_t=True after loader timestamp canonicalization"
```

### Cell 10: Phase C & E — Ocular Baselines (`O0`–`O9`), Spatial Shortcut Controls & 16-Fold LOSO
```python
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

REPO_DIR = Path("/kaggle/working/gaze_aad")
PHASE_CE_DIR = Path("/kaggle/working/stage3_8_results/phase_c_e_baselines")
FREEZE_DIR = Path("/kaggle/working/stage3_6_freeze")
GAZE_CACHE_NPZ = Path("/kaggle/working/stage3_8_gaze_cache.npz")
CACHE_DIR = Path("/kaggle/working/maestro_cache")

cmd = [
    sys.executable,
    "scripts/58_stage3_8_ocular_baselines.py",
    "--out-dir", str(PHASE_CE_DIR),
    "--split-manifest", str(FREEZE_DIR / "split_manifest_52_12_16_20.json"),
    "--oof-npz", str(FREEZE_DIR / "stage3_6_oof_predictions.npz"),
    "--cache-npz", str(GAZE_CACHE_NPZ),
    "--cache-dir", str(CACHE_DIR),
    "--tcn-epochs", "20",
    "--num-workers", "8",
    "--run-loso",
]
subprocess.run(cmd, cwd=REPO_DIR, check=True)

summary = json.loads((PHASE_CE_DIR / "stage3_8_ocular_baselines_summary.json").read_text(encoding="utf-8"))
assert summary["n_windows_total"] == 8000, f"Expected 8000 windows, got {summary['n_windows_total']}"
assert 7000 <= summary["n_windows_valid"] <= 7990, f"Unexpected n_windows_valid={summary['n_windows_valid']}"
assert summary.get("loso_secondary") is not None, "Expected LOSO results from --run-loso"

oof = np.load(PHASE_CE_DIR / "stage3_8_ocular_oof_predictions.npz", allow_pickle=False)
cal_keys = [k for k in oof.files if k.startswith("cal_logits_")]
assert len(cal_keys) > 0, "Expected fold-specific cal_logits_* keys in stage3_8_ocular_oof_predictions.npz"
for row in summary["results"]:
    print(f"{row['model']:38s} | 10s_valid={row['acc_10s_valid']:.4f} | 30s_valid={row['acc_30s_valid']:.4f}")
```

### Cell 11: Phase D — Ocular Speech Tracking (Multi-Speaker Ridge TRF, 1,000 Permutations)
```python
import json
import subprocess
import sys
from pathlib import Path

REPO_DIR = Path("/kaggle/working/gaze_aad")
PHASE_D_DIR = Path("/kaggle/working/stage3_8_results/phase_d_speech_tracking")
GAZE_CACHE_NPZ = Path("/kaggle/working/stage3_8_gaze_cache.npz")
FREEZE_DIR = Path("/kaggle/working/stage3_6_freeze")
AUDIO_CACHE_DIR = Path(
    "/kaggle/working/b2_cache/preprocessed_64hz_causal_b2_temporal_6ch_fc_cp_good_subset_car_legacy_rolling_30s_w0.5_500ms"
)

npz_files = list(AUDIO_CACHE_DIR.glob("*.npz"))
assert len(npz_files) == 1600, f"Expected 1,600 audio cache .npz files, found {len(npz_files)}"

cmd = [
    sys.executable,
    "scripts/59_stage3_8_ocular_speech_tracking.py",
    "--out-dir", str(PHASE_D_DIR),
    "--gaze-cache-npz", str(GAZE_CACHE_NPZ),
    "--split-manifest", str(FREEZE_DIR / "split_manifest_52_12_16_20.json"),
    "--audio-cache-dir", str(AUDIO_CACHE_DIR),
    "--n-perm", "1000",
]
subprocess.run(cmd, cwd=REPO_DIR, check=True)

trf_summary = json.loads((PHASE_D_DIR / "stage3_8_speech_tracking_summary.json").read_text(encoding="utf-8"))
n_loaded = trf_summary.get("n_audio_trials_loaded", trf_summary.get("audio_provenance", {}).get("n_audio_trials_loaded"))
assert n_loaded == 1600, f"Expected n_audio_trials_loaded == 1600, got {n_loaded}"
print("Phase D TRF complete (n_audio_trials_loaded=1600). Causal targets:")
for t_name, t_res in trf_summary["causal"]["targets"].items():
    print(f"  {t_name:16s} | att-unatt={t_res['att_minus_unatt_r']:+.5f} | p={t_res['perm_p_value']:.4f}")
```

### Cell 12: Phase F — Predeclared Primary Causal Ocular Model (O6) & Incremental Multimodal Fusion
```python
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

REPO_DIR = Path("/kaggle/working/gaze_aad")
PHASE_CE_DIR = Path("/kaggle/working/stage3_8_results/phase_c_e_baselines")
PHASE_F_DIR = Path("/kaggle/working/stage3_8_results/phase_f_fusion")
FREEZE_DIR = Path("/kaggle/working/stage3_6_freeze")
B2_AUDIO_EEG_DIR = Path(
    "/kaggle/working/b2_cache/preprocessed_64hz_causal_b2_temporal_6ch_fc_cp_good_subset_car_legacy_rolling_30s_w0.5_500ms"
)

# Predeclared primary causal ocular model (never selected via outer-test acc_10s_*)
PRIMARY_MODEL = "O6_causal_G1_G5__logreg"
PRIMARY_KEY = "probs_O6_causal_G1_G5__logreg"

oof_path = PHASE_CE_DIR / "stage3_8_ocular_oof_predictions.npz"
oof = np.load(oof_path, allow_pickle=False)
assert PRIMARY_KEY in oof.files, f"Primary ocular key {PRIMARY_KEY!r} missing from {oof_path}"
print(f"Using predeclared primary causal ocular model: {PRIMARY_MODEL} -> --ocular-key {PRIMARY_KEY}")

cmd = [
    sys.executable,
    "scripts/60_stage3_8_ocular_fusion.py",
    "--out-dir", str(PHASE_F_DIR),
    "--stage3-6-oof", str(FREEZE_DIR / "stage3_6_oof_predictions.npz"),
    "--stage3-6-freeze-dir", str(FREEZE_DIR),
    "--b2-cache-dir", str(B2_AUDIO_EEG_DIR),
    "--ocular-oof", str(oof_path),
    "--split-manifest", str(FREEZE_DIR / "split_manifest_52_12_16_20.json"),
    "--ocular-key", PRIMARY_KEY,
]
subprocess.run(cmd, cwd=REPO_DIR, check=True)

fusion_summary = json.loads((PHASE_F_DIR / "stage3_8_fusion_summary.json").read_text(encoding="utf-8"))
for m in fusion_summary["metrics"]:
    print(f"{m['model']:28s} | 10s_all={m['acc_10s_all']:.4f} | 30s_all={m['acc_30s_all']:.4f}")
print("Paired M4 - M0:", json.dumps(fusion_summary["paired_delta_M4_minus_M0"], indent=2))

# Optional secondary exploratory fusion with O7_causal_tcn (set RUN_SECONDARY_O7 = True to run)
RUN_SECONDARY_O7 = False
if RUN_SECONDARY_O7:
    SECONDARY_KEY = "probs_O7_causal_tcn"
    assert SECONDARY_KEY in oof.files, f"Secondary ocular key {SECONDARY_KEY!r} missing from {oof_path}"
    PHASE_F_O7_DIR = Path("/kaggle/working/stage3_8_results/phase_f_fusion_secondary_o7")
    subprocess.run(
        [
            sys.executable,
            "scripts/60_stage3_8_ocular_fusion.py",
            "--out-dir", str(PHASE_F_O7_DIR),
            "--stage3-6-oof", str(FREEZE_DIR / "stage3_6_oof_predictions.npz"),
            "--stage3-6-freeze-dir", str(FREEZE_DIR),
            "--b2-cache-dir", str(B2_AUDIO_EEG_DIR),
            "--ocular-oof", str(oof_path),
            "--split-manifest", str(FREEZE_DIR / "split_manifest_52_12_16_20.json"),
            "--ocular-key", SECONDARY_KEY,
        ],
        cwd=REPO_DIR,
        check=True,
    )
```

### Cell 13: Comprehensive Artifact & Protocol Integrity Validator
```python
import json
from pathlib import Path
import numpy as np

RESULTS_DIR = Path("/kaggle/working/stage3_8_results")
FREEZE_DIR = Path("/kaggle/working/stage3_6_freeze")
GAZE_CACHE_NPZ = Path("/kaggle/working/stage3_8_gaze_cache.npz")

expected_files = [
    RESULTS_DIR / "provenance.json",
    RESULTS_DIR / "archive_paths.json",
    RESULTS_DIR / "phase_a_audit" / "gaze_data_audit.json",
    RESULTS_DIR / "phase_a_audit" / "gaze_schema.json",
    RESULTS_DIR / "phase_a_audit" / "gaze_trial_quality.csv",
    RESULTS_DIR / "phase_a_audit" / "gaze_subject_quality.csv",
    RESULTS_DIR / "phase_a_audit" / "gaze_missing_trials.csv",
    RESULTS_DIR / "phase_a_audit" / "gaze_coverage_by_subject.png",
    RESULTS_DIR / "phase_a_audit" / "gaze_nan_and_dt_distributions.png",
    RESULTS_DIR / "phase_c_e_baselines" / "stage3_8_ocular_baselines_summary.json",
    RESULTS_DIR / "phase_c_e_baselines" / "stage3_8_ocular_oof_predictions.npz",
    RESULTS_DIR / "phase_c_e_baselines" / "stage3_8_ocular_per_subject.csv",
    RESULTS_DIR / "phase_d_speech_tracking" / "stage3_8_speech_tracking_summary.json",
    RESULTS_DIR / "phase_f_fusion" / "stage3_8_fusion_summary.json",
    RESULTS_DIR / "phase_f_fusion" / "stage3_8_fusion_per_subject.csv",
    GAZE_CACHE_NPZ,
]
for p in expected_files:
    assert p.exists() and p.stat().st_size > 0, f"Missing or empty artifact: {p}"

# 1. JSON parsing & real-data assertions
audit = json.loads((RESULTS_DIR / "phase_a_audit" / "gaze_data_audit.json").read_text(encoding="utf-8"))
ce_sum = json.loads((RESULTS_DIR / "phase_c_e_baselines" / "stage3_8_ocular_baselines_summary.json").read_text(encoding="utf-8"))
trf_sum = json.loads((RESULTS_DIR / "phase_d_speech_tracking" / "stage3_8_speech_tracking_summary.json").read_text(encoding="utf-8"))
fus_sum = json.loads((RESULTS_DIR / "phase_f_fusion" / "stage3_8_fusion_summary.json").read_text(encoding="utf-8"))

assert audit["n_trials_expected"] == 1680 and audit["n_trials_present"] == 1678
assert ce_sum["n_windows_total"] == 8000 and 7000 <= ce_sum["n_windows_valid"] <= 7990
n_audio_loaded = trf_sum.get("n_audio_trials_loaded", trf_sum.get("audio_provenance", {}).get("n_audio_trials_loaded"))
assert n_audio_loaded == 1600, f"Unexpected n_audio_trials_loaded={n_audio_loaded}"
assert fus_sum["ocular_key"] == "probs_O6_causal_G1_G5__logreg"

# 2. Global window index alignment & array shapes
s36 = np.load(FREEZE_DIR / "stage3_6_oof_predictions.npz", allow_pickle=False)
gcache = np.load(GAZE_CACHE_NPZ, allow_pickle=True)
ocoof = np.load(RESULTS_DIR / "phase_c_e_baselines" / "stage3_8_ocular_oof_predictions.npz", allow_pickle=False)

for arr_name in ("y_all", "subjects", "trial_ids"):
    assert np.array_equal(s36[arr_name], gcache[arr_name]), f"Mismatch on {arr_name} vs gaze cache"
    assert np.array_equal(s36[arr_name], ocoof[arr_name]), f"Mismatch on {arr_name} vs ocular OOF"
assert np.array_equal(s36["content_tid"].astype(str), gcache["content_tid"].astype(str))
assert str(gcache["cache_version"].item() if hasattr(gcache["cache_version"], "item") else gcache["cache_version"]) == "stage3_8_gaze_v3"
for gap_key in ("gaze2d_gap_sec", "gaze3d_gap_sec", "L_pupil_gap_sec", "R_pupil_gap_sec"):
    assert gap_key in gcache.files and gcache[gap_key].shape == (8000, 640), f"Missing/bad {gap_key}"
assert int(np.sum(ocoof["has_gaze"])) == ce_sum["n_windows_valid"]

probs_keys = [k for k in ocoof.files if k.startswith("probs_")]
assert len(probs_keys) >= 10
for k in probs_keys:
    arr = ocoof[k]
    assert arr.shape == (8000, 4), f"Bad shape for {k}: {arr.shape}"
    assert np.all(np.isfinite(arr)), f"Non-finite values in {k}"

# 3. Split integrity & fold-specific calibration provenance
manifest = json.loads((FREEZE_DIR / "split_manifest_52_12_16_20.json").read_text(encoding="utf-8"))
for f in manifest["folds"]:
    sets = [set(f["train_gidx"]), set(f["inner_val_gidx"]), set(f["calibration_gidx"]), set(f["outer_test_gidx"])]
    assert sum(len(s) for s in sets) == 8000
    assert len(set().union(*sets)) == 8000, f"Overlap in fold {f['fold']}"

for k in range(5):
    cal_key = f"cal_logits_O6_causal_G1_G5__logreg_f{k}"
    assert cal_key in ocoof.files, f"Missing fold-specific calibration array {cal_key}"
cal_prov = fus_sum.get("calibration_provenance", {})
assert cal_prov.get("ocular_cal_source") == "fold_specific_cal_logits_O6_causal_G1_G5__logreg", f"Unexpected ocular_cal_source: {cal_prov}"
assert all("oof_fallback" not in str(v) for v in cal_prov.values()), f"Calibration fell back to OOF: {cal_prov}"
assert "fold_weights" in fus_sum and len(fus_sum["fold_weights"]["M4_eeg_imu_plus_ocular"]) == 5

print(f"Split and artifact integrity checks passed (8,000 windows, {ce_sum['n_windows_valid']} valid gaze, 1,600 audio trials).")
```

### Cell 12b: O10 Strict Non-Spatial Pupil TCN, Controls, LOSO & M4-O10 Fusion
```python
import json, subprocess, sys
from pathlib import Path

REPO_DIR = Path("/kaggle/working/gaze_aad")
O10_DIR = Path("/kaggle/working/stage3_8_results/o10_nonspatial_pupil")
FREEZE_DIR = Path("/kaggle/working/stage3_6_freeze")
B2_CACHE_DIR = Path("/kaggle/working/b2_cache")
GAZE_CACHE_NPZ = Path("/kaggle/working/stage3_8_gaze_cache.npz")
PHASE_CE_DIR = Path("/kaggle/working/stage3_8_results/phase_c_e_baselines")

cmd = [
    sys.executable,
    "scripts/61_stage3_8_o10_nonspatial_pupil.py",
    "--out-dir", str(O10_DIR),
    "--cache-npz", str(GAZE_CACHE_NPZ),
    "--split-manifest", str(FREEZE_DIR / "split_manifest_52_12_16_20.json"),
    "--stage3-6-oof", str(FREEZE_DIR / "stage3_6_oof_predictions.npz"),
    "--stage3-6-freeze-dir", str(FREEZE_DIR),
    "--b2-cache-dir", str(B2_CACHE_DIR),
    "--ocular-oof", str(PHASE_CE_DIR / "stage3_8_ocular_oof_predictions.npz"),
    "--tcn-epochs", "15",
    "--n-perm", "20",
]
subprocess.run(cmd, cwd=REPO_DIR, check=True)

o10_sum = json.loads((O10_DIR / "stage3_8_o10_pupil_summary.json").read_text(encoding="utf-8"))
print("O10 primary:", json.dumps(o10_sum["O10_primary"], indent=2))
print("O10 missingness:", json.dumps(o10_sum["missingness_summary"], indent=2))
if o10_sum.get("fusion_o10_summary"):
    for row in o10_sum["fusion_o10_summary"]["metrics"]:
        print(f"{row['model']:30s} | 10s_all={row['acc_10s_all']:.4f} | 30s_all={row['acc_30s_all']:.4f}")
```

### Cell 14: Bundle `/kaggle/working/stage3_8_results.tar.gz` and Display Download Link
```python
import shutil
import subprocess
import tarfile
from pathlib import Path
from IPython.display import FileLink, display

WORKING_DIR = Path("/kaggle/working")
RESULTS_DIR = WORKING_DIR / "stage3_8_results"
REPO_DIR = WORKING_DIR / "gaze_aad"
BUNDLE_PATH = WORKING_DIR / "stage3_8_results.tar.gz"

# Snapshot git state & gaze cache provenance inside stage3_8_results/meta_snapshot/
snap_dir = RESULTS_DIR / "meta_snapshot"
snap_dir.mkdir(parents=True, exist_ok=True)
git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_DIR, check=True, text=True, capture_output=True).stdout.strip()
git_log = subprocess.run(["git", "log", "-5", "--oneline"], cwd=REPO_DIR, check=True, text=True, capture_output=True).stdout.strip()
(snap_dir / "git_state.txt").write_text(f"HEAD={git_head}\n\n{git_log}\n", encoding="utf-8")
shutil.copy2(REPO_DIR / "requirements.txt", snap_dir / "requirements.txt")

subprocess.run(
    ["tar", "-czf", str(BUNDLE_PATH), "-C", str(WORKING_DIR), "stage3_8_results"],
    check=True,
)

with tarfile.open(BUNDLE_PATH, "r:gz") as tf:
    members = tf.getnames()
print(f"Created {BUNDLE_PATH} ({BUNDLE_PATH.stat().st_size / 1e6:.2f} MB, {len(members)} archived entries)")

print("\nDownload via Kaggle Output panel (/kaggle/working/stage3_8_results.tar.gz) or link below:")
display(FileLink("stage3_8_results.tar.gz"))
```

---

## 3. Completion Criteria (Gates 0–6)

All 7 gates must pass before claiming Stage 3.8 Kaggle execution is complete:

1. **Gate 0 — Environment, Branch & Archive Provenance (Cells 1–4)**:
   - Clean checkout of `stage3-8-ocular-study` matching `origin/stage3-8-ocular-study`, commit SHA written to `provenance.json`.
   - Both `/kaggle/input` archives uniquely discovered, gzip magic bytes verified, `>= 3.0 GB` free disk confirmed.
   - `HF_TOKEN` loaded securely (never printed) and gated `aspire-osu/maestro-eeg-dataset` revision verified.
2. **Gate 1 — Freeze, B2 Cache & Offline Test Suite (Cells 5–8)**:
   - Stage 3.6 freeze manifest (`8,000` windows, `5` folds), OOF NPZ, and worker calibration NPZs validated.
   - All `1,600` B2 `.npz` files validated (`eeg_w` + `aud_w_0..3`).
   - All Stage 3.8 + regression `pytest` suites pass with zero failures.
3. **Gate 2 — Phase A Raw Gaze Forensic Audit (Cell 9)**:
   - `1,680` expected trials, `1,678` present trials, exact 2 missing (`S02/eval_077`, `S02/eval_078`), `all_monotonic_t == True`, schema and PNG plots generated.
4. **Gate 3 — Phase C/E Ocular Baselines & Spatial Controls (Cell 10)**:
   - `8,000` total / `7,511` valid gaze windows (`489` invalid = `6.11%`) evaluated across `O0`–`O9`, spatial controls (`O6c`, `E_ctrl_per_window_demeaned_G1_G5__logreg`, `E_ctrl_shuffled_windows__logreg`, `O5_G6_quality_only`), `O10_strict_nonspatial_pupil_tcn` + `O11_nonspatial_event`, window sweep (`5s/10s/15s/30s`), and 16-fold LOSO, with fold-specific `cal_logits_*` arrays saved.
5. **Gate 4 — Phase D Ocular Speech Tracking (Cell 11)**:
   - `n_audio_trials_loaded == 1600`, `1,000` within-subject blocked trial-level speaker permutations (conditional test-set label-association permutation test conditioned on trained TRF weights) across 7 ocular targets with BH-FDR `perm_p_value_fdr` and causal vs symmetric/noncausal lag controls.
6. **Gate 5 — Phase F Incremental Multimodal Fusion (Cell 12)**:
   - Predeclared primary causal ocular model (`probs_O6_causal_G1_G5__logreg`, with `probs_O7_causal_tcn` as optional secondary), fold-specific calibration weights (with frozen Stage 3.6 worker `cal` + `--b2-cache-dir` exact 5-stream `M0` parity), `M0`–`M4` (including `M3_imu_only_plus_ocular` and `M3b_warmjoint_plus_ocular`), paired cluster-bootstrap 95% CIs, and McNemar p-values.
7. **Gate 6 — Final Artifact Validation & Result Bundle (Cells 13–14)**:
   - Cell 13 validator passes all schema, shape `(8000, 4)`, global index alignment, split-disjointness, and provenance assertions.
   - `/kaggle/working/stage3_8_results.tar.gz` verified non-empty and ready for download.
