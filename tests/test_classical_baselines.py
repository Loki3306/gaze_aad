from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.classical_baselines import (
    BackwardRidgeDecoder,
    ForwardTRFDecoder,
    RegularizedCCADecoder,
    build_classical_decoder,
)


def _make_synthetic_tracking_dataset(
    *,
    n_train: int = 80,
    n_test: int = 40,
    n_time: int = 256,
    n_ch: int = 6,
    seed: int = 123,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    total = n_train + n_test
    audio_env = rng.normal(0.0, 1.0, size=(total, 4, n_time)).astype(np.float32)
    label = rng.integers(0, 4, size=(total,), dtype=np.int64)

    spatial_pattern = np.array([1.2, -0.8, 0.9, -1.1, 0.7, -0.6], dtype=np.float32)
    eeg = rng.normal(0.0, 0.15, size=(total, n_time, n_ch)).astype(np.float32)
    for i in range(total):
        att = audio_env[i, int(label[i])]
        shifted = np.roll(att, 4)  # lag=4 matches DEFAULT_BASIL_LAGS
        shifted[:4] = 0.0
        eeg[i] += shifted[:, None] * spatial_pattern[None, :]

    att_env = np.take_along_axis(audio_env, label[:, None, None], axis=1).squeeze(1)
    return {
        "eeg_train": eeg[:n_train],
        "att_env_train": att_env[:n_train],
        "env_train": audio_env[:n_train],
        "label_train": label[:n_train],
        "eeg_test": eeg[n_train:],
        "att_env_test": att_env[n_train:],
        "env_test": audio_env[n_train:],
        "label_test": label[n_train:],
    }


@pytest.mark.parametrize("method", ["ridge", "forward_trf", "cca"])
def test_classical_decoders_recover_synthetic_tracking_and_zero_eeg_is_chance(method: str) -> None:
    ds = _make_synthetic_tracking_dataset()
    dec = build_classical_decoder(method)
    dec.fit(ds["eeg_train"], ds["att_env_train"])

    scores_real = dec.score_candidates(ds["eeg_test"], ds["env_test"])
    assert scores_real.shape == (ds["eeg_test"].shape[0], 4)
    assert np.all(np.isfinite(scores_real))
    acc_real = float((scores_real.argmax(axis=1) == ds["label_test"]).mean())
    assert acc_real >= 0.85, f"{method} failed synthetic recovery: acc_real={acc_real:.3f}"

    zero_eeg = np.zeros_like(ds["eeg_test"])
    scores_zero = dec.score_candidates(zero_eeg, ds["env_test"])
    assert scores_zero.shape == (ds["eeg_test"].shape[0], 4)
    assert np.allclose(scores_zero, 0.0, atol=1e-6)


def test_classical_baselines_script_smoke(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_classical_baselines", str(ROOT / "scripts" / "25_run_classical_baselines.py")
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ds = _make_synthetic_tracking_dataset(n_train=16, n_test=8, n_time=128, seed=7)
    eeg_all = np.concatenate([ds["eeg_train"], ds["eeg_test"]], axis=0)
    env_all = np.concatenate([ds["env_train"], ds["env_test"]], axis=0)
    lbl_all = np.concatenate([ds["label_train"], ds["label_test"]], axis=0)
    n = eeg_all.shape[0]
    audio_4ch = [env_all[:, k, :][..., None] for k in range(4)]

    fake_data = {
        "eeg": eeg_all,
        "audio": audio_4ch,
        "att_idxs": lbl_all,
        "trial_ids": np.arange(n, dtype=np.int64),
        "trial_meta_ids": np.arange(n, dtype=np.int64),
        "trial_meta_subject": np.array([(i % 2) + 1 for i in range(n)], dtype=np.int64),
        "trial_meta_tid": np.array([f"eval_{i // 2 + 1:03d}" for i in range(n)], dtype=object),
    }
    monkeypatch.setattr(mod, "build_eeg_subset_dataset", lambda **kwargs: fake_data)
    monkeypatch.setattr(
        mod,
        "make_candidate_bank",
        lambda data, **kwargs: {
            "A": np.stack([a[:, :, 0] for a in data["audio"]], axis=1),
            "pos": data["att_idxs"],
        },
    )
    monkeypatch.setattr(mod, "audio_only_probe", lambda bank, win_content, seed=42: {"accuracy": 0.25})
    monkeypatch.setattr(mod, "load_within_splits", lambda cache_dir=None: [{"fold": 0}])
    monkeypatch.setattr(
        mod,
        "get_official_split_windows",
        lambda data, f_info: (np.arange(16), np.arange(16, 24)),
    )
    monkeypatch.setattr(
        mod,
        "carve_inner_val_content",
        lambda data, tr_idx, val_frac=0.2, seed=42: (tr_idx[:12], tr_idx[12:]),
    )

    out_dir = tmp_path / "classical_out"
    rc = mod.main(
        [
            "--method",
            "ridge",
            "--out-dir",
            str(out_dir),
            "--n-boot",
            "20",
        ]
    )
    assert isinstance(rc, dict)
    summary_files = list(out_dir.rglob("classical_baselines_summary.json"))
    assert len(summary_files) == 1
    summary = json.loads(summary_files[0].read_text(encoding="utf-8"))
    assert "ridge" in summary["results"]
    assert summary["results"]["ridge"]["real_acc"] >= 0.75
    assert summary["results"]["ridge"]["zero_acc"] == pytest.approx(0.25, abs=0.15)


def test_classical_lag_direction_with_impulse_and_known_delay() -> None:
    rng = np.random.default_rng(99)
    n_w, n_t, n_ch = 40, 256, 6
    att = rng.normal(0.0, 1.0, size=(n_w, n_t)).astype(np.float32)
    spatial = np.array([1.0, -0.5, 0.8, -0.7, 0.4, -0.3], dtype=np.float32)

    # Causal response: EEG at time t reflects attended audio at t - 6 (delay = +6 samples).
    eeg = np.zeros((n_w, n_t, n_ch), dtype=np.float32)
    eeg[:, 6:, :] = att[:, :-6, None] * spatial[None, None, :]
    eeg += rng.normal(0.0, 0.02, size=eeg.shape).astype(np.float32)

    ridge = BackwardRidgeDecoder().fit(eeg, att)
    assert ridge.w is not None
    w_lags = ridge.w.reshape(len(ridge.lags), n_ch)
    lag_norms_ridge = np.linalg.norm(w_lags, axis=1)
    assert ridge.lags[int(np.argmax(lag_norms_ridge))] == 6

    trf = ForwardTRFDecoder().fit(eeg, att)
    assert trf.w is not None
    lag_norms_trf = np.linalg.norm(trf.w, axis=1)
    assert trf.lags[int(np.argmax(lag_norms_trf))] == 6


def test_classical_zero_eeg_slot0_tiebreak_and_per_subject_smoke(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_classical_baselines", str(ROOT / "scripts" / "25_run_classical_baselines.py")
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ds = _make_synthetic_tracking_dataset(n_train=16, n_test=8, n_time=128, seed=11)
    eeg_all = np.concatenate([ds["eeg_train"], ds["eeg_test"]], axis=0)
    env_all = np.concatenate([ds["env_train"], ds["env_test"]], axis=0)
    lbl_all = np.concatenate([ds["label_train"], ds["label_test"]], axis=0)
    n = eeg_all.shape[0]
    fake_data = {
        "eeg": eeg_all,
        "audio": [env_all[:, k, :][..., None] for k in range(4)],
        "att_idxs": lbl_all,
        "trial_ids": np.arange(n, dtype=np.int64),
        "trial_meta_ids": np.arange(n, dtype=np.int64),
        "trial_meta_subject": np.array([(i % 2) + 1 for i in range(n)], dtype=np.int64),
        "trial_meta_tid": np.array([f"eval_{i // 2 + 1:03d}" for i in range(n)], dtype=object),
        "selected_channels": ["FC5", "T7", "CP5", "FC6", "T8", "CP6"],
        "bad_channels_mask": np.zeros((n, 6), dtype=np.int64),
        "n_excluded_bad_trials": 0,
    }
    monkeypatch.setattr(mod, "build_eeg_subset_dataset", lambda **kwargs: fake_data)
    monkeypatch.setattr(
        mod,
        "make_candidate_bank",
        lambda data, **kwargs: {
            "A": np.stack([a[:, :, 0] for a in data["audio"]], axis=1),
            "pos": data["att_idxs"],
        },
    )
    monkeypatch.setattr(mod, "audio_only_probe", lambda bank, win_content, seed=42: {"accuracy": 0.25})
    monkeypatch.setattr(mod, "load_within_splits", lambda cache_dir=None: [{"fold": 0}])
    monkeypatch.setattr(
        mod,
        "get_official_split_windows",
        lambda data, f_info: (np.arange(16), np.arange(16, 24)),
    )
    monkeypatch.setattr(
        mod,
        "carve_inner_val_content",
        lambda data, tr_idx, val_frac=0.2, seed=42: (tr_idx[:12], tr_idx[12:]),
    )

    out_dir = tmp_path / "classical_per_subj"
    summary = mod.main(
        [
            "--method",
            "ridge",
            "--fit-mode",
            "per_subject",
            "--out-dir",
            str(out_dir),
            "--n-boot",
            "20",
        ]
    )
    res = summary["results"]["ridge"]
    assert res["zero_diagnostics"]["pred_dist"] == {"0": 8, "1": 0, "2": 0, "3": 0} or res["zero_diagnostics"]["pred_dist"] == {0: 8, 1: 0, 2: 0, 3: 0}
    assert res["zero_diagnostics"]["balanced_accuracy"] == pytest.approx(0.25, abs=1e-6)
    assert res["zero_acc"] == pytest.approx(res["folds"][0]["slot0_label_freq"], abs=1e-6)
    assert len(res["by_listener"]) == 2
