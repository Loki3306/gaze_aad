"""Unit test for Stage 2.4 fold aggregation."""

from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


def test_aggregate_fold_results():
    spec = spec_from_file_location(
        "bench_mod",
        Path(__file__).resolve().parents[1] / "scripts" / "12_run_official_benchmark.py",
    )
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)

    folds = {
        0: {"accuracy": 0.60, "null_mean": 0.25, "contribution": 0.35, "classification_metrics": {"macro_f1": 0.59}},
        1: {"accuracy": 0.64, "null_mean": 0.27, "contribution": 0.37, "classification_metrics": {"macro_f1": 0.63}},
    }
    agg = mod.aggregate_fold_results(folds)
    assert agg["n_folds"] == 2
    assert abs(agg["accuracy"]["mean"] - 0.62) < 1e-9
    assert abs(agg["accuracy"]["std"] - 0.02) < 1e-9
    assert abs(agg["macro_f1"]["mean"] - 0.61) < 1e-9
