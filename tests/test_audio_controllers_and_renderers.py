"""Tests for Controllers A/B/C, Topology A/B/C renderers and the product audio benchmark."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.deployment.audio_controller import (
    AudioControllerConfig,
    ConfidenceAwareAudioController,
    HeintzAudioController,
    HybridHeintzAudioController,
    db_to_linear,
    make_audio_controller,
)
from src.deployment.audio_renderer import (
    BeamformerRendererAdapter,
    CausalSourceSeparatorProtocol,
    MonoExtractionBoundary,
    RendererConfig,
    StreamMixerRenderer,
)

REPO = Path(__file__).resolve().parents[1]
MODES = ("A_conf", "B_heintz", "C_hybrid")


def _p(target: int, k: int, conf: float = 0.9) -> np.ndarray:
    p = np.full(k, (1.0 - conf) / max(k - 1, 1))
    p[target] = conf
    return p


def _ctrl(mode: str, **kw) -> ConfidenceAwareAudioController:
    return make_audio_controller(mode, AudioControllerConfig(n_candidates=4, **kw))


def test_factory_types_and_modes() -> None:
    assert type(_ctrl("A_conf")) is ConfidenceAwareAudioController
    assert isinstance(_ctrl("B_heintz"), HeintzAudioController)
    assert isinstance(_ctrl("C_hybrid"), HybridHeintzAudioController)
    assert _ctrl("B_heintz").controller_mode == "B_heintz"
    with pytest.raises(ValueError):
        make_audio_controller("nope")


@pytest.mark.parametrize("mode", MODES)
def test_dynamic_kt_arrival_departure(mode: str) -> None:
    ctrl = _ctrl(mode)
    schedule = (
        [["a", "b"]] * 3
        + [["a", "b", "c"]] * 3
        + [["a", "b", "c", "d"]] * 3
        + [["a", "c"]] * 3  # b, d depart
        + [["a"]] * 2
    )
    prev = None
    for sids in schedule:
        out = ctrl.update_attention(_p(0, len(sids)), delta_t=1.0, source_ids=sids)
        assert np.all(np.isfinite(out["target_gains_lin"]))
        assert np.isfinite(out["target_gain_db"]) and np.isfinite(out["competitor_gain_db"])
        assert set(ctrl.ema_by_id) == set(sids)
        assert set(ctrl.target_gains_by_id) == set(sids)
        assert set(ctrl.current_gains_by_id) == set(sids)
        assert ctrl.active_source_id is None or ctrl.active_source_id in sids
        assert out["controller_mode"] == mode
        cur = dict(zip(sids, out["target_gains_lin"]))
        if prev is not None and mode != "A_conf":
            # B/C: bounded step in dB per update => smooth transitions
            for s in set(cur) & set(prev):
                assert abs(20 * np.log10(cur[s] / prev[s])) <= 10.0 / 1.0
        prev = cur
    assert ctrl.active_source_id is None  # K_t == 1 -> neutral


@pytest.mark.parametrize("mode", MODES)
def test_active_source_cleared_when_it_disappears(mode: str) -> None:
    ctrl = _ctrl(mode, hysteresis_updates=1, tau_sec=0.01)
    sids = ["a", "b", "c", "d"]
    for _ in range(6):
        ctrl.update_attention(_p(1, 4, 0.94), delta_t=1.0, source_ids=sids)
    assert ctrl.active_source_id == "b"
    # b disappears and the posterior is near-uniform: it must not remain active
    out = ctrl.update_attention(np.full(3, 1 / 3), delta_t=1.0, source_ids=["a", "c", "d"])
    assert ctrl.active_source_id != "b"
    assert out["active_source_id"] != "b"
    assert "b" not in ctrl.ema_by_id and "b" not in ctrl.current_gains_by_id
    assert "b" not in ctrl.target_gains_by_id


def test_pending_id_purged() -> None:
    ctrl = _ctrl("A_conf", hysteresis_updates=3, tau_sec=0.01)
    ctrl.update_attention(_p(2, 4), delta_t=1.0, source_ids=["a", "b", "c", "d"])
    assert ctrl._pending_source_id == "c"
    ctrl.update_attention(np.full(3, 1 / 3), delta_t=1.0, source_ids=["a", "b", "d"])
    assert ctrl._pending_source_id != "c"


def test_heintz_rule_and_bounds() -> None:
    ctrl = _ctrl("B_heintz", heintz_horizon_sec=2.0)  # N_step = 2 at dt=1
    p = np.array([0.7, 0.1, 0.1, 0.1])
    ctrl.update_attention(p, delta_t=1.0, source_ids=list(range(4)))
    # delta_0 = (0.7-0.25)/2 ; dG = 10 * delta
    assert ctrl.gain_db_by_id[0] == pytest.approx(10.0 * 0.45 / 2.0, abs=1e-9)
    assert ctrl.gain_db_by_id[1] == pytest.approx(10.0 * (-0.15) / 2.0, abs=1e-9)
    for _ in range(200):
        ctrl.update_attention(p, delta_t=1.0, source_ids=list(range(4)))
    assert max(ctrl.gain_db_by_id.values()) == pytest.approx(4.0)
    assert min(ctrl.gain_db_by_id.values()) == pytest.approx(-6.0)
    assert "engineering adaptation" in HeintzAudioController.__doc__.lower()


def test_hybrid_decays_under_low_certainty_and_drives_less() -> None:
    b, c = _ctrl("B_heintz"), _ctrl("C_hybrid")
    p = np.array([0.4, 0.2, 0.2, 0.2])  # low certainty
    for ctrl in (b, c):
        ctrl.update_attention(p, delta_t=1.0, source_ids=list(range(4)))
    assert abs(c.gain_db_by_id[0]) < abs(b.gain_db_by_id[0])
    # sustained uniform input pulls C back to 0 dB
    for _ in range(300):
        c.update_attention(np.full(4, 0.25), delta_t=1.0, source_ids=list(range(4)))
    assert all(abs(g) < 1e-6 for g in c.gain_db_by_id.values())


@pytest.mark.parametrize("mode", MODES)
def test_temperature_scaling(mode: str) -> None:
    logits = np.array([2.0, 0.0, 0.0, 0.0])
    hot = _ctrl(mode, temperature=5.0, tau_sec=1e-3)
    cold = _ctrl(mode, temperature=1.0, tau_sec=1e-3)
    hot_out = hot.update_attention(logits=logits, delta_t=1.0)
    cold_out = cold.update_attention(logits=logits, delta_t=1.0)
    assert hot_out["ema_probs"][0] < cold_out["ema_probs"][0]
    # probs path also honours T and equals logits path: softmax(log p / T)
    p = np.exp(logits) / np.exp(logits).sum()
    hot2 = _ctrl(mode, temperature=5.0, tau_sec=1e-3)
    out2 = hot2.update_attention(p, delta_t=1.0)
    assert np.allclose(out2["ema_probs"], hot_out["ema_probs"], atol=1e-6)


def test_controller_a_unchanged_default_behaviour() -> None:
    ctrl = _ctrl("A_conf", tau_sec=0.01)
    out = ctrl.update_attention(np.array([0.02, 0.94, 0.02, 0.02]), delta_t=1.0)
    assert ctrl.active_source_id == 1
    assert out["target_gain_db"] == pytest.approx(4.0)
    assert out["competitor_gain_db"] == pytest.approx(-6.0)


def test_controller_mix_not_scaled_by_row_count() -> None:
    ctrl = _ctrl("A_conf")
    one = ctrl.process_audio_frame(np.full((1, 64), 0.4), source_ids=["a"])
    ctrl2 = _ctrl("A_conf")
    two = ctrl2.process_audio_frame(np.vstack([np.full((1, 64), 0.4), np.zeros((1, 64))]), source_ids=["a", "b"])
    assert np.allclose(one, two)


# ---------------- Topology A ----------------
def _speech_like(n: int, seed: int, rms: float = 0.1) -> np.ndarray:
    x = np.random.default_rng(seed).normal(size=n)
    return x * rms / np.sqrt(np.mean(x ** 2))


def test_topology_a_headroom_and_no_clipping() -> None:
    fs, n = 16000, 320
    rend = StreamMixerRenderer(RendererConfig(sample_rate_hz=fs))
    streams = {f"s{i}": _speech_like(fs * 3, i) for i in range(4)}
    gains = {f"s{i}": float(db_to_linear(4.0 if i == 0 else -6.0)) for i in range(4)}
    for s in range(0, fs * 3, n):
        out = rend.render({k: v[s:s + n] for k, v in streams.items()}, gains)
        assert out.dtype == np.float32 and np.all(np.isfinite(out))
    tel = rend.get_telemetry()
    assert tel["clipping_rate"] < 1e-3
    assert tel["max_output_peak"] <= 0.95
    # extreme input is still bounded by the limiter
    loud = {f"s{i}": np.full(n, 9.0) for i in range(4)}
    assert np.max(np.abs(rend.render(loud, {k: 1.0 for k in loud}))) <= 0.95 + 1e-9
    assert StreamMixerRenderer(RendererConfig(safety_peak=1.5)).peak_limit == 0.95


def test_topology_a_no_level_jump_on_arrival_and_purge() -> None:
    fs, n = 16000, 320
    rend = StreamMixerRenderer(RendererConfig(sample_rate_hz=fs, gain_ramp_sec=0.05))
    base = {"a": _speech_like(n * 40, 1), "b": _speech_like(n * 40, 2)}
    gains = {"a": 1.0, "b": 1.0, "c": 1.0}
    outs = []
    for i in range(40):
        fr = {k: v[i * n:(i + 1) * n] for k, v in base.items()}
        if i >= 20:
            fr["c"] = _speech_like(n, 100 + i)
        outs.append(rend.render(fr, gains))
    # source "c" fades in: first frame after arrival is no louder than a "full" mix
    rms = [float(np.sqrt(np.mean(o.astype(np.float64) ** 2))) for o in outs]
    assert rms[20] < 2.0 * np.mean(rms[10:20])
    assert "c" in rend.current_gains_by_id
    rend.render({k: v[:n] for k, v in base.items()}, gains)
    assert "c" not in rend.current_gains_by_id  # stale purged
    with pytest.raises(ValueError):
        rend.render({}, {})


def test_controller_plus_renderer_end_to_end_dynamic() -> None:
    n = 320
    ctrl = _ctrl("C_hybrid")
    rend = StreamMixerRenderer()
    for hop in range(10):
        sids = ["a", "b", "c"] if hop < 5 else ["a", "c"]
        ctrl.update_attention(_p(0, len(sids)), delta_t=1.0, source_ids=sids)
        for _ in range(5):
            y = rend.render({s: _speech_like(n, hop) for s in sids}, ctrl.target_gains_by_id)
            assert np.all(np.isfinite(y))
    assert rend.get_telemetry()["max_output_peak"] <= 0.95


# ---------------- Topology B / C ----------------
class _FakeBF:
    def beamform(self, x_mic, cand_dir_head, target_gains_lin):
        return x_mic[0]


def test_topology_b_contract() -> None:
    x = np.random.default_rng(0).normal(size=(4, 160)) * 0.1
    dirs = {"a": np.array([1.0, 0, 0]), "b": np.array([0, 1.0, 0])}
    pi = {"a": 0.9, "b": 0.1}
    adapter = BeamformerRendererAdapter(_FakeBF())
    y = adapter.render(x, dirs, pi, {"a": 1.0, "b": 0.5}, doa_conf=0.8)
    assert adapter.last_mode == "beamform" and y.shape == (160,)
    adapter.render(x, dirs, pi, {}, doa_conf=0.0)
    assert adapter.last_mode == "bypass"
    adapter.render(x, dirs, {"a": 0.5, "b": 0.5}, {}, doa_conf=1.0)
    assert adapter.last_mode == "bypass"
    assert BeamformerRendererAdapter(None).render(x, dirs, pi, {}) .shape == (160,)
    with pytest.raises(ValueError):
        adapter.render(x[0], dirs, pi, {})
    assert np.max(np.abs(y)) <= 0.95


class _FakeSep:
    def process_frame(self, x_mono):
        return {"s0": 0.5 * x_mono, "s1": 0.5 * x_mono}


class _BadSep:
    def process_frame(self, x_mono):
        return {"s0": x_mono[:-1]}


def test_topology_c_boundary() -> None:
    x = np.random.default_rng(1).normal(size=160) * 0.1
    assert isinstance(_FakeSep(), CausalSourceSeparatorProtocol)
    none = MonoExtractionBoundary(None)
    assert not none.available
    with pytest.raises(NotImplementedError):
        none.render(x, {})
    b = MonoExtractionBoundary(_FakeSep())
    assert b.available and set(b.separate(x)) == {"s0", "s1"}
    assert b.render(x, {"s0": 1.0, "s1": 1.0}).shape == (160,)
    with pytest.raises(ValueError):
        MonoExtractionBoundary(_BadSep()).separate(x)


# ---------------- Benchmark script ----------------
def test_benchmark_synthetic_smoke(tmp_path: Path) -> None:
    script = REPO / "scripts" / "63_product_audio_benchmark.py"
    res = subprocess.run(
        [sys.executable, str(script), "--synthetic-smoke", "--out-dir", str(tmp_path), "--n-hops", "6"],
        capture_output=True, text=True, cwd=str(REPO), timeout=300,
    )
    assert res.returncode == 0, res.stderr[-2000:]
    d = json.loads((tmp_path / "product_audio_benchmark_summary.json").read_text(encoding="utf-8"))
    assert "SYNTHETIC" in d["data_source"] and "NOT" in d["data_source"]
    assert set(d["controllers"]) == set(MODES)
    assert set(d["episodes"]) == {"static_k4", "arrival", "removal", "switch"}
    for ep in d["episodes"].values():
        for kind in ("oracle", "noisy_model"):
            for mode in MODES:
                m = ep[kind][mode]
                assert m["finite_output"] and m["no_stale_ids"]
                assert m["max_output_peak"] <= 0.95 and m["clipping_rate"] < 1e-3
    # oracle selection should improve over unity mix for A under oracle probabilities
    assert d["episodes"]["static_k4"]["oracle"]["A_conf"]["si_sdr_gain_db"] > 0.0


def test_benchmark_real_mode_requires_input(tmp_path: Path) -> None:
    script = REPO / "scripts" / "63_product_audio_benchmark.py"
    res = subprocess.run(
        [sys.executable, str(script), "--out-dir", str(tmp_path)],
        capture_output=True, text=True, cwd=str(REPO), timeout=120,
    )
    assert res.returncode != 0  # no silent fallback to synthetic data


def test_benchmark_real_loader_with_flac(tmp_path: Path) -> None:
    sf = pytest.importorskip("soundfile")
    spec = importlib.util.spec_from_file_location("bench63", REPO / "scripts" / "63_product_audio_benchmark.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    paths = []
    for i in range(4):
        p = tmp_path / f"spk{i}.flac"
        sf.write(str(p), _speech_like(16000 * 8, i, 0.05), 16000)
        paths.append(p)
    streams = mod.load_real_streams(paths, 16000 * 4, offset_sec=1.0)
    assert streams.shape == (4, 64000)
    out = mod.run_dynamic_benchmark(streams, n_hops=4)
    assert out["arrival"]["oracle"]["B_heintz"]["finite_output"]
