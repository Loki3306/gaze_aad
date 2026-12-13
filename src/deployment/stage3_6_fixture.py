"""Deterministic synthetic Stage 3.6 freeze bundle & raw multimodal trial fixture generator.

Used ONLY by local unit/integration tests (`tests/test_stage3_6_raw_streaming_runtime.py`) and
`scripts/55_stage3_6_raw_realtime_system_benchmark.py --synthetic-smoke` when offline without
the gated Hugging Face MAESTRO dataset. Never used in real MAESTRO benchmark runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.data.imu_sequence_builder import build_trial_causal_imu_sequences
from src.deployment.causal_dsp import apply_causal_window_candidate_transforms
from src.deployment.h1b_runtime import FROZEN_H1B_CHANNELS, FROZEN_H1B_CONFIG
from src.deployment.imu_streaming_preprocessor import FAST_V2_CHANNELS, SLOW_V2_CHANNELS
from src.deployment.stage3_6_streaming_runtime import (
    EXPECTED_H1B_SEEDS,
    EXPECTED_JOINT_SEEDS,
    apply_stage3_6_factorized_fusion,
    compute_world_yaw_batch,
    reconstruct_or_load_non_neural_artifacts,
    sha256_bytes,
    sha256_file,
)
from src.deployment.streaming_runtime import ModeBStreamingRuntime, QueuedWindowWorkItem
from src.deployment.streaming_simulator import build_trial_packet_schedule
from src.models.eeg_spatial_net import BilateralSpatialEEGNet
from src.models.imu_dual_path_tcn import DualPathCausalIMUTCN
from src.models.joint_cross_modal_aad import JointTemporalCrossModalNet
from src.models.ref_c_aad import RefCAADModel
from src.preprocessing.audio_preprocessing import AUDIO_FS_RAW, N_SPEAKERS
from src.preprocessing.eeg_preprocessing import EEG_FS_RAW
from src.preprocessing.imu_preprocessing import clean_imu_dataframe
from src.synchronization.timing_parser import parse_timing_json


class _StubCollector:
    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.live_fold = 0
        self.items: list[QueuedWindowWorkItem] = []

    def reset_session_aggregator(self, session_id: str) -> None:
        _ = session_id

    def enqueue(self, item: QueuedWindowWorkItem) -> bool:
        self.items.append(item)
        return True


def make_synthetic_raw_multimodal_trial(
    *,
    sid: str = "S01",
    tid: str = "eval_001",
    attended_speaker: int = 0,
    seed: int = 101,
    duration_sec: float = 30.0,
    include_imu: bool = True,
    inject_tobii_nan_rows: bool = True,
) -> dict[str, Any]:
    """Generate realistic raw 32-ch 500 Hz EEG, 4x 16 kHz audio, timing JSON, and ~120.61 Hz Tobii IMU."""
    rng = np.random.default_rng(int(seed))
    anchor_unix = 1_700_000_100.0
    eeg_start_unix = anchor_unix - 1.0
    tobii_start_unix = anchor_unix - 1.0

    # 32-channel 500 Hz raw EEG covering [-1.0, duration_sec + 0.5] s
    extra_ch = [f"CH{i:02d}" for i in range(26)]
    ch_names = list(FROZEN_H1B_CHANNELS) + extra_ch
    n_eeg = int(round((duration_sec + 1.5) * EEG_FS_RAW))
    t_sec = np.arange(n_eeg, dtype=np.float64) / float(EEG_FS_RAW)
    eeg_raw = (rng.standard_normal((n_eeg, len(ch_names))) * 12.0).astype(np.float64)
    # Add low-frequency physiological-scale oscillations differentiated by hemisphere
    hemi_sign = -1.0 if attended_speaker in (0, 1) else 1.0
    alpha_wave = np.sin(2.0 * np.pi * 10.0 * t_sec)[:, None]
    eeg_raw[:, 0:3] += (2.5 * hemi_sign) * alpha_wave
    eeg_raw[:, 3:6] -= (2.5 * hemi_sign) * alpha_wave

    # 4x 16 kHz candidate speech-like modulated waveforms
    n_aud = int(round((duration_sec + 1.0) * AUDIO_FS_RAW))
    t_aud = np.arange(n_aud, dtype=np.float64) / float(AUDIO_FS_RAW)
    audio_files: dict[int, dict[str, Any]] = {}
    for spk_n in range(1, N_SPEAKERS + 1):
        carrier = rng.standard_normal(n_aud) * 0.08
        env = 0.5 + 0.45 * np.sin(2.0 * np.pi * (2.0 + 0.7 * spk_n) * t_aud + spk_n)
        wav = (carrier * env).astype(np.float32)
        audio_files[spk_n] = {"waveform": wav, "sample_rate": AUDIO_FS_RAW}

    raw_timing = {
        "trial_id": tid,
        "subject_id": sid,
        "align": {
            "anchor_unix": anchor_unix,
            "end_unix": anchor_unix + duration_sec,
            "overlap_sec": duration_sec,
        },
        "eeg": {
            "first_sample_unix": eeg_start_unix,
            "t0_internal_sec": 0.0,
            "sample_rate": EEG_FS_RAW,
        },
        "audio": {
            "t0_unix": anchor_unix,
            "devices": [
                {"device_id_raw": raw_id, "playback_start_unix": anchor_unix}
                for raw_id in (6, 5, 3, 4)
            ],
        },
        "tobii": {
            "recording_start_unix": tobii_start_unix,
            "gaze_t_first": 0.006,
            "imu_t_first": 0.006,
        },
    }
    timing = parse_timing_json(raw_timing)

    imu_df: pd.DataFrame | None = None
    if include_imu:
        dt_imu = 1.0 / 120.612
        t_imu = np.arange(0.006, duration_sec + 1.2, dt_imu, dtype=np.float64)
        n_i = len(t_imu)
        t_rel = (tobii_start_unix + t_imu) - anchor_unix

        # Quiet pre-anchor warmup (||g|| <= 3 deg/s with realistic +1.8 deg/s DC bias), then head orienting turn
        az_target = [-67.5, -22.5, 22.5, 67.5][attended_speaker]
        turn_profile = np.where(
            (t_rel >= 0.4) & (t_rel <= 2.4),
            (az_target / 2.0) * np.sin(np.pi * np.clip((t_rel - 0.4) / 2.0, 0.0, 1.0)),
            0.0,
        )
        gx = 0.25 + rng.normal(0.0, 0.15, size=n_i)
        gy = 1.80 + turn_profile + rng.normal(0.0, 0.20, size=n_i)
        gz = -0.35 + rng.normal(0.0, 0.15, size=n_i)

        ax = 0.15 + rng.normal(0.0, 0.04, size=n_i)
        ay = 9.79 + rng.normal(0.0, 0.04, size=n_i)
        az = -1.10 + rng.normal(0.0, 0.04, size=n_i)

        df_clean = pd.DataFrame({"t": t_imu, "ax": ax, "ay": ay, "az": az, "gx": gx, "gy": gy, "gz": gz})
        if inject_tobii_nan_rows:
            # Inject ~7% interleaved Tobii all-NaN placeholder rows with slightly shifted timestamps
            nan_idx = np.arange(15, n_i, 14)
            nan_df = pd.DataFrame({
                "t": np.maximum(0.001, t_imu[nan_idx] - 0.35),
                "ax": np.nan,
                "ay": np.nan,
                "az": np.nan,
                "gx": np.nan,
                "gy": np.nan,
                "gz": np.nan,
            })
            imu_df = pd.concat([df_clean, nan_df], ignore_index=True)
        else:
            imu_df = df_clean

    return {
        "sid": sid,
        "tid": tid,
        "attended_speaker": int(attended_speaker),
        "eeg_raw": eeg_raw,
        "ch_names": ch_names,
        "t_sec": t_sec,
        "audio_files": audio_files,
        "timing": timing,
        "raw_timing": raw_timing,
        "imu_raw_df": imu_df,
    }


def build_synthetic_stage3_6_freeze_fixture(
    root_dir: str | Path,
    *,
    n_contents: int = 20,
    n_subjects: int = 1,
    h1b_seeds: tuple[int, ...] = EXPECTED_H1B_SEEDS,
    joint_seeds: tuple[int, ...] = EXPECTED_JOINT_SEEDS,
) -> dict[str, Any]:
    """Create a complete, SHA-256-verified synthetic Stage 3.6 freeze directory & reference OOF archive."""
    rdir = Path(root_dir)
    fdir = rdir / "stage3_6_freeze"
    fdir.mkdir(parents=True, exist_ok=True)

    audio_layout = {
        "speakers": [
            {"speaker": 1, "azimuth_deg": -67.5, "attendable": True, "device": 1},
            {"speaker": 2, "azimuth_deg": -22.5, "attendable": True, "device": 2},
            {"speaker": 3, "azimuth_deg": 22.5, "attendable": True, "device": 3},
            {"speaker": 4, "azimuth_deg": 67.5, "attendable": True, "device": 4},
        ]
    }
    layout_bytes = json.dumps(audio_layout, indent=2).encode("utf-8")
    (fdir / "pinned_audio_layout.json").write_bytes(layout_bytes)
    layout_sha = sha256_bytes(layout_bytes)

    # Generate raw trials (include 1 missing-IMU trial to exercise exact-zero fallback!)
    contents = [f"eval_{i + 1:03d}" for i in range(n_contents)]
    raw_trials: list[dict[str, Any]] = []
    eeg_ws, aud_ws, mod_eq_ws, qm_ws = [], [], [], []
    slow_ws, fast_ws, has_imu_l = [], [], []
    y_l, subj_l, tid_num_l, ctid_l, wpos_l = [], [], [], [], []

    collector = _StubCollector()
    rt_b = ModeBStreamingRuntime(collector, ch_names=list(FROZEN_H1B_CHANNELS) + [f"CH{i:02d}" for i in range(26)])  # type: ignore[arg-type]

    t_num = 0
    for s_idx in range(1, n_subjects + 1):
        sid = f"S{s_idx:02d}"
        for c_i, cid in enumerate(contents):
            att_spk = c_i % 4
            inc_imu = not (s_idx == n_subjects and c_i == n_contents - 1)
            tr = make_synthetic_raw_multimodal_trial(
                sid=sid,
                tid=cid,
                attended_speaker=att_spk,
                seed=1000 * s_idx + c_i,
                include_imu=inc_imu,
            )
            tr["trial_id_num"] = t_num
            tr["base_gidx"] = t_num * 5
            raw_trials.append(tr)

            # Build reference `causal_b2` windows
            collector.items.clear()
            pkts = build_trial_packet_schedule(
                eeg_raw=tr["eeg_raw"],
                t_sec=tr["t_sec"],
                audio_files=tr["audio_files"],
                audio_layout=audio_layout,
                timing=tr["timing"],
                eeg_chunk_ms=500.0,
                audio_chunk_ms=500.0,
                pre_anchor_warmup_sec=0.5,
                align_mode="legacy",
            )
            rt_b.start_session(
                session_id=f"{sid}_{cid}",
                anchor_unix=tr["timing"].anchor_unix,
                fold=0,
                base_global_window_index=t_num * 5,
            )
            for p in pkts:
                if p.kind == "eeg":
                    rt_b.push_eeg_chunk(p.samples, p.start_unix)
                elif p.kind == "audio_sync":
                    rt_b.push_synchronized_audio_chunks(p.samples, p.start_unix)
                else:
                    rt_b.push_audio_chunk(p.stream_idx, p.samples, p.start_unix)

            for wp, it in enumerate(collector.items):
                eeg_ws.append(it.eeg_window_tc)
                aud_ws.append(it.audio_windows_ktm)
                from src.preprocessing.multiband_audio import equalize_modulation_4_8_hz
                aeq = equalize_modulation_4_8_hz(it.audio_windows_ktm[None, ...], fs=64.0)[0]
                _, aqm = apply_causal_window_candidate_transforms(it.audio_windows_ktm, it.perm_slot_to_spk)
                mod_eq_ws.append(aeq)
                qm_ws.append(aqm)
                y_l.append(att_spk)
                subj_l.append(s_idx)
                tid_num_l.append(t_num)
                ctid_l.append(cid)
                wpos_l.append(wp)

            if tr["imu_raw_df"] is not None:
                cln = clean_imu_dataframe(tr["imu_raw_df"])
                cln["has_imu"] = cln["n_clean"] >= 10
            else:
                cln = {"has_imu": False}
            iseq = build_trial_causal_imu_sequences(cln, tr["timing"])
            for wp in range(5):
                slow_ws.append(iseq["slow_w"][wp])
                fast_ws.append(iseq["fast_w"][wp])
                has_imu_l.append(bool(iseq["has_imu"][wp]))
            t_num += 1

    eeg_all = np.stack(eeg_ws, axis=0).astype(np.float32)
    aud_all = np.stack(aud_ws, axis=0).astype(np.float32)
    meq_all = np.stack(mod_eq_ws, axis=0).astype(np.float32)
    qm_all = np.stack(qm_ws, axis=0).astype(np.float32)
    slow_all = np.stack(slow_ws, axis=0).astype(np.float32)
    fast_all = np.stack(fast_ws, axis=0).astype(np.float32)
    has_imu = np.array(has_imu_l, dtype=bool)
    y_all = np.array(y_l, dtype=np.int64)
    subj_all = np.array(subj_l, dtype=np.int64)
    tid_all = np.array(tid_num_l, dtype=np.int64)
    ctid_all = np.array(ctid_l, dtype=str)
    wpos_all = np.array(wpos_l, dtype=np.int64)
    n_win = len(y_all)

    sv2, fv2 = compute_world_yaw_batch(slow_all, fast_all, has_imu, tid_all, wpos_all)

    # Partition `n_contents` (must be >=20, multiple of 4 & 5) so every split in every fold has all 4 speaker classes
    if n_contents < 20:
        raise ValueError(f"Synthetic Stage 3.6 fixture requires n_contents >= 20 for 4-way 4-class splits, got {n_contents}")
    n_folds = 5
    # Group contents by speaker class (c_i % 4) so train/iv/cal/te are stratified across all 4 speakers!
    by_cls = {spk: [contents[i] for i in range(n_contents) if (i % 4) == spk] for spk in range(4)}
    manifest_folds = []
    for fnum in range(n_folds):
        te_c = sorted([by_cls[spk][fnum % len(by_cls[spk])] for spk in range(4)])
        rem_by_cls = {spk: [c for c in by_cls[spk] if c not in te_c] for spk in range(4)}
        cal_c = sorted([rem_by_cls[spk][0] for spk in range(4)])
        iv_c = sorted([rem_by_cls[spk][1] for spk in range(4)])
        tr_c = sorted([c for spk in range(4) for c in rem_by_cls[spk][2:]])

        tr_g = np.where(np.isin(ctid_all, tr_c))[0]
        iv_g = np.where(np.isin(ctid_all, iv_c))[0]
        cal_g = np.where(np.isin(ctid_all, cal_c))[0]
        te_g = np.where(np.isin(ctid_all, te_c))[0]
        perms = [np.random.default_rng(9000 + fnum * 100 + p).permutation(len(te_g)).tolist() for p in range(20)]
        manifest_folds.append({
            "fold": fnum,
            "n_contents": {"train": len(tr_c), "inner_val": len(iv_c), "calibration": len(cal_c), "outer_test": len(te_c)},
            "n_windows": {"train": len(tr_g), "inner_val": len(iv_g), "calibration": len(cal_g), "outer_test": len(te_g)},
            "train_contents": tr_c,
            "inner_val_contents": iv_c,
            "calibration_contents": cal_c,
            "outer_test_contents": te_c,
            "train_gidx": tr_g.tolist(),
            "inner_val_gidx": iv_g.tolist(),
            "calibration_gidx": cal_g.tolist(),
            "outer_test_gidx": te_g.tolist(),
            "outer_test_perms": perms,
        })

    manifest = {
        "protocol": "Stage3_6_Uniform_52_12_16_20_Content_Disjoint_SyntheticFixture",
        "pinned_revision": "synthetic_fixture",
        "base_seed": 42,
        "n_total_windows": n_win,
        "n_total_contents": n_contents,
        "n_perm": 20,
        "folds": manifest_folds,
    }
    m_bytes = json.dumps(manifest, indent=2).encode("utf-8")
    (fdir / "split_manifest_52_12_16_20.json").write_bytes(m_bytes)
    manifest_sha = sha256_bytes(m_bytes)

    # Save deterministic frozen checkpoints + fusion weights
    ckpt_hashes: dict[str, Any] = {"h1b": {}, "joint": {}}
    fold_fusion_weights: dict[str, Any] = {}
    for hs in h1b_seeds:
        ckpt_hashes["h1b"][str(hs)] = {}
        d_h = fdir / "checkpoints" / f"h1b_s{hs}"
        d_h.mkdir(parents=True, exist_ok=True)
        for fnum in range(n_folds):
            torch.manual_seed(int(hs) + fnum * 17)
            m_h = RefCAADModel(
                n_eeg_ch=FROZEN_H1B_CONFIG["n_eeg_ch"],
                norm_mode=FROZEN_H1B_CONFIG["norm_mode"],
                eeg_backbone=FROZEN_H1B_CONFIG["eeg_backbone"],
                n_segments=FROZEN_H1B_CONFIG["n_segments"],
                audio_n_bands=FROZEN_H1B_CONFIG["n_audio_bands"],
            )
            cp = d_h / f"fold_{fnum:02d}.pt"
            torch.save(m_h.state_dict(), cp)
            ckpt_hashes["h1b"][str(hs)][f"fold_{fnum:02d}"] = sha256_file(cp)

    for js in joint_seeds:
        ckpt_hashes["joint"][str(js)] = {}
        d_j = fdir / "checkpoints" / f"joint_s{js}"
        d_j.mkdir(parents=True, exist_ok=True)
        for fnum in range(n_folds):
            torch.manual_seed(int(js) + fnum * 31)
            m_e = BilateralSpatialEEGNet(hemi_dim=12, dropout=0.30)
            m_i = DualPathCausalIMUTCN(
                slow_in_ch=len(SLOW_V2_CHANNELS), fast_in_ch=len(FAST_V2_CHANNELS), path_dim=16, embed_dim=16, dropout=0.30
            )
            m_j = JointTemporalCrossModalNet(
                slow_in_ch=len(SLOW_V2_CHANNELS),
                fast_in_ch=len(FAST_V2_CHANNELS),
                eeg_hemi_dim=12,
                imu_path_dim=16,
                token_dim=24,
                dropout=0.30,
            )
            for tag, mod in (("bieeg", m_e), ("m1v2", m_i), ("warmjoint", m_j)):
                cp = d_j / f"{tag}_fold_{fnum:02d}.pt"
                torch.save(mod.state_dict(), cp)
                ckpt_hashes["joint"][str(js)][f"{tag}_fold_{fnum:02d}"] = sha256_file(cp)

    for fnum in range(n_folds):
        fold_fusion_weights[str(fnum)] = {
            "tau_h1b": 1.15,
            "tau_wj": 0.95,
            "w_h1b_wj": [1.05, 0.75],
            "wh_af": [0.45, 0.25, 0.25, 0.15],
            "we_af": [0.40, 0.20, 0.30, 0.15],
            "w4_af": [0.55, 0.20, 0.25, 0.15, 0.30],
            "wh_ab": [0.40, 0.35, 0.20, 0.20, 0.10],
            "we_ab": [0.45, 0.30, 0.15, 0.25, 0.10],
            "w4_ab": [0.95, 0.45, 0.15, 0.20, 0.10, 0.35],
        }

    summary = {
        "protocol": manifest["protocol"],
        "split_manifest_sha256": manifest_sha,
        "pinned_audio_layout": {"sha256": layout_sha},
        "h1b_seeds": list(h1b_seeds),
        "joint_seeds": list(joint_seeds),
        "fold_fusion_weights": fold_fusion_weights,
        "checkpoint_sha256": ckpt_hashes,
    }
    (fdir / "stage3_6_confirmatory_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Reconstruct `train_52` (here train split) non-neural artifacts and compute exact reference OOF predictions!
    nn_arts, _ = reconstruct_or_load_non_neural_artifacts(
        freeze_dir=fdir,
        manifest=manifest,
        summary=summary,
        eeg_all_for_train52=eeg_all,
        y_all_for_train52=y_all,
        sv2_for_train52=sv2,
        fv2_for_train52=fv2,
        has_imu_for_train52=has_imu,
    )

    # Compute exact batch OOF reference `stage3_6_oof_predictions.npz`
    from src.deployment.stage3_6_streaming_runtime import load_stage3_6_deployment_bundle

    bundle = load_stage3_6_deployment_bundle(fdir, device="cpu", fold_policy="oof_fold_lookup")
    h1b_oof = np.zeros((n_win, 4), dtype=np.float64)
    wj_oof = np.zeros((n_win, 4), dtype=np.float64)
    be_oof = np.zeros((n_win, 4), dtype=np.float64)
    mi_oof = np.zeros((n_win, 4), dtype=np.float64)
    ri_oof = np.zeros((n_win, 4), dtype=np.float64)
    p_h1b = np.zeros((n_win, 4), dtype=np.float64)
    p_wj = np.zeros((n_win, 4), dtype=np.float64)
    p_af = np.zeros((n_win, 4), dtype=np.float64)
    p_hw = np.zeros((n_win, 4), dtype=np.float64)
    p_full = np.zeros((n_win, 4), dtype=np.float64)

    with torch.inference_mode():
        for mf in manifest_folds:
            fnum = int(mf["fold"])
            te_idx = np.asarray(mf["outer_test_gidx"], dtype=np.int64)
            fb = bundle.folds[fnum]
            nna = nn_arts[fnum]

            perms = np.stack([np.random.default_rng(int(g)).permutation(4) for g in te_idx], axis=0).astype(np.int64)
            cands = np.take_along_axis(qm_all[te_idx], perms[:, :, None, None], axis=1)
            et = torch.from_numpy(eeg_all[te_idx])
            ct = [torch.from_numpy(cands[:, k]) for k in range(4)]
            pt = torch.from_numpy(perms)

            h_acc = np.zeros((len(te_idx), 4), dtype=np.float64)
            for hs in h1b_seeds:
                sl = fb.h1b_models[hs](eeg=et, audio=ct, spk_of_slot=pt)["logits"].numpy().astype(np.float64)
                can = np.empty_like(sl)
                can[np.arange(len(te_idx))[:, None], perms] = sl
                h_acc += can / len(h1b_seeds)

            st = torch.from_numpy((sv2[te_idx] / nna.imu_slow_scales[None, None, :]).astype(np.float32))
            ft = torch.from_numpy((fv2[te_idx] / nna.imu_fast_scales[None, None, :]).astype(np.float32))
            ht = torch.from_numpy(has_imu[te_idx].astype(np.float32))

            nj = float(len(joint_seeds))
            be_d = {"spk": np.zeros((len(te_idx), 4)), "hemi": np.zeros((len(te_idx), 2)), "ecc": np.zeros((len(te_idx), 2))}
            mi_d = {"spk": np.zeros((len(te_idx), 4)), "hemi": np.zeros((len(te_idx), 2)), "ecc": np.zeros((len(te_idx), 2))}
            wj_d = {"joint": np.zeros((len(te_idx), 4)), "hemi": np.zeros((len(te_idx), 2)), "ecc": np.zeros((len(te_idx), 2))}
            for js in joint_seeds:
                oe = fb.bieeg_models[js](et)
                oi = fb.m1v2_models[js](st, ft, has_imu=ht)
                oj = fb.warmjoint_models[js](et, st, ft, has_imu=ht)
                for k_o, k_m in (("spk", "logits_spk"), ("hemi", "logits_hemi"), ("ecc", "logits_ecc")):
                    be_d[k_o] += oe[k_m].numpy().astype(np.float64) / nj
                    mi_d[k_o] += oi[k_m].numpy().astype(np.float64) / nj
                for k_o, k_m in (("joint", "logits_joint"), ("hemi", "logits_hemi"), ("ecc", "logits_ecc")):
                    wj_d[k_o] += oj[k_m].numpy().astype(np.float64) / nj

            ri_d = nna.predict_richeeg96(eeg_all[te_idx])
            fus = apply_stage3_6_factorized_fusion(
                h1b_logits=h_acc,
                warmjoint_out=wj_d,
                bieeg_out=be_d,
                m1v2_out=mi_d,
                richeeg96_out=ri_d,
                fusion_weights=nna.fusion_weights,
            )

            h1b_oof[te_idx] = h_acc
            wj_oof[te_idx] = wj_d["joint"]
            be_oof[te_idx] = be_d["spk"]
            mi_oof[te_idx] = mi_d["spk"]
            ri_oof[te_idx] = ri_d["spk"]
            p_h1b[te_idx] = fus["probs_h1b_3seed"]
            p_wj[te_idx] = fus["probs_warmjoint_af"]
            p_af[te_idx] = fus["probs_af_ens"]
            p_hw[te_idx] = fus["probs_h1b_plus_warmjoint"]
            p_full[te_idx] = fus["probs_stage3_6_full"]

    oof_p = fdir / "stage3_6_oof_predictions.npz"
    np.savez_compressed(
        oof_p,
        y_all=y_all,
        has_imu=has_imu,
        subjects=subj_all,
        content_tid=ctid_all,
        trial_ids=tid_all,
        win_pos=wpos_all,
        h1b_3seed_logits=h1b_oof,
        warmjoint_af_logits=wj_oof,
        bieeg_5seed_logits=be_oof,
        m1v2_5seed_logits=mi_oof,
        richeeg96_logits=ri_oof,
        probs_h1b_3seed=p_h1b,
        probs_warmjoint_af=p_wj,
        probs_af_ens=p_af,
        probs_h1b_plus_warmjoint=p_hw,
        probs_stage3_6_full=p_full,
    )
    summary["oof_predictions_sha256"] = sha256_file(oof_p)
    (fdir / "stage3_6_confirmatory_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {
        "freeze_dir": fdir,
        "audio_layout": audio_layout,
        "raw_trials": raw_trials,
        "ref_eeg_w": eeg_all,
        "ref_aud_w": aud_all,
        "ref_mod_eq": meq_all,
        "ref_qmatch": qm_all,
        "ref_imu_sv2": sv2,
        "ref_imu_fv2": fv2,
        "ref_has_imu": has_imu,
        "y_all": y_all,
        "subjects": subj_all,
        "trial_ids": tid_all,
        "content_tid": ctid_all,
        "win_pos": wpos_all,
    }


__all__ = [
    "build_synthetic_stage3_6_freeze_fixture",
    "make_synthetic_raw_multimodal_trial",
]
