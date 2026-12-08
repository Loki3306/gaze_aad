"""CONF-003: EEG zero-input temporal artifact attribution and coupling analysis."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def resolve_boundary_width(n_t: int, receptive_field: int) -> int:
    """Derive nominal context radius from encoder receptive field, clamped safely for short T."""
    if n_t <= 0 or int(receptive_field) <= 1:
        return 0
    bw = (int(receptive_field) - 1) // 2
    if 2 * bw >= n_t:
        bw = max(1, n_t // 4)
    if 2 * bw >= n_t:
        bw = 0
    return int(bw)


def snapshot_model_parameters(model: nn.Module) -> dict[str, torch.Tensor]:
    """Capture immutable CPU clone of all model parameters and buffers."""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def assert_model_parameters_unchanged(
    model: nn.Module,
    snapshot: dict[str, torch.Tensor],
    atol: float = 0.0,
) -> float:
    """Verify frozen model state_dict matches pre-run snapshot within atol."""
    curr = model.state_dict()
    if set(curr.keys()) != set(snapshot.keys()):
        raise AssertionError("Model state_dict keys changed during evaluation.")
    max_diff = 0.0
    for k, ref_v in snapshot.items():
        cur_v = curr[k].detach().cpu()
        if ref_v.is_floating_point():
            d = float((cur_v - ref_v).abs().max().item()) if ref_v.numel() > 0 else 0.0
        else:
            d = 0.0 if torch.equal(cur_v, ref_v) else 1.0
        max_diff = max(max_diff, d)
        if d > atol:
            raise AssertionError(
                f"Frozen model parameter '{k}' changed during evaluation: max_diff={d:.3e} > {atol:.3e}"
            )
    return max_diff


def verify_intervention_invariance(
    ref_audio_stack: torch.Tensor,
    ref_spk_of_slot: torch.Tensor,
    cond_audio_map: dict[str, list[torch.Tensor]],
    cond_spk_map: dict[str, torch.Tensor],
    expect_mismatch_audio: tuple[str, ...] = ("mismatched_audio",),
) -> dict[str, float]:
    """Verify paired interventions preserve identical audio and slot permutations against immutable clones."""
    audio_max_diff = 0.0
    spk_max_diff = 0.0
    mismatch_max_diff = 0.0

    for cname, spk_t in cond_spk_map.items():
        if spk_t.shape != ref_spk_of_slot.shape:
            raise AssertionError(
                f"spk_of_slot shape mismatch in '{cname}': {spk_t.shape} != {ref_spk_of_slot.shape}"
            )
        d_spk = float((spk_t - ref_spk_of_slot).abs().max().item()) if spk_t.numel() > 0 else 0.0
        spk_max_diff = max(spk_max_diff, d_spk)
        if d_spk != 0.0:
            raise AssertionError(f"spk_of_slot mutated in '{cname}': max_abs_diff={d_spk:.6e}")

    for cname, aud_list in cond_audio_map.items():
        aud_stack = torch.stack(aud_list, dim=1)
        if aud_stack.shape != ref_audio_stack.shape:
            raise AssertionError(
                f"Audio shape mismatch in '{cname}': {aud_stack.shape} != {ref_audio_stack.shape}"
            )
        d_aud = float((aud_stack - ref_audio_stack).abs().max().item()) if aud_stack.numel() > 0 else 0.0
        if cname in expect_mismatch_audio:
            mismatch_max_diff = max(mismatch_max_diff, d_aud)
            if (
                ref_audio_stack.shape[0] > 1
                and ref_audio_stack.numel() > 0
                and float(ref_audio_stack.float().std().item()) > 0.0
                and d_aud == 0.0
            ):
                raise AssertionError(
                    f"Expected '{cname}' audio to differ from reference audio, got max_abs_diff=0.0"
                )
        else:
            audio_max_diff = max(audio_max_diff, d_aud)
            if d_aud != 0.0:
                raise AssertionError(
                    f"Reference audio mutated in '{cname}': max_abs_diff={d_aud:.6e}"
                )

    return {
        "audio_max_abs_diff": audio_max_diff,
        "spk_of_slot_max_abs_diff": spk_max_diff,
        "mismatched_audio_max_abs_diff": mismatch_max_diff,
    }


def compute_temporal_centering_stats(
    emb: np.ndarray,
    receptive_field: int,
) -> dict[str, Any]:
    """Phase A: Compute raw and temporally mean-centred boundary/central statistics on (N, T, D)."""
    z = np.asarray(emb, dtype=np.float64)
    if z.ndim != 3:
        raise ValueError(f"Expected 3D (N, T, D) embedding, got {z.shape}")
    n_w, n_t, n_d = z.shape
    if n_w == 0 or n_t == 0 or n_d == 0:
        empty = np.array([], dtype=np.float64)
        return {
            "receptive_field": int(receptive_field),
            "boundary_width": 0,
            "n_time": int(n_t),
            "nominal_edge_proportion": float("nan"),
            "raw_overall_rms": float("nan"),
            "raw_temporal_std": float("nan"),
            "mean_temporal_embedding_rms": float("nan"),
            "mean_temporal_embedding_abs": float("nan"),
            "centered_overall_rms": float("nan"),
            "centered_temporal_std": float("nan"),
            "centered_first_edge_rms": float("nan"),
            "centered_last_edge_rms": float("nan"),
            "centered_edge_rms": float("nan"),
            "centered_center_rms": float("nan"),
            "centered_boundary_to_center_rms_ratio": float("nan"),
            "centered_edge_energy_fraction": float("nan"),
            "centered_center_energy_fraction": float("nan"),
            "raw_rms_profile": empty,
            "centered_rms_profile": empty,
            "per_window_avg_raw_rms_profile": empty,
            "per_window_avg_centered_rms_profile": empty,
        }

    bw = resolve_boundary_width(n_t, receptive_field)
    z_mean = np.mean(z, axis=1, keepdims=True)  # (N, 1, D)
    zc = z - z_mean

    raw_overall_rms = float(np.sqrt(np.mean(z ** 2)))
    raw_temporal_std = float(np.mean(np.std(z, axis=1)))
    mean_temp_rms = float(np.sqrt(np.mean(z_mean ** 2)))
    mean_temp_abs = float(np.mean(np.abs(z_mean)))

    centered_overall_rms = float(np.sqrt(np.mean(zc ** 2)))
    centered_temporal_std = float(np.mean(np.std(zc, axis=1)))

    if bw > 0:
        zc_first = zc[:, :bw, :]
        zc_last = zc[:, n_t - bw :, :]
        zc_edges = np.concatenate([zc_first, zc_last], axis=1)
        zc_center = zc[:, bw : n_t - bw, :]

        c_first_rms = float(np.sqrt(np.mean(zc_first ** 2)))
        c_last_rms = float(np.sqrt(np.mean(zc_last ** 2)))
        c_edge_rms = float(np.sqrt(np.mean(zc_edges ** 2)))
        c_center_rms = float(np.sqrt(np.mean(zc_center ** 2)))

        if c_center_rms > 1e-15:
            c_b2c_ratio = float(c_edge_rms / c_center_rms)
        elif c_edge_rms <= 1e-15:
            c_b2c_ratio = 0.0
        else:
            c_b2c_ratio = float("nan")

        tot_energy = float(np.sum(zc ** 2))
        edge_energy = float(np.sum(zc_edges ** 2))
        center_energy = float(np.sum(zc_center ** 2))
        if tot_energy > 1e-24:
            edge_frac = float(edge_energy / tot_energy)
            center_frac = float(center_energy / tot_energy)
        else:
            edge_frac = float("nan")
            center_frac = float("nan")
        nominal_prop = float(2 * bw) / float(n_t)
    else:
        c_first_rms = float("nan")
        c_last_rms = float("nan")
        c_edge_rms = float("nan")
        c_center_rms = centered_overall_rms
        c_b2c_ratio = float("nan")
        edge_frac = 0.0
        center_frac = 1.0 if centered_overall_rms > 1e-15 else float("nan")
        nominal_prop = 0.0

    raw_rms_profile = np.sqrt(np.mean(z ** 2, axis=(0, 2)))
    centered_rms_profile = np.sqrt(np.mean(zc ** 2, axis=(0, 2)))
    per_win_raw_profile = np.mean(np.sqrt(np.mean(z ** 2, axis=2)), axis=0)
    per_win_centered_profile = np.mean(np.sqrt(np.mean(zc ** 2, axis=2)), axis=0)

    return {
        "receptive_field": int(receptive_field),
        "boundary_width": int(bw),
        "n_time": int(n_t),
        "nominal_edge_proportion": nominal_prop,
        "raw_overall_rms": raw_overall_rms,
        "raw_temporal_std": raw_temporal_std,
        "mean_temporal_embedding_rms": mean_temp_rms,
        "mean_temporal_embedding_abs": mean_temp_abs,
        "centered_overall_rms": centered_overall_rms,
        "centered_temporal_std": centered_temporal_std,
        "centered_first_edge_rms": c_first_rms,
        "centered_last_edge_rms": c_last_rms,
        "centered_edge_rms": c_edge_rms,
        "centered_center_rms": c_center_rms,
        "centered_boundary_to_center_rms_ratio": c_b2c_ratio,
        "centered_edge_energy_fraction": edge_frac,
        "centered_center_energy_fraction": center_frac,
        "raw_rms_profile": raw_rms_profile,
        "centered_rms_profile": centered_rms_profile,
        "per_window_avg_raw_rms_profile": per_win_raw_profile,
        "per_window_avg_centered_rms_profile": per_win_centered_profile,
    }


def _summarize_stage_pair(
    act_zero_btd: torch.Tensor,
    act_real_btd: torch.Tensor,
    receptive_field: int,
) -> dict[str, float]:
    """Summarize raw and centred metrics for a (zero, real) activation pair of shape (B, T, D)."""
    z_np = act_zero_btd.detach().cpu().numpy()
    r_np = act_real_btd.detach().cpu().numpy()
    sz = compute_temporal_centering_stats(z_np, receptive_field)
    sr = compute_temporal_centering_stats(r_np, receptive_field)

    n_t = z_np.shape[1]
    bw = resolve_boundary_width(n_t, receptive_field)
    if bw > 0:
        z_edges = np.concatenate([z_np[:, :bw, :], z_np[:, n_t - bw :, :]], axis=1)
        z_cent = z_np[:, bw : n_t - bw, :]
        z_raw_edge_rms = float(np.sqrt(np.mean(z_edges ** 2)))
        z_raw_cent_rms = float(np.sqrt(np.mean(z_cent ** 2)))
        z_raw_b2c = float(z_raw_edge_rms / z_raw_cent_rms) if z_raw_cent_rms > 1e-15 else (0.0 if z_raw_edge_rms <= 1e-15 else float("nan"))

        r_edges = np.concatenate([r_np[:, :bw, :], r_np[:, n_t - bw :, :]], axis=1)
        r_cent = r_np[:, bw : n_t - bw, :]
        r_raw_edge_rms = float(np.sqrt(np.mean(r_edges ** 2)))
        r_raw_cent_rms = float(np.sqrt(np.mean(r_cent ** 2)))
        r_raw_b2c = float(r_raw_edge_rms / r_raw_cent_rms) if r_raw_cent_rms > 1e-15 else (0.0 if r_raw_edge_rms <= 1e-15 else float("nan"))
    else:
        z_raw_edge_rms = float("nan")
        z_raw_cent_rms = sz["raw_overall_rms"]
        z_raw_b2c = float("nan")
        r_raw_edge_rms = float("nan")
        r_raw_cent_rms = sr["raw_overall_rms"]
        r_raw_b2c = float("nan")

    diff_rms = float(np.sqrt(np.mean((r_np.astype(np.float64) - z_np.astype(np.float64)) ** 2)))
    return {
        "zero_raw_overall_rms": sz["raw_overall_rms"],
        "zero_temporal_mean_rms": sz["mean_temporal_embedding_rms"],
        "zero_raw_temporal_std": sz["raw_temporal_std"],
        "zero_raw_boundary_rms": z_raw_edge_rms,
        "zero_raw_center_rms": z_raw_cent_rms,
        "zero_raw_boundary_to_center_ratio": z_raw_b2c,
        "zero_centered_overall_rms": sz["centered_overall_rms"],
        "zero_centered_temporal_std": sz["centered_temporal_std"],
        "zero_centered_boundary_rms": sz["centered_edge_rms"],
        "zero_centered_center_rms": sz["centered_center_rms"],
        "zero_centered_boundary_to_center_ratio": sz["centered_boundary_to_center_rms_ratio"],
        "zero_centered_edge_energy_fraction": sz["centered_edge_energy_fraction"],
        "real_raw_overall_rms": sr["raw_overall_rms"],
        "real_centered_overall_rms": sr["centered_overall_rms"],
        "real_centered_boundary_rms": sr["centered_edge_rms"],
        "real_centered_center_rms": sr["centered_center_rms"],
        "real_centered_boundary_to_center_ratio": sr["centered_boundary_to_center_rms_ratio"],
        "real_centered_edge_energy_fraction": sr["centered_edge_energy_fraction"],
        "zero_vs_real_rms_diff": diff_rms,
    }


@torch.no_grad()
def inspect_dilated_encoder_layers(
    encoder: nn.Module,
    x_real: torch.Tensor,
    x_zero: torch.Tensor,
    proj: nn.Module | None = None,
    modality_name: str = "eeg",
) -> tuple[list[dict[str, Any]], dict[str, dict[str, np.ndarray]]]:
    """Phase B: Non-intrusive layer-by-layer inspection of DilatedEncoder under zero and real inputs."""
    was_training = encoder.training
    encoder.eval()
    if proj is not None:
        proj_was_training = proj.training
        proj.eval()

    try:
        full_rf = int(encoder.receptive_field)
        n_t = int(x_real.shape[1])
        full_bw = resolve_boundary_width(n_t, full_rf)

        rows: list[dict[str, Any]] = []
        profiles: dict[str, dict[str, np.ndarray]] = {}

        xr = x_real.transpose(1, 2)  # (B, C, T)
        xz = x_zero.transpose(1, 2)

        if getattr(encoder, "spatial", False):
            xr = encoder.spatial_conv(xr)
            xz = encoder.spatial_conv(xz)
            sc_bias = encoder.spatial_conv.bias
            sc_bias_rms = float(torch.sqrt(torch.mean(sc_bias.double() ** 2)).item()) if sc_bias is not None else 0.0
            rows.append({
                "modality": modality_name,
                "layer_idx": -1,
                "layer_name": "spatial_conv_1x1",
                "stage": "post_spatial_conv",
                "cumulative_rf": 1,
                "local_boundary_width": 0,
                "conv_bias_rms": sc_bias_rms,
                "gn_weight_rms": float("nan"),
                "gn_bias_rms": float("nan"),
                "gn_zero_group_mean_avg": float("nan"),
                "gn_zero_group_std_avg": float("nan"),
                "gn_zero_boundary_std_shift": float("nan"),
                "gn_manual_verify_max_diff": float("nan"),
                **_summarize_stage_pair(xz.transpose(1, 2), xr.transpose(1, 2), 1),
            })

        cum_rf = 1
        for i, (conv, norm) in enumerate(zip(encoder.convs, encoder.norms)):
            dilation = int(conv.dilation[0])
            ksize = int(conv.kernel_size[0])
            cum_rf += dilation * (ksize - 1)
            local_bw = resolve_boundary_width(n_t, cum_rf)

            pre_r = conv(xr)
            pre_z = conv(xz)
            trim = int(encoder.trims[i])
            if trim > 0:
                pre_r = pre_r[:, :, :-trim] if encoder.direction == "past" else pre_r[:, :, trim:]
                pre_z = pre_z[:, :, :-trim] if encoder.direction == "past" else pre_z[:, :, trim:]

            c_bias = conv.bias
            conv_bias_rms = float(torch.sqrt(torch.mean(c_bias.double() ** 2)).item()) if c_bias is not None else 0.0
            gn_w_rms = float(torch.sqrt(torch.mean(norm.weight.double() ** 2)).item()) if norm.weight is not None else float("nan")
            gn_b_rms = float(torch.sqrt(torch.mean(norm.bias.double() ** 2)).item()) if norm.bias is not None else float("nan")

            # Verify exact PyTorch GroupNorm calculation over (C // G, T)
            bsz, n_ch, cur_t = pre_z.shape
            n_grp = int(norm.num_groups)
            grouped_z = pre_z.view(bsz, n_grp, n_ch // n_grp, cur_t)
            g_mean = grouped_z.mean(dim=(2, 3), keepdim=True)
            g_var = grouped_z.var(dim=(2, 3), unbiased=False, keepdim=True)
            g_std = torch.sqrt(g_var + norm.eps)
            manual_gn = ((grouped_z - g_mean) / g_std).view(bsz, n_ch, cur_t)
            if norm.affine:
                manual_gn = manual_gn * norm.weight.view(1, -1, 1) + norm.bias.view(1, -1, 1)

            post_norm_r = norm(pre_r)
            post_norm_z = norm(pre_z)
            gn_verify_diff = float((post_norm_z - manual_gn).abs().max().item())

            if local_bw > 0 and cur_t > 2 * local_bw:
                cent_z = grouped_z[:, :, :, local_bw : cur_t - local_bw]
                cent_std = torch.sqrt(cent_z.var(dim=(2, 3), unbiased=False, keepdim=True) + norm.eps)
                gn_std_shift = float((g_std - cent_std).abs().mean().item())
            else:
                gn_std_shift = float("nan")

            base_meta = {
                "modality": modality_name,
                "layer_idx": i,
                "layer_name": f"dilated_conv_{i}_d{dilation}",
                "cumulative_rf": cum_rf,
                "local_boundary_width": local_bw,
                "conv_bias_rms": conv_bias_rms,
                "gn_weight_rms": gn_w_rms,
                "gn_bias_rms": gn_b_rms,
                "gn_zero_group_mean_avg": float(g_mean.mean().item()),
                "gn_zero_group_std_avg": float(g_std.mean().item()),
                "gn_zero_boundary_std_shift": gn_std_shift,
                "gn_manual_verify_max_diff": gn_verify_diff,
            }

            rows.append({
                **base_meta,
                "stage": "pre_norm",
                **_summarize_stage_pair(pre_z.transpose(1, 2), pre_r.transpose(1, 2), cum_rf),
            })
            rows.append({
                **base_meta,
                "stage": "post_norm",
                **_summarize_stage_pair(post_norm_z.transpose(1, 2), post_norm_r.transpose(1, 2), cum_rf),
            })

            if i < int(encoder.n_layers) - 1:
                post_act_r = F.relu(post_norm_r)
                post_act_z = F.relu(post_norm_z)
            else:
                post_act_r = post_norm_r
                post_act_z = post_norm_z

            rows.append({
                **base_meta,
                "stage": "post_act",
                **_summarize_stage_pair(post_act_z.transpose(1, 2), post_act_r.transpose(1, 2), cum_rf),
            })

            sz_act = compute_temporal_centering_stats(post_act_z.transpose(1, 2).cpu().numpy(), cum_rf)
            sr_act = compute_temporal_centering_stats(post_act_r.transpose(1, 2).cpu().numpy(), cum_rf)
            profiles[f"layer_{i}_d{dilation}"] = {
                "zero_raw": sz_act["raw_rms_profile"],
                "zero_centered": sz_act["centered_rms_profile"],
                "real_raw": sr_act["raw_rms_profile"],
                "real_centered": sr_act["centered_rms_profile"],
            }

            xr = post_act_r
            xz = post_act_z

        if proj is not None:
            out_r = proj(xr.transpose(1, 2))
            out_z = proj(xz.transpose(1, 2))
            p_bias = getattr(proj, "bias", None)
            p_bias_rms = float(torch.sqrt(torch.mean(p_bias.double() ** 2)).item()) if p_bias is not None else 0.0
            rows.append({
                "modality": modality_name,
                "layer_idx": int(encoder.n_layers),
                "layer_name": "final_linear_proj",
                "stage": "post_proj",
                "cumulative_rf": full_rf,
                "local_boundary_width": full_bw,
                "conv_bias_rms": p_bias_rms,
                "gn_weight_rms": float("nan"),
                "gn_bias_rms": float("nan"),
                "gn_zero_group_mean_avg": float("nan"),
                "gn_zero_group_std_avg": float("nan"),
                "gn_zero_boundary_std_shift": float("nan"),
                "gn_manual_verify_max_diff": float("nan"),
                **_summarize_stage_pair(out_z, out_r, full_rf),
            })
            sz_p = compute_temporal_centering_stats(out_z.cpu().numpy(), full_rf)
            sr_p = compute_temporal_centering_stats(out_r.cpu().numpy(), full_rf)
            profiles["final_proj"] = {
                "zero_raw": sz_p["raw_rms_profile"],
                "zero_centered": sz_p["centered_rms_profile"],
                "real_raw": sr_p["raw_rms_profile"],
                "real_centered": sr_p["centered_rms_profile"],
            }

        return rows, profiles
    finally:
        encoder.train(was_training)
        if proj is not None:
            proj.train(proj_was_training)


def make_temporally_constant(z: torch.Tensor) -> torch.Tensor:
    """Condition 2: Replace every time point with per-window, per-channel temporal mean."""
    return z.mean(dim=1, keepdim=True).expand_as(z).clone()


def suppress_edges_with_center_mean(z: torch.Tensor, bw: int) -> torch.Tensor:
    """Conditions 3, 6, 7: Replace first and last bw time points with central per-channel mean."""
    n_t = z.shape[1]
    if bw <= 0 or 2 * bw >= n_t:
        return z.clone()
    center_mean = z[:, bw : n_t - bw, :].mean(dim=1, keepdim=True)
    out = z.clone()
    out[:, :bw, :] = center_mean
    out[:, n_t - bw :, :] = center_mean
    return out


def crop_to_center(z: torch.Tensor, bw: int) -> torch.Tensor:
    """Condition 4: Crop to central [:, bw:-bw, :] time points."""
    n_t = z.shape[1]
    if bw <= 0 or 2 * bw >= n_t:
        return z.clone()
    return z[:, bw : n_t - bw, :].contiguous()


def keep_edges_only_constant_center(z: torch.Tensor, bw: int) -> torch.Tensor:
    """Condition 5: Preserve first and last bw positions; replace center with constant central mean."""
    n_t = z.shape[1]
    if bw <= 0 or 2 * bw >= n_t:
        return z.clone()
    center_mean = z[:, bw : n_t - bw, :].mean(dim=1, keepdim=True)
    out = z.clone()
    out[:, bw : n_t - bw, :] = center_mean
    return out


@torch.no_grad()
def score_coupling_condition(
    head: nn.Module,
    brain_enc: torch.Tensor,
    audio_encs: list[torch.Tensor],
    labels: np.ndarray,
    chunk_size: int = 512,
) -> dict[str, Any]:
    """Evaluate frozen CouplingHead on a (brain_enc, audio_encs) condition."""
    n_tot = brain_enc.shape[0]
    k_cands = len(audio_encs)
    if n_tot == 0:
        return {
            "coupling_only_acc": float("nan"),
            "coupling_logit_std": float("nan"),
            "per_window_logit_std": float("nan"),
            "coupling_logit_rms": float("nan"),
            "mean_abs_coupling_score": float("nan"),
            "mean_abs_coupling_logit": float("nan"),
            "pred_dist": [float("nan")] * k_cands,
            "head_parity_max_diff": 0.0,
            "couple_logits": np.empty((0, k_cands), dtype=np.float64),
            "preds": np.empty((0,), dtype=np.int64),
        }

    raw_scores_list, logits_list = [], []
    max_parity_diff = 0.0
    for s0 in range(0, n_tot, chunk_size):
        s1 = min(s0 + chunk_size, n_tot)
        b_sub = brain_enc[s0:s1]
        a_sub = [a[s0:s1] for a in audio_encs]
        raw_s = torch.stack([head.score_from_corr(head.corr(b_sub, a_k)) for a_k in a_sub], dim=1)
        lg = raw_s - raw_s.mean(dim=1, keepdim=True)
        lg_ref = head(b_sub, a_sub)
        max_parity_diff = max(max_parity_diff, float((lg - lg_ref).abs().max().item()))
        raw_scores_list.append(raw_s.detach().cpu().numpy())
        logits_list.append(lg.detach().cpu().numpy())

    raw_np = np.concatenate(raw_scores_list, axis=0).astype(np.float64)
    lg_np = np.concatenate(logits_list, axis=0).astype(np.float64)
    y = np.asarray(labels, dtype=np.int64)
    preds = np.argmax(lg_np, axis=1)

    return {
        "coupling_only_acc": float(np.mean(preds == y)),
        "coupling_logit_std": float(np.std(lg_np)),
        "per_window_logit_std": float(np.mean(np.std(lg_np, axis=1))),
        "coupling_logit_rms": float(np.sqrt(np.mean(lg_np ** 2))),
        "mean_abs_coupling_score": float(np.mean(np.abs(raw_np))),
        "mean_abs_coupling_logit": float(np.mean(np.abs(lg_np))),
        "pred_dist": [float(np.mean(preds == k)) for k in range(k_cands)],
        "head_parity_max_diff": max_parity_diff,
        "couple_logits": lg_np,
        "preds": preds,
    }


def stable_pearson_corr(
    b: torch.Tensor,
    a: torch.Tensor,
    eps: float = 1e-6,
    norm_tol: float = 1e-12,
) -> torch.Tensor:
    """Float64 time-centred Pearson correlation that returns exact 0.0 on constant embeddings."""
    b64 = b.detach().double()
    a64 = a.detach().double()
    bc = b64 - b64.mean(dim=1, keepdim=True)
    ac = a64 - a64.mean(dim=1, keepdim=True)
    nb = bc.norm(dim=1, keepdim=True)
    na = ac.norm(dim=1, keepdim=True)
    zero_mask = (nb <= norm_tol) | (na <= norm_tol)
    b_norm = torch.where(nb > norm_tol, bc / (nb + eps), torch.zeros_like(bc))
    a_norm = torch.where(na > norm_tol, ac / (na + eps), torch.zeros_like(ac))
    corr = (b_norm * a_norm).sum(dim=1)
    return torch.where(zero_mask.squeeze(1), torch.zeros_like(corr), corr)


@torch.no_grad()
def score_coupling_stable(
    head: nn.Module,
    brain_enc: torch.Tensor,
    audio_encs: list[torch.Tensor],
    labels: np.ndarray,
    chunk_size: int = 512,
    norm_tol: float = 1e-12,
) -> dict[str, Any]:
    """Evaluate CouplingHead with numerically stable float64 Pearson correlation."""
    n_tot = brain_enc.shape[0]
    k_cands = len(audio_encs)
    if n_tot == 0:
        return {
            "coupling_only_acc": float("nan"),
            "coupling_logit_rms": float("nan"),
            "mean_abs_coupling_score": float("nan"),
            "pred_dist": [float("nan")] * k_cands,
            "couple_logits": np.empty((0, k_cands), dtype=np.float64),
            "preds": np.empty((0,), dtype=np.int64),
        }

    w64 = head.w.weight.detach().double().view(1, -1)
    scale64 = float(head.log_tau.detach().double().exp().item())
    raw_list, lg_list = [], []
    for s0 in range(0, n_tot, chunk_size):
        s1 = min(s0 + chunk_size, n_tot)
        b_sub = brain_enc[s0:s1]
        a_sub = [a[s0:s1] for a in audio_encs]
        raw_s = torch.stack(
            [(stable_pearson_corr(b_sub, a_k, norm_tol=norm_tol) * w64).sum(dim=1) * scale64 for a_k in a_sub],
            dim=1,
        )
        lg = raw_s - raw_s.mean(dim=1, keepdim=True)
        raw_list.append(raw_s.cpu().numpy())
        lg_list.append(lg.cpu().numpy())

    raw_np = np.concatenate(raw_list, axis=0)
    lg_np = np.concatenate(lg_list, axis=0)
    y = np.asarray(labels, dtype=np.int64)
    preds = np.argmax(lg_np, axis=1)
    return {
        "coupling_only_acc": float(np.mean(preds == y)),
        "coupling_logit_rms": float(np.sqrt(np.mean(lg_np ** 2))),
        "mean_abs_coupling_score": float(np.mean(np.abs(raw_np))),
        "pred_dist": [float(np.mean(preds == k)) for k in range(k_cands)],
        "couple_logits": lg_np,
        "preds": preds,
    }


@torch.no_grad()
def decompose_coupling_correlations(
    head: nn.Module,
    brain_enc: torch.Tensor,
    audio_encs: list[torch.Tensor],
    labels: np.ndarray,
    bw: int,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Phase D: Exact numerator & full-denominator decomposition of CouplingHead Pearson correlation."""
    n_tot, n_t, _ = brain_enc.shape
    k_cands = len(audio_encs)
    if n_tot == 0 or n_t == 0 or bw <= 0 or 2 * bw >= n_t:
        raise ValueError(f"Invalid shape/bw for decomposition: shape={brain_enc.shape}, bw={bw}")

    b64 = brain_enc.detach().double()
    zc = b64 - b64.mean(dim=1, keepdim=True)
    # Match CouplingHead.corr float32 denominator convention in float64 precision
    denom_z = zc.norm(dim=1, keepdim=True) + 1e-6  # (N, 1, D)

    w_vec = head.w.weight.detach().double().view(1, -1)  # (1, D)
    scale = float(head.log_tau.detach().double().exp().item())

    num_add_max_diff = 0.0
    corr_match_max_diff = 0.0

    n_full_all, n_edge_all, n_cent_all = [], [], []
    s_full_all, s_edge_all, s_cent_all = [], [], []
    denom_a_means = []

    for k in range(k_cands):
        a64 = audio_encs[k].detach().double()
        ac = a64 - a64.mean(dim=1, keepdim=True)
        denom_a = ac.norm(dim=1, keepdim=True) + 1e-6  # (N, 1, D)
        denom_a_means.append(float(denom_a.mean().item()))

        prod = zc * ac  # (N, T, D)
        n_full = prod.sum(dim=1)
        n_edge = prod[:, :bw, :].sum(dim=1) + prod[:, n_t - bw :, :].sum(dim=1)
        n_cent = prod[:, bw : n_t - bw, :].sum(dim=1)

        add_diff = float((n_full - (n_edge + n_cent)).abs().max().item())
        num_add_max_diff = max(num_add_max_diff, add_diff)
        if add_diff > atol:
            raise AssertionError(f"N_full != N_edge + N_center: max_diff={add_diff:.3e}")

        denom_full = (denom_z * denom_a).squeeze(1)  # (N, D)
        c_full = n_full / denom_full
        c_edge_part = n_edge / denom_full
        c_cent_part = n_cent / denom_full

        c_ref = head.corr(brain_enc, audio_encs[k]).detach().double()
        c_diff = float((c_full - c_ref).abs().max().item())
        corr_match_max_diff = max(corr_match_max_diff, c_diff)
        if c_diff > 1e-3:
            raise AssertionError(f"Decomposed correlation != CouplingHead.corr: max_diff={c_diff:.3e}")

        s_full = (c_full * w_vec).sum(dim=1) * scale
        s_edge = (c_edge_part * w_vec).sum(dim=1) * scale
        s_cent = (c_cent_part * w_vec).sum(dim=1) * scale

        n_full_all.append(n_full.cpu().numpy())
        n_edge_all.append(n_edge.cpu().numpy())
        n_cent_all.append(n_cent.cpu().numpy())
        s_full_all.append(s_full.cpu().numpy())
        s_edge_all.append(s_edge.cpu().numpy())
        s_cent_all.append(s_cent.cpu().numpy())

    nf = np.stack(n_full_all, axis=1)  # (N, K, D)
    ne = np.stack(n_edge_all, axis=1)
    nc = np.stack(n_cent_all, axis=1)

    sf = np.stack(s_full_all, axis=1)  # (N, K)
    se = np.stack(s_edge_all, axis=1)
    sc = np.stack(s_cent_all, axis=1)

    lg_full = sf - sf.mean(axis=1, keepdims=True)
    lg_edge = se - se.mean(axis=1, keepdims=True)
    lg_cent = sc - sc.mean(axis=1, keepdims=True)
    logit_add_diff = float(np.max(np.abs(lg_full - (lg_edge + lg_cent))))
    if logit_add_diff > atol:
        raise AssertionError(f"lg_full != lg_edge + lg_center: max_diff={logit_add_diff:.3e}")

    y = np.asarray(labels, dtype=np.int64)
    row_idx = np.arange(n_tot)

    def _margin(lg: np.ndarray) -> float:
        att = lg[row_idx, y]
        # Since lg is zero-mean across K slots: att - mean(distractors) = att * K / (K - 1)
        dist_mean = (lg.sum(axis=1) - att) / max(1, k_cands - 1)
        return float(np.mean(att - dist_mean))

    abs_ne = float(np.mean(np.abs(ne)))
    abs_nc = float(np.mean(np.abs(nc)))
    abs_lge = float(np.mean(np.abs(lg_edge)))
    abs_lgc = float(np.mean(np.abs(lg_cent)))

    def _det_argmax(lg: np.ndarray) -> np.ndarray:
        clean = np.where(np.max(np.abs(lg), axis=1, keepdims=True) <= 1e-6, 0.0, lg)
        return np.argmax(clean, axis=1)

    return {
        "numerator_additivity_max_diff": num_add_max_diff,
        "corr_match_max_diff": corr_match_max_diff,
        "logit_additivity_max_diff": logit_add_diff,
        "mean_denom_brain": float(denom_z.mean().item()),
        "mean_denom_audio": float(np.mean(denom_a_means)),
        "mean_signed_N_full": float(np.mean(nf)),
        "mean_signed_N_edge": float(np.mean(ne)),
        "mean_signed_N_center": float(np.mean(nc)),
        "attended_signed_N_edge": float(np.mean(ne[row_idx, y, :])),
        "attended_signed_N_center": float(np.mean(nc[row_idx, y, :])),
        "mean_abs_N_full": float(np.mean(np.abs(nf))),
        "mean_abs_N_edge": abs_ne,
        "mean_abs_N_center": abs_nc,
        "edge_abs_numerator_share": float(abs_ne / (abs_ne + abs_nc + 1e-15)) if (abs_ne + abs_nc) > 0 else float("nan"),
        "full_logit_rms": float(np.sqrt(np.mean(lg_full ** 2))),
        "edge_part_logit_rms": float(np.sqrt(np.mean(lg_edge ** 2))),
        "center_part_logit_rms": float(np.sqrt(np.mean(lg_cent ** 2))),
        "edge_abs_logit_share": float(abs_lge / (abs_lge + abs_lgc + 1e-15)) if (abs_lge + abs_lgc) > 0 else float("nan"),
        "full_attended_margin": _margin(lg_full),
        "edge_part_attended_margin": _margin(lg_edge),
        "center_part_attended_margin": _margin(lg_cent),
        "full_acc": float(np.mean(_det_argmax(lg_full) == y)),
        "edge_part_only_acc": float(np.mean(_det_argmax(lg_edge) == y)),
        "center_part_only_acc": float(np.mean(_det_argmax(lg_cent) == y)),
    }


def extend_input_context(
    x: torch.Tensor,
    bw: int,
    mode: str = "zeros",
) -> torch.Tensor:
    """Phase E: Extend (B, T, C) input by bw samples on both temporal boundaries."""
    if bw <= 0:
        return x.clone()
    if x.ndim != 3:
        raise ValueError(f"Expected 3D (B, T, C) tensor, got {x.shape}")
    if mode == "zeros":
        pad_shape = (x.shape[0], bw, x.shape[2])
        zeros = torch.zeros(pad_shape, dtype=x.dtype, device=x.device)
        return torch.cat([zeros, x, zeros], dim=1)
    x_bct = x.transpose(1, 2)
    if mode in ("reflect", "replicate"):
        eff_mode = mode if (mode != "reflect" or x.shape[1] > bw) else "replicate"
        padded = F.pad(x_bct, (bw, bw), mode=eff_mode)
        return padded.transpose(1, 2).contiguous()
    raise ValueError(f"Unsupported context extension mode: {mode}")


def crop_extended_output(
    z_ext: torch.Tensor,
    bw: int,
    orig_len: int,
) -> torch.Tensor:
    """Phase E: Crop extended encoder representation back to the exact orig_len central samples."""
    if bw < 0 or z_ext.shape[1] < bw + orig_len:
        raise ValueError(
            f"Cannot crop orig_len={orig_len} with bw={bw} from extended shape {z_ext.shape}"
        )
    cropped = z_ext[:, bw : bw + orig_len, :].contiguous()
    if cropped.shape[1] != orig_len:
        raise AssertionError(f"Expected {orig_len} cropped time steps, got {cropped.shape[1]}")
    return cropped


def paired_delta_group_bootstrap(
    vals_cond: np.ndarray,
    vals_ref: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    """Phase F: Content-group bootstrap 95% CI for mean paired difference mean(vals_cond - vals_ref)."""
    vc = np.asarray(vals_cond, dtype=np.float64)
    vr = np.asarray(vals_ref, dtype=np.float64)
    grp = np.asarray(groups)
    if len(vc) == 0 or len(vr) == 0 or len(vc) != len(vr) or len(vc) != len(grp):
        return {
            "mean_cond": float("nan"),
            "mean_ref": float("nan"),
            "delta": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "n_groups": 0,
        }

    diffs = vc - vr
    point_cond = float(np.mean(vc))
    point_ref = float(np.mean(vr))
    point_delta = float(np.mean(diffs))

    unique_g = np.unique(grp)
    n_g = len(unique_g)
    g_indices = [np.where(grp == g)[0] for g in unique_g]

    if n_boot <= 0:
        return {
            "mean_cond": point_cond,
            "mean_ref": point_ref,
            "delta": point_delta,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "n_groups": int(n_g),
        }

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sampled_g = rng.integers(0, n_g, size=n_g)
        b_idx = np.concatenate([g_indices[gi] for gi in sampled_g])
        boots[b] = float(np.mean(diffs[b_idx]))

    return {
        "mean_cond": point_cond,
        "mean_ref": point_ref,
        "delta": point_delta,
        "ci_low": float(np.percentile(boots, 2.5)),
        "ci_high": float(np.percentile(boots, 97.5)),
        "n_groups": int(n_g),
    }
