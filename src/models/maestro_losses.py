"""Official MAESTRO training objective (`scripts/losses.py`)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

DEFAULTS = dict(
    smoothing=0.1,
    w_aux=0.3,
    w_clip=1.0,
    w_null=0.5,
    w_vic=0.1,
    w_adv=0.3,
    margin=0.5,
)


def pairwise_scores(head, brain_enc: torch.Tensor, audio_enc: torch.Tensor) -> torch.Tensor:
    b = brain_enc - brain_enc.mean(1, keepdim=True)
    a = audio_enc - audio_enc.mean(1, keepdim=True)
    b = b / (b.norm(dim=1, keepdim=True) + 1e-6)
    a = a / (a.norm(dim=1, keepdim=True) + 1e-6)
    C = torch.einsum("itd,jtd->ijd", b, a)
    return head.score_from_corr(C)


def contrastive(head, brain_enc: torch.Tensor, audio_pos: torch.Tensor, subject: torch.Tensor) -> torch.Tensor:
    B = brain_enc.shape[0]
    S = pairwise_scores(head, brain_enc, audio_pos)
    same = subject[:, None] == subject[None, :]
    S = S.masked_fill(~same, float("-inf"))
    tgt = torch.arange(B, device=brain_enc.device)
    usable = same.sum(1) >= 2
    if usable.sum() == 0:
        return brain_enc.sum() * 0.0
    return 0.5 * (
        F.cross_entropy(S[usable], tgt[usable]) + F.cross_entropy(S.t()[usable], tgt[usable])
    )


def null_hinges(head, brain_enc: torch.Tensor, audio_pos: torch.Tensor, margin: float = 0.5) -> torch.Tensor:
    B = brain_enc.shape[0]
    roll = torch.roll(torch.arange(B, device=brain_enc.device), 1)
    s_real = head.score_from_corr(head.corr(brain_enc, audio_pos))
    s_perm = head.score_from_corr(head.corr(brain_enc[roll], audio_pos))
    s_zero = head.score_from_corr(head.corr(torch.zeros_like(brain_enc), audio_pos))
    return F.softplus(s_perm - s_real + margin).mean() + F.softplus(s_zero - s_real + margin).mean()


def anti_collapse(brain_enc: torch.Tensor, gamma: float = 0.5, l_var: float = 1.0, l_cov: float = 0.04) -> torch.Tensor:
    zc = brain_enc - brain_enc.mean(1, keepdim=True)
    var = F.relu(gamma - zc.std(1)).mean()
    z = zc.reshape(-1, brain_enc.shape[-1])
    z = z - z.mean(0)
    cov = (z.t() @ z) / max(1, z.shape[0] - 1)
    D = z.shape[1]
    off = (cov.pow(2).sum() - cov.diagonal().pow(2).sum()) / D
    return l_var * var + l_cov * off


def total_loss(out: dict, label: torch.Tensor, subject: torch.Tensor, head, cfg: dict | None = None, spk_label: torch.Tensor | None = None):
    cfg = {**DEFAULTS, **(cfg or {})}
    parts: dict[str, float] = {}

    loss = F.cross_entropy(out["logits"], label, label_smoothing=cfg["smoothing"])
    parts["task"] = float(loss.detach())

    spk_logits = out.get("spk_logits") or {}
    branches = [v for k, v in spk_logits.items() if k != "fused"]
    if branches and spk_label is not None and cfg["w_aux"] > 0:
        aux = sum(F.cross_entropy(v, spk_label) for v in branches) / len(branches)
        loss = loss + cfg["w_aux"] * aux
        parts["aux"] = float(aux.detach())

    brain_enc, audio_encs = out.get("brain_enc"), out.get("audio_encs")
    if brain_enc is not None and audio_encs is not None:
        audio_pos = torch.stack(audio_encs, 1)[torch.arange(len(label), device=label.device), label]
        if cfg["w_clip"] > 0:
            v = contrastive(head, brain_enc, audio_pos, subject)
            loss = loss + cfg["w_clip"] * v
            parts["clip"] = float(v.detach())
        if cfg["w_null"] > 0:
            v = null_hinges(head, brain_enc, audio_pos, cfg["margin"])
            loss = loss + cfg["w_null"] * v
            parts["null"] = float(v.detach())
        if cfg["w_vic"] > 0:
            v = anti_collapse(brain_enc)
            loss = loss + cfg["w_vic"] * v
            parts["vic"] = float(v.detach())
        if "adv_logits" in out and cfg["w_adv"] > 0:
            v = F.cross_entropy(out["adv_logits"], label)
            loss = loss + cfg["w_adv"] * v
            parts["adv"] = float(v.detach())

    return loss, parts
