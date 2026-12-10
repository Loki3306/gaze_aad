"""Official MAESTRO permutation battery evaluator (`scripts/evaluation.py`)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from src.evaluation.metrics import compute_classification_metrics


class Evaluator:
    """Encodes the test set once, then re-scores under permutations & zeros ablation."""

    def __init__(self, model, loader, device, chunk: int = 512, strata=None):
        self.model = model
        self.device = device
        self.chunk = chunk
        self.strata = {} if strata is None else {k: np.asarray(v) for k, v in strata.items()}
        model.eval()

        embs = {m: [] for m in model.modalities}
        auds, labels, perms, spks, zero_e = [], [], [], [], {}
        with torch.no_grad():
            for eeg, video, gaze, imu, audio, lab, spk_of_slot, att, subj in loader:
                inputs = {"eeg": eeg.to(device) if eeg is not None else None}
                e = model.encode(inputs)
                for m, v in e.items():
                    embs[m].append(v.cpu())
                if model.couple_mod is not None:
                    if getattr(model, "audio_n_bands", 1) > 1:
                        a = torch.stack(model._encode_audio_bands([x.to(device) for x in audio]), 1)
                    else:
                        a = torch.stack([model.audio_encoder(x.to(device)) for x in audio], 1)
                    auds.append(a.cpu())
                labels.append(lab)
                perms.append(spk_of_slot)
                spks.append(att)
                if not zero_e:
                    z = model.encode({k: (torch.zeros_like(v) if v is not None else None) for k, v in inputs.items()})
                    zero_e = {m: v[:1].cpu() for m, v in z.items()}

        self.embs = {m: torch.cat(v) for m, v in embs.items() if v}
        self.aud = torch.cat(auds) if auds else None
        self.labels = torch.cat(labels)
        self.perms = torch.cat(perms)
        self.spks = torch.cat(spks)
        self.zero_e = zero_e
        self.N = len(self.labels)
        self.K = self.aud.shape[1] if self.aud is not None else self.perms.shape[1]

        try:
            self.embs = {m: v.to(device) for m, v in self.embs.items()}
            if self.aud is not None:
                self.aud = self.aud.to(device)
            self.perms = self.perms.to(device)
            self.labels = self.labels.to(device)
            self.zero_e = {m: v.to(device) for m, v in (zero_e or {}).items()}
        except (RuntimeError, torch.cuda.OutOfMemoryError):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    @torch.no_grad()
    def logits(self, perm=None, zero: bool = False) -> torch.Tensor:
        m0 = self.model
        idx = torch.arange(self.N) if perm is None else torch.as_tensor(perm)
        out = []
        for s in range(0, self.N, self.chunk):
            sl = slice(s, min(s + self.chunk, self.N))
            n = sl.stop - sl.start
            if zero:
                e = {m: self.zero_e[m].expand(n, -1, -1).to(self.device) for m in self.embs}
            else:
                e = {m: self.embs[m][idx[sl]].to(self.device) for m in self.embs}
            lg = None
            if m0.couple_mod is not None and self.aud is not None:
                a = [self.aud[sl, k].to(self.device) for k in range(self.aud.shape[1])]
                if getattr(m0, "audio_n_bands", 1) > 1:
                    lg, _ = m0.couple_from_encoded_audio_bands(e[m0.couple_mod], a)
                else:
                    lg = m0.head(e[m0.couple_mod], a)
            if m0.spatial_heads:
                sp = {m: m0.spatial_heads[m](e[m]) for m in m0.modalities if m in e}
                key = next(iter(sp))
                slot = torch.gather(sp[key], 1, self.perms[sl].to(self.device))
                lg = slot if lg is None else lg + slot
            out.append(lg)
        return torch.cat(out)

    def accuracy(self, lg: torch.Tensor) -> float:
        return float((lg.argmax(1) == self.labels).float().mean())

    def _permutation(self, rng: np.random.Generator, stratum: str | None = None) -> np.ndarray:
        if stratum is None or stratum not in self.strata:
            return rng.permutation(self.N)
        st = self.strata[stratum]
        p = np.arange(self.N)
        for g in np.unique(st):
            m = np.where(st == g)[0]
            p[m] = m[rng.permutation(len(m))]
        return p

    def battery(self, n_shuffle: int = 20, seed: int = 1000, include_metrics: bool = False) -> dict:
        real_lg = self.logits()
        real = self.accuracy(real_lg)

        nulls, flips = [], []
        strat = {k: [] for k in self.strata}
        for k in range(n_shuffle):
            rng = np.random.default_rng(seed + k)
            lg = self.logits(perm=self._permutation(rng))
            nulls.append(self.accuracy(lg))
            flips.append(float((lg.argmax(1) != real_lg.argmax(1)).float().mean()))
            for nm in self.strata:
                srng = np.random.default_rng(5000 + k)
                strat[nm].append(self.accuracy(self.logits(perm=self._permutation(srng, nm))))
        nulls_arr = np.array(nulls)

        m = self.model.couple_mod or self.model.modalities[0]
        E = self.embs[m]
        sel = torch.randperm(len(E))[:min(512, len(E))]
        Ec = E[sel] - E[sel].mean(1, keepdim=True)
        Ec = Ec / (Ec.norm(dim=1, keepdim=True) + 1e-6)
        V = F.normalize(Ec.reshape(len(sel), -1), dim=-1)
        n = len(V)
        collapse = float(((V @ V.t()).sum() - n) / max(1, n * (n - 1)))

        res = dict(
            accuracy=real,
            null_mean=float(nulls_arr.mean()),
            null_std=float(nulls_arr.std()),
            contribution=float(real - nulls_arr.mean()),
            p_permutation=float((np.sum(nulls_arr >= real) + 1) / (n_shuffle + 1)),
            zeros_accuracy=self.accuracy(self.logits(zero=True)),
            flip_rate=float(np.mean(flips)),
            collapse=collapse,
            chance=1.0 / self.K,
            n_windows=self.N,
        )
        for nm, v in strat.items():
            res[f"null_{nm}"] = float(np.mean(v))
            res[f"contribution_{nm}"] = float(real - np.mean(v))
        if include_metrics:
            y_true = self.labels.cpu().numpy()
            y_pred = real_lg.argmax(1).cpu().numpy()
            res["classification_metrics"] = compute_classification_metrics(y_true, y_pred, n_classes=self.K)
        return res
