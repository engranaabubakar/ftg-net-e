"""Training, evaluation and the FTG-Net-E ensemble."""
from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass, replace

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler
from torch_geometric.loader import DataLoader

from .graphs import N_STATS, FTGData
from .models import FTGNet, ModelConfig


@dataclass
class TrainConfig:
    lr: float = 1e-3
    epochs: int = 100
    batch_size: int = 16          # time slots per batch
    patience: int = 10            # early stopping on validation weighted F1
    weight_decay: float = 0.0
    pos_weight: float | str | None = None  # BCE weight of the attack class; "auto" = n_benign / n_attack
    seed: int = 0


# ---------------------------------------------------------------- data helpers
def scale_stats(train: list[FTGData], *others: list[FTGData]):
    """StandardScaler fitted on training-slot pair stats, applied to all splits (copies)."""
    sc = StandardScaler().fit(torch.cat([g.stats for g in train]).numpy())
    out = []
    for split in (train, *others):
        new = []
        for g in split:
            g = copy.copy(g)
            g.stats = torch.tensor(sc.transform(g.stats.numpy()), dtype=torch.float32)
            new.append(g)
        out.append(new)
    return out, sc


def slot_strata(graphs: list[FTGData]) -> np.ndarray:
    return np.array([int((g.y == 1).any()) for g in graphs])


# ---------------------------------------------------------------- metrics
def compute_metrics(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict:
    yhat = (p >= thr).astype(int)
    m = {
        "accuracy": accuracy_score(y, yhat),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),
        "f1": f1_score(y, yhat, zero_division=0),
        "weighted_f1": f1_score(y, yhat, average="weighted", zero_division=0),
        "confusion": confusion_matrix(y, yhat, labels=[0, 1]).tolist(),
        "n": int(len(y)),
    }
    m["roc_auc"] = roc_auc_score(y, p) if len(np.unique(y)) == 2 else float("nan")
    return m


# ---------------------------------------------------------------- single model
def _loader(graphs, bs, shuffle):
    return DataLoader(graphs, batch_size=bs, shuffle=shuffle)


@torch.no_grad()
def predict(model: FTGNet, graphs: list[FTGData], batch_size: int = 32):
    """Returns (y, prob) over labelled pairs, and mean inference time per slot (ms)."""
    model.eval()
    ys, ps, t = [], [], 0.0
    for b in _loader(graphs, batch_size, False):
        t0 = time.perf_counter()
        p = torch.sigmoid(model(b))
        t += time.perf_counter() - t0
        m = b.y >= 0
        ys.append(b.y[m].numpy())
        ps.append(p[m].numpy())
    return np.concatenate(ys), np.concatenate(ps), 1000 * t / max(len(graphs), 1)


def train_model(mcfg: ModelConfig, tcfg: TrainConfig, train: list[FTGData], val: list[FTGData],
                node_weights: list[torch.Tensor] | None = None, log=print) -> FTGNet:
    """BCE on labelled pairs, Adam, early stopping on validation weighted F1 (restores best weights)."""
    torch.manual_seed(tcfg.seed)
    model = FTGNet(mcfg)
    opt = torch.optim.Adam(model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    if node_weights is not None:
        train = [copy.copy(g) for g in train]
        for g, w in zip(train, node_weights):
            g.w = w
    pw = tcfg.pos_weight
    if pw == "auto":
        y_all = torch.cat([g.y for g in train])
        pw = float((y_all == 0).sum()) / max(float((y_all == 1).sum()), 1.0)
    pw = None if pw is None else torch.tensor(float(pw))
    best, best_state, bad = -1.0, None, 0
    for ep in range(tcfg.epochs):
        model.train()
        tot = 0.0
        for b in _loader(train, tcfg.batch_size, True):
            m = b.y >= 0
            if not m.any():
                continue
            logit = model(b)[m]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logit, b.y[m].float(), weight=b.w[m] if node_weights is not None else None, pos_weight=pw)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
        y, p, _ = predict(model, val)
        f1w = compute_metrics(y, p)["weighted_f1"]
        log(f"  epoch {ep + 1:3d} loss {tot:.4f} val_wF1 {f1w:.4f}")
        if f1w > best:
            best, best_state, bad = f1w, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= tcfg.patience:
                log(f"  early stop at epoch {ep + 1}")
                break
    model.load_state_dict(best_state)
    model.val_wf1 = best
    return model


# ---------------------------------------------------------------- ensemble
@dataclass
class Member:
    model: ModelConfig
    train: TrainConfig


def default_members(use_stats: bool = True) -> list[Member]:
    """Three base learners differing in lr / hidden size / dropout, GCN and GraphSAGE."""
    stats = list(range(N_STATS)) if use_stats else []
    base = ModelConfig(flow_dropout=0.5, batchnorm=True, stat_idx=stats, edge_keep=0.8)
    return [
        Member(replace(base, conv="gcn", hidden=128, dropout=0.5), TrainConfig(lr=1e-3, seed=1)),
        Member(replace(base, conv="sage", hidden=256, dropout=0.3), TrainConfig(lr=1e-4, seed=2)),
        Member(replace(base, conv="gcn", hidden=512, dropout=0.5), TrainConfig(lr=1e-4, seed=3)),
    ]


class FTGNetE:
    """Ensemble of FTG-Net base learners.

    sampling: 'bagging'  - each member on a bootstrap sample of time slots
              'boosting' - AdaBoost-style re-weighting of training pairs between members
              'none'     - all members on the full training set
    feature_frac: fraction of pair stats randomly kept per member (sub-features)
    combine:  'soft' - average of probabilities (soft voting)
              'rank' - probabilities weighted by the members' validation-F1 rank
              (with boosting, members are always weighted by their AdaBoost alpha)
    """

    def __init__(self, members: list[Member], sampling: str = "bagging", combine: str = "soft",
                 feature_frac: float = 1.0, seed: int = 0, log=print):
        self.members, self.sampling, self.combine = members, sampling, combine
        self.feature_frac, self.rng, self.log = feature_frac, np.random.default_rng(seed), log
        self.models: list[FTGNet] = []
        self.weights: list[float] = []

    def _subfeatures(self, cfg: ModelConfig) -> ModelConfig:
        if self.feature_frac >= 1.0 or not cfg.stat_idx:
            return cfg
        k = max(1, int(round(self.feature_frac * len(cfg.stat_idx))))
        return replace(cfg, stat_idx=sorted(self.rng.choice(cfg.stat_idx, k, replace=False).tolist()))

    def fit(self, train: list[FTGData], val: list[FTGData]):
        w = [torch.ones(g.y.size(0)) for g in train]
        alphas = []
        for i, mem in enumerate(self.members):
            cfg = self._subfeatures(mem.model)
            self.log(f"member {i + 1}/{len(self.members)}: {cfg.conv} hidden={cfg.hidden} "
                     f"dropout={cfg.dropout} lr={mem.train.lr} stats={cfg.stat_idx}")
            if self.sampling == "bagging":
                idx = self.rng.integers(0, len(train), len(train))
                model = train_model(cfg, mem.train, [train[j] for j in idx], val, log=self.log)
            elif self.sampling == "boosting":
                model = train_model(cfg, mem.train, train, val, node_weights=w, log=self.log)
                alphas.append(self._boost_update(model, train, w))
            else:
                model = train_model(cfg, mem.train, train, val, log=self.log)
            self.models.append(model)
        if self.sampling == "boosting":
            self.weights = alphas
        elif self.combine == "rank":
            order = np.argsort(np.argsort([m.val_wf1 for m in self.models]))  # 0 = worst
            self.weights = (order + 1).astype(float).tolist()
        else:
            self.weights = [1.0] * len(self.models)
        s = sum(self.weights)
        self.weights = [x / s for x in self.weights]
        return self

    @torch.no_grad()
    def _boost_update(self, model, train, w) -> float:
        model.eval()
        miss_all, w_all = [], []
        for g, wg in zip(train, w):
            b = next(iter(_loader([g], 1, False)))
            miss = ((torch.sigmoid(model(b)) >= 0.5).long() != g.y) & (g.y >= 0)
            miss_all.append(miss)
            w_all.append(wg * (g.y >= 0))
        miss_c, w_c = torch.cat(miss_all).float(), torch.cat(w_all)
        err = float((w_c * miss_c).sum() / w_c.sum().clamp_min(1e-12))
        err = min(max(err, 1e-6), 0.5 - 1e-6)
        alpha = 0.5 * math.log((1 - err) / err)
        for wg, miss in zip(w, miss_all):
            wg.mul_(torch.exp(alpha * miss.float()))
        mean = torch.cat(w).mean()
        for wg in w:
            wg.div_(mean)
        self.log(f"  boosting: weighted error {err:.4f} alpha {alpha:.3f}")
        return alpha

    @torch.no_grad()
    def predict(self, graphs: list[FTGData]):
        p, t = 0.0, 0.0
        for model, wt in zip(self.models, self.weights):
            y, pm, tm = predict(model, graphs)
            p, t = p + wt * pm, t + tm
        return y, p, t

    def state(self) -> dict:
        return {"members": [asdict(m) for m in self.members], "weights": self.weights,
                "sampling": self.sampling, "combine": self.combine,
                "state_dicts": [m.state_dict() for m in self.models],
                "configs": [asdict(m.cfg) for m in self.models]}
