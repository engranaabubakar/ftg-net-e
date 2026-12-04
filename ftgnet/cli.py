"""Command line: preprocess pcaps -> FTG graphs, generate synthetic graphs, train/evaluate FTG-Net / FTG-Net-E.

    python -m ftgnet preprocess --pcap Friday.pcap --csv Friday-DDos.csv --tz-offset 3 --pm-fix --out data/fri.pt
    python -m ftgnet synth --out data/synth.pt
    python -m ftgnet train --graphs data/fri.pt --model ftgnete --folds 5 --out results/ftgnete.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split

from .graphs import build_ftgs
from .models import ModelConfig
from .packets import label_packets, label_packets_rules, read_pcap
from .synthetic import make_trace
from .train import (FTGNetE, Member, TrainConfig, compute_metrics, default_members, predict,
                    scale_stats, slot_strata, train_model)


def _save_graphs(graphs, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(graphs, path)
    n_pairs = sum(g.y.size(0) for g in graphs)
    n_att = sum(int((g.y == 1).sum()) for g in graphs)
    n_ben = sum(int((g.y == 0).sum()) for g in graphs)
    print(f"saved {len(graphs)} slots, {n_pairs} pairs ({n_ben} benign, {n_att} attack) -> {path}")


def cmd_preprocess(a):
    frames = []
    for p in a.pcap:
        print(f"reading {p}")
        frames.append(read_pcap(p, a.max_packets))
    pkts = pd.concat(frames, ignore_index=True)
    if a.start or a.end:
        lo = pd.Timestamp(a.start, tz="UTC").timestamp() if a.start else -np.inf
        hi = pd.Timestamp(a.end, tz="UTC").timestamp() if a.end else np.inf
        pkts = pkts[(pkts.ts >= lo) & (pkts.ts < hi)].reset_index(drop=True)
    if a.rules:
        with open(a.rules) as fh:
            rules = json.load(fh)
        for r in rules:
            r["start"], r["end"] = (pd.Timestamp(r[k], tz="UTC").timestamp() for k in ("start", "end"))
        print(f"{len(pkts)} packets; labelling from {len(rules)} attack rule(s) in {a.rules}")
        pkts = label_packets_rules(pkts, rules)
    else:
        print(f"{len(pkts)} packets; labelling from {len(a.csv)} CSV file(s)")
        pkts = label_packets(pkts, a.csv, a.tz_offset, a.pm_fix, a.tolerance)
    print(f"labelled packets: attack {(pkts.label == 1).sum()}, benign {(pkts.label == 0).sum()}, "
          f"unlabelled {(pkts.label < 0).sum()}")
    if a.packets_out:
        pkts.to_parquet(a.packets_out)
    _save_graphs(build_ftgs(pkts, a.slot, a.min_labelled, max_pkts=a.max_flow_pkts), a.out)


def cmd_synth(a):
    _save_graphs(build_ftgs(make_trace(duration=a.duration, seed=a.seed), a.slot, 0.2), a.out)


def _split(idx, strata, frac, seed):
    try:
        return train_test_split(idx, test_size=frac, stratify=strata[idx], random_state=seed)
    except ValueError:  # a class too small to stratify
        return train_test_split(idx, test_size=frac, random_state=seed)


def _fit_eval(a, train, val, test):
    (train, val, test), _ = scale_stats(train, val, test)
    if a.model == "ftgnet":
        mcfg = ModelConfig(hidden=a.hidden, dropout=a.dropout, conv=a.conv,
                           stat_idx=list(range(train[0].stats.size(1))) if a.use_stats else [])
        tcfg = TrainConfig(lr=a.lr, epochs=a.epochs, batch_size=a.batch_size, patience=a.patience,
                           pos_weight=a.pos_weight, seed=a.seed)
        model = train_model(mcfg, tcfg, train, val)
        return predict(model, test), {"config": asdict(mcfg)}
    members = default_members(use_stats=not a.no_stats)
    members = [Member(m.model, replace(m.train, epochs=a.epochs, batch_size=a.batch_size, patience=a.patience,
                                       pos_weight=a.pos_weight))
               for m in members]
    ens = FTGNetE(members, a.sampling, a.combine, a.feature_frac, a.seed).fit(train, val)
    return ens.predict(test), {"weights": ens.weights, "configs": [asdict(m.cfg) for m in ens.models]}


def cmd_train(a):
    graphs = [g for p in a.graphs for g in torch.load(p, weights_only=False)]
    strata = slot_strata(graphs)
    idx = np.arange(len(graphs))
    print(f"{len(graphs)} slots ({strata.sum()} with attacks); model {a.model}")
    folds = []
    if a.folds > 1:
        try:
            splits = StratifiedKFold(a.folds, shuffle=True, random_state=a.seed).split(idx, strata)
        except ValueError:
            from sklearn.model_selection import KFold
            splits = KFold(a.folds, shuffle=True, random_state=a.seed).split(idx)
        for tr, te in splits:
            tr, va = _split(tr, strata, 0.15, a.seed)
            folds.append((tr, va, te))
    else:  # 70 / 15 / 15
        tr, rest = _split(idx, strata, 0.30, a.seed)
        va, te = _split(rest, strata, 0.50, a.seed)
        folds.append((tr, va, te))

    ys, ps, per_fold = [], [], []
    for k, (tr, va, te) in enumerate(folds):
        print(f"=== fold {k + 1}/{len(folds)}: train {len(tr)} val {len(va)} test {len(te)} slots")
        (y, p, ms), info = _fit_eval(a, [graphs[i] for i in tr], [graphs[i] for i in va], [graphs[i] for i in te])
        m = compute_metrics(y, p)
        m["inference_ms_per_slot"] = ms
        print(f"fold {k + 1}: " + ", ".join(f"{x}={m[x]:.4f}" for x in
                                             ["accuracy", "precision", "recall", "f1", "weighted_f1", "roc_auc"]))
        per_fold.append({**m, **info})
        ys.append(y)
        ps.append(p)
    overall = compute_metrics(np.concatenate(ys), np.concatenate(ps))
    print("overall: " + ", ".join(f"{x}={overall[x]:.4f}" for x in
                                  ["accuracy", "precision", "recall", "f1", "weighted_f1", "roc_auc"]))
    print(f"confusion [[TN, FP], [FN, TP]]: {overall['confusion']}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        clean = lambda v: None if isinstance(v, float) and math.isnan(v) else v
        res = {"args": {k: v for k, v in vars(a).items() if k != "fn"}, "overall": {k: clean(v) for k, v in overall.items()},
               "folds": [{k: clean(v) for k, v in f.items()} for f in per_fold]}
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=2)
        print(f"results -> {a.out}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ftgnet")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("preprocess", help="pcap + CICFlowMeter CSV -> FTG graphs")
    p.add_argument("--pcap", nargs="+", required=True)
    lab = p.add_mutually_exclusive_group(required=True)
    lab.add_argument("--csv", nargs="+", help="labelled CSVs with Source/Destination IP")
    lab.add_argument("--rules", help="JSON attack rules (attackers, victims, start, end in UTC ISO)")
    p.add_argument("--start", help="keep packets from this UTC time (ISO)")
    p.add_argument("--end", help="keep packets before this UTC time (ISO)")
    p.add_argument("--tz-offset", type=float, default=0.0, help="hours to add to CSV timestamps to get UTC")
    p.add_argument("--pm-fix", action="store_true", help="add 12 h to CSV hours < 8 (CIC-IDS2017)")
    p.add_argument("--tolerance", type=float, default=60.0, help="seconds of slack around flow intervals")
    p.add_argument("--slot", type=float, default=5.0, help="time slot size in seconds")
    p.add_argument("--min-labelled", type=float, default=0.2)
    p.add_argument("--max-packets", type=int)
    p.add_argument("--max-flow-pkts", type=int, help="cap packets per pair per slot in Flow Graphs (default: none)")
    p.add_argument("--packets-out", help="optional parquet of labelled packets")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_preprocess)

    p = sub.add_parser("synth", help="synthetic FTG graphs for testing")
    p.add_argument("--out", required=True)
    p.add_argument("--slot", type=float, default=5.0)
    p.add_argument("--duration", type=float, default=300.0)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_synth)

    p = sub.add_parser("train", help="train and evaluate")
    p.add_argument("--graphs", nargs="+", required=True)
    p.add_argument("--model", choices=["ftgnet", "ftgnete"], default="ftgnete")
    p.add_argument("--folds", type=int, default=5, help="k-fold CV over slots; <=1 for a 70/15/15 split")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pos-weight", type=lambda s: s if s == "auto" else float(s), default=None,
                   help="BCE weight of the attack class (float or 'auto'); default: unweighted")
    # FTG-Net
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--conv", choices=["gcn", "sage"], default="gcn")
    p.add_argument("--use-stats", action="store_true", help="FTG-Net: add pair stats (default: structure only)")
    # FTG-Net-E
    p.add_argument("--sampling", choices=["bagging", "boosting", "none"], default="bagging")
    p.add_argument("--combine", choices=["soft", "rank"], default="soft")
    p.add_argument("--feature-frac", type=float, default=1.0)
    p.add_argument("--no-stats", action="store_true", help="FTG-Net-E: structure only")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_train)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
