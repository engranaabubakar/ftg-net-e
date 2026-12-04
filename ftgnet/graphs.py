"""Flow-to-Traffic Graph (FTG) construction.

One FTG per time slot:
  * Flow Graph per endpoint pair: one node per packet, feature = signed packet length
    (+ upstream client->server, - downstream). Consecutive same-direction packets form a
    mini-group; adjacent packets in a mini-group are linked, and first/last packets of
    consecutive mini-groups are linked.
  * Traffic Graph: one node per endpoint pair; edge when two pairs share the source (client)
    IP or the destination (server) IP. Node features = Flow GNN embedding (+ optional stats).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from .packets import ACK, ECE, FIN, PSH, RST, SYN, URG

# pair-level attributes
STAT_NAMES = [
    "urg_cnt", "syn_cnt", "rst_cnt", "psh_cnt", "pkt_size_avg", "flow_pkts_s",
    "fin_cnt", "ece_cnt", "ack_cnt", "dst_port", "proto_0", "proto_6", "proto_17",
]
N_STATS = len(STAT_NAMES)


class FTGData(Data):
    """One time slot. Packet level: x_pkt, edge_index_pkt, pkt2flow. Pair level: stats, edge_index, y."""

    def __inc__(self, key, value, *args, **kwargs):
        if key == "edge_index_pkt":
            return self.x_pkt.size(0)
        if key in ("edge_index", "pkt2flow"):
            return self.y.size(0)
        return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key, value, *args, **kwargs):
        if key == "edge_index_pkt":
            return 1
        return super().__cat_dim__(key, value, *args, **kwargs)


def _clique_edges(groups: np.ndarray) -> np.ndarray:
    """Undirected edges (both directions) between all nodes sharing a group id."""
    order = np.argsort(groups, kind="stable")
    g = groups[order]
    bounds = np.flatnonzero(np.diff(g)) + 1
    out = []
    for members in np.split(order, bounds):
        if len(members) < 2:
            continue
        a, b = np.meshgrid(members, members, indexing="ij")
        m = a != b
        out.append(np.stack([a[m], b[m]]))
    return np.concatenate(out, 1) if out else np.empty((2, 0), dtype=np.int64)


def build_slot(df: pd.DataFrame, slot_start: float, slot_size: float, len_scale: float = 1500.0,
               max_pkts: int | None = None) -> FTGData:
    """Build the FTG of one time slot from its packets (sorted by ts)."""
    a, b = df["src"].to_numpy(), df["dst"].to_numpy()
    key = np.where(a <= b, a + "|" + b, b + "|" + a)
    pair, uniq = pd.factorize(key)  # pair ids in first-seen order
    n_pairs = len(uniq)

    # client = sender of the first packet of the pair
    first = pd.Series(np.arange(len(pair))).groupby(pair).first().to_numpy()
    client, server = a[first], b[first]
    upstream = a == client[pair]
    signed_len = np.where(upstream, 1.0, -1.0) * df["length"].to_numpy(dtype=np.float64) / len_scale

    # optional cap: Flow Graph keeps only the first `max_pkts` packets of each pair (stats/labels use all)
    gpair, gup, glen = pair, upstream, signed_len
    if max_pkts:
        keep = pd.Series(pair).groupby(pair).cumcount().to_numpy() < max_pkts
        gpair, gup, glen = pair[keep], upstream[keep], signed_len[keep]

    # group packets by pair, preserving time order
    order = np.argsort(gpair, kind="stable")
    p_sorted, up_sorted = gpair[order], gup[order]
    n = len(order)
    same_pair = p_sorted[1:] == p_sorted[:-1]
    same_dir = up_sorted[1:] == up_sorted[:-1]
    i = np.arange(n - 1)
    intra = i[same_pair & same_dir]
    e_intra = np.stack([intra, intra + 1])
    # mini-groups (runs)
    run_start = np.concatenate([[True], ~(same_pair & same_dir)])
    starts = np.flatnonzero(run_start)
    ends = np.concatenate([starts[1:] - 1, [n - 1]])
    run_pair = p_sorted[starts]
    nxt = run_pair[1:] == run_pair[:-1]
    e_first = np.stack([starts[:-1][nxt], starts[1:][nxt]])
    e_last = np.stack([ends[:-1][nxt], ends[1:][nxt]])
    e = np.concatenate([e_intra, e_first, e_last], 1)
    e = np.unique(np.sort(e, 0), axis=1)
    e = e[:, e[0] != e[1]]
    edge_pkt = np.concatenate([e, e[::-1]], 1)

    # pair-level stats
    flags = df["flags"].to_numpy()
    ts = df["ts"].to_numpy()
    g = pd.DataFrame({
        "p": pair,
        "len": df["length"].to_numpy(dtype=np.float64),
        "ts": ts,
        **{n_: (flags & bit) > 0 for n_, bit in
           [("urg", URG), ("syn", SYN), ("rst", RST), ("psh", PSH), ("fin", FIN), ("ece", ECE), ("ack", ACK)]},
    }).groupby("p", sort=True)
    agg = g.agg(
        urg=("urg", "sum"), syn=("syn", "sum"), rst=("rst", "sum"), psh=("psh", "sum"),
        fin=("fin", "sum"), ece=("ece", "sum"), ack=("ack", "sum"),
        avg=("len", "mean"), cnt=("len", "size"), t0=("ts", "min"), t1=("ts", "max"),
    )
    dur = np.maximum((agg["t1"] - agg["t0"]).to_numpy(), 1e-3)
    proto = df["proto"].to_numpy()[first]
    stats = np.stack([
        agg["urg"], agg["syn"], agg["rst"], agg["psh"], agg["avg"], agg["cnt"].to_numpy() / dur,
        agg["fin"], agg["ece"], agg["ack"], df["dport"].to_numpy()[first],
        proto == 0, proto == 6, proto == 17,
    ], 1).astype(np.float32)

    # labels: 1 if any attack packet, 0 if labelled and none attack, -1 if no labelled packet
    lab = df["label"].to_numpy()
    y = np.full(n_pairs, -1, dtype=np.int64)
    np.maximum.at(y, pair, lab)  # -1 < 0 < 1

    # traffic edges: shared client IP or shared server IP
    cg, _ = pd.factorize(client)
    sg, _ = pd.factorize(server)
    et = np.concatenate([_clique_edges(cg), _clique_edges(sg)], 1)
    if et.size:
        et = np.unique(et, axis=1)

    return FTGData(
        x_pkt=torch.tensor(glen[order], dtype=torch.float32).unsqueeze(1),
        edge_index_pkt=torch.tensor(edge_pkt, dtype=torch.long),
        pkt2flow=torch.tensor(p_sorted, dtype=torch.long),
        stats=torch.tensor(stats),
        edge_index=torch.tensor(et, dtype=torch.long),
        y=torch.tensor(y),
        num_nodes=n_pairs,  # traffic-graph nodes (endpoint pairs)
        slot_start=torch.tensor([slot_start], dtype=torch.float64),
        labelled_frac=torch.tensor([(lab >= 0).mean()], dtype=torch.float32),
    )


def build_ftgs(pkts: pd.DataFrame, slot_size: float = 5.0, min_labelled: float = 0.2,
               len_scale: float = 1500.0, max_pkts: int | None = None) -> list[FTGData]:
    """Split packets into time slots of `slot_size` s and build one FTG per slot.

    Slots with fewer than `min_labelled` labelled packets are dropped (default 20%).
    """
    pkts = pkts.sort_values("ts", kind="stable").reset_index(drop=True)
    if pkts.empty:
        return []
    t0 = pkts["ts"].iloc[0]
    slot = ((pkts["ts"] - t0) // slot_size).astype(np.int64).to_numpy()
    out = []
    uniq, starts = np.unique(slot, return_index=True)
    ends = np.append(starts[1:], len(pkts))
    for s, lo, hi in zip(uniq, starts, ends):
        part = pkts.iloc[lo:hi]
        if (part["label"].to_numpy() >= 0).mean() < min_labelled:
            continue
        g = build_slot(part, t0 + s * slot_size, slot_size, len_scale, max_pkts)
        if (g.y >= 0).any():
            out.append(g)
    return out
