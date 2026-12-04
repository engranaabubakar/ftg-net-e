import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from ftgnet.graphs import N_STATS, build_ftgs, build_slot
from ftgnet.models import FTGNet, ModelConfig
from ftgnet.packets import label_packets
from ftgnet.synthetic import make_trace
from ftgnet.train import FTGNetE, Member, TrainConfig, compute_metrics, default_members, predict, scale_stats

FIG1 = [60, -74, 66, 182, 54, -71, -590, -590, -720, 72, 60, -54, -70]


def _pkts(lengths, c="10.0.0.1", s="10.0.0.2", t0=0.0, label=0):
    rows = []
    for i, ln in enumerate(lengths):
        up = ln > 0
        rows.append((t0 + i * 0.01, c if up else s, s if up else c, 1234 if up else 80, 80 if up else 1234,
                     6, abs(ln), 0x10, label))
    return pd.DataFrame(rows, columns=["ts", "src", "dst", "sport", "dport", "proto", "length", "flags", "label"])


def test_flow_graph_minigroup_edges():
    g = build_slot(_pkts(FIG1), 0.0, 5.0, len_scale=1.0)
    assert g.x_pkt.squeeze(1).tolist() == FIG1
    got = {tuple(sorted(e)) for e in g.edge_index_pkt.t().tolist()}
    expected = {(2, 3), (3, 4), (5, 6), (6, 7), (7, 8), (9, 10), (11, 12),  # inside mini-groups
                (0, 1), (1, 2), (1, 4), (2, 5), (4, 8), (5, 9), (8, 10), (9, 11), (10, 12)}  # first/last links
    assert got == expected
    assert g.edge_index_pkt.size(1) == 2 * len(expected)  # undirected


def test_max_pkts_caps_flow_graph_only():
    g = build_slot(_pkts(FIG1), 0.0, 5.0, len_scale=1.0, max_pkts=5)
    assert g.x_pkt.squeeze(1).tolist() == FIG1[:5]
    assert g.edge_index_pkt.max() < 5
    assert g.stats[0, 8] == len(FIG1)  # ACK count still over all packets


def test_traffic_graph_edges_and_labels():
    df = pd.concat([
        _pkts([60, -60], "1.1.1.1", "9.9.9.9", 0.0, 0),   # pair 0
        _pkts([60, -60], "2.2.2.2", "9.9.9.9", 0.1, 1),   # pair 1: same server as 0
        _pkts([60], "1.1.1.1", "8.8.8.8", 0.2, -1),       # pair 2: same client as 0, unlabelled
        _pkts([60], "3.3.3.3", "7.7.7.7", 0.3, 0),        # pair 3: isolated
    ]).sort_values("ts")
    g = build_slot(df, 0.0, 5.0)
    assert g.y.tolist() == [0, 1, -1, 0]
    got = {tuple(e) for e in g.edge_index.t().tolist()}
    assert got == {(0, 1), (1, 0), (0, 2), (2, 0)}
    assert g.stats.shape == (4, N_STATS)


def test_batching_offsets():
    graphs = build_ftgs(make_trace(duration=30, seed=1), 5.0)
    b = next(iter(DataLoader(graphs[:3], batch_size=3)))
    assert b.pkt2flow.max() == b.y.size(0) - 1
    assert b.edge_index_pkt.max() < b.x_pkt.size(0)
    assert b.edge_index.max() < b.y.size(0)


def test_label_packets_from_csv(tmp_path):
    pk = _pkts([60, -60, 60], "1.1.1.1", "9.9.9.9", 1499432160.0, -1)  # 2017-07-07 12:56 UTC
    csv = tmp_path / "f.csv"
    pd.DataFrame({" Source IP": ["9.9.9.9"], " Destination IP": ["1.1.1.1"], " Timestamp": ["7/7/2017 9:56"],
                  " Flow Duration": [1_000_000], " Label": ["DDoS"]}).to_csv(csv, index=False)
    out = label_packets(pk, [str(csv)], tz_offset_hours=3, tolerance_s=1)
    assert out.label.tolist() == [1, 1, 1]
    out = label_packets(pk, [str(csv)], tz_offset_hours=0, tolerance_s=1)
    assert out.label.tolist() == [-1, -1, -1]


def test_ftgnet_learns_synthetic():
    graphs = build_ftgs(make_trace(duration=150, seed=0), 5.0)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(graphs))
    tr, va, te = [[graphs[i] for i in part] for part in np.split(idx, [18, 24])]
    (tr, va, te), _ = scale_stats(tr, va, te)
    model = __import__("ftgnet.train", fromlist=["train_model"]).train_model(
        ModelConfig(), TrainConfig(lr=1e-2, epochs=40, patience=40, batch_size=4, pos_weight="auto"),
        tr, va, log=lambda *_: None)
    y, p, _ = predict(model, te)
    m = compute_metrics(y, p)  # structure only
    assert m["roc_auc"] > 0.95 and m["f1"] > 0.6


def test_ensemble_runs_bagging_and_boosting():
    graphs = build_ftgs(make_trace(duration=60, seed=2), 5.0)
    (tr, va), _ = scale_stats(graphs[:8], graphs[8:])
    members = [Member(m.model, TrainConfig(lr=m.train.lr, epochs=2, patience=2, batch_size=4))
               for m in default_members()]
    for sampling, combine in [("bagging", "soft"), ("none", "rank"), ("boosting", "soft")]:
        ens = FTGNetE(members, sampling, combine, feature_frac=0.5, log=lambda *_: None).fit(tr, va)
        y, p, _ = ens.predict(va)
        assert len(ens.models) == 3 and abs(sum(ens.weights) - 1) < 1e-6
        assert p.shape == y.shape and ((p >= 0) & (p <= 1)).all()


def test_label_packets_rules():
    from ftgnet.packets import label_packets_rules
    df = pd.concat([_pkts([60, -60], "6.6.6.6", "9.9.9.9", 10.0), _pkts([60], "1.1.1.1", "9.9.9.9", 10.5),
                    _pkts([60], "6.6.6.6", "9.9.9.9", 50.0)])
    out = label_packets_rules(df, [{"attackers": ["6.6.6.6"], "victims": ["9.9.9.9"], "start": 0, "end": 20}])
    assert out.label.tolist() == [1, 1, 0, 0]


def test_read_pcap_roundtrip(tmp_path):
    import socket

    import dpkt

    from ftgnet.packets import read_pcap
    path = tmp_path / "t.pcap"
    with open(path, "wb") as fh:
        w = dpkt.pcap.Writer(fh)
        for i, (s, d, fl) in enumerate([("10.0.0.1", "10.0.0.2", dpkt.tcp.TH_SYN),
                                         ("10.0.0.2", "10.0.0.1", dpkt.tcp.TH_SYN | dpkt.tcp.TH_ACK)]):
            tcp = dpkt.tcp.TCP(sport=1234 if i == 0 else 80, dport=80 if i == 0 else 1234, flags=fl)
            ip = dpkt.ip.IP(src=socket.inet_aton(s), dst=socket.inet_aton(d), p=6, data=tcp)
            ip.len = len(bytes(ip))
            w.writepkt(bytes(dpkt.ethernet.Ethernet(type=dpkt.ethernet.ETH_TYPE_IP, data=ip)), ts=100.0 + i)
    df = read_pcap(str(path))
    assert df[["src", "dst", "sport", "dport", "proto", "flags"]].values.tolist() == [
        ["10.0.0.1", "10.0.0.2", 1234, 80, 6, 0x02], ["10.0.0.2", "10.0.0.1", 80, 1234, 6, 0x12]]
    assert (df.length == 40).all() and (df.label == -1).all()


def test_scale_stats_does_not_mutate_input():
    graphs = build_ftgs(make_trace(duration=20, seed=3), 5.0)
    before = graphs[0].stats.clone()
    scale_stats(graphs)
    assert torch.equal(graphs[0].stats, before)
