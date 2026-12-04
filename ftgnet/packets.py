"""Packet table: pcap -> DataFrame, and CIC-IDS CSV labelling.

Packet table columns:
    ts (float, epoch s), src, dst (str IP), sport, dport (int), proto (int),
    length (int, IP total length), flags (int, TCP flag bits), label (int: 1 attack, 0 benign, -1 unlabelled)
"""
from __future__ import annotations

import socket
from collections import defaultdict

import numpy as np
import pandas as pd

COLUMNS = ["ts", "src", "dst", "sport", "dport", "proto", "length", "flags", "label"]

# TCP flag bits
FIN, SYN, RST, PSH, ACK, URG, ECE = 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40


def _ip_str(raw: bytes) -> str:
    fam = socket.AF_INET if len(raw) == 4 else socket.AF_INET6
    return socket.inet_ntop(fam, raw)


def read_pcap(path: str, max_packets: int | None = None) -> pd.DataFrame:
    """Parse an Ethernet pcap/pcapng into the packet table (IPv4/IPv6 only)."""
    import dpkt

    rows = {c: [] for c in COLUMNS[:-1]}
    with open(path, "rb") as fh:
        try:
            reader = dpkt.pcap.Reader(fh)
        except ValueError:
            fh.seek(0)
            reader = dpkt.pcapng.Reader(fh)
        for n, (ts, buf) in enumerate(reader):
            if max_packets is not None and n >= max_packets:
                break
            try:
                eth = dpkt.ethernet.Ethernet(buf)
            except (dpkt.UnpackError, IndexError):
                continue
            ip = eth.data
            if isinstance(ip, dpkt.ip.IP):
                length, proto = ip.len, ip.p
            elif isinstance(ip, dpkt.ip6.IP6):
                length, proto = ip.plen + 40, ip.nxt
            else:
                continue
            l4 = ip.data
            sport = dport = flags = 0
            if isinstance(l4, (dpkt.tcp.TCP, dpkt.udp.UDP)):
                sport, dport = l4.sport, l4.dport
                if isinstance(l4, dpkt.tcp.TCP):
                    flags = l4.flags
            rows["ts"].append(float(ts))
            rows["src"].append(_ip_str(ip.src))
            rows["dst"].append(_ip_str(ip.dst))
            rows["sport"].append(sport)
            rows["dport"].append(dport)
            rows["proto"].append(proto)
            rows["length"].append(length)
            rows["flags"].append(flags)
    df = pd.DataFrame(rows)
    df["label"] = -1
    return df.sort_values("ts", kind="stable").reset_index(drop=True)


def _norm_cols(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df


def _in_union(t: np.ndarray, iv: np.ndarray) -> np.ndarray:
    """Boolean mask: t inside the union of closed intervals iv[:, (start, end)]."""
    iv = iv[np.argsort(iv[:, 0])]
    starts, ends = [iv[0, 0]], [iv[0, 1]]
    for s, e in iv[1:]:
        if s <= ends[-1]:
            ends[-1] = max(ends[-1], e)
        else:
            starts.append(s)
            ends.append(e)
    starts, ends = np.asarray(starts), np.asarray(ends)
    k = np.searchsorted(starts, t, side="right") - 1
    return (k >= 0) & (t <= ends[np.clip(k, 0, None)])


def label_packets_rules(pkts: pd.DataFrame, rules: list[dict]) -> pd.DataFrame:
    """Label from published attack tables (e.g. CSE-CIC-IDS2018, whose CSVs have no IPs).

    rules: [{"attackers": [ip...], "victims": [ip...], "start": utc_epoch, "end": utc_epoch}, ...]
    Packets between an attacker and a victim inside a rule window -> 1; every other packet -> 0.
    """
    src, dst, ts = pkts["src"].to_numpy(), pkts["dst"].to_numpy(), pkts["ts"].to_numpy()
    labels = np.zeros(len(pkts), dtype=np.int64)
    for r in rules:
        att, vic = set(r["attackers"]), set(r["victims"])
        s_att = np.isin(src, list(att))
        d_att = np.isin(dst, list(att))
        s_vic = np.isin(src, list(vic))
        d_vic = np.isin(dst, list(vic))
        hit = ((s_att & d_vic) | (d_att & s_vic)) & (ts >= r["start"]) & (ts <= r["end"])
        labels[hit] = 1
    out = pkts.copy()
    out["label"] = labels
    return out


def label_packets(
    pkts: pd.DataFrame,
    csv_paths: list[str],
    tz_offset_hours: float = 0.0,
    pm_fix: bool = False,
    tolerance_s: float = 60.0,
    benign_label: str = "BENIGN",
) -> pd.DataFrame:
    """Label packets from CICFlowMeter CSVs (needs Source IP, Destination IP, Timestamp, Flow Duration, Label).

    A packet is attack (1) if its unordered IP pair and time fall in an attack flow interval,
    benign (0) if they fall only in benign intervals, otherwise unlabelled (-1).
    CSV timestamps are local time: tz_offset_hours converts them to UTC (CIC-IDS2017: +3).
    pm_fix adds 12 h to hours < 8 (CIC-IDS2017 afternoon files use a 12-hour clock without AM/PM).
    """
    frames = []
    for p in csv_paths:
        df = _norm_cols(pd.read_csv(p, low_memory=False, encoding="latin-1"))
        need = {"source_ip", "destination_ip", "timestamp", "flow_duration", "label"}
        missing = need - set(df.columns)
        if missing:
            raise ValueError(f"{p}: missing columns {sorted(missing)}")
        frames.append(df[list(need)].dropna())
    flows = pd.concat(frames, ignore_index=True)
    t = pd.to_datetime(flows["timestamp"], format="mixed", dayfirst=False, errors="coerce")
    ok = t.notna()
    flows, t = flows[ok], t[ok]
    if pm_fix:
        t = t + pd.to_timedelta(np.where(t.dt.hour < 8, 12, 0), unit="h")
    start = (t - pd.Timestamp("1970-01-01")).dt.total_seconds() + tz_offset_hours * 3600
    dur = pd.to_numeric(flows["flow_duration"], errors="coerce").fillna(0).clip(lower=0) / 1e6
    is_attack = flows["label"].astype(str).str.strip().str.upper() != benign_label.upper()

    intervals: dict[tuple, list] = defaultdict(list)
    for a, b, s, d, att in zip(flows["source_ip"], flows["destination_ip"], start, dur, is_attack):
        key = (a, b) if a <= b else (b, a)
        intervals[key].append((s - tolerance_s, s + d + tolerance_s, bool(att)))

    labels = np.full(len(pkts), -1, dtype=np.int64)
    src, dst, ts = pkts["src"].to_numpy(), pkts["dst"].to_numpy(), pkts["ts"].to_numpy()
    pair_idx: dict[tuple, list] = defaultdict(list)
    for i, (a, b) in enumerate(zip(src, dst)):
        pair_idx[(a, b) if a <= b else (b, a)].append(i)
    for key, idx in pair_idx.items():
        iv = intervals.get(key)
        if not iv:
            continue
        arr = np.asarray(iv, dtype=np.float64)
        idx = np.asarray(idx)
        pt = ts[idx]
        labels[idx[_in_union(pt, arr[:, :2])]] = 0
        att = arr[arr[:, 2] > 0, :2]
        if len(att):
            labels[idx[_in_union(pt, att)]] = 1
    out = pkts.copy()
    out["label"] = labels
    return out
