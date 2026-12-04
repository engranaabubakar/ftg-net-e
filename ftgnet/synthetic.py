"""Small synthetic packet trace (benign TCP sessions + SYN/HTTP floods) for tests and smoke runs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .packets import ACK, FIN, PSH, SYN


def make_trace(duration: float = 120.0, n_clients: int = 30, n_servers: int = 5, n_attackers: int = 10,
               attack_window: tuple[float, float] = (30.0, 90.0), seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    clients = [f"10.0.0.{i + 1}" for i in range(n_clients)]
    servers = [f"192.168.1.{i + 1}" for i in range(n_servers)]
    attackers = [f"172.16.{i // 250}.{i % 250 + 1}" for i in range(n_attackers)]
    rows = []

    def add(ts, s, d, sp, dp, ln, fl, lab):
        rows.append((ts, s, d, sp, dp, 6, ln, fl, lab))

    # benign sessions: handshake, request/response exchange, close
    t = 0.0
    while t < duration:
        t += rng.exponential(0.15)
        c, s = rng.choice(clients), rng.choice(servers)
        sp, dp = int(rng.integers(1024, 65535)), int(rng.choice([80, 443, 22]))
        tt = t
        for fl, fwd, ln in [(SYN, 1, 60), (SYN | ACK, 0, 60), (ACK, 1, 52)]:
            tt += rng.exponential(0.01)
            add(tt, c if fwd else s, s if fwd else c, sp if fwd else dp, dp if fwd else sp, ln, fl, 0)
        for _ in range(int(rng.integers(1, 6))):
            tt += rng.exponential(0.05)
            add(tt, c, s, sp, dp, int(rng.integers(80, 600)), PSH | ACK, 0)
            for _ in range(int(rng.integers(1, 5))):
                tt += rng.exponential(0.01)
                add(tt, s, c, dp, sp, int(rng.integers(500, 1500)), ACK, 0)
        tt += rng.exponential(0.02)
        add(tt, c, s, sp, dp, 52, FIN | ACK, 0)
        add(tt + 0.01, s, c, dp, sp, 52, FIN | ACK, 0)

    # attacks on servers[0]: SYN flood (no completion) and HTTP GET flood (short, repeated)
    victim = servers[0]
    a0, a1 = attack_window
    t = a0
    while t < a1:
        t += rng.exponential(0.004)
        a = rng.choice(attackers)
        sp = int(rng.integers(1024, 65535))
        if rng.random() < 0.6:
            add(t, a, victim, sp, 80, 60, SYN, 1)
            if rng.random() < 0.3:
                add(t + 0.001, victim, a, 80, sp, 60, SYN | ACK, 1)
        else:
            add(t, a, victim, sp, 80, int(rng.integers(100, 140)), PSH | ACK, 1)
            add(t + 0.002, victim, a, 80, sp, 52, ACK, 1)

    df = pd.DataFrame(rows, columns=["ts", "src", "dst", "sport", "dport", "proto", "length", "flags", "label"])
    df["ts"] += 1.5e9
    return df.sort_values("ts", kind="stable").reset_index(drop=True)
