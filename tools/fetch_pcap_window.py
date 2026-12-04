"""Download only a time window of a large remote pcap/pcapng via HTTP range requests.

Binary-searches file offsets by packet timestamp (small range reads), then streams the byte range
between two record boundaries into a valid capture (original file header + records).

    python tools/fetch_pcap_window.py URL --start 2017-07-07T18:46:00 --end 2017-07-07T19:26:00 --out data/raw/fri.pcapng
    python tools/fetch_pcap_window.py URL --start ... --end ... --dry-run     # only report the byte range
Times are UTC. pcapng: little-endian, single microsecond-resolution interface (as CIC-IDS2017).
"""
from __future__ import annotations

import argparse
import struct
import sys
import urllib.request
from datetime import datetime, timezone

CHUNK = 1 << 18
UA = {"User-Agent": "ftgnet-fetch"}


def _local(url: str) -> bool:
    return not url.startswith(("http://", "https://"))


def _get(url: str, lo: int, hi: int) -> bytes:
    if _local(url):
        with open(url, "rb") as fh:
            fh.seek(lo)
            return fh.read(hi - lo + 1)
    req = urllib.request.Request(url, headers={"Range": f"bytes={lo}-{hi}", **UA})
    with urllib.request.urlopen(req, timeout=120) as r:
        if r.status != 206:
            raise RuntimeError(f"server ignored Range (status {r.status})")
        return r.read()


def _size(url: str) -> int:
    if _local(url):
        import os
        return os.path.getsize(url)
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0", **UA})
    with urllib.request.urlopen(req, timeout=120) as r:
        return int(r.headers["Content-Range"].rsplit("/", 1)[1])


class Capture:
    def __init__(self, url: str):
        self.url, self.size = url, _size(url)
        head = _get(url, 0, 4095)
        if head[:4] == b"\x0a\x0d\x0d\x0a":
            if head[8:12] != b"\x4d\x3c\x2b\x1a":
                raise ValueError("only little-endian pcapng supported")
            self.ng = True
            p = 0  # copy SHB + IDB(s) up to the first packet block
            while struct.unpack("<I", head[p:p + 4])[0] != 6:
                p += struct.unpack("<I", head[p + 4:p + 8])[0]
            self.header, first = head[:p], p
        elif head[:4] == b"\xd4\xc3\xb2\xa1":
            self.ng, self.header, first = False, head[:24], 24
        else:
            raise ValueError("unsupported capture format")
        self.first = first
        self.t_first = self._rec(head, first)[0]

    def _rec(self, buf: bytes, p: int):
        """(timestamp or None, record length) of the record at p, or None if implausible/truncated."""
        if self.ng:
            if p + 28 > len(buf):
                return None
            typ, ln = struct.unpack("<II", buf[p:p + 8])
            if typ not in (1, 2, 3, 4, 5, 6) or ln < 12 or ln % 4 or ln > 262144 + 64:
                return None
            if p + ln <= len(buf) and struct.unpack("<I", buf[p + ln - 4:p + ln])[0] != ln:
                return None
            if typ != 6:
                return None, ln
            hi_, lo_, cap, orig = struct.unpack("<IIII", buf[p + 12:p + 28])
            if cap > orig or cap + 32 > ln:
                return None
            return ((hi_ << 32) | lo_) / 1e6, ln
        if p + 16 > len(buf):
            return None
        s, us, incl, orig = struct.unpack("<IIII", buf[p:p + 16])
        if us >= 1_000_000 or not 0 < incl <= orig <= 262144:
            return None
        return s + us / 1e6, 16 + incl

    def _sane_ts(self, t):
        return t is None or self.t_first - 1 <= t <= self.t_first + 7 * 86400

    def _boundary(self, buf: bytes, p: int, depth: int = 4) -> bool:
        for k in range(depth):
            r = self._rec(buf, p)
            if r is None:
                return k > 0 and p + 28 > len(buf)
            if not self._sane_ts(r[0]):
                return False
            p += r[1]
        return True

    def record_at(self, off: int) -> tuple[int, float]:
        """First packet-record boundary at or after `off` and its timestamp."""
        off = max(off, self.first)
        if self.ng:
            off += -off % 4  # pcapng blocks are 32-bit aligned
        if off >= self.size:
            return self.size, float("inf")
        buf = _get(self.url, off, min(off + CHUNK, self.size) - 1)
        for p in range(0, len(buf) - 28, 4 if self.ng else 1):
            if self._boundary(buf, p):
                while p < len(buf):  # skip non-packet blocks
                    r = self._rec(buf, p)
                    if r is None:
                        break
                    if r[0] is not None:
                        return off + p, r[0]
                    p += r[1]
        raise RuntimeError(f"no record boundary near offset {off}")

    def offset_for(self, t: float) -> int:
        """Boundary of the first packet with timestamp >= t (binary search, then linear scan)."""
        lo, hi = self.first, self.size
        while hi - lo > CHUNK:
            mid = (lo + hi) // 2
            rec, ts = self.record_at(mid)
            if ts < t:
                lo = rec + 1
            else:
                hi = mid
        rec, ts = self.record_at(lo)
        while ts < t:
            buf = _get(self.url, rec, min(rec + CHUNK, self.size) - 1)
            p = 0
            while True:
                r = self._rec(buf, p)
                if r is None or p + r[1] > len(buf):
                    break
                if r[0] is not None and r[0] >= t:
                    return rec + p
                p += r[1]
            if p == 0 or rec + p >= self.size:
                return self.size
            rec += p
        return rec


def _utc(s: str) -> float:
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--start", required=True, help="UTC, ISO format")
    ap.add_argument("--end", required=True, help="UTC, ISO format")
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cap = Capture(a.url)
    lo, hi = cap.offset_for(_utc(a.start)), cap.offset_for(_utc(a.end))
    print(f"file {cap.size / 1e9:.3f} GB ({'pcapng' if cap.ng else 'pcap'}), "
          f"first packet {datetime.fromtimestamp(cap.t_first, timezone.utc)}")
    print(f"window bytes {lo}..{hi} = {(hi - lo) / 1e9:.3f} GB")
    if a.dry_run or not a.out:
        return
    done = 0
    if _local(a.url):
        with open(a.out, "wb") as fh, open(a.url, "rb") as src:
            fh.write(cap.header)
            src.seek(lo)
            left = hi - lo
            while left > 0 and (chunk := src.read(min(1 << 24, left))):
                fh.write(chunk)
                left -= len(chunk)
        print(f"saved {a.out}")
        return
    with open(a.out, "wb") as fh:
        fh.write(cap.header)
        req = urllib.request.Request(a.url, headers={"Range": f"bytes={lo}-{hi - 1}", **UA})
        with urllib.request.urlopen(req, timeout=300) as r:
            while chunk := r.read(1 << 22):
                fh.write(chunk)
                done += len(chunk)
                print(f"\r{done / 1e9:.2f}/{(hi - lo) / 1e9:.2f} GB", end="", file=sys.stderr)
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
