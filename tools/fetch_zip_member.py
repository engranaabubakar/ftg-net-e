"""List or extract one member of a large remote zip via HTTP range requests (no full download).

    python tools/fetch_zip_member.py URL --list [--grep 172.31.69.28]
    python tools/fetch_zip_member.py URL --member "pcap/UCAP172.31.69.28 part 1" --out data/raw/victim.pcap
"""
from __future__ import annotations

import argparse
import struct
import sys
import urllib.request
import zlib

UA = {"User-Agent": "ftgnet-fetch"}


def _get(url, lo, hi):
    req = urllib.request.Request(url, headers={"Range": f"bytes={lo}-{hi}", **UA})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def central_directory(url):
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0", **UA})
    with urllib.request.urlopen(req, timeout=120) as r:
        size = int(r.headers["Content-Range"].rsplit("/", 1)[1])
    tail = _get(url, max(0, size - 65600), size - 1)
    i = tail.rfind(b"PK\x05\x06")
    n, cd_size, cd_off = struct.unpack("<HII", tail[i + 10:i + 20])
    if 0xFFFFFFFF in (cd_size, cd_off) or n == 0xFFFF:
        j = tail.rfind(b"PK\x06\x06")
        n, cd_size, cd_off = struct.unpack("<QQQ", tail[j + 32:j + 56])
    cd = _get(url, cd_off, cd_off + cd_size - 1)
    out, p = [], 0
    while cd[p:p + 4] == b"PK\x01\x02":
        meth = struct.unpack("<H", cd[p + 10:p + 12])[0]
        csz, usz = struct.unpack("<II", cd[p + 20:p + 28])
        fl, el, cl = struct.unpack("<HHH", cd[p + 28:p + 34])
        off = struct.unpack("<I", cd[p + 42:p + 46])[0]
        name = cd[p + 46:p + 46 + fl].decode("utf-8", "replace")
        ex, q = cd[p + 46 + fl:p + 46 + fl + el], 0
        while q + 4 <= len(ex):
            hid, hl = struct.unpack("<HH", ex[q:q + 4])
            if hid == 1:  # zip64 extra: fields present only when the 32-bit one is saturated
                vals = list(struct.unpack("<" + "Q" * (hl // 8), ex[q + 4:q + 4 + hl // 8 * 8]))
                if usz == 0xFFFFFFFF:
                    usz = vals.pop(0)
                if csz == 0xFFFFFFFF:
                    csz = vals.pop(0)
                if off == 0xFFFFFFFF:
                    off = vals.pop(0)
            q += 4 + hl
        out.append({"name": name, "method": meth, "csize": csz, "usize": usz, "offset": off})
        p += 46 + fl + el + cl
    return out


def extract(url, m, out_path):
    lh = _get(url, m["offset"], m["offset"] + 29)
    fl, el = struct.unpack("<HH", lh[26:30])
    lo = m["offset"] + 30 + fl + el
    req = urllib.request.Request(url, headers={"Range": f"bytes={lo}-{lo + m['csize'] - 1}", **UA})
    if m["method"] not in (0, 8):
        raise ValueError(f"unsupported compression method {m['method']}")
    dec = zlib.decompressobj(-15) if m["method"] == 8 else None
    got = written = 0
    with urllib.request.urlopen(req, timeout=300) as r, open(out_path, "wb") as fh:
        while chunk := r.read(1 << 22):
            got += len(chunk)
            data = dec.decompress(chunk) if dec else chunk
            fh.write(data)
            written += len(data)
            print(f"\rdownloaded {got / 1e9:.2f}/{m['csize'] / 1e9:.2f} GB, written {written / 1e9:.2f} GB",
                  end="", file=sys.stderr)
        if dec:
            rest = dec.flush()
            fh.write(rest)
            written += len(rest)
    if written != m["usize"]:
        raise RuntimeError(f"size mismatch: wrote {written}, expected {m['usize']}")
    print(f"\nsaved {out_path} ({written / 1e9:.2f} GB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--grep", default="")
    ap.add_argument("--member")
    ap.add_argument("--out")
    a = ap.parse_args()
    members = central_directory(a.url)
    if a.list:
        for m in members:
            if a.grep in m["name"]:
                print(f"{m['csize'] / 1e9:8.3f} GB -> {m['usize'] / 1e9:8.3f} GB  {m['name']}")
        return
    m = next(x for x in members if x["name"] == a.member)
    extract(a.url, m, a.out)


if __name__ == "__main__":
    main()
