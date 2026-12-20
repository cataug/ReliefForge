#!/usr/bin/env python3
"""ReliefForge Lite. Python 3.9+, standard library only.

Data sources:
Micro-Topo: Siemens (2023), doi:10.25835/pngok8op, CC BY-NC 3.0.
Ti6Al4V: Moreira et al. (2024), doi:10.17632/8df2swps9b.1, CC BY 4.0.
VISION Datasets: Bai et al. (2023), arXiv:2306.07890, gated HF dataset.
"""
import argparse
import csv
import getpass
import gzip
import hashlib
import http.client
import io
import os
import sys
import time
import zipfile
import zlib
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

M = 1 << 20
LUH = "https://data.uni-hannover.de"
VAULT = LUH + "/vault/imr/siemens/micro-topo/"
CSV_URL = LUH + "/dataset/89bc917c-038e-445e-ba9a-b95dd87c0515/resource/6d7b61e8-5e11-474a-a7b4-bc3da323cd31/download/dataset.csv"
CSV_SHA = "ed4fa7ae74664bb2f9b84c76730620f524d74292f23aa15a217825290659e6cd"
PARTS = (11305407775, 10375998626, 7954648087, 7693631859, 7510407323, 7455091727,
         7170560091, 7469627233, 19921831609, 7774751099, 9196623565, 7721848792)
TI = "https://data.mendeley.com/public-api/zip/8df2swps9b/download/1"
HF = "https://huggingface.co/datasets/VISION-Workshop/VISION-Datasets"
GROOVE = HF + "/resolve/bc14e85d80c1ba9fedb7b3e8164d1800a805bf57/Groove.tar.gz"
GROOVE_BYTES = 51370706

def fetch(url, n, span=None, token=None):
    headers = {"User-Agent": "ReliefForge/1.0", "Accept-Encoding": "identity"}
    if span:
        lo, hi, total = span
        headers["Range"] = f"bytes={lo}-{hi-1}"
    req = Request(url, headers=headers)
    if token:
        req.add_unredirected_header("Authorization", "Bearer " + token)
    for attempt in range(4):
        try:
            with urlopen(req, timeout=45) as r:
                if span and (r.status != 206 or r.headers.get("Content-Range") != f"bytes {lo}-{hi-1}/{total}"):
                    raise ValueError("Server did not return the requested byte range. Full ZIP download refused.")
                if not span and r.status != 200:
                    raise ValueError(f"Unexpected HTTP status {r.status}")
                data = r.read(n + 1)
                if len(data) != n:
                    raise OSError(f"Expected {n} bytes, received {len(data)}")
                return data
        except (OSError, URLError, http.client.HTTPException) as e:
            if attempt == 3 or isinstance(e, HTTPError) and e.code in (401, 403, 404):
                raise
            print(f"  retry {attempt+1}/3 ({type(e).__name__})", flush=True)
            time.sleep(2 ** attempt)

class RangeFile(io.RawIOBase):
    """Seekable view of a remote ZIP. No request may read over 8 MiB."""
    def __init__(self, url, size):
        self.url, self.size, self.pos = url, size, 0
        self.base, self.buf = 0, b""

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        p = (0, self.pos, self.size)[whence] + offset
        if p < 0:
            raise OSError("Negative seek")
        self.pos = p
        return p

    def cache(self, start, stop, ahead=0):
        if self.base <= start and stop <= self.base + len(self.buf):
            return
        stop = min(self.size, max(stop, start + ahead))
        if not 0 < stop - start <= 8*M:
            raise ValueError("Range exceeds the Lite limit")
        self.buf = fetch(self.url, stop-start, (start, stop, self.size))
        self.base = start

    def read(self, n=-1):
        p = self.pos
        end = self.size if n < 0 else min(self.size, p+n)
        if end <= p:
            return b""
        if p >= self.size - M:
            self.cache(self.size-M, self.size)
        else:
            self.cache(p, end)
        self.pos = end
        return self.buf[p-self.base:end-self.base]

def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.part")
    try:
        temp.write_bytes(data)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)

def copy_members(archive, entries, ahead):
    count = 0
    for info, path in sorted(entries, key=lambda x: x[0].header_offset):
        if path.is_file() and path.stat().st_size == info.file_size and zlib.crc32(path.read_bytes()) == info.CRC:
            continue
        fp = archive.fp
        start = info.header_offset
        fp.cache(start, min(fp.size, start + info.compress_size + 1024), ahead)
        save(path, archive.read(info))
        count += 1
        if count % 10 == 0:
            print(f"  saved {count} new files", flush=True)
    return count

def micro(root, n):
    folder = root / "MicroTopo"
    meta = folder / "dataset.csv"
    raw = meta.read_bytes() if meta.is_file() else b""
    if hashlib.sha256(raw).hexdigest() != CSV_SHA:
        raw = fetch(CSV_URL, 5540869)
        if hashlib.sha256(raw).hexdigest() != CSV_SHA:
            raise ValueError("LUH metadata changed")
        save(meta, raw)
    rows = [r for r in csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
            if r["material"] and r["processing"] and r["sample_name"]
            and (r["img_columns"], r["img_rows"], float(r["lens_magnification"])) == ("1024", "768", 20)]
    rows.sort(key=lambda r: hashlib.sha256(r["path_rgb"].encode()).digest())
    selected, materials, methods, combos = [], Counter(), Counter(), Counter()
    for _ in range(n):
        r = min(rows, key=lambda x: (materials[x["material"]], methods[x["processing"]],
                                     combos[x["material"], x["processing"]]))
        selected.append(r)
        materials[r["material"]] += 1
        methods[r["processing"]] += 1
        combos[r["material"], r["processing"]] += 1
        rows = [x for x in rows if x["sample_name"] != r["sample_name"]]
    keys = ("path_rgb", "path_height")
    wanted = {r[k] for r in selected for k in keys}
    for i, size in enumerate(PARTS, 1):
        if not wanted:
            break
        print(f"[MicroTopo] remote index {i}/12", flush=True)
        with zipfile.ZipFile(RangeFile(VAULT + f"measurement_data_part_{i}.zip", size)) as z:
            hits = [(x, folder / "npy" / Path(x.filename).name)
                    for x in z.infolist() if Path(x.filename).name in wanted]
            count = copy_members(z, hits, 0)
            wanted.difference_update(p.name for _, p in hits)
            print(f"  matched {len(hits)}, downloaded {count}", flush=True)
    if wanted:
        raise ValueError(f"{len(wanted)} NPY files missing")
    out = io.StringIO()
    cols = [k for k in selected[0] if k not in ("path_laser", "path_lcolor")]
    writer = csv.DictWriter(out, cols, extrasaction="ignore")
    writer.writeheader()
    for r in selected:
        writer.writerow({**r, **{k: "npy/" + r[k] for k in keys}})
    save(folder / f"subset_{n}.csv", out.getvalue().encode())
    print(f"[MicroTopo OK] {n} specimens, {2*n} NPY, {len(materials)} materials, {len(methods)} processes")

def titanium(root):
    folder = root / "Ti6Al4V"
    with zipfile.ZipFile(RangeFile(TI, 636486195)) as z:
        groups, entries = Counter(), []
        for info in z.infolist():
            parts = Path(info.filename).parts[1:]
            if len(parts) < 2 or ".." in parts:
                continue
            group, suffix = parts[0], Path(parts[-1]).suffix.lower()
            if (group == "Surfaces" and suffix == ".sur") or (group in ("Mean Profiles", "Roughness Parameters") and suffix == ".csv"):
                groups[group] += 1
                entries.append((info, folder.joinpath(*parts)))
        if groups != {"Surfaces": 46, "Mean Profiles": 46, "Roughness Parameters": 94}:
            raise ValueError(f"Unexpected Ti6Al4V inventory: {groups}")
        count = copy_members(z, entries, 2*M)
    print(f"[Ti6Al4V OK] {len(entries)} files, downloaded {count}")

def vision(root, ask, optional):
    target = root / "VISION" / "Groove.tar.gz"
    def check(data):
        if len(data) != GROOVE_BYTES:
            raise ValueError("Wrong Groove archive size")
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as f:
            while f.read(M):
                pass
    if target.is_file():
        try:
            check(target.read_bytes())
            print("[VISION OK] Groove already verified")
            return
        except (OSError, EOFError, ValueError, zlib.error):
            pass
    hfhome = Path(os.getenv("HF_HOME") or Path(os.getenv("XDG_CACHE_HOME") or Path.home()/".cache")/"huggingface")
    tokenfile = Path(os.getenv("HF_TOKEN_PATH") or hfhome/"token").expanduser()
    token = getpass.getpass("HF read token: ").strip() if ask else os.getenv("HF_TOKEN", "").strip()
    if not token and tokenfile.is_file():
        token = tokenfile.read_text().strip()
    if not token:
        if optional:
            print("[VISION SKIPPED] No HF token. Run --only vision --ask-token after accepting access.")
            return
        raise ValueError(f"Groove requires accepted terms at {HF} and an HF read token (use --ask-token)")
    data = fetch(GROOVE, GROOVE_BYTES, token=token)
    check(data)
    save(target, data)
    print("[VISION OK] Groove.tar.gz")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path.home() / "ReliefForge")
    p.add_argument("--pairs", type=int, choices=range(1, 33), default=32, metavar="1..32")
    p.add_argument("--only", choices=("all", "micro", "ti", "vision"), default="all")
    p.add_argument("--ask-token", action="store_true")
    a = p.parse_args()
    root = a.root.expanduser()
    root.mkdir(parents=True, exist_ok=True)
    print("Root:", root, flush=True)
    jobs = {"ti": lambda: titanium(root), "micro": lambda: micro(root, a.pairs),
            "vision": lambda: vision(root, a.ask_token, a.only == "all")}
    failed = []
    for name, job in jobs.items():
        if a.only in ("all", name):
            print(f"[START] {name}", flush=True)
            try:
                job()
            except Exception as e:
                failed.append(name)
                print(f"[INCOMPLETE] {name}: {e}", file=sys.stderr, flush=True)
    if failed:
        print("Retry --only for:", ", ".join(failed), flush=True)
    return int(bool(failed))

if __name__ == "__main__":
    raise SystemExit(main())
