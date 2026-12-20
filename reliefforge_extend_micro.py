#!/usr/bin/env python3
"""Extend ReliefForge MicroTopo to up to three RGB/height pairs per specimen.

Requires reliefforge_lite.py in the same directory. Python 3.9+, stdlib only.
Large source ZIP files are accessed by HTTP Range; they are never stored.
"""
import argparse
import csv
import hashlib
import io
import zipfile
from collections import defaultdict
from pathlib import Path

from reliefforge_lite import PARTS, VAULT, RangeFile, copy_members, save


def eligible(row):
    try:
        return (row["sample_name"] and row["material"] and row["processing"]
                and row["path_rgb"] and row["path_height"]
                and row["img_columns"] == "1024" and row["img_rows"] == "768"
                and float(row["lens_magnification"]) == 20)
    except (KeyError, ValueError):
        return False


def choose(folder, k):
    metadata = folder / "dataset.csv"
    subset = folder / "subset_32.csv"
    if not metadata.is_file() or not subset.is_file():
        raise FileNotFoundError("Run reliefforge_lite.py --pairs 32 first")
    with metadata.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if eligible(r)]
    by_path = {r["path_rgb"]: r for r in rows}
    groups = defaultdict(list)
    for r in rows:
        groups[r["sample_name"]].append(r)
    with subset.open(encoding="utf-8-sig", newline="") as f:
        existing = list(csv.DictReader(f))
    held = {}
    for r in existing:
        key = Path(r["path_rgb"]).name
        original = by_path.get(key)
        if original is None or original["sample_name"] != r["sample_name"]:
            raise ValueError(f"subset_32.csv contains an unknown measurement: {key}")
        if r["sample_name"] in held:
            raise ValueError("subset_32.csv repeats a specimen")
        held[r["sample_name"]] = original
    selected = []
    for name in sorted(groups):
        candidates = sorted(groups[name],
            key=lambda r: hashlib.sha256(r["path_rgb"].encode()).digest())
        first = [held[name]] if name in held else []
        selected += first + [r for r in candidates if r not in first][:k-len(first)]
    if len({r["path_rgb"] for r in selected}) != len(selected):
        raise ValueError("Selected duplicate measurements")
    return selected, len(groups), len(existing)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path.home() / "ReliefForge")
    p.add_argument("--per-specimen", type=int, choices=(2, 3), default=3)
    p.add_argument("--plan-only", action="store_true")
    a = p.parse_args()
    folder = a.root.expanduser() / "MicroTopo"
    selected, specimens, old = choose(folder, a.per_specimen)
    target = folder / f"subset_{len(selected)}.csv"
    print(f"MicroTopo: {specimens} specimens, {len(selected)} RGB/height pairs; "
          f"original subset {old} pairs; target {target.name}", flush=True)
    if a.plan_only:
        print("Plan only: nothing downloaded or changed.", flush=True)
        return
    wanted = {r[k] for r in selected for k in ("path_rgb", "path_height")}
    downloaded = 0
    for i, size in enumerate(PARTS, 1):
        if not wanted:
            break
        print(f"[MicroTopo] remote index {i}/{len(PARTS)}", flush=True)
        with zipfile.ZipFile(RangeFile(VAULT + f"measurement_data_part_{i}.zip", size)) as z:
            hits = [(info, folder / "npy" / Path(info.filename).name)
                    for info in z.infolist() if Path(info.filename).name in wanted]
            new = copy_members(z, hits, 0)
            downloaded += new
            wanted.difference_update(path.name for _, path in hits)
            print(f"  matched {len(hits)}, downloaded {new}", flush=True)
    if wanted:
        raise ValueError(f"{len(wanted)} NPY files could not be found; rerun to resume")
    out = io.StringIO()
    columns = [k for k in selected[0] if k not in ("path_laser", "path_lcolor")]
    writer = csv.DictWriter(out, columns, extrasaction="ignore")
    writer.writeheader()
    for row in selected:
        writer.writerow({**row, "path_rgb": "npy/" + row["path_rgb"],
                         "path_height": "npy/" + row["path_height"]})
    save(target, out.getvalue().encode("utf-8"))
    print(f"[OK] {len(selected)} pairs across {specimens} specimens; "
          f"downloaded {downloaded} new NPY files; wrote {target}", flush=True)
    print("Next: python3 -u " + str(a.root.expanduser() / "reliefforge_manifest.py")
          + " --root " + str(a.root.expanduser()), flush=True)


if __name__ == "__main__":
    main()
