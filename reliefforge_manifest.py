#!/usr/bin/env python3
"""Inventory a local ReliefForge Lite download. Python 3.9+, stdlib only."""
import argparse
import ast
import csv
import hashlib
import json
import struct
import tarfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

DATASETS = ("MicroTopo", "Ti6Al4V", "VISION")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def npy_info(path):
    with path.open("rb") as f:
        if f.read(6) != b"\x93NUMPY":
            raise ValueError("bad NPY signature")
        major, minor = f.read(2)
        n = struct.unpack("<H" if major == 1 else "<I", f.read(2 if major == 1 else 4))[0]
        header = ast.literal_eval(f.read(n).decode("latin1"))
    return {"shape": list(header["shape"]), "dtype": header["descr"],
            "fortran_order": header["fortran_order"], "version": [major, minor]}


def inventory(root):
    result = []
    for folder in DATASETS:
        if not (root / folder).is_dir():
            continue
        for p in sorted((root / folder).rglob("*")):
            if p.is_file():
                item = {"path": p.relative_to(root).as_posix(), "bytes": p.stat().st_size,
                        "sha256": sha256(p)}
                if p.suffix == ".npy":
                    try:
                        item["npy"] = npy_info(p)
                    except Exception as e:
                        item["error"] = str(e)
                result.append(item)
    return result


def micro(root, files):
    folder = root / "MicroTopo"
    original = folder / "dataset.csv"
    if original.is_file():
        with original.open(encoding="utf-8-sig", newline="") as f:
            metadata_rows = sum(1 for _ in csv.DictReader(f))
    else:
        metadata_rows = 0
    subsets = sorted(folder.glob("subset_*.csv"))
    chosen = max(subsets, key=lambda p: int(p.stem.split("_")[-1])) if subsets else None
    rows = list(csv.DictReader(chosen.open(encoding="utf-8-sig", newline=""))) if chosen else []
    missing = []
    bad_shapes = []
    by_path = {item["path"]: item for item in files}
    for row in rows:
        rgb = folder / row["path_rgb"]
        height = folder / row["path_height"]
        for p in (rgb, height):
            if not p.is_file():
                missing.append(str(p.relative_to(root)))
        if rgb.is_file() and height.is_file():
            a = by_path.get(rgb.relative_to(root).as_posix(), {}).get("npy", {})
            b = by_path.get(height.relative_to(root).as_posix(), {}).get("npy", {})
            if a.get("shape", [])[:2] != b.get("shape", []):
                bad_shapes.append(row["sample_name"])
    npys = [f for f in files if f["path"].startswith("MicroTopo/npy/")]
    return {"subset_csv": chosen.name if chosen else None, "metadata_rows": metadata_rows,
            "selected_specimens": len(rows),
            "rgb_files": sum("_img_rgb_" in f["path"] for f in npys),
            "height_files": sum("_img_height_" in f["path"] for f in npys),
            "materials": dict(sorted(Counter(r["material"] for r in rows).items())),
            "processes": dict(sorted(Counter(r["processing"] for r in rows).items())),
            "shapes_and_types": dict(Counter(
                str(f.get("npy", {}).get("shape")) + " " + f.get("npy", {}).get("dtype", "?")
                for f in npys)), "missing_pairs": missing, "bad_spatial_shapes": bad_shapes,
            "samples": [{k: r[k] for k in ("sample_name", "material", "processing",
                        "path_rgb", "path_height", "nominal_ra", "nominal_rz")}
                        for r in rows]}


def titanium(root, files):
    folder = root / "Ti6Al4V"
    names = {Path(f["path"]).stem for f in files if f["path"].endswith(".sur")}
    profiles = list((folder / "Mean Profiles").rglob("*.csv"))
    profile_names = {p.stem.removesuffix("_meanprofile") for p in profiles}
    row_counts = Counter()
    for p in profiles:
        with p.open(encoding="utf-8-sig", errors="replace", newline="") as f:
            row_counts[sum(1 for _ in csv.reader(f)) - 1] += 1
    groups = Counter(f["path"].split("/")[1] for f in files
                     if f["path"].startswith("Ti6Al4V/") and "/" in f["path"])
    rough = Counter(Path(f["path"]).parts[2] for f in files
                    if f["path"].startswith("Ti6Al4V/Roughness Parameters/"))
    return {"groups": dict(sorted(groups.items())), "roughness_groups": dict(sorted(rough.items())),
            "surface_profile_pairs": len(names & profile_names),
            "surfaces_without_profile": sorted(names - profile_names),
            "profiles_without_surface": sorted(profile_names - names),
            "mean_profile_rows": dict(sorted(row_counts.items()))}


def vision(root):
    archive = root / "VISION/Groove.tar.gz"
    if not archive.is_file():
        return {"archive_present": False}
    members, splits, annotations = [], Counter(), {}
    with tarfile.open(archive, "r:gz") as tar:
        for m in tar:
            if not m.isfile():
                continue
            members.append({"path": m.name, "bytes": m.size})
            parts = Path(m.name).parts
            split = next((s for s in ("train", "val", "inference") if s in parts), "other")
            if Path(m.name).suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
                splits[split] += 1
            if m.name.endswith("_annotations.coco.json"):
                try:
                    with tar.extractfile(m) as f:
                        coco = json.load(f)
                    annotations[split] = {"path": m.name, "images": len(coco.get("images", [])),
                        "instances": len(coco.get("annotations", [])),
                        "categories": [c.get("name", str(c.get("id"))) for c in coco.get("categories", [])]}
                except (OSError, ValueError, TypeError) as e:
                    annotations[split] = {"path": m.name, "error": str(e)}
    return {"archive_present": True, "archive_members": members,
            "image_counts_by_split": dict(sorted(splits.items())), "coco_annotations": annotations}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path.home() / "ReliefForge")
    root = p.parse_args().root.expanduser().resolve()
    files = inventory(root)
    sizes = {name: sum(f["bytes"] for f in files if f["path"].startswith(name + "/"))
             for name in DATASETS}
    data = {"generated_utc": datetime.now(timezone.utc).isoformat(), "root": str(root),
            "total_files": len(files), "total_bytes": sum(x["bytes"] for x in files),
            "dataset_bytes": sizes,
            "datasets": {"MicroTopo": micro(root, files), "Ti6Al4V": titanium(root, files),
                         "VISION": vision(root)}, "files": files}
    m, t, v = (data["datasets"][x] for x in DATASETS)
    lines = ["ReliefForge Lite — manifest", f"Root: {root}",
             f"Files: {data['total_files']} | stored: {data['total_bytes'] / (1 << 20):.1f} MiB", "",
             f"MicroTopo: {sizes['MicroTopo'] / (1 << 20):.1f} MiB; "
             f"{m['selected_specimens']} specimens, {m['rgb_files']} RGB, {m['height_files']} height",
             f"  metadata rows: {m['metadata_rows']} (downloaded subset: {m['selected_specimens']})",
             f"  paired files missing: {len(m['missing_pairs'])}; mismatched shapes: {len(m['bad_spatial_shapes'])}",
             "  materials: " + ", ".join(f"{k} {v}" for k, v in m["materials"].items()),
             "  processes: " + ", ".join(f"{k} {v}" for k, v in m["processes"].items()),
             "  NPY: " + ", ".join(f"{k} ×{v}" for k, v in m["shapes_and_types"].items()), "",
             f"Ti6Al4V: {sizes['Ti6Al4V'] / (1 << 20):.1f} MiB; "
             + ", ".join(f"{k} {v}" for k, v in t["groups"].items()),
             f"  surface/profile pairs: {t['surface_profile_pairs']}",
             "  mean-profile lengths: " + ", ".join(f"{k} rows ×{v}" for k, v in t["mean_profile_rows"].items()),
             "  roughness: " + ", ".join(f"{k} {v}" for k, v in t["roughness_groups"].items()), "",
             f"VISION/Groove.tar.gz: {'present' if v['archive_present'] else 'missing'} "
             f"({sizes['VISION'] / (1 << 20):.1f} MiB)"]
    if v["archive_present"]:
        lines += ["  images: " + ", ".join(f"{k} {n}" for k, n in v["image_counts_by_split"].items()),
                  "  tar members: " + str(len(v["archive_members"]))]
        for split, ann in sorted(v["coco_annotations"].items()):
            lines.append(f"  {split} COCO: {ann.get('images', '?')} images, "
                         f"{ann.get('instances', '?')} instances, categories={ann.get('categories', ann.get('error'))}")
    output = root / "manifest.json"
    output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = root / "manifest.txt"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved: {output} and {report}")


if __name__ == "__main__":
    main()
