"""Strict SUR V1 reader, safe COCO read, conservative autodiscovery and explicit override CSV."""

import io
import json
import os
import re
import struct
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

from base import REF, check, digest, ident, rows, sha

TI = {r["map_id"]: r for r in rows(REF / "inventory.csv")}
FAM = {r["specimen"]: r["family"] for r in rows(REF / "settings.csv")}
IMG = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".npy"}


def sur(raw):
    check(raw[:12] == b"DIGITAL SURF" and len(raw) >= 512, "Not Digital Surf")
    no, _, typ = struct.unpack_from("<3H", raw, 14)
    bits = struct.unpack_from("<H", raw, 98)[0]
    lo, hi, nx, ny, n, dx, dy, dz = struct.unpack_from("<5i3f", raw, 100)
    start = 512 + sum(struct.unpack_from("<2H", raw, 334))
    units = [raw[i : i + 16].split(b"\0")[0].strip() for i in [180, 196, 212]]
    check(
        no == 1
        and typ == 2
        and bits == 32
        and nx * ny == n
        and min(nx, ny) > 5
        and min(dx, dy, dz) > 0
        and len(raw) == start + 4 * n
        and all(u in [b"\xe6m", b"\xb5m", b"um"] for u in units),
        "Unsupported SUR layout or axis units",
    )
    v = np.frombuffer(raw, "<i4", count=n, offset=start).reshape(ny, nx)
    z = (v.astype(np.float64) - lo) * dz
    z[(v < lo) | (v > hi)] = np.nan
    check(np.isfinite(z).any(), "Empty SUR")
    return z.astype("f4"), dx, dy


def rgb(p):
    if Path(p).suffix.lower() == ".npy":
        a = np.load(p, allow_pickle=False)
        if a.ndim == 2:
            a = np.repeat(a[..., None], 3, axis=-1)
        check(a.ndim == 3 and a.shape[-1] == 3 and a.dtype == np.uint8, "RGB NPY must be HWC uint8")
        return a
    with Image.open(p) as im:
        return np.array(im.convert("RGB"))


def maskfile(p, shape):
    if Path(p).suffix.lower() == ".npy":
        a = np.load(p, allow_pickle=False)
    else:
        with Image.open(p) as im:
            a = np.array(im)
    if a.ndim == 3:
        check(a.shape[-1] in (3, 4) and np.all(a[..., 0:1] == a[..., :3]), "Expect greyscale mask")
        if a.shape[-1] == 4:
            check(np.all(a[..., 3] == 255), "Unexpected transparent pixels")
        a = a[..., 0]
    check(
        a.shape == tuple(shape) and np.isin(a, [0, 1, 255]).all(),
        "Mask must use 0/1/255 at native resolution",
    )
    if (
        not str(p).endswith((".independent.png", ".corrected.png"))
        and (a == 255).any()
        and not (a == 1).any()
    ):
        raise ValueError(
            "Ambiguous 0/255 mask. Convert foreground to 1 and reserve 255 for ignore."
        )
    return a.astype("u1")


def record(domain, key, group="", family="", **kw):
    return dict(domain=domain, id=ident(key), group=group, family=family, **kw)


def add_file(r, key, p):
    p = Path(p).resolve()
    check(p.is_file(), str(p) + " missing")
    r[key] = str(p)
    r[key + "_sha"] = sha(p)


def scan_ti(src, allow_subset=False):
    found = {}

    def add(name, h, where):
        k = Path(name).stem
        if k not in TI or not k.startswith("LA-"):
            return
        check(h == TI[k]["sha256"], "Changed Ti6Al4V V1 source " + str(where))
        if k not in found:
            found[k] = record(
                "ti", k, k.split("_")[0], FAM[k.split("_")[0]], sur=where, source_sha=h
            )

    if src.is_file():
        with zipfile.ZipFile(src) as z:
            for n in z.infolist():
                if n.filename.lower().endswith(".sur") and Path(n.filename).stem in TI:
                    check(n.file_size < 2_000_000, "Oversize SUR")
                    add(n.filename, digest(z.read(n)), [str(src), n.filename])
    else:
        for dirpath, ds, fs in os.walk(src):
            ds[:] = sorted(
                q
                for q in ds
                if not q.startswith(".")
                and q not in ("work", "node_modules", "__pycache__", "experiments_adaptive_v2")
            )
            for n in sorted(fs):
                if n.lower().endswith(".sur") and Path(n).stem in TI and n.startswith("LA-"):
                    p = Path(dirpath) / n
                    add(n, sha(p), [str(p)])
    check(
        allow_subset or len(found) == 34,
        f"Expected 34 Ti laser maps, found {len(found)}. Check --data or use --subset explicitly.",
    )
    return [found[k] for k in sorted(found)]


def skeleton_key(p):
    # Identical samples may have height and colour in separate folders or as suffixes.
    return (
        re.sub(
            r"(?i)(?:^|[_. -])(rgb|colour|color|heightmap|height|zmap|texture|topography|depth|image)(?=[_. -]|$)",
            "",
            p.stem,
        )
        .strip("_.- ")
        .lower()
    )


def scan_micro(folder, notes):
    buckets = defaultdict(list)
    for p in sorted(folder.rglob("*.npy")):
        a = np.load(p, allow_pickle=False, mmap_mode="r")
        if a.ndim == 3 and a.shape[-1] == 3 and a.dtype == np.uint8:
            typ = "rgb"
        elif a.ndim == 2 and min(a.shape) > 31 and a.dtype.kind in "uif":
            typ = "height"
        else:
            continue
        buckets[skeleton_key(p)].append((typ, p, a.shape[:2]))
    out = []
    for key, files in sorted(buckets.items()):
        hs = [p for t, p, _ in files if t == "height"]
        rs = [p for t, p, _ in files if t == "rgb"]
        if not key or len(hs) != 1 or len(rs) > 1 or len(set(v for _, _, v in files)) != 1:
            notes.append("micro needs explicit CSV: " + ", ".join(str(p) for _, p, _ in files))
            for p in hs:
                r = record(
                    "micro",
                    "MT_" + digest(p.relative_to(folder).as_posix().encode())[:14],
                    registered=False,
                    eligible=False,
                )
                add_file(r, "height", p)
                out.append(r)
            continue
        r = record("micro", "MT_" + digest(key.encode())[:14], registered=False, eligible=False)
        add_file(r, "height", hs[0])
        if rs:
            add_file(r, "rgb", rs[0])
        out.append(r)
    return out


def scan_extra(path, domains):
    out = []
    for q in rows(path):
        d = q["domain"].lower()
        check(d in ("znse", "micro"), "CSV domain should be znse or micro")
        if d not in domains:
            continue
        key = q["id"]
        check(ident(key) == key, "Unsafe id " + key)
        reg = q.get("registered", "") == "1"
        g = q.get("group", "").strip()
        r = record(
            d,
            key,
            g,
            q.get("family", "").strip(),
            registered=reg,
            eligible=q.get("eligible", "") == "1",
        )
        for k in ["rgb", "height", "mask"]:
            if q.get(k):
                add_file(r, k, path.parent / q[k])
        if "mask" in r:
            r["kind"] = q.get("kind", "")
            check(
                r["kind"] in ("independent", "corrected"),
                "CSV masks require independent or corrected kind",
            )
        check("rgb" in r or "height" in r, "Missing input")
        if reg:
            check("rgb" in r and "height" in r, "Missing registered pair")
        if "height" in r:
            if q.get("invalid", ""):
                r["invalid"] = float(q["invalid"])
            if q.get("dx_um", "") or q.get("dy_um", "") or q.get("dz_um", ""):
                for k in ["dx_um", "dy_um", "dz_um"]:
                    r[k] = float(q[k])
                    check(np.isfinite(r[k]) and r[k] > 0, "Bad calibration")
        if r["eligible"]:
            check(g, "Eligible rows need a physical group")
        out.append(r)
    return out


def coco_mask(ann, h, w):
    from pycocotools import mask as cm

    s = ann.get("segmentation")
    check(bool(s), "No COCO segmentation, refuse box-as-mask")
    if isinstance(s, list):
        if isinstance(s[0], (int, float)):
            s = [s]
        check(
            all(len(x) >= 6 and len(x) % 2 == 0 and np.isfinite(x).all() for x in s), "Bad polygon"
        )
        r = cm.merge(cm.frPyObjects(s, h, w))
    else:
        check(s["size"] == [h, w], "Bad RLE dimensions")
        r = cm.frPyObjects(s, h, w) if isinstance(s["counts"], list) else s
    m = cm.decode(r).astype(bool)
    check(m.shape == (h, w) and m.any(), "Empty or malformed COCO instance")
    return m


def stream_vision(p, notes, include_inference=False):
    # No extractall, resolve the exact image by its COCO path and split.
    with tarfile.open(p, "r:*") as f:
        members = [
            n
            for n in f.getmembers()
            if n.isfile() and not PurePosixPath(n.name).name.startswith("._")
        ]
        pics = [n for n in members if Path(n.name).suffix.lower() in IMG - {".npy"}]
        seen = set()
        splits = set()
        todo = []
        for n in members:
            if not n.name.lower().endswith(".json"):
                continue
            pp = PurePosixPath(n.name)
            split = next(
                (
                    x
                    for x in ["inference", "train", "val"]
                    if x in {t.lower() for t in pp.parts}
                    or re.search(r"(^|[_.-])" + x + r"([_.-]|$)", pp.name.lower())
                ),
                None,
            )
            if not split or (split == "inference" and not include_inference):
                continue
            check(n.size <= 64 << 20, "Oversized JSON")
            a = json.load(f.extractfile(n))
            if not isinstance(a, dict) or "images" not in a or "categories" not in a:
                continue
            cat = {c["id"]: c["name"] for c in a["categories"]}
            check(set(cat.values()) == {"s_burr", "s_scratch"}, "Unexpected Groove taxonomy")
            by = defaultdict(list)
            for x in a["annotations"]:
                by[x["image_id"]].append(x)
            check(set(by) <= set(x["id"] for x in a["images"]), "Orphan COCO annotations")
            if split != "inference":
                check(bool(a["annotations"]), "Empty labelled split")
            splits.add(split)
            for im in a["images"]:
                name = im["file_name"].replace("\\", "/").lstrip("./")
                key = (split, im["id"])
                check(key not in seen, "Duplicate COCO id")
                seen.add(key)
                paths = [t for t in pics if t.name.endswith("/" + name) or t.name == name]
                if not paths:
                    paths = [
                        t for t in pics if PurePosixPath(t.name).name == PurePosixPath(name).name
                    ]
                subset = [
                    t for t in paths if split in {q.lower() for q in PurePosixPath(t.name).parts}
                ]
                paths = subset or paths
                check(len(paths) == 1, "Ambiguous or missing COCO file " + name)
                todo.append((paths[0], split, im, cat, by.get(im["id"], [])))
        check({"train", "val"} <= splits, "Expected train and val COCO JSON")
        notes.append(
            f"VISION: {len(todo)} COCO images, classes s_burr/s_scratch, inference never scored"
        )
        for n, split, im, cat, anns in sorted(todo, key=lambda e: e[0].offset):
            check(n.size <= 64 << 20, "Image too large")
            b = f.extractfile(n).read()
            with Image.open(io.BytesIO(b)) as img:
                a = np.array(img.convert("RGB"))
            h, w = a.shape[:2]
            check((h, w) == (im["height"], im["width"]), "COCO shape mismatch")
            y = np.zeros((2, h, w), "u1")
            ignore = np.zeros_like(y, bool)
            for x in anns:
                k = ["s_burr", "s_scratch"].index(cat[x["category_id"]])
                m = coco_mask(x, h, w)
                if x.get("iscrowd", 0) or x.get("ignore", 0):
                    ignore[k] |= m
                else:
                    y[k, m] = 1
            y[ignore] = 255
            if split == "inference":
                y.fill(255)
            key = ident("VIS_" + split + "_" + str(im["id"]))
            yield (
                record(
                    "vision",
                    key,
                    key,
                    split=split,
                    name=n.name,
                    source_sha=digest(b),
                    instances=len(anns),
                ),
                a,
                y,
            )


def load(r):
    for k in ["rgb", "height", "mask"]:
        if k in r:
            check(sha(r[k]) == r[k + "_sha"], "Source changed: " + r[k])
    a = rgb(r["rgb"]) if "rgb" in r else None
    if "sur" in r:
        p, *rest = r["sur"]
        if rest:
            with zipfile.ZipFile(p) as f:
                b = f.read(rest[0])
        else:
            b = Path(p).read_bytes()
        check(digest(b) == r["source_sha"], "SUR changed")
        z, dx, dy = sur(b)
    elif "height" in r:
        z = np.load(r["height"], allow_pickle=False).astype("f8")
        check(z.ndim == 2, "Expected 2D height NPY")
        if "invalid" in r:
            z[z == r["invalid"]] = np.nan
        check(np.isfinite(z).any(), "All heights invalid")
        z = ((z - np.nanmedian(z[np.isfinite(z)])) * r.get("dz_um", 1)).astype("f4")
        z[~np.isfinite(z)] = np.nan
        dx = r.get("dx_um", 1)
        dy = r.get("dy_um", 1)
        if a is not None:
            check(a.shape[:2] == z.shape, "Height/RGB mismatch")
    else:
        z = None
        dx = dy = 1
    return a, z, dx, dy
