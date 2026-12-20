import csv
import io
import json
import re
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from .core import atomic_json, digest, file_hash, save_npz, log


def csv_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def detrend_map(z):
    z = np.asarray(z, np.float64)
    yy, xx = np.mgrid[:z.shape[0], :z.shape[1]]
    valid = np.isfinite(z)
    if valid.mean() < .95:
        raise ValueError("Over 5% invalid height pixels")
    step = max(1, z.size//30000)
    a = np.c_[xx[valid][::step], yy[valid][::step], np.ones(valid.sum())[::step]]
    c = np.linalg.lstsq(a, z[valid][::step], rcond=None)[0]
    return (z-c[0]*xx-c[1]*yy-c[2]).astype(np.float32)


def resized_rgb(image, size):
    return np.asarray(Image.fromarray(np.asarray(image, np.uint8)).convert("RGB").resize(
        (size, size), Image.Resampling.BILINEAR))


def micro_records(root, cache, size, length):
    folder = root/"MicroTopo"
    candidates = [folder/"dataset.csv"] + sorted(folder.glob("subset*.csv"))
    seen, records = set(), []
    for table in candidates:
        if not table.is_file():
            continue
        for row in csv_rows(table):
            name = Path(row["path_height"]).name
            if name in seen:
                continue
            rp = folder/"npy"/Path(row["path_rgb"]).name
            hp = folder/"npy"/name
            if not (rp.is_file() and hp.is_file()):
                continue
            seen.add(name)
            token = digest([row, file_hash(rp), file_hash(hp), size, length, "plane-v1"])
            out = cache/(token+".npz")
            if not out.is_file():
                rgb, raw = np.load(rp, allow_pickle=False), np.load(hp, allow_pickle=False)
                if rgb.shape[:2] != raw.shape or rgb.ndim != 3:
                    raise ValueError(f"RGB/height mismatch: {name}")
                z = raw.astype(np.float64)*float(row["z_length_per_digit"])/1000
                if np.issubdtype(raw.dtype, np.unsignedinteger):
                    z[raw == np.iinfo(raw.dtype).max] = np.nan
                z = detrend_map(z)
                paths = np.linspace(.15, .85, 5)*(z.shape[0]-1)
                x = np.linspace(0, z.shape[1]-1, length)
                y = np.stack([np.interp(x, np.arange(z.shape[1]), z[int(round(t))]) for t in paths])
                if not np.isfinite(y).all():
                    raise ValueError(f"Invalid height on evaluation paths: {name}")
                save_npz(out, image=resized_rgb(rgb, size), y=y.astype("float32"))
            records.append(dict(id=token[:18], group=row["sample_name"],
                stratum=row.get("material", "unknown"), process=row.get("processing", ""),
                cache=str(out), span_um=(int(row["img_columns"])-1)*float(row["x_length_per_pixel"])/1000,
                groove=False, source=str(hp), fingerprint=token))
    return sorted(records, key=lambda r:r["id"])


def ti_records(root, cache, length):
    folder = root/"Ti6Al4V"
    table = folder/"Roughness Parameters/Compiled Data/mean_peaks.csv"
    if not table.is_file():
        return [], []
    rows = {r.get("Smaple", r.get("Sample", "")).strip():r for r in csv_rows(table)}
    references=folder/"reference.csv"
    references={r["id"]:r for r in csv_rows(references)} if references.is_file() else {}
    columns = ["Power", "Frequency", "Scanning Speed", "Repetitions"]
    laser, edm = [], []
    for path in sorted((folder/"Mean Profiles").rglob("*.csv")):
        group = path.stem.split("_")[0]
        if group not in rows and not group.startswith("SE-"):
            continue
        arr = np.genfromtxt(path, delimiter=",", skip_header=1)
        if arr.ndim != 2 or arr.shape[1] < 2 or not np.isfinite(arr[:, 1]).all():
            raise ValueError(f"Malformed profile: {path}")
        # CSV explicitly records mean height in metres; its lateral column is an index.
        y0 = arr[:, 1]*1e6
        coordinate = np.linspace(-1, 1, len(y0))
        reference=references.get(path.stem)
        if reference:
            y0=y0-float(reference["reference_height_um"])
        else:
            y0 = y0-np.polyval(np.polyfit(coordinate, y0, 1), coordinate)
        y = np.interp(np.linspace(0, 1, length), np.linspace(0, 1, len(y0)), y0)[None]
        surf = next(iter((folder/"Surfaces").rglob(path.stem.replace("_meanprofile", "")+".sur")), None)
        span, calibration = None, "unknown"
        if surf:
            try:
                from surfalize import Surface
                surface = Surface.load(surf)
                # Surfalize standardizes surface coordinates and heights to micrometres.
                if surface.data.shape[1] == len(y0):
                    span = float(surface.step_x)*(len(y0)-1)
                    calibration = "SUR_x_spacing_um"
            except (ImportError, ValueError, OSError, RuntimeError) as error:
                calibration = f"unavailable: {type(error).__name__}"
        token = digest([file_hash(path), file_hash(surf) if surf else None, length, reference, "linear-v1"])
        out = cache/(token+".npz")
        save_npz(out, y=y.astype("float32"))
        record = dict(id=path.stem, group=group, stratum="laser" if group in rows else "EDM",
            cache=str(out), span_um=span, calibration=calibration,
            groove=bool(reference and reference.get("groove")=="1"),
            source=str(path), fingerprint=token,
            features=[float(rows[group][k]) for k in columns] if group in rows else None,
            feature_names=columns)
        (laser if group in rows else edm).append(record)
    return laser, edm


def decode_coco_mask(annotation, height, width):
    seg = annotation.get("segmentation", [])
    if isinstance(seg, dict):
        from pycocotools import mask as cm
        rle = cm.frPyObjects(seg, height, width) if isinstance(seg.get("counts"), list) else seg
        return cm.decode(rle).astype(bool)
    mask = Image.new("1", (width, height))
    painter = ImageDraw.Draw(mask)
    for polygon in seg:
        if len(polygon) >= 6:
            painter.polygon(list(zip(polygon[::2], polygon[1::2])), fill=1)
    return np.asarray(mask, bool)


def vision_records(root, cache, size):
    archive = root/"VISION/Groove.tar.gz"
    if not archive.is_file():
        return [], {}
    records, seen, counts = [], {}, Counter()
    with tarfile.open(archive, "r:gz") as tar:
        members = {m.name:m for m in tar.getmembers() if m.isfile() and not Path(m.name).name.startswith("._")}
        for name in sorted(members):
            if not name.endswith(".coco.json"):
                continue
            split = next((s for s in ("train", "val", "inference") if s in Path(name).parts), "other")
            coco = json.load(tar.extractfile(members[name]))
            counts[split+"_coco_images"] += len(coco.get("images", []))
            if split not in ("train", "val"):
                continue
            categories = {c["id"]:c["name"] for c in coco["categories"]}
            allowed = ["s_burr", "s_scratch"]
            if not set(categories.values()) <= set(allowed):
                raise ValueError(f"Unexpected Groove categories: {categories}")
            anns = {}
            for ann in coco.get("annotations", []):
                anns.setdefault(ann["image_id"], []).append(ann)
            for item in coco["images"]:
                exact = (Path(name).parent/Path(item["file_name"])).as_posix()
                hits = [exact] if exact in members else [n for n in members if
                    Path(n).name == Path(item["file_name"]).name and split in Path(n).parts]
                if len(hits) != 1:
                    raise ValueError(f"COCO file resolves to {len(hits)} files: {item['file_name']}")
                image = Image.open(io.BytesIO(tar.extractfile(members[hits[0]]).read())).convert("RGB")
                if image.size!=(int(item["width"]),int(item["height"])):
                    raise ValueError(f"COCO dimensions disagree with pixels: {item['file_name']}")
                raw = np.asarray(image)
                ihash = digest([list(raw.shape), __import__('hashlib').sha256(raw.tobytes()).hexdigest()])
                mask = np.zeros((2, image.height, image.width), np.uint8)
                for ann in anns.get(item["id"], []):
                    cls = allowed.index(categories[ann["category_id"]])
                    mask[cls] |= decode_coco_mask(ann, image.height, image.width)
                mhash = __import__('hashlib').sha256(mask.tobytes()).hexdigest()
                if ihash in seen:
                    if seen[ihash] != mhash:
                        raise ValueError("Same pixels have conflicting annotations; resolve before splitting")
                    counts["exact_duplicates_removed"] += 1
                    continue
                seen[ihash] = mhash
                target = np.stack([np.asarray(Image.fromarray(m).resize((size, size), Image.Resampling.NEAREST)) for m in mask])
                token = digest([ihash, mhash, size])
                out = cache/(token+".npz")
                save_npz(out, image=np.asarray(image.resize((size, size), Image.Resampling.BILINEAR)), mask=target)
                records.append(dict(id=ihash[:18], group=ihash, cache=str(out),
                    stratum="".join(map(str, mask.reshape(2, -1).any(-1).astype(int))),
                    fingerprint=token, source=hits[0]))
    counts["usable_unique_images"] = len(records)
    return records, dict(counts)


def znse_records(root, cache, size, length):
    table = root/"ZnSe/observations.csv"
    if not table.is_file():
        return []
    records = []
    for row in csv_rows(table):
        folder = table.parent
        image = (folder/row["image_path"]).resolve()
        profile = (folder/row["profile_path"]).resolve()
        a = np.genfromtxt(profile, delimiter=",", names=True)
        if not {"x_um", "z_um"} <= set(a.dtype.names or []):
            raise ValueError("ZnSe profile requires x_um,z_um columns in calibrated physical units")
        x, z = a["x_um"], a["z_um"]
        if not np.isfinite(z).all() or not np.all(np.diff(x) > 0):
            raise ValueError("Invalid ZnSe profile coordinates")
        # z_um must ALREADY use a prescribed physical datum; no per-test alignment.
        target = np.interp(np.linspace(x[0], x[-1], length), x, z)[None].astype("float32")
        cols = [k for k in row if k.startswith("p_")]
        if not cols:
            raise ValueError("ZnSe needs pre-processing features named p_power, p_frequency, ...")
        token = digest([row, file_hash(image), file_hash(profile), size, length])
        out = cache/(token+".npz")
        save_npz(out, image=resized_rgb(np.asarray(Image.open(image).convert("RGB")), size), y=target)
        records.append(dict(id=row["id"], group=row["group"], stratum="ZnSe", cache=str(out),
            span_um=float(x[-1]-x[0]), groove=row.get("groove", "0")=="1",
            features=[float(row[k]) for k in cols], feature_names=cols,
            source=str(image), fingerprint=token))
    spans = [round(r["span_um"], 5) for r in records]
    if len(set(spans)) > 1:
        raise ValueError("ZnSe uses different physical windows: resample to one prescribed window first")
    return records


def prepare(root, work, size=224, length=224):
    root, work = Path(root).resolve(), Path(work).resolve()
    cache = work/"cache"
    cache.mkdir(parents=True, exist_ok=True)
    micro = micro_records(root, cache, size, length)
    log(f"MicroTopo: {len(micro)} measurements / {len({r['group'] for r in micro})} specimens")
    ti, edm = ti_records(root, cache, length)
    log(f"Ti6Al4V: {len(ti)} LA profiles / {len({r['group'] for r in ti})} settings; {len(edm)} EDM profiles")
    vision, vaudit = vision_records(root, cache, size)
    znse = znse_records(root, cache, size, length)
    datasets = dict(micro=micro, ti=ti, ti_edm=edm, vision=vision, znse=znse)
    index = dict(root=str(root), size=size, length=length, datasets=datasets,
                 vision_audit=vaudit, fingerprint=digest(datasets))
    atomic_json(work/"index.json", index)
    return index


def arrays(records, key="y"):
    return np.stack([np.load(r["cache"], allow_pickle=False)[key] for r in records])
