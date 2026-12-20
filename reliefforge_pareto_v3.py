#!/usr/bin/env python3
"""ReliefForge Pareto v3: native dense supervision, frozen pretrained adapters,
fixed/FAMO/CAGrad objectives, validation-only pilots. Python 3.10+ / torch 2.3+.

Run with the EXISTING .venv_rfbench/bin/python. No other ReliefForge scripts are
needed. Reads experiments_adaptive_v2/{index,splits,config}.json and original
MicroTopo NPY / VISION/Groove.tar.gz. Never loads calibration/test targets.

    python reliefforge_pareto_v3.py run --root /home/tahiti/ReliefForge
    python reliefforge_pareto_v3.py status --root /home/tahiti/ReliefForge
    python reliefforge_pareto_v3.py run --models dinov3,dinov3_famo,dinov3_cagrad
    python reliefforge_pareto_v3.py selftest

Default schedule: 2 training-only sanity checks + 12 pilot fits (2 tasks x 6).
These are NEW experiments, not established SOTA results. Reference methods are
pretrained-encoder adapters under this protocol, not reproductions of published
scores. No physical cross-dataset pairing, uncertainty claim or test-set claim.

FAMO: Liu et al., NeurIPS 2023, arXiv:2306.03792.
CAGrad: Liu et al., NeurIPS 2021, arXiv:2110.14048.
DINOv2: Oquab et al., 2023, https://github.com/facebookresearch/dinov2
DINOv3: Simeoni et al., 2025, https://github.com/facebookresearch/dinov3
Independently written optimization code; equations follow the cited methods.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import getpass
import hashlib
import io
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
from collections import OrderedDict, defaultdict
from datetime import datetime
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
try:
    os.nice(19)
except (AttributeError, OSError):
    pass

import numpy as np
from PIL import Image, ImageDraw

VERSION = "ReliefForge-Pareto-3.0.0"
MODELS = ("dinov3", "dinov3_famo", "dinov3_cagrad", "dinov2", "unet", "reference")
LABELS = ("burr", "scratch")
BG, PANEL, GRID = "#FAF8F2", "#F4F1E8", "#D8D3C5"
TORCH = None


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {} if default is None else default


def clean_json(x):
    if isinstance(x, dict):
        return {str(k): clean_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean_json(v) for v in x]
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, np.ndarray):
        return clean_json(x.tolist())
    if isinstance(x, np.generic):
        return clean_json(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    part.write_text(json.dumps(clean_json(data), ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    part.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def digest(x):
    return hashlib.sha256(json.dumps(clean_json(x), sort_keys=True).encode()).hexdigest()


def mean_finite(x):
    x = np.asarray(x, dtype=float)
    return float(x[np.isfinite(x)].mean()) if np.isfinite(x).any() else float("nan")


def grouped(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["group"]].append(r)
    out = []
    for group, rr in sorted(by.items()):
        row = {k: rr[0][k] for k in ("group", "material", "process") if k in rr[0]}
        row["observations"] = len(rr)
        for k in rr[0]:
            if isinstance(rr[0][k], (float, int, np.generic)):
                row[k] = mean_finite([r[k] for r in rr])
        out.append(row)
    return out


def corr(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    good = np.isfinite(a) & np.isfinite(b)
    a, b = a[good], b[good]
    if not len(a):
        return float("nan")
    a, b = a - a.mean(), b - b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den > 1e-12 else float("nan")


def positions(length, patch, stride):
    last = max(0, length - patch)
    return sorted(set(range(0, last + 1, stride)) | {last})


def resize_float(a, shape):
    return np.asarray(Image.fromarray(np.asarray(a, np.float32), mode="F").resize(
        (shape[1], shape[0]), Image.Resampling.BILINEAR), dtype=np.float32)


def thumbnail(a, size):
    return np.asarray(Image.fromarray(np.asarray(a, np.uint8)).resize(
        (size, size), Image.Resampling.BILINEAR)).copy()


def detrend(z):
    # Exact plane-v1 convention of the existing benchmark, including fit stride.
    yy, xx = np.mgrid[:z.shape[0], :z.shape[1]]
    valid = np.isfinite(z)
    if valid.mean() < .95:
        raise ValueError("More than 5% invalid height pixels")
    step = max(1, z.size // 30000)
    a = np.c_[xx[valid][::step], yy[valid][::step], np.ones(valid.sum())[::step]]
    c = np.linalg.lstsq(a, z[valid][::step], rcond=None)[0]
    return (z - c[0] * xx - c[1] * yy - c[2]).astype(np.float32), valid


def extract_profiles(z, length):
    yy = np.rint(np.linspace(.15, .85, 5) * (z.shape[0] - 1)).astype(int)
    xx = np.linspace(0, z.shape[1] - 1, length)
    return np.stack([np.interp(xx, np.arange(z.shape[1]), z[y]) for y in yy]).astype(np.float32)


def get_torch(threads=1):
    global TORCH
    if TORCH is None:
        try:
            import torch
        except ImportError as e:
            raise RuntimeError("Use /home/tahiti/ReliefForge/.venv_rfbench/bin/python; torch is missing here") from e
        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        TORCH = torch
    return TORCH


class Data:
    def __init__(self, args, out, log):
        self.args, self.out, self.log = args, out, log
        self.work = (args.work or args.root / "experiments_adaptive_v2").resolve()
        self.index = read_json(self.work / "index.json")
        self.splits = read_json(self.work / "splits.json")
        self.config = read_json(self.work / "config.json")
        if not self.index.get("datasets") or not self.splits:
            raise ValueError(f"Missing original index.json / splits.json: {self.work}")
        self.records = self.index["datasets"]
        self.cache = args.root / "PARETO_V3" / "native_cache"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.paths, self.meta, self.manifest, self.lru = {}, {}, [], OrderedDict()
        self.scale = 1.
        self.length = int(self.config.get("length", self.index.get("length", 224)))
        self.audit = []
        for task in args.tasks:
            ss = self.split(task)
            groups = {}
            all_indices = []
            for part in ("train", "val", "cal", "test"):
                indices = ss.get(part, [])
                if any(not isinstance(i, int) or not 0 <= i < len(self.records[task]) for i in indices):
                    raise ValueError(f"Invalid {task}/{part} indices")
                groups[part] = {self.records[task][i]["group"] for i in indices}
                all_indices.extend(indices)
            if len(all_indices) != len(set(all_indices)):
                raise ValueError(f"Observation overlap: {task}")
            for a in groups:
                for b in groups:
                    if a < b and groups[a] & groups[b]:
                        raise ValueError(f"Specimen leakage: {task}/{a}/{b}")
            if not ss.get("train") or not ss.get("val"):
                raise ValueError(f"Empty training/validation partition: {task}")
            for part in ("train", "val"):
                self.audit.append(dict(task=task, partition=part, observations=len(ss[part]), groups=len(groups[part])))
            self.log(f"{task}: train={len(ss['train'])}/{len(groups['train'])} groups; val={len(ss['val'])}/{len(groups['val'])} groups")

    def split(self, task):
        value = self.splits.get(task, [])
        if isinstance(value, dict):
            value = value.get(str(self.args.fold), value.get(self.args.fold))
        else:
            value = value[self.args.fold] if self.args.fold < len(value) else None
        if not value:
            raise ValueError(f"No fold {self.args.fold} for {task}")
        return value

    def allowed(self, task, i):
        ss = self.split(task)
        if i not in ss["train"] and i not in ss["val"]:
            raise PermissionError(f"Calibration/test target access prohibited: {task}/{i}")

    def prepare(self):
        if "micro" in self.args.tasks:
            self.prepare_micro()
        if "vision" in self.args.tasks:
            self.prepare_vision()
        write_json(self.out / "source_manifest.json", self.manifest)
        write_csv(self.out / "split_audit.csv", self.audit)

    def prepare_micro(self):
        folder = self.args.root / "MicroTopo"
        rows = {}
        for table in [folder / "dataset.csv", *sorted(folder.glob("subset*.csv"))]:
            if table.is_file():
                with table.open(encoding="utf-8-sig", newline="") as f:
                    for r in csv.DictReader(f):
                        rows.setdefault(Path(r["path_height"]).name, r)
        scales, pitches, duplicates = [], [], {}
        ss = self.split("micro")
        for n, i in enumerate([*ss["train"], *ss["val"]]):
            self.allowed("micro", i)
            rec = self.records["micro"][i]
            name = Path(rec["source"]).name
            if name not in rows:
                raise ValueError(f"No MicroTopo metadata for {name}")
            r = rows[name]
            def resolve(key):
                rel = Path(r[key])
                choices = [folder / "npy" / rel.name, folder / rel, folder / rel.name]
                if key == "path_height":
                    choices.insert(0, Path(rec["source"]))
                return next((p.resolve() for p in choices if p.is_file()), None)
            rgb, raw = resolve("path_rgb"), resolve("path_height")
            if rgb is None or raw is None:
                raise FileNotFoundError(f"Original paired RGB/height NPY missing: {name}")
            raw_hash, rgb_hash = sha_file(raw), sha_file(rgb)
            key = digest([VERSION, "plane-v1", raw_hash, rgb_hash, r])
            old = duplicates.get(raw_hash)
            if old is not None and self.records["micro"][old]["group"] != rec["group"]:
                raise ValueError("Identical height pixels have different specimen groups")
            duplicates[raw_hash] = i
            base = self.cache / key
            height_path, info_path = base.with_suffix(".height.npy"), base.with_suffix(".json")
            if not height_path.is_file() or not info_path.is_file():
                a = np.load(raw, allow_pickle=False)
                color = np.load(rgb, mmap_mode="r", allow_pickle=False)
                if color.shape != (*a.shape, 3) or color.dtype != np.uint8:
                    raise ValueError(f"RGB-height dimensions/dtype invalid: {name}")
                z = a.astype(np.float64) * float(r["z_length_per_digit"]) / 1000.
                if np.issubdtype(a.dtype, np.unsignedinteger):
                    z[a == np.iinfo(a.dtype).max] = np.nan
                z, valid = detrend(z)
                with height_path.with_suffix(".part").open("wb") as f:
                    np.save(f, z, allow_pickle=False)
                height_path.with_suffix(".part").replace(height_path)
                write_json(info_path, dict(shape=list(z.shape), sq_um=float(np.std(z[valid])),
                    valid_fraction=float(valid.mean())))
            info = read_json(info_path)
            dx = float(r["x_length_per_pixel"]) / 1000.
            dy = float(r.get("y_length_per_pixel") or r["x_length_per_pixel"]) / 1000.
            if min(dx, dy) <= 0:
                raise ValueError("Nonpositive physical pixel pitch")
            self.paths[("micro", i)] = (rgb, height_path)
            self.meta[("micro", i)] = dict(dx=dx, dy=dy, sq=float(info["sq_um"]))
            # Check the new dense target against the ORIGINAL five cached curves.
            z = np.load(height_path, mmap_mode="r", allow_pickle=False)
            with np.load(rec["cache"], allow_pickle=False) as d:
                old_y = d["y"]
            new_y = extract_profiles(z, old_y.shape[-1])
            if old_y.shape != new_y.shape or not np.isfinite(new_y).all():
                raise ValueError(f"Original profile path is invalid: {name}")
            delta = float(np.max(np.abs(old_y - new_y)))
            if delta > max(2e-4, float(np.max(np.abs(old_y))) * 2e-5):
                raise ValueError(f"Dense/profile preprocessing mismatch {name}: {delta:.6g} um")
            if i in ss["train"]:
                scales.append((rec["group"], float(info["sq_um"])))
                pitches.append((dx, dy))
            self.manifest.append(dict(task="micro", index=i, id=rec["id"], group=rec["group"],
                rgb_sha256=rgb_hash, height_sha256=raw_hash, metadata=r, profile_max_difference_um=delta))
            if n % 10 == 0:
                self.log(f"[DATA] MicroTopo native maps {n+1}/{len(ss['train'])+len(ss['val'])}")
        by = defaultdict(list)
        for group, value in scales:
            by[group].append(value)
        self.scale = max(float(np.median([np.median(x) for x in by.values()])), .001)
        self.pitch_center = np.log(np.asarray(pitches)).mean(0)
        self.log(f"[DATA] Native height targets verified; TRAIN-only scale={self.scale:.6g} um")

    def prepare_vision(self):
        ss = self.split("vision")
        allowed = [*ss["train"], *ss["val"]]
        wanted = {self.records["vision"][i]["source"]: i for i in allowed}
        archive = self.args.root / "VISION" / "Groove.tar.gz"
        self.log("[DATA] Original Groove annotations; native resolution; TRAIN/VAL only")
        found, rawhashes = set(), {}
        with tarfile.open(archive, "r:gz") as tar:
            members = {m.name: m for m in tar.getmembers() if m.isfile()}
            for name in sorted(members):
                if not name.endswith(".coco.json"):
                    continue
                if not any(str(Path(s).parent) == str(Path(name).parent) for s in wanted):
                    continue
                f = tar.extractfile(members[name])
                content = f.read()
                coco = json.loads(content)
                cats = {int(c["id"]): c["name"] for c in coco.get("categories", [])}
                if not set(cats.values()) <= {"s_burr", "s_scratch"}:
                    raise ValueError(f"Unknown original Groove classes: {cats}")
                anns = defaultdict(list)
                for a in coco.get("annotations", []):
                    anns[int(a["image_id"])].append(a)
                for item in coco.get("images", []):
                    source = (Path(name).parent / item["file_name"]).as_posix()
                    if source not in wanted:
                        continue
                    i = wanted[source]
                    if i in found:
                        raise ValueError(f"Ambiguous COCO resolution: {source}")
                    raw_bytes = tar.extractfile(members[source]).read()
                    rgb = np.asarray(Image.open(io.BytesIO(raw_bytes)).convert("RGB"))
                    h, w = rgb.shape[:2]
                    if (h, w) != (int(item["height"]), int(item["width"])):
                        raise ValueError("COCO/pixel dimensions disagree")
                    mask = np.zeros((2, h, w), dtype=np.uint8)
                    for a in anns.get(int(item["id"]), []):
                        c = ("s_burr", "s_scratch").index(cats[int(a["category_id"])])
                        seg = a.get("segmentation", [])
                        if isinstance(seg, dict):
                            from pycocotools import mask as cm
                            rle = cm.frPyObjects(seg, h, w) if isinstance(seg.get("counts"), list) else seg
                            decoded = cm.decode(rle)
                            if decoded.ndim == 3:
                                decoded = decoded.any(-1)
                            mask[c] |= decoded.astype(np.uint8)
                        else:
                            m = Image.new("1", (w, h)); draw = ImageDraw.Draw(m)
                            for poly in seg:
                                if len(poly) >= 6:
                                    draw.polygon(list(zip(poly[::2], poly[1::2])), fill=1)
                            mask[c] |= np.asarray(m, dtype=np.uint8)
                    ihash = digest([list(rgb.shape), hashlib.sha256(rgb.tobytes()).hexdigest()])
                    if ihash in rawhashes and rawhashes[ihash] != i:
                        raise ValueError("Duplicate Groove pixels remain in the original index")
                    rawhashes[ihash] = i
                    key = digest([VERSION, ihash, hashlib.sha256(mask.tobytes()).hexdigest()])
                    rp, mp = self.cache / (key + ".rgb.npy"), self.cache / (key + ".mask.npy")
                    if not rp.is_file():
                        np.save(rp, rgb, allow_pickle=False)
                    if not mp.is_file():
                        np.save(mp, mask, allow_pickle=False)
                    self.paths[("vision", i)] = (rp, mp)
                    self.meta[("vision", i)] = dict(dx=1., dy=1.)
                    self.manifest.append(dict(task="vision", index=i, id=self.records["vision"][i]["id"],
                        pixels_sha256=ihash, coco_sha256=hashlib.sha256(content).hexdigest(),
                        mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(), source=source))
                    found.add(i)
        if found != set(allowed):
            raise ValueError(f"Could not resolve native Groove images: {set(allowed)-found}")
        self.positive = {c: [] for c in range(2)}
        self.points = {}
        prevalence = []
        for part in ("train", "val"):
            counts = [0, 0]; pixels = [0, 0]; total = 0
            for i in ss[part]:
                _, mask = self.get("vision", i)
                total += mask.shape[-2] * mask.shape[-1]
                for c in range(2):
                    yy, xx = np.nonzero(mask[c])
                    counts[c] += bool(len(yy)); pixels[c] += len(yy)
                    if part == "train" and len(yy):
                        self.positive[c].append(i)
                        # Bounded coordinate reservoir, training masks only.
                        step = max(1, len(yy) // 4096)
                        self.points[(i, c)] = (yy[::step], xx[::step])
            for c, label in enumerate(LABELS):
                prevalence.append(dict(partition=part, label=label, positive_images=counts[c],
                    images=len(ss[part]), positive_pixels=pixels[c], prevalence=pixels[c]/max(total, 1)))
                self.log(f"[DATA] {part}/{label}: {counts[c]}/{len(ss[part])} positive images, prevalence={pixels[c]/max(total,1):.7f}")
        if any(not self.positive[c] for c in range(2)):
            raise ValueError("A Groove class has no positive TRAIN image")
        write_csv(self.out / "groove_prevalence.csv", prevalence)

    def get(self, task, i):
        self.allowed(task, i)
        key = (task, i)
        if key not in self.lru:
            self.lru[key] = tuple(np.load(p, mmap_mode="r", allow_pickle=False) for p in self.paths[key])
        self.lru.move_to_end(key)
        while len(self.lru) > 6:
            self.lru.popitem(last=False)
        return self.lru[key]

    def sample_index(self, task, rng):
        groups = defaultdict(list)
        for i in self.split(task)["train"]:
            groups[self.records[task][i]["group"]].append(i)
        group = sorted(groups)[int(rng.integers(len(groups)))]
        return int(rng.choice(groups[group]))

    def patch(self, task, i, y, x, augment=False, rng=None, patch=None):
        rgb, target = self.get(task, i)
        p = patch or self.args.patch
        h, w = rgb.shape[:2]
        ih, iw = min(p, h-y), min(p, w-x)
        color = np.asarray(rgb[y:y+ih, x:x+iw]).copy()
        if task == "micro":
            z = np.asarray(target[y:y+ih, x:x+iw]).copy()
            valid = np.isfinite(z)
            z[~valid] = 0
            z = z[None] / self.scale
        else:
            z = np.asarray(target[:, y:y+ih, x:x+iw], dtype=np.float32).copy()
            valid = np.ones((ih, iw), dtype=bool)
        color = np.pad(color, ((0, p-ih), (0, p-iw), (0, 0)), mode="edge")
        z = np.pad(z, ((0, 0), (0, p-ih), (0, p-iw)), mode="constant")
        valid = np.pad(valid, ((0, p-ih), (0, p-iw)), mode="constant")
        # Global coordinates make a patch's metric datum identifiable from context.
        yy = 2*(y+np.arange(p))/max(h-1, 1)-1
        xx = 2*(x+np.arange(p))/max(w-1, 1)-1
        grid = np.stack(np.broadcast_arrays(xx[None, :], yy[:, None]), -1).astype(np.float32)
        pitch = np.zeros(2, dtype=np.float32)
        if task == "micro":
            m = self.meta[(task, i)]
            pitch = (np.log([m["dx"], m["dy"]])-self.pitch_center).astype(np.float32)
        global_rgb = thumbnail(rgb, self.args.context)
        if augment and rng is not None:
            # Flip the sampling grid with the local image; global context stays fixed.
            if rng.random() < .5:
                color, z, valid, grid = color[:, ::-1], z[:, :, ::-1], valid[:, ::-1], grid[:, ::-1]
            if rng.random() < .5:
                color, z, valid, grid = color[::-1], z[:, ::-1], valid[::-1], grid[::-1]
        return dict(x=np.ascontiguousarray(color.transpose(2, 0, 1), dtype=np.float32)/255.,
            y=np.ascontiguousarray(z, dtype=np.float32), valid=np.ascontiguousarray(valid[None], dtype=np.float32),
            context=np.ascontiguousarray(global_rgb.transpose(2, 0, 1), dtype=np.float32)/255.,
            grid=np.ascontiguousarray(grid), pitch=pitch, index=i, origin=(y, x), original=(ih, iw))

    def sample(self, task, rng, positive=False):
        if task == "vision" and positive:
            c = int(rng.integers(2)); i = int(rng.choice(self.positive[c]))
        else:
            i = self.sample_index(task, rng)
        rgb, _ = self.get(task, i); h, w = rgb.shape[:2]; p = self.args.patch
        if task == "vision" and positive:
            yy, xx = self.points[(i, c)]; k = int(rng.integers(len(yy)))
            y = int(np.clip(yy[k]-p//2+rng.integers(-p//4, p//4+1), 0, max(0, h-p)))
            x = int(np.clip(xx[k]-p//2+rng.integers(-p//4, p//4+1), 0, max(0, w-p)))
        else:
            y, x = int(rng.integers(max(1, h-p+1))), int(rng.integers(max(1, w-p+1)))
        return self.patch(task, i, y, x, augment=True, rng=rng)


class ModelUnavailable(RuntimeError):
    pass


def pinned_revision(repo, run):
    path = run.out / "model_revisions.json"
    saved = read_json(path)
    if repo in saved:
        return saved[repo]
    from huggingface_hub import HfApi
    revision = HfApi().model_info(repo).sha
    if not revision:
        raise ModelUnavailable(f"No revision resolved for {repo}")
    saved[repo] = revision
    write_json(path, saved)
    return revision


def ensure_timm(run):
    # Install only timm itself into a private import directory. Do not change torch,
    # transformers, NumPy or the user's original environments.
    target = run.args.root / "PARETO_V3" / "runtime" / "timm_1_0_22"
    if (target / "timm" / "__init__.py").is_file():
        sys.path.insert(0, str(target))
    try:
        from importlib.metadata import version
        available = tuple(int(x) for x in version("timm").split(".")[:3]) >= (1, 0, 20)
    except (ImportError, ValueError):
        available = False
    if available or (target / "timm" / "__init__.py").is_file():
        import timm
        if "convnext_tiny.dinov3_lvd1689m" in timm.list_models(pretrained=True):
            return timm
    if run.args.no_bootstrap:
        raise ModelUnavailable("DINOv3 needs timm >=1.0.20; omit --no-bootstrap for private timm installation")
    run.log(f"[SETUP] Installing timm==1.0.22 without dependencies into {target}")
    subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
        "--no-deps", "--target", str(target), "timm==1.0.22"], check=True)
    # A previously imported old timm cannot be safely hot-reloaded.
    if "timm" in sys.modules:
        raise ModelUnavailable("Private timm installed. Repeat the same command to load it in a fresh Python process.")
    sys.path.insert(0, str(target))
    import timm
    return timm


def build_model(task, variant, run, pretrained=True):
    torch = get_torch(run.args.threads)
    nn, F = torch.nn, torch.nn.functional
    kind = "dinov3" if variant.startswith("dinov3") else variant

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.kind = kind
            self.net = None
            self.channels = []
            try:
                if kind == "dinov3":
                    timm = ensure_timm(run)
                    repo = "timm/convnext_tiny.dinov3_lvd1689m"
                    rev = pinned_revision(repo, run) if pretrained else None
                    name = f"hf-hub:{repo}@{rev}" if pretrained else "convnext_tiny"
                    self.net = timm.create_model(name, pretrained=pretrained, features_only=True,
                        out_indices=(0, 1, 2, 3))
                    self.channels = list(self.net.feature_info.channels())
                elif kind == "dinov2":
                    from transformers import AutoModel
                    repo = "facebook/dinov2-small"
                    self.net = AutoModel.from_pretrained(repo, revision=pinned_revision(repo, run))
                    self.channels = [int(self.net.config.hidden_size)] * 4
                elif kind == "reference" and task == "micro":
                    from transformers import AutoModelForDepthEstimation
                    repo = "depth-anything/Depth-Anything-V2-Small-hf"
                    self.net = AutoModelForDepthEstimation.from_pretrained(repo, revision=pinned_revision(repo, run))
                    self.channels = [1]
                elif kind == "reference":
                    from transformers import SegformerModel
                    repo = "nvidia/segformer-b0-finetuned-ade-512-512"
                    self.net = SegformerModel.from_pretrained(repo, revision=pinned_revision(repo, run))
                    self.channels = list(self.net.config.hidden_sizes)
                elif kind != "unet":
                    raise ValueError(kind)
            except Exception as e:
                raise ModelUnavailable(f"{kind}: {type(e).__name__}: {e}") from e
            if self.net is not None:
                self.net.requires_grad_(False)
                self.net.eval()

        def train(self, mode=True):
            super().train(False)
            return self

        def forward(self, x):
            self.extent = (1., 1.)
            if self.net is None:
                return []
            mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
            std = x.new_tensor([.229, .224, .225])[None, :, None, None]
            z = (x-mean)/std
            with torch.no_grad():
                if self.kind == "dinov3":
                    return list(self.net(z))
                if self.kind in ("dinov2", "reference") and (self.kind == "dinov2" or task == "micro"):
                    # Preserve all native pixels: pad to patch14, never resize to224.
                    h, w = z.shape[-2:]
                    z = F.pad(z, (0, (-w) % 14, 0, (-h) % 14), mode="replicate")
                    self.extent = (h/z.shape[-2], w/z.shape[-1])
                if self.kind == "dinov2":
                    out = self.net(pixel_values=z, output_hidden_states=True)
                    hh, ww = z.shape[-2]//14, z.shape[-1]//14
                    result = []
                    for k in (3, 6, 9, 12):
                        tokens = out.hidden_states[k][:, 1:]
                        if tokens.shape[1] != hh*ww:
                            raise ValueError("Unexpected DINOv2 token grid")
                        result.append(tokens.transpose(1, 2).reshape(x.shape[0], -1, hh, ww))
                    return result
                if task == "micro":
                    return [self.net(pixel_values=z).predicted_depth[:, None]]
                return list(self.net(pixel_values=z, output_hidden_states=True).hidden_states)

    class Block(nn.Sequential):
        def __init__(self, a, b):
            super().__init__(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(4, b), nn.SiLU(),
                nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(4, b), nn.SiLU())

    class DenseAdapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = Encoder()
            # Identical DINOv3 initialization for fixed, FAMO and CAGrad variants.
            torch.manual_seed(run.args.seed)
            width = run.args.width
            self.local0 = Block(3, width)
            self.local1 = Block(width, width*2)
            self.local2 = Block(width*2, width*4)
            self.local3 = Block(width*4, width*4)
            self.global_net = nn.Sequential(Block(3, width), nn.AvgPool2d(2),
                Block(width, width*2), nn.AvgPool2d(2), nn.Conv2d(width*2, width, 1))
            self.proj = nn.ModuleList([nn.Conv2d(c, width, 1) for c in self.encoder.channels])
            self.fuse = Block(width*(5+len(self.proj))+2, width*4)
            self.up1 = Block(width*6, width*2)
            self.up0 = Block(width*3, width)
            self.head = nn.Conv2d(width, 1 if task == "micro" else 2, 1)
            self.coarse = nn.Conv2d(width*4, 1, 1)
            self.amplitude = nn.Linear(width*4, 1)
            self.objectness = nn.Linear(width*4, 2)
            if task == "vision":
                nn.init.constant_(self.head.bias, -1.5)
                nn.init.constant_(self.objectness.bias, -1.5)

        def forward(self, b):
            x = b["x"]; shape = x.shape[-2:]
            a = self.local0(x)
            c = self.local1(F.avg_pool2d(a, 2))
            d = self.local2(F.avg_pool2d(c, 2))
            e = self.local3(F.avg_pool2d(d, 2))
            size = e.shape[-2:]
            grid = F.interpolate(b["grid"].permute(0, 3, 1, 2), size=size,
                mode="bilinear", align_corners=True).permute(0, 2, 3, 1)
            global_feature = F.grid_sample(self.global_net(b["context"]), grid,
                mode="bilinear", padding_mode="border", align_corners=True)
            features = [e, global_feature]
            encoded = self.encoder(x)
            for project, feature in zip(self.proj, encoded):
                # Crop the PADDED feature field in continuous coordinates. Resizing
                # all 266px DINO features directly onto a 256px patch shifts geometry.
                fy = (torch.arange(size[0], device=x.device, dtype=x.dtype)+.5)/size[0]
                fx = (torch.arange(size[1], device=x.device, dtype=x.dtype)+.5)/size[1]
                gy, gx = torch.meshgrid(2*fy*self.encoder.extent[0]-1,
                    2*fx*self.encoder.extent[1]-1, indexing="ij")
                sample_grid = torch.stack([gx, gy], -1)[None].expand(x.shape[0], -1, -1, -1)
                features.append(F.grid_sample(project(feature), sample_grid, mode="bilinear",
                    padding_mode="border", align_corners=False))
            pitch = b["pitch"][:, :, None, None].expand(-1, -1, *size)
            features.append(pitch)
            fused = self.fuse(torch.cat(features, 1))
            pooled = fused.mean((-2, -1))
            z = self.up1(torch.cat([F.interpolate(fused, size=c.shape[-2:], mode="bilinear", align_corners=False), c], 1))
            z = self.up0(torch.cat([F.interpolate(z, size=shape, mode="bilinear", align_corners=False), a], 1))
            raw = self.head(z)
            if task == "vision":
                obj = self.objectness(pooled)[:, :, None, None]
                probability = (raw.sigmoid()*obj.sigmoid()).clamp(1e-7, 1-1e-7)
                return dict(pred=probability, conditional=raw, objectness=obj[:, :, 0, 0])
            coarse = F.interpolate(self.coarse(fused), size=shape, mode="bilinear", align_corners=False)
            residual = raw-raw.mean((-2, -1), keepdim=True)
            residual = residual/(residual.square().mean((-2, -1), keepdim=True)+1e-4).sqrt()
            amplitude = F.softplus(self.amplitude(pooled))[:, :, None, None]+1e-4
            return dict(pred=coarse+amplitude*residual, coarse=coarse, amplitude=amplitude)

    return DenseAdapter()


def to_batch(patches, device):
    torch = get_torch()
    return {key: torch.from_numpy(np.stack([p[key] for p in patches])).to(device)
        for key in ("x", "y", "valid", "context", "grid", "pitch")}


def objective_vector(task, model, batches):
    torch = get_torch(); F = torch.nn.functional
    if task == "micro":
        b = batches[0]; out = model(b); pred, target, valid = out["pred"], b["y"], b["valid"]
        def avg(x):
            return (x*valid).sum((-2, -1))/valid.sum((-2, -1)).clamp_min(1)
        center_y, center_p = avg(target)[:, :, None, None], avg(pred)[:, :, None, None]
        sq_y = avg((target-center_y).square()).clamp_min(1e-8).sqrt()
        sq_p = avg((pred-center_p).square()).clamp_min(1e-8).sqrt()
        relative = sq_y.detach().clamp_min(.05)[:, :, None, None]
        height = avg(F.smooth_l1_loss(pred/relative, target/relative, reduction="none", beta=.5)).mean()
        # Coarse supervision discourages the two branches from cancelling each other.
        smooth = F.avg_pool2d(F.pad(target*valid, (7, 7, 7, 7), mode="replicate"), 15, stride=1)
        smooth = smooth/F.avg_pool2d(F.pad(valid, (7, 7, 7, 7), mode="replicate"), 15, stride=1).clamp_min(.01)
        height = height+.2*avg(F.smooth_l1_loss(out["coarse"]/relative, smooth/relative,
            reduction="none", beta=.5)).mean()
        amplitude = (torch.log(sq_p+.02)-torch.log(sq_y+.02)).abs().mean()
        gradient_terms = []
        for axis in (-2, -1):
            mask = valid.diff(dim=axis).abs() == 0
            mask = mask & ((valid.narrow(axis, 0, valid.shape[axis]-1)) > 0)
            error = F.smooth_l1_loss(pred.diff(dim=axis)/relative,
                target.diff(dim=axis)/relative, reduction="none", beta=.2)
            gradient_terms.append((error*mask).sum()/mask.sum().clamp_min(1))
        # Windowed PSD is a secondary structural objective, never a phase substitute.
        h, w = pred.shape[-2:]
        window = torch.hann_window(h, periodic=False, device=pred.device)[:, None]*torch.hann_window(w, periodic=False, device=pred.device)[None, :]
        pp = torch.fft.rfft2((pred-center_p)*valid*window, norm="ortho").abs().square()
        tt = torch.fft.rfft2((target-center_y)*valid*window, norm="ortho").abs().square()
        spectrum = (torch.log1p(pp)-torch.log1p(tt)).abs().mean()
        structure = .5*sum(gradient_terms)+.25*spectrum
        return torch.stack([height+1e-8, amplitude+1e-8, structure+1e-8])
    # The uniform stream retains natural foreground prevalence. The extra positive
    # stream supplies conditional shape/boundary supervision, not a replacement prior.
    natural, positive = batches
    a, b = model(natural), model(positive)
    valid, target = natural["valid"], natural["y"]
    risk = (F.binary_cross_entropy(a["pred"], target, reduction="none")*valid).sum()/(2*valid.sum().clamp_min(1))
    presence = (target*valid).flatten(2).any(-1).float()
    risk = risk+.2*F.binary_cross_entropy_with_logits(a["objectness"], presence)
    yy, vv = positive["y"], positive["valid"]
    prob = b["conditional"].sigmoid()
    present = (yy*vv).sum((-2, -1)) > 0
    inter = (prob*yy*vv).sum((-2, -1))
    denominator = ((prob+yy)*vv).sum((-2, -1))
    dice = 1-(2*inter+1e-5)/(denominator+1e-5)
    region = dice[present].mean() if present.any() else prob.mean()*0
    pos_presence = (yy*vv).flatten(2).any(-1).float()
    region = region+.2*F.binary_cross_entropy_with_logits(b["objectness"], pos_presence)
    # Boundary band loss only on positive ROIs; no unverified hard-negative mining.
    outer = F.max_pool2d(yy, 5, stride=1, padding=2)
    inner = -F.max_pool2d(-yy, 5, stride=1, padding=2)
    band = (outer-inner)*vv
    edge = (F.binary_cross_entropy_with_logits(b["conditional"], yy, reduction="none")*band).sum()/band.sum().clamp_min(1)
    return torch.stack([risk+1e-8, region+1e-8, edge+1e-8])


class MultiObjective:
    """FAMO same-batch before/after update, or three-objective CAGrad.

    All variants use identical fixed initial objective scales. FAMO task logits
    live on CPU and are updated with the closed-form softmax Jacobian product.
    CAGrad uses all trainable adapter parameters and a 3x3 simplex subproblem.
    """
    def __init__(self, method, normalizer, alpha=.5):
        torch = get_torch()
        self.method, self.alpha = method, alpha
        self.normalizer = np.maximum(np.asarray(normalizer, float), 1e-4)
        self.logits = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        self.optimizer = torch.optim.Adam([self.logits], lr=.025, weight_decay=.01)
        self.last_weights = [1/3]*3

    def normalized(self, losses):
        return losses/losses.new_tensor(self.normalizer)

    def backward(self, losses, params):
        torch = get_torch()
        values = self.normalized(losses)
        if not torch.isfinite(values).all():
            raise FloatingPointError(f"Nonfinite objectives: {values.detach().cpu().tolist()}")
        if self.method == "fixed":
            values.mean().backward(); self.last_weights = [1/3]*3
        elif self.method == "famo":
            d = values.detach().clamp_min(1e-8)
            z = self.logits.detach().softmax(0).to(d.device, dtype=d.dtype)
            weights = z/d
            weights = weights/weights.sum()
            (weights*values).sum().backward()
            self.before = d.cpu().double()
            self.last_weights = weights.cpu().tolist()
        else:
            from scipy.optimize import minimize
            gradients = []
            for k in range(3):
                gs = torch.autograd.grad(values[k], params, retain_graph=k < 2, allow_unused=True)
                gradients.append(torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(gs, params)]))
            gg = torch.stack(gradients)
            gram = (gg @ gg.T).detach().cpu().double().numpy()
            # Rescale the tiny convex problem for numerical stability only.
            gram = gram/max(float(np.trace(gram)), 1e-20)
            uniform = np.full(3, 1/3)
            coefficient = self.alpha*np.sqrt(max(float(uniform @ gram @ uniform), 0))
            def value(w):
                return float(w @ gram @ uniform+coefficient*np.sqrt(max(float(w @ gram @ w), 1e-20)))
            def jac(w):
                return gram @ uniform+coefficient*(gram @ w)/np.sqrt(max(float(w @ gram @ w), 1e-20))
            solution = minimize(value, uniform, jac=jac, method="SLSQP", bounds=[(0, 1)]*3,
                constraints=[dict(type="eq", fun=lambda w: w.sum()-1, jac=lambda w: np.ones(3))],
                options=dict(maxiter=100, ftol=1e-10))
            if not solution.success or not np.isfinite(solution.x).all():
                raise RuntimeError(f"CAGrad simplex solver failed: {solution.message}")
            w = np.maximum(solution.x, 0); w /= w.sum()
            norm = np.sqrt(max(float(w @ gram @ w), 1e-20))
            weights = uniform+coefficient/norm*w
            # Explicit CAGrad rescaling convention: 1/(1+alpha).
            final = (torch.as_tensor(weights, device=gg.device, dtype=gg.dtype) @ gg)/(1+self.alpha)
            offset = 0
            for p in params:
                p.grad = final[offset:offset+p.numel()].view_as(p).clone()
                offset += p.numel()
            self.last_weights = (weights/(1+self.alpha)).tolist()
        return values.detach().cpu().numpy()

    def update_after(self, after):
        if self.method != "famo":
            return
        torch = get_torch()
        current = self.normalized(after).detach().clamp_min(1e-8).cpu().double()
        delta = self.before.log()-current.log()
        z = self.logits.detach().softmax(0)
        gradient = z*(delta-(z*delta).sum())
        self.optimizer.zero_grad(set_to_none=True)
        self.logits.grad = gradient
        self.optimizer.step()

    def state_dict(self):
        return dict(method=self.method, alpha=self.alpha, normalizer=self.normalizer.tolist(),
            logits=self.logits.detach().clone(), optimizer=self.optimizer.state_dict(), last_weights=self.last_weights)

    def load_state_dict(self, d):
        self.normalizer = np.asarray(d["normalizer"], float)
        with get_torch().no_grad():
            self.logits.copy_(d["logits"])
        self.optimizer.load_state_dict(d["optimizer"])
        self.last_weights = d["last_weights"]


class Resources:
    def __init__(self, run):
        self.run, self.args = run, run.args
        self.device = "cpu"
        self.cooldown = 0.
        self.last_probe = 0.

    def ram_available(self):
        try:
            import psutil
            return psutil.virtual_memory().available/2**30
        except ImportError:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1])/2**20
        return float("inf")

    def gpu_info(self):
        try:
            result = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.free",
                "--format=csv,noheader,nounits", f"--id={self.args.gpu}"],
                capture_output=True, text=True, timeout=5, check=True)
            total, free = map(float, result.stdout.strip().splitlines()[0].split(","))
            return total/1024, free/1024
        except (OSError, ValueError, subprocess.SubprocessError):
            return None

    def choose(self):
        torch = get_torch()
        if self.args.device == "cpu" or not torch.cuda.is_available() or time.monotonic() < self.cooldown:
            if self.args.device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but unavailable")
            return "cpu"
        info = self.gpu_info()
        if not info or info[1] < self.args.gpu_reserve_gb+.75:
            return "cpu"
        try:
            torch.cuda.set_device(self.args.gpu)
            torch.cuda.init()
            warm_free, total = torch.cuda.mem_get_info(self.args.gpu)
            info2 = self.gpu_info()
            free = min(warm_free/2**30, info2[1] if info2 else float("inf"))
            budget = min(self.args.gpu_cap_gb, free-self.args.gpu_reserve_gb)
            if budget < .65:
                return "cpu"
            torch.cuda.set_per_process_memory_fraction(min(.90, budget/(total/2**30)), self.args.gpu)
            self.run.log(f"[GPU] warm free={free:.2f} GiB; allocator cap={budget:.2f}; reserve={self.args.gpu_reserve_gb:.2f}")
            return f"cuda:{self.args.gpu}"
        except (RuntimeError, ValueError):
            return "cpu"

    def move(self, model, optimizer, device):
        torch = get_torch()
        model.to(device)
        if optimizer:
            for state in optimizer.state.values():
                for key, value in state.items():
                    if torch.is_tensor(value):
                        state[key] = value.to(device)
        self.device = device

    def probe(self, model, optimizer=None, force=False):
        now = time.monotonic()
        if not force and now-self.last_probe < 15:
            return
        self.last_probe = now
        available = self.ram_available()
        if available < self.args.ram_reserve_gb:
            raise MemoryError(f"RAM available={available:.2f} GiB below reserve={self.args.ram_reserve_gb}; checkpoint then resume later")
        desired = self.device
        if self.device == "cpu":
            desired = self.choose()
        else:
            info = self.gpu_info()
            if info and info[1] < max(.25, self.args.gpu_reserve_gb-.2):
                desired = "cpu"; self.cooldown = now+60
        if desired != self.device:
            old = self.device
            try:
                self.move(model, optimizer, desired)
                self.run.log(f"[HANDOFF] {old} -> {desired}; optimizer preserved")
            except RuntimeError as e:
                if "out of memory" not in str(e).lower():
                    raise
                self.fallback(model, optimizer)
        info = self.gpu_info()
        self.run.log(f"[RESOURCES] device={self.device}; RAM available={available:.1f} GiB; GPU free={info[1]:.2f} GiB" if info else
            f"[RESOURCES] device={self.device}; RAM available={available:.1f} GiB")

    def fallback(self, model, optimizer=None):
        torch = get_torch()
        if optimizer:
            optimizer.zero_grad(set_to_none=True)
        self.move(model, optimizer, "cpu")
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        self.cooldown = time.monotonic()+120
        self.run.log("[OOM] Continuing on CPU; GPU retry after 120 seconds")


def micro_summary(rows):
    groups = grouped(rows)
    result = {key: mean_finite([r[key] for r in groups]) for key in (
        "mae_um", "mse_um2", "zero_mae_um", "corr", "sq_ratio", "profile_mae_um", "profile_zero_mae_um", "profile_corr")}
    result["rmse_um"] = math.sqrt(max(result["mse_um2"], 0))
    result["skill0_pct"] = 100*(1-result["mae_um"]/max(result["zero_mae_um"], 1e-12))
    result["profile_skill0_pct"] = 100*(1-result["profile_mae_um"]/max(result["profile_zero_mae_um"], 1e-12))
    result["flat_pct"] = 100*mean_finite([r["flat"] for r in groups])
    # Macro specimen-relative error stops two rough specimens from determining
    # essentially every checkpoint decision. Raw micrometre scores remain primary
    # reported physical errors and are never renormalized at inference.
    result["balanced_relative_mae"] = mean_finite([r["mae_um"]/max(r["zero_mae_um"], .001) for r in groups])
    result["balanced_skill0_pct"] = 100*(1-result["balanced_relative_mae"])
    result["median_group_sq_ratio"] = float(np.median([r["sq_ratio"] for r in groups]))
    result["groups"] = len(groups)
    return result, groups


def micro_row(rec, truth, pred, length):
    valid = np.isfinite(truth)
    a, b = truth[valid].astype(float), pred[valid].astype(float)
    yy, pp = extract_profiles(truth, length), extract_profiles(pred, length)
    sq, psq = max(float(np.std(a)), 1e-9), float(np.std(b))
    return dict(id=rec["id"], group=rec["group"], material=rec.get("stratum", ""), process=rec.get("process", ""),
        mae_um=float(np.mean(abs(a-b))), mse_um2=float(np.mean((a-b)**2)), zero_mae_um=float(np.mean(abs(a))),
        corr=corr(a, b), target_sq_um=sq, predicted_sq_um=psq, sq_ratio=psq/sq, flat=float(psq/sq < .1),
        profile_mae_um=float(np.nanmean(abs(yy-pp))), profile_zero_mae_um=float(np.nanmean(abs(yy))),
        profile_corr=mean_finite([corr(x, y) for x, y in zip(yy, pp)]))


class SegStats:
    """Full-image streaming PR histograms. AP is explicitly a logit-bin approximation.

    No pixel subsampling; 65,536 fixed bins over logits [-24,16]. The same bins
    determine validation operating points. Empty-image FP means ANY predicted
    pixel, with no mask-guided cropping or connected-component postprocessing.
    """
    def __init__(self, min_recall=.5, max_fp=.2, bins=65536):
        self.bins, self.min_recall, self.max_fp = bins, min_recall, max_fp
        self.items = []

    def add(self, name, truth, pred):
        entry = dict(name=name, positive=[], negative=[], maxbin=[])
        for c in range(2):
            score = np.clip(np.asarray(pred[c], np.float64), 1e-12, 1-1e-12)
            logits = np.log(score)-np.log1p(-score)
            bucket = np.clip(np.floor((logits+24)/40*self.bins), 0, self.bins-1).astype(np.int32)
            yy = np.asarray(truth[c], bool)
            entry["positive"].append(np.bincount(bucket[yy], minlength=self.bins))
            entry["negative"].append(np.bincount(bucket[~yy], minlength=self.bins))
            entry["maxbin"].append(int(bucket.max()))
        self.items.append(entry)

    def summarize(self):
        result, details, curves = {}, [], {}
        all_feasible, aps, dices = True, [], []
        for c, label in enumerate(LABELS):
            positive = np.stack([x["positive"][c] for x in self.items])
            negative = np.stack([x["negative"][c] for x in self.items])
            gt = positive.sum(1)
            tp = np.cumsum(positive[:, ::-1], axis=1)[:, ::-1]
            fp = np.cumsum(negative[:, ::-1], axis=1)[:, ::-1]
            total_positive = max(int(gt.sum()), 1)
            recall = tp.sum(0)/total_positive
            precision = tp.sum(0)/np.maximum(tp.sum(0)+fp.sum(0), 1)
            positive_images = gt > 0
            empty_images = ~positive_images
            if positive_images.any():
                dice_pos = (2*tp[positive_images]/np.maximum(gt[positive_images, None]+tp[positive_images]+fp[positive_images], 1)).mean(0)
                detection_recall = (tp[positive_images] > 0).mean(0)
            else:
                dice_pos = np.full(self.bins, np.nan); detection_recall = np.zeros(self.bins)
            empty_fp = (fp[empty_images] > 0).mean(0) if empty_images.any() else np.full(self.bins, np.nan)
            feasible = (recall >= self.min_recall) & (detection_recall >= self.min_recall) & (empty_fp <= self.max_fp)
            feasible &= positive_images.any() and empty_images.any()
            ok = bool(feasible.any())
            all_feasible &= ok
            choices = np.where(feasible)[0] if ok else np.where(recall >= self.min_recall)[0]
            if not len(choices):
                choices = np.arange(self.bins)
            best = int(choices[np.nanargmax(dice_pos[choices])]) if np.isfinite(dice_pos[choices]).any() else self.bins-1
            fixed = min(self.bins-1, int(24/40*self.bins))
            rec_high, prec_high = recall[::-1], precision[::-1]
            ap = float(np.sum(np.diff(np.r_[0, rec_high])*prec_high)) if gt.sum() else float("nan")
            aps.append(ap); dices.append(float(dice_pos[best]))
            threshold_logit = -24+40*best/self.bins
            result.update({f"{label}_ap_binned": ap, f"{label}_prevalence": float(gt.sum()/(positive.sum()+negative.sum())),
                f"{label}_dice_positive_05": float(dice_pos[fixed]), f"{label}_dice_positive_tuned": float(dice_pos[best]),
                f"{label}_precision": float(precision[best]), f"{label}_recall": float(recall[best]),
                f"{label}_image_detection_recall": float(detection_recall[best]), f"{label}_empty_fp": float(empty_fp[best]),
                f"{label}_threshold": float(1/(1+math.exp(-threshold_logit))), f"{label}_feasible": ok,
                f"{label}_positive_images": int(positive_images.sum()), f"{label}_empty_images": int(empty_images.sum())})
            for j, item in enumerate(self.items):
                t, f, g = int(tp[j, best]), int(fp[j, best]), int(gt[j])
                details.append(dict(id=item["name"], label=label, gt_pixels=g, tp=t, fp=f,
                    dice_positive=2*t/(g+t+f) if g else float("nan"), empty_fp=float(f > 0) if not g else float("nan")))
            keep = np.unique(np.linspace(0, self.bins-1, 512).astype(int))
            curves[label] = dict(recall=recall[keep].tolist(), precision=precision[keep].tolist(),
                empty_fp=empty_fp[keep].tolist(), positive_dice=dice_pos[keep].tolist())
        result["mean_ap_binned"] = mean_finite(aps)
        result["worst_class_ap_binned"] = float(np.nanmin(aps))
        result["mean_positive_dice_tuned"] = mean_finite(dices)
        result["worst_class_positive_dice_tuned"] = float(np.nanmin(dices))
        result["feasible_empirical_validation"] = all_feasible
        result["ap_definition"] = f"full-pixel logit histogram, {self.bins} bins [-24,16]"
        result["threshold_selection_partition"] = "validation; exploratory, not an independent test"
        return result, details, curves


def model_adapter_state(model):
    # Frozen pretrained weights stay in the Hub cache, not in 24 duplicate files.
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if not k.startswith("encoder.")}


def load_adapter(model, state):
    missing = model.load_state_dict(state, strict=False)
    if missing.unexpected_keys or any(not k.startswith("encoder.") for k in missing.missing_keys):
        raise ValueError(f"Adapter checkpoint mismatch: {missing}")


def atomic_torch_save(path, data):
    torch = get_torch(); path = Path(path)
    part = path.with_suffix(path.suffix+".part")
    torch.save(data, part)
    part.replace(path)


def cpu_snapshot(x):
    """Small trainable-state rollback; never clones the frozen backbone on GPU."""
    torch = get_torch()
    if torch.is_tensor(x):
        return x.detach().cpu().clone()
    if isinstance(x, dict):
        return {k: cpu_snapshot(v) for k, v in x.items()}
    if isinstance(x, list):
        return [cpu_snapshot(v) for v in x]
    if isinstance(x, tuple):
        return tuple(cpu_snapshot(v) for v in x)
    return x


class Run:
    def __init__(self, args):
        self.args = args
        args.root = args.root.expanduser().resolve()
        self.out = (args.out or args.root / "PARETO_V3" / f"pilot_f{args.fold}_s{args.seed}").expanduser().resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        import fcntl
        self.lock = (self.out / "run.lock").open("a+")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError(f"This v3 output already has a live process: {self.out}") from e
        self.logfile = (self.out / "live.log").open("a", buffering=1)
        self.stop = False
        import signal
        def interrupted(signum, frame):
            self.stop = True
            self.log("[INTERRUPT] Saving at the next completed update; repeat the command to resume")
        signal.signal(signal.SIGINT, interrupted)
        signal.signal(signal.SIGTERM, interrupted)
        self.log(f"{VERSION} — NEW VALIDATION-ONLY PILOT")
        self.log(f"Output: {self.out}")
        self.log("No claim of SOTA. No calibration/test masks or heights are loaded. Existing test results are development-exposed.")
        self.data = Data(args, self.out, self.log)
        params = {k: v for k, v in vars(args).items() if k not in (
            "command", "device", "gpu", "gpu_cap_gb", "gpu_reserve_gb", "ram_reserve_gb", "threads", "ask_token", "no_bootstrap", "max_seconds", "out")}
        science = dict(version=VERSION, parameters=params, script=sha_file(Path(__file__)),
            index=sha_file(self.data.work/"index.json"), splits=sha_file(self.data.work/"splits.json"),
            config=sha_file(self.data.work/"config.json"))
        self.signature = digest(science)
        old = read_json(self.out / "protocol.json")
        if old and old.get("signature") != self.signature:
            raise ValueError("Scientific settings/source changed. Choose a NEW --out directory; old results were retained.")
        write_json(self.out / "protocol.json", dict(signature=self.signature, scientific=science,
            started=old.get("started", datetime.now().astimezone().isoformat()),
            selection="validation only", annotation_version="original VISION burr/scratch; not DS-VISION"))
        if args.ask_token:
            token = getpass.getpass("HF read token (hidden; Enter uses the cached login): ").strip()
            if token:
                os.environ["HF_TOKEN"] = token
                os.environ["HUGGING_FACE_HUB_TOKEN"] = token
        self.resource = Resources(self)
        self.results = []

    def log(self, message):
        text = datetime.now().astimezone().strftime("[%H:%M:%S] ")+str(message)
        print(text, flush=True)
        self.logfile.write(text+"\n")

    def status(self, folder, state, **extra):
        write_json(folder / "status.json", dict(state=state, updated=datetime.now().astimezone().isoformat(), **extra))

    def batches(self, task, step, seed_offset=0):
        rng = np.random.default_rng(self.args.seed+step*1009+seed_offset)
        patches = [self.data.sample(task, rng)]
        if task == "vision":
            patches.append(self.data.sample(task, rng, positive=True))
        return [[p] for p in patches]

    def forward_patch(self, model, patch, optimizer=None):
        torch = get_torch()
        try:
            with torch.no_grad():
                return model(to_batch([patch], self.resource.device))["pred"][0].cpu().numpy()
        except RuntimeError as e:
            if "out of memory" not in str(e).lower() or not self.resource.device.startswith("cuda"):
                raise
            self.resource.fallback(model, optimizer)
            with torch.no_grad():
                return model(to_batch([patch], "cpu"))["pred"][0].cpu().numpy()

    def predict(self, model, task, i, optimizer=None):
        self.resource.probe(model, optimizer)
        rgb, _ = self.data.get(task, i)
        h, w = rgb.shape[:2]; p = self.args.patch
        channels = 1 if task == "micro" else 2
        total = np.zeros((channels, h, w), dtype=np.float32)
        count = np.zeros((h, w), dtype=np.float32)
        # Positive taper avoids uncovered edges while reducing patch seams.
        taper = np.outer(np.hanning(p)+.1, np.hanning(p)+.1).astype(np.float32)
        model.eval()
        for y in positions(h, p, self.args.stride):
            for x in positions(w, p, self.args.stride):
                patch = self.data.patch(task, i, y, x)
                ph, pw = patch["original"]
                pred = self.forward_patch(model, patch, optimizer)[:, :ph, :pw]
                total[:, y:y+ph, x:x+pw] += pred*taper[:ph, :pw]
                count[y:y+ph, x:x+pw] += taper[:ph, :pw]
        if (count <= 0).any():
            raise RuntimeError("Tiling left uncovered native pixels")
        pred = total/count[None]
        return pred[0]*self.data.scale if task == "micro" else pred

    def evaluate(self, model, task, folder, step, optimizer=None, final=False, indices=None):
        rows, selected = [], []
        indices = indices if indices is not None else self.data.split(task)["val"]
        stats = SegStats(self.args.min_recall, self.args.max_empty_fp) if task == "vision" else None
        model.eval()
        predictions = folder / "predictions"
        if final:
            predictions.mkdir(exist_ok=True)
        for k, i in enumerate(indices):
            pred = self.predict(model, task, i, optimizer)
            _, truth = self.data.get(task, i)
            rec = self.data.records[task][i]
            if task == "micro":
                rows.append(micro_row(rec, truth, pred, self.data.length))
            else:
                stats.add(rec["id"], truth, pred)
            if final:
                # Full maps, not just attractive crops; compressed arrays keep size bounded.
                path = predictions / f"{rec['id']}.npz"
                with path.open("wb") as f:
                    np.savez_compressed(f, pred=pred.astype(np.float32), index=i)
                if len(selected) < 3:
                    selected.append((i, np.asarray(pred).copy()))
            if k % 5 == 0 or k == len(indices)-1:
                self.log(f"[VAL] {folder.name} step={step}: full native images {k+1}/{len(indices)} on {self.resource.device}")
        if task == "micro":
            metrics, groups = micro_summary(rows)
            write_csv(folder / ("final_observations.csv" if final else "latest_observations.csv"), rows)
            write_csv(folder / ("final_groups.csv" if final else "latest_groups.csv"), groups)
        else:
            metrics, rows, curves = stats.summarize()
            write_csv(folder / ("final_images.csv" if final else "latest_images.csv"), rows)
            write_json(folder / ("final_pr_curves.json" if final else "latest_pr_curves.json"), curves)
        metrics["step"] = step
        if final:
            write_json(folder / "final_validation.json", metrics)
            self.figures(task, selected, folder, metrics)
        return metrics

    def comparison_key(self, task, metrics):
        if task == "micro":
            accepted = self.micro_acceptable(metrics)
            return (float(accepted), -float(metrics["balanced_relative_mae"]), -float(metrics["mae_um"]))
        if metrics["feasible_empirical_validation"]:
            return (1., metrics["worst_class_positive_dice_tuned"], metrics["mean_positive_dice_tuned"])
        return (0., metrics["worst_class_ap_binned"], metrics["mean_ap_binned"])

    def micro_acceptable(self, metrics):
        # Explicit feasibility screen for a PILOT, not a definition of SOTA.
        return (metrics["skill0_pct"] > 0 and metrics["balanced_skill0_pct"] > 0
            and metrics["corr"] >= self.args.min_micro_corr
            and self.args.min_sq_ratio <= metrics["median_group_sq_ratio"] <= self.args.max_sq_ratio
            and metrics["flat_pct"] < 50)

    def checkpoint(self, folder, model, optimizer, moo, step, best_key, history, elapsed):
        atomic_torch_save(folder / "last.pt", dict(signature=self.signature, model=model_adapter_state(model),
            optimizer=optimizer.state_dict(), moo=moo.state_dict(), step=step, best_key=best_key,
            history=history, seconds=elapsed, torch_rng=get_torch().get_rng_state(),
            cuda_rng=get_torch().cuda.get_rng_state_all() if get_torch().cuda.is_initialized() else None))

    def fit(self, task, variant):
        torch = get_torch(self.args.threads)
        name = f"{task}__{variant}__f{self.args.fold}"
        folder = self.out / name; folder.mkdir(exist_ok=True)
        finished = read_json(folder / "result.json")
        if finished.get("finished"):
            self.results.append(finished)
            self.log(f"[REUSE] {name}")
            return True
        self.status(folder, "LOADING", task=task, model=variant)
        random.seed(self.args.seed); np.random.seed(self.args.seed); torch.manual_seed(self.args.seed)
        self.log(f"[MODEL] {name}: loading real pretrained weights where requested; no random fallback")
        model = build_model(task, variant, self)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=self.args.lr,
            weight_decay=1e-4, foreach=False)
        params = [p for p in model.parameters() if p.requires_grad]
        self.resource.device = "cpu"
        self.resource.probe(model, optimizer, force=True)
        method = "famo" if variant.endswith("_famo") else "cagrad" if variant.endswith("_cagrad") else "fixed"
        limit = self.args.micro_steps if task == "micro" else self.args.vision_steps
        step, history, best_key, previous = 0, [], (-float("inf"),), 0.
        path = folder / "last.pt"
        if path.is_file():
            saved = torch.load(path, map_location="cpu", weights_only=False)
            if saved["signature"] != self.signature:
                raise ValueError("Checkpoint signature differs")
            load_adapter(model, saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            self.resource.move(model, optimizer, self.resource.device)
            moo = MultiObjective(method, saved["moo"]["normalizer"], self.args.cagrad_alpha)
            moo.load_state_dict(saved["moo"])
            step, history, best_key, previous = saved["step"], saved["history"], tuple(saved["best_key"]), saved["seconds"]
            torch.set_rng_state(saved["torch_rng"])
            if saved.get("cuda_rng") is not None and torch.cuda.is_initialized():
                torch.cuda.set_rng_state_all(saved["cuda_rng"])
            self.log(f"[RESUME] {name}: completed update {step}/{limit}")
        else:
            initial = []
            for k in range(3):
                patches = self.batches(task, k, seed_offset=7919)
                while True:
                    try:
                        with torch.no_grad():
                            batches = [to_batch(p, self.resource.device) for p in patches]
                            initial.append(objective_vector(task, model, batches).cpu().numpy())
                        break
                    except RuntimeError as e:
                        if "out of memory" not in str(e).lower() or self.resource.device == "cpu":
                            raise
                        batches = None; self.resource.fallback(model, optimizer)
            moo = MultiObjective(method, np.mean(initial, 0), self.args.cagrad_alpha)
        write_json(folder / "fit_protocol.json", dict(task=task, variant=variant, optimizer=method,
            fixed_initial_objective_scales=moo.normalizer.tolist(), trainable_parameters=sum(p.numel() for p in params),
            total_parameters=sum(p.numel() for p in model.parameters()), initial_seed=self.args.seed,
            pretrained_encoder_frozen=variant != "unet", reference="pretrained frozen encoder + native trainable adapter",
            cagrad_rescaling="1/(1+alpha)", famo_update="same minibatch before/after model step",
            native_patch=self.args.patch, split_fingerprint=self.signature))
        start = time.monotonic(); completed = step
        self.log(f"[START] {name}: {method}; updates={limit}; trainable={sum(p.numel() for p in params):,}; device={self.resource.device}")
        try:
            if not (folder / "best.pt").is_file():
                metrics = self.evaluate(model, task, folder, step, optimizer)
                best_key = self.comparison_key(task, metrics)
                atomic_torch_save(folder / "best.pt", dict(model=model_adapter_state(model), step=step, metrics=metrics, signature=self.signature))
                history.append(dict(kind="validation", **metrics))
            self.checkpoint(folder, model, optimizer, moo, completed, best_key, history, previous)
            for step in range(completed+1, limit+1):
                if self.stop or (self.args.max_seconds and time.monotonic()-start >= self.args.max_seconds):
                    break
                self.resource.probe(model, optimizer)
                patches = self.batches(task, step)
                model.train()
                while True:
                    batches = None; losses = None
                    # AdamW may fail after updating only some tensors. Preserve the
                    # small adapter + moments before a CUDA update, then roll back
                    # before retrying on CPU, rather than applying a partial step twice.
                    rollback = (model_adapter_state(model), cpu_snapshot(optimizer.state_dict())) if self.resource.device.startswith("cuda") else None
                    try:
                        optimizer.zero_grad(set_to_none=True)
                        batches = [to_batch(p, self.resource.device) for p in patches]
                        losses = objective_vector(task, model, batches)
                        raw = losses.detach().cpu().numpy()
                        normalized = moo.backward(losses, params)
                        grad_norm = torch.nn.utils.clip_grad_norm_(params, 5., error_if_nonfinite=True)
                        if float(grad_norm) == 0:
                            raise RuntimeError("All training gradients are zero")
                        optimizer.step()
                        break
                    except RuntimeError as e:
                        if "out of memory" not in str(e).lower() or self.resource.device == "cpu":
                            raise
                        batches = losses = None
                        self.resource.fallback(model, optimizer)
                        if rollback is not None:
                            load_adapter(model, rollback[0]); optimizer.load_state_dict(rollback[1])
                        rollback = None
                completed = step
                if method == "famo":
                    while True:
                        try:
                            with torch.no_grad():
                                batches = [to_batch(p, self.resource.device) for p in patches]
                                after = objective_vector(task, model, batches)
                            moo.update_after(after)
                            break
                        except RuntimeError as e:
                            if "out of memory" not in str(e).lower() or self.resource.device == "cpu":
                                raise
                            batches = losses = None; self.resource.fallback(model, optimizer)
                batches = losses = None
                if step % self.args.log_every == 0 or step == limit:
                    elapsed = time.monotonic()-start
                    rate = elapsed/max(1, step-(saved["step"] if path.is_file() and 'saved' in locals() else 0))
                    self.log(f"[TRAIN] {name} {step}/{limit}; L={','.join(f'{x:.4g}' for x in raw)}; w={','.join(f'{x:.3f}' for x in moo.last_weights)}; {rate:.2f}s/update; {self.resource.device}")
                    history.append(dict(kind="train", step=step, seconds=previous+elapsed, loss0=float(raw[0]),
                        loss1=float(raw[1]), loss2=float(raw[2]), normalized_mean=float(np.mean(normalized)), grad_norm=float(grad_norm)))
                    self.status(folder, "RUNNING", task=task, model=variant, step=step, limit=limit, device=self.resource.device)
                if step % self.args.eval_every == 0 or step == limit:
                    metrics = self.evaluate(model, task, folder, step, optimizer)
                    history.append(dict(kind="validation", **metrics))
                    key = self.comparison_key(task, metrics)
                    if key > best_key:
                        best_key = key
                        atomic_torch_save(folder / "best.pt", dict(model=model_adapter_state(model), step=step, metrics=metrics, signature=self.signature))
                    if task == "micro":
                        self.log(f"[SCORE] {name}: MAE={metrics['mae_um']:.4f} um; skill0={metrics['skill0_pct']:.2f}%; corr={metrics['corr']:.3f}; SqRatio={metrics['sq_ratio']:.3f}")
                    else:
                        self.log(f"[SCORE] {name}: APbin={metrics['mean_ap_binned']:.5f}; Dice+={metrics['mean_positive_dice_tuned']:.3f}; feasible={metrics['feasible_empirical_validation']}")
                if step % self.args.save_every == 0 or step % self.args.eval_every == 0 or step == limit:
                    self.checkpoint(folder, model, optimizer, moo, completed, best_key, history, previous+time.monotonic()-start)
                    write_csv(folder / "history.csv", history)
            self.checkpoint(folder, model, optimizer, moo, completed, best_key, history, previous+time.monotonic()-start)
            write_csv(folder / "history.csv", history)
            if completed < limit:
                self.status(folder, "PAUSED", task=task, model=variant, step=completed, limit=limit)
                self.log(f"[PAUSED] {name}: update {completed}; repeat the SAME command")
                return False
            best = torch.load(folder / "best.pt", map_location="cpu", weights_only=False)
            load_adapter(model, best["model"])
            metrics = self.evaluate(model, task, folder, best["step"], optimizer, final=True)
            # A fixed training probe describes optimization, not an unbiased TRAIN score.
            probe = []; groups = set()
            for i in self.data.split(task)["train"]:
                g = self.data.records[task][i]["group"]
                if g not in groups:
                    probe.append(i); groups.add(g)
                if len(probe) == 4:
                    break
            train_metrics = self.evaluate(model, task, folder, best["step"], optimizer, indices=probe)
            write_json(folder / "train_probe.json", dict(indices=probe, metrics=train_metrics,
                note="fixed <=4 TRAIN groups; diagnostic subset, not full TRAIN performance"))
            result = dict(task=task, model=variant, fold=self.args.fold, finished=True, selected_step=best["step"],
                completed_steps=completed, seconds=previous+time.monotonic()-start, validation=metrics,
                train_probe=train_metrics, source_signature=self.signature, independent_test_evaluated=False)
            if task == "micro":
                result["acceptable_pilot_validation"] = self.micro_acceptable(metrics)
                if not result["acceptable_pilot_validation"]:
                    result["warning"] = "MicroTopo pilot feasibility screen NOT passed; inspect skill/correlation/amplitude, not just MAE"
            if task == "vision" and not metrics["feasible_empirical_validation"]:
                result["warning"] = "NO FEASIBLE validation operating point; saved thresholds are diagnostic"
            write_json(folder / "result.json", result)
            self.status(folder, "DONE", task=task, model=variant, step=completed, limit=limit, warning=result.get("warning"))
            self.results.append(result)
            self.log(f"[DONE] {name}; selected update={best['step']}; {result.get('warning', 'see validation metrics')}")
            return True
        except BaseException:
            self.checkpoint(folder, model, optimizer, moo, completed, best_key, history, previous+time.monotonic()-start)
            raise
        finally:
            model.to("cpu"); del optimizer, model
            gc.collect()
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
            self.resource.device = "cpu"

    def sanity(self, task):
        """A bounded TRAIN-only memorization gate, not a performance experiment."""
        torch = get_torch(); F = torch.nn.functional
        folder = self.out / ("sanity_"+task); folder.mkdir(exist_ok=True)
        old = read_json(folder / "result.json")
        if old.get("passed"):
            self.log(f"[REUSE] {task} sanity passed")
            return True
        model = build_model(task, "unet", self)
        optimizer = torch.optim.Adam(model.parameters(), lr=.002)
        self.resource.device = "cpu"; self.resource.probe(model, optimizer, force=True)
        rng = np.random.default_rng(self.args.seed+173)
        p = min(128, self.args.patch)
        if task == "micro":
            i = self.data.split(task)["train"][0]
            rgb, _ = self.data.get(task, i); h, w = rgb.shape[:2]
            patches = [self.data.patch(task, i, max(0, (h-p)//2), max(0, (w-p)//2), patch=p)]
        else:
            patches = []
            for c in range(2):
                i = self.data.positive[c][0]
                yy, xx = self.data.points[(i, c)]; k = len(yy)//2
                rgb, _ = self.data.get(task, i); h, w = rgb.shape[:2]
                y = int(np.clip(yy[k]-p//2, 0, max(0, h-p)))
                x = int(np.clip(xx[k]-p//2, 0, max(0, w-p)))
                patches.append(self.data.patch(task, i, y, x, patch=p))
        history = []; initial = None
        self.log(f"[SANITY] {task}: memorizing {len(patches)} fixed TRAIN patch(es), {p}px, {self.args.sanity_steps} updates")
        try:
            for step in range(1, self.args.sanity_steps+1):
                if self.stop:
                    return False
                self.resource.probe(model, optimizer)
                model.train(); optimizer.zero_grad(set_to_none=True)
                batches = [to_batch([patches[(step-1) % len(patches)]], self.resource.device)]
                try:
                    out = model(batches[0]); yy = batches[0]["y"]; vv = batches[0]["valid"]
                    if task == "micro":
                        loss = ((out["pred"]-yy).square()*vv).sum()/vv.sum().clamp_min(1)
                    else:
                        pred = out["pred"]
                        bce = F.binary_cross_entropy(pred, yy, reduction="none")
                        positive = yy.sum((-2, -1)) > 0
                        dice = 1-(2*(pred*yy).sum((-2, -1))+1e-5)/((pred+yy).sum((-2, -1))+1e-5)
                        loss = bce.mean()+dice[positive].mean()
                    if initial is None:
                        initial = float(loss.detach())
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite sanity loss")
                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
                    optimizer.step()
                except RuntimeError as e:
                    if "out of memory" not in str(e).lower() or self.resource.device == "cpu":
                        raise
                    batches = None; out = None; loss = None
                    self.resource.fallback(model, optimizer)
                    continue
                history.append(dict(step=step, loss=float(loss.detach().cpu())))
                if step % 25 == 0:
                    self.log(f"[SANITY] {task} {step}/{self.args.sanity_steps}: loss={history[-1]['loss']:.5g}")
            model.eval(); ratios, dices = [], []
            for k, patch in enumerate(patches):
                pred = self.forward_patch(model, patch, optimizer)
                yy = patch["y"]; valid = patch["valid"].astype(bool)
                if task == "micro":
                    ratios.append(float(abs(pred-yy)[valid].mean()/max(abs(yy)[valid].mean(), 1e-8)))
                else:
                    for c in range(2):
                        gt = yy[c] > .5
                        if gt.any():
                            pp = pred[c] >= .5
                            dices.append(float(2*(pp & gt).sum()/max(pp.sum()+gt.sum(), 1)))
                with (folder / f"train_patch_{k}.npz").open("wb") as f:
                    np.savez_compressed(f, rgb=patch["x"], y=yy, pred=pred)
            passed = mean_finite(ratios) < .35 if task == "micro" else mean_finite(dices) > .65
            result = dict(task=task, passed=bool(passed), train_only=True, patches=len(patches),
                relative_mae_to_zero=mean_finite(ratios), positive_patch_dice_05=mean_finite(dices),
                initial_loss=initial, final_loss=history[-1]["loss"] if history else None,
                criterion="TRAIN patch MAE/zero <0.35" if task == "micro" else "TRAIN positive-patch Dice@0.5 >0.65",
                note="engineering sanity gate; no validation or test performance claim")
            write_json(folder / "result.json", result); write_csv(folder / "history.csv", history)
            self.log(f"[SANITY {'PASS' if passed else 'FAIL'}] {task}: {clean_json(result)}")
            return bool(passed)
        finally:
            model.to("cpu"); del optimizer, model
            gc.collect()
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
            self.resource.device = "cpu"

    def controls(self):
        folder = self.out / "CONTROLS"; folder.mkdir(exist_ok=True)
        if read_json(folder / "result.json").get("finished"):
            return
        results = []
        if "micro" in self.args.tasks:
            self.log("[CONTROL] MicroTopo ZERO and specimen-balanced TRAIN mean map")
            means = defaultdict(list)
            for i in self.data.split("micro")["train"]:
                _, target = self.data.get("micro", i)
                means[self.data.records["micro"][i]["group"]].append(resize_float(np.nan_to_num(target), (64, 64)))
            template = np.mean([np.mean(v, 0) for v in means.values()], 0)
            for name in ("ZERO", "TRAIN_MEAN_MAP"):
                rows = []
                for i in self.data.split("micro")["val"]:
                    _, target = self.data.get("micro", i)
                    pred = np.zeros_like(target) if name == "ZERO" else resize_float(template, target.shape)
                    rows.append(micro_row(self.data.records["micro"][i], target, pred, self.data.length))
                metrics, groups = micro_summary(rows)
                write_csv(folder / f"micro_{name}_groups.csv", groups)
                results.append(dict(task="micro", model=name, validation=metrics))
        if "vision" in self.args.tasks:
            self.log("[CONTROL] Groove constant and coordinate-only TRAIN foreground prior")
            maps = []
            for i in self.data.split("vision")["train"]:
                _, mask = self.data.get("vision", i)
                maps.append(np.stack([resize_float(m, (32, 32)) for m in mask]))
            template = np.mean(maps, 0)
            for name in ("CONSTANT_PRIOR", "COORDINATE_PRIOR"):
                stats = SegStats(self.args.min_recall, self.args.max_empty_fp)
                for i in self.data.split("vision")["val"]:
                    _, mask = self.data.get("vision", i)
                    if name == "COORDINATE_PRIOR":
                        pred = np.stack([resize_float(m, mask.shape[-2:]) for m in template])
                    else:
                        pred = np.broadcast_to(template.mean((-2, -1))[:, None, None], mask.shape)
                    stats.add(self.data.records["vision"][i]["id"], mask, pred)
                metrics, rows, _ = stats.summarize()
                write_csv(folder / f"vision_{name}_images.csv", rows)
                results.append(dict(task="vision", model=name, validation=metrics))
        write_json(folder / "result.json", dict(finished=True, results=results, fit_count=0))

    def figures(self, task, selected, folder, metrics):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            self.log("[FIGURES] matplotlib is missing; numerical predictions were saved")
            return
        plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
            "font.size": 13, "axes.titlesize": 15, "axes.titleweight": "bold", "axes.labelsize": 14,
            "axes.labelweight": "bold", "axes.edgecolor": "black", "axes.labelcolor": "black",
            "xtick.color": "black", "ytick.color": "black", "grid.color": GRID,
            "figure.constrained_layout.use": True, "pdf.fonttype": 42, "ps.fonttype": 42})
        q = folder / "QUALITATIVE"; q.mkdir(exist_ok=True)
        colors = plt.colormaps["viridis"](np.linspace(.15, .85, 3))
        for i, pred in selected:
            rgb, truth = self.data.get(task, i)
            rec = self.data.records[task][i]
            if task == "micro":
                fig, axes = plt.subplots(2, 3, figsize=(17, 9))
                bound = max(float(np.nanpercentile(abs(truth), 98)), .001)
                axes[0, 0].imshow(rgb); axes[0, 0].set_title("Input RGB")
                for ax, value, title in ((axes[0, 1], truth, "Measured relative height"),
                                         (axes[0, 2], pred, "Predicted relative height")):
                    im = ax.imshow(value, cmap="viridis", vmin=-bound, vmax=bound)
                    ax.set_title(title); fig.colorbar(im, ax=ax, label="Height (µm)", shrink=.75)
                error = abs(truth-pred)
                im = axes[1, 0].imshow(error, cmap="viridis"); axes[1, 0].set_title("Absolute error")
                fig.colorbar(im, ax=axes[1, 0], label="Error (µm)", shrink=.75)
                y, pp = extract_profiles(truth, self.data.length), extract_profiles(pred, self.data.length)
                dx = self.data.meta[(task, i)]["dx"]
                x = np.linspace(0, (truth.shape[1]-1)*dx, self.data.length)
                for k, ax in enumerate((axes[1, 1], axes[1, 2])):
                    path = (1, 3)[k]
                    ax.plot(x, y[path], color="black", lw=1.8, label="Measured")
                    ax.plot(x, pp[path], color=colors[0], lw=2, label="Predicted")
                    ax.set_xlabel("Lateral position (µm)"); ax.set_ylabel("Height (µm)")
                    ax.set_title(f"Fixed path {path+1}/5"); ax.grid(alpha=.65); ax.legend()
                for ax in axes[0]:
                    ax.set_axis_off()
                axes[1, 0].set_axis_off()
                fig.suptitle(f"VALIDATION | {rec['group']} | height colour limits ±98th percentile; profiles unscaled", fontsize=17, fontweight="bold")
            else:
                fig, axes = plt.subplots(1, 4, figsize=(19, 5))
                axes[0].imshow(rgb); axes[0].set_title("Input RGB")
                for ax, masks, title in ((axes[1], truth, "Original VISION annotations"),
                    (axes[2], np.stack([pred[c] >= metrics[LABELS[c]+"_threshold"] for c in range(2)]), "Validation-selected prediction")):
                    image = np.asarray(rgb, float)/255.
                    for c in range(2):
                        m = masks[c].astype(bool)
                        image[m] = .35*image[m]+.65*np.asarray(colors[c])[:3]
                    ax.imshow(image); ax.set_title(title)
                im = axes[3].imshow(pred.max(0), cmap="viridis", vmin=0, vmax=1)
                axes[3].set_title("Maximum class probability"); fig.colorbar(im, ax=axes[3], shrink=.8)
                for ax in axes:
                    ax.set_axis_off()
                feasible = metrics["feasible_empirical_validation"]
                fig.suptitle(f"VALIDATION | {rec['id']} | empirical operating point feasible={feasible}; burr=purple, scratch=green", fontsize=16, fontweight="bold")
            fig.savefig(q / f"{rec['id']}.png", dpi=170)
            fig.savefig(q / f"{rec['id']}.pdf")
            plt.close(fig)
        self.log(f"[FIGURES] {q}")

    def execute(self):
        self.data.prepare()
        fingerprint = digest(self.data.manifest)
        old = read_json(self.out / "data_fingerprint.json")
        if old and old.get("sha256") != fingerprint:
            raise ValueError("Original data changed; select a new --out directory")
        write_json(self.out / "data_fingerprint.json", dict(sha256=fingerprint))
        torch = get_torch(self.args.threads)
        write_json(self.out / "environment.json", dict(python=sys.version, executable=sys.executable,
            torch=torch.__version__, cuda=torch.version.cuda, threads=torch.get_num_threads(),
            gpu=torch.cuda.get_device_name(self.args.gpu) if torch.cuda.is_available() else None))
        plan = [dict(task=task, model=model) for model in self.args.models for task in self.args.tasks]
        write_json(self.out / "plan.json", dict(jobs=plan, scheduled_fits=len(plan),
            sanity_checks=len(self.args.tasks) if self.args.sanity_steps else 0,
            note="pilot feasibility study; reference adapters use frozen pretrained encoders"))
        if self.args.sanity_steps:
            for task in self.args.tasks:
                if not self.sanity(task):
                    if self.stop:
                        return
                    if not self.args.allow_sanity_failure:
                        self.log("[STOP] TRAIN-only sanity gate failed. See sanity_*/result.json; no 12-fit sweep was started. --allow-sanity-failure is an explicit override.")
                        return
        self.controls()
        errors = []
        for n, job in enumerate(plan):
            if self.stop:
                break
            self.log(f"[QUEUE] {n+1}/{len(plan)}: {job['task']}/{job['model']}")
            folder = self.out / f"{job['task']}__{job['model']}__f{self.args.fold}"
            try:
                if not self.fit(job["task"], job["model"]):
                    break
            except ModelUnavailable as e:
                self.status(folder, "BLOCKED_MODEL", **job, reason=str(e))
                errors.append(dict(**job, state="BLOCKED_MODEL", error=str(e)))
                self.log(f"[BLOCKED_MODEL] {e}")
            except (MemoryError, KeyboardInterrupt):
                self.log("[PAUSED] Memory reserve or interrupt; saved work retained")
                break
            except Exception as e:
                self.status(folder, "FAILED", **job, reason=f"{type(e).__name__}: {e}")
                errors.append(dict(**job, state="FAILED", error=f"{type(e).__name__}: {e}"))
                (folder / "error.txt").write_text(traceback.format_exc())
                self.log(f"[FAILED] {job}: {e}")
                if not self.args.continue_on_error:
                    break
            finally:
                gc.collect()
                if torch.cuda.is_initialized():
                    torch.cuda.empty_cache()
            write_json(self.out / "summary.json", dict(results=self.results, errors=errors))
        write_json(self.out / "summary.json", dict(results=self.results, errors=errors))
        rows = [dict(task=r["task"], model=r["model"], selected_step=r["selected_step"], **r["validation"]) for r in self.results]
        write_csv(self.out / "summary.csv", rows)
        self.log(f"[OUTPUT] {self.out}; completed {len(self.results)}/{len(plan)} pilot fits; no test-set evaluation")


def print_status(args):
    out = (args.out or args.root / "PARETO_V3" / f"pilot_f{args.fold}_s{args.seed}").expanduser().resolve()
    print(f"ReliefForge Pareto — saved status\nOutput: {out}")
    for path in sorted(out.glob("sanity_*/result.json")):
        d = read_json(path)
        print(f"{path.parent.name}: passed={d.get('passed')}; {d.get('criterion')}")
    states = defaultdict(int)
    def number(d, key):
        value = d.get(key)
        return float(value) if isinstance(value, (int, float)) else float("nan")
    for path in sorted(out.glob("*__*__f*/status.json")):
        d = read_json(path); states[d.get("state", "UNKNOWN")] += 1
        r = read_json(path.parent / "result.json")
        v = r.get("validation", {})
        if r.get("task") == "micro":
            score = f" MAE={number(v,'mae_um'):.4f} um skill0={number(v,'skill0_pct'):.2f}% corr={number(v,'corr'):.3f}"
        elif r.get("task") == "vision":
            score = f" APbin={number(v,'mean_ap_binned'):.5f} Dice+={number(v,'mean_positive_dice_tuned'):.3f} feasible={v.get('feasible_empirical_validation')}"
        else:
            score = ""
        print(f"{path.parent.name:38} {d.get('state','?'):14} {d.get('step',0)}/{d.get('limit','?')} {d.get('device','')}{score}")
        if d.get("reason"):
            print(" ", d["reason"])
    print("States:", dict(states))
    print("Validation-selected scores are development results; APbin is a fixed-bin approximation.")


def download_refined(args):
    # Separate labels on purpose: DS-VISION scratch/abrasion != VISION scratch/burr.
    from huggingface_hub import snapshot_download, HfApi
    repo = "DefectSpectrum/Defect_Spectrum"
    rev = HfApi().dataset_info(repo).sha
    dest = args.root / "PARETO_V3" / "ANNOTATION_REVIEW" / "DefectSpectrum"
    snapshot_download(repo, repo_type="dataset", revision=rev, local_dir=str(dest),
        allow_patterns=["DS-VISION/DS-VISION.md", "DS-VISION/Groove/**"], max_workers=2)
    write_json(dest / "annotation_warning.json", dict(repo=repo, revision=rev,
        original_classes=["burr", "scratch"], refined_classes=["scratch", "abrasion"],
        automatic_remapping_performed=False, used_for_training=False,
        next_step="Match image identities/geometries and review class meanings before a separate annotation-version experiment"))
    print(f"Downloaded the small Groove subset for annotation review: {dest}\nTraining annotations were not changed.")


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", nargs="?", choices=("run", "status", "selftest", "download-refined"), default="run")
    p.add_argument("--root", type=Path, default=Path("/home/tahiti/ReliefForge"))
    p.add_argument("--work", type=Path, help="Original experiments_adaptive_v2 directory")
    p.add_argument("--out", type=Path, help="New v3 output; default PARETO_V3/pilot_f0_s42; automatic resume")
    p.add_argument("--tasks", default="micro,vision")
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patch", type=int, default=256)
    p.add_argument("--stride", type=int, default=192)
    p.add_argument("--context", type=int, default=128)
    p.add_argument("--width", type=int, default=12)
    p.add_argument("--micro-steps", type=int, default=600)
    p.add_argument("--vision-steps", type=int, default=1000)
    p.add_argument("--sanity-steps", type=int, default=250, help="Bounded TRAIN-only gate per task; 0 explicitly skips it")
    p.add_argument("--allow-sanity-failure", action="store_true")
    p.add_argument("--lr", type=float, default=.0005)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--max-seconds", type=float, default=0, help="Optional wall-time limit per fit per invocation; preserves resume state")
    p.add_argument("--cagrad-alpha", type=float, default=.5)
    p.add_argument("--min-recall", type=float, default=.5, help="Exploratory validation pixel and image detection recall constraint")
    p.add_argument("--max-empty-fp", type=float, default=.2, help="Exploratory fraction of empty validation images with ANY false pixel")
    p.add_argument("--min-micro-corr", type=float, default=.1, help="Exploratory pilot feasibility screen, not a SOTA cutoff")
    p.add_argument("--min-sq-ratio", type=float, default=.25, help="Minimum median group predicted/measured Sq for pilot feasibility")
    p.add_argument("--max-sq-ratio", type=float, default=4., help="Maximum median group predicted/measured Sq for pilot feasibility")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--gpu-cap-gb", type=float, default=1.)
    p.add_argument("--gpu-reserve-gb", type=float, default=1.5)
    p.add_argument("--ram-reserve-gb", type=float, default=8.)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--ask-token", action="store_true")
    p.add_argument("--no-bootstrap", action="store_true", help="Do not install the optional private timm package")
    p.add_argument("--continue-on-error", action="store_true")
    return p


def main():
    args = parser().parse_args()
    args.root = args.root.expanduser().resolve()
    args.tasks = list(dict.fromkeys(s.strip() for s in args.tasks.split(",") if s.strip()))
    args.models = list(dict.fromkeys(s.strip() for s in args.models.split(",") if s.strip()))
    if not args.tasks or not set(args.tasks) <= {"micro", "vision"}:
        raise ValueError("--tasks accepts micro,vision")
    if not args.models or not set(args.models) <= set(MODELS):
        raise ValueError(f"--models accepts {','.join(MODELS)}")
    if args.patch < 32 or args.patch % 32 or not 0 < args.stride <= args.patch:
        raise ValueError("--patch must be a multiple of32 >=32; 0 < stride <= patch")
    if args.width < 4 or args.width % 4:
        raise ValueError("--width must be a multiple of4")
    if args.context < 16 or args.gpu_cap_gb <= 0 or min(args.gpu_reserve_gb, args.ram_reserve_gb) < 0:
        raise ValueError("Context >=16, GPU cap >0, reserves >=0 required")
    if min(args.eval_every, args.save_every, args.log_every, args.micro_steps, args.vision_steps, args.threads) <= 0:
        raise ValueError("Steps, reporting intervals and thread count must be positive")
    if args.sanity_steps < 0 or not 0 < args.min_recall <= 1 or not 0 <= args.max_empty_fp <= 1:
        raise ValueError("Invalid sanity or operating-point constraints")
    if not 0 <= args.cagrad_alpha < 1:
        raise ValueError("CAGrad alpha must lie in [0,1)")
    if not -1 <= args.min_micro_corr <= 1 or not 0 < args.min_sq_ratio < args.max_sq_ratio:
        raise ValueError("Invalid MicroTopo feasibility constraints")
    if args.command == "status":
        print_status(args)
    elif args.command == "selftest":
        selftest()
    elif args.command == "download-refined":
        download_refined(args)
    else:
        run = Run(args)
        run.execute()


def selftest():
    """Meaningful mathematical/metric checks; no downloads or real-data access."""
    torch = get_torch()
    assert positions(25, 16, 8) == [0, 8, 9]
    cover = np.zeros((51, 69))
    for y in positions(51, 32, 24):
        for x in positions(69, 32, 24):
            cover[y:y+32, x:x+32] += 1
    assert cover.min() > 0
    yy, xx = np.mgrid[:48, :64]
    z = .1*xx+.2*yy+3+np.sin(xx/4)*np.cos(yy/5)
    dt, valid = detrend(z)
    assert valid.all() and abs(dt.mean()) < 1e-5
    assert extract_profiles(dt, 224).shape == (5, 224)
    stats = SegStats(.5, .2)
    truth = np.zeros((2, 16, 16), dtype=bool); truth[0, 2:5, 2:5] = 1; truth[1, 8:10, 7:9] = 1
    perfect = truth*.98+.01
    stats.add("positive", truth, perfect)
    stats.add("negative", np.zeros_like(truth), np.zeros_like(perfect)+.01)
    result, _, _ = stats.summarize()
    assert result["feasible_empirical_validation"]
    assert result["mean_positive_dice_tuned"] == 1.
    assert abs(result["mean_ap_binned"]-1.) < 1e-9
    stats = SegStats(); stats.add("a", truth, np.full(truth.shape, .1)); stats.add("b", np.zeros_like(truth), np.full(truth.shape, .1))
    result, _, _ = stats.summarize()
    assert not result["feasible_empirical_validation"]
    assert abs(result["burr_ap_binned"]-result["burr_prevalence"]) < 1e-9
    for method in ("fixed", "famo", "cagrad"):
        p = torch.nn.Parameter(torch.tensor([2., -1.]))
        opt = torch.optim.SGD([p], lr=.05)
        moo = MultiObjective(method, [1., 1., 1.])
        for _ in range(4):
            opt.zero_grad(set_to_none=True)
            losses = torch.stack([(p**2).sum()+.1, ((p-1)**2).sum()+.1, ((p+.3)**2).sum()+.1])
            moo.backward(losses, [p])
            assert torch.isfinite(p.grad).all()
            if method == "cagrad":
                g0 = (2*p.detach()+2*(p.detach()-1)+2*(p.detach()+.3))/3
                assert float(g0 @ p.grad) >= -1e-6
            opt.step()
            with torch.no_grad():
                after = torch.stack([(p**2).sum()+.1, ((p-1)**2).sum()+.1, ((p+.3)**2).sum()+.1])
            moo.update_after(after)
        restored = MultiObjective(method, [2., 2., 2.]); restored.load_state_dict(moo.state_dict())
        assert torch.equal(restored.logits.detach(), moo.logits.detach())
    print("SELFTEST PASS: tiling, metric units/plane, original profile coordinates, PR/constraints, FAMO/CAGrad gradients and optimizer state")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. Repeat the same command to resume completed updates.", flush=True)
    except Exception as error:
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        raise



