#!/usr/bin/env python3
"""ReliefForge focused training-only sanity checks; Python 3.10+.

Uses the existing rfbench environment/source. No downloads or benchmark edits.
Four bounded memorization fits are diagnostic, never held-out performance scores.
Optional --stop-old stops only the rfbench supervisor holding this work's run.lock.
"""
import argparse
import csv
import gc
import hashlib
import importlib
import io
import json
import os
import signal
import subprocess
import sys
import tarfile
import time
import traceback
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
try:
    os.nice(19)
except OSError:
    pass

import numpy as np
from PIL import Image
from scipy.interpolate import BSpline

VERSION = "ReliefForge-sanity-2.0"
BG, PANEL, GRID = "#FAF8F2", "#F4F1E8", "#D8D3C5"


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {} if default is None else default


def write_json(path, data):
    def convert(obj):
        if isinstance(obj, Path):
            return str(obj)
        if isinstance(obj, np.generic):
            return obj.item()
        raise TypeError(type(obj).__name__)
    temp = path.with_suffix(path.suffix+".part")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=convert)+"\n")
    temp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def basis(rank, length):
    if not 4 <= rank <= length:
        raise ValueError(f"Invalid spline rank {rank} for length {length}")
    knots = np.r_[[-1.]*4, np.linspace(-1, 1, rank-2)[1:-1], [1.]*4]
    return BSpline(knots, np.eye(rank), 3)(np.linspace(-1, 1, length))


def projection(y, rank):
    b = basis(rank, y.shape[-1])
    return (y @ np.linalg.pinv(b).T) @ b.T


def group_mean(values, groups):
    values, groups = np.asarray(values, float), np.asarray(groups, str)
    means = []
    for g in np.unique(groups):
        a = values[groups == g]
        a = a[np.isfinite(a)]
        if len(a):
            means.append(a.mean())
    return float(np.mean(means)) if means else float("nan")


def shape_correlation(a, b):
    a, b = a-a.mean(-1, keepdims=True), b-b.mean(-1, keepdims=True)
    den = np.sqrt((a*a).sum(-1)*(b*b).sum(-1))
    return np.divide((a*b).sum(-1), den, out=np.full_like(den, np.nan), where=den > 1e-12)


def choose(records, indices, n, seed=42, unique_inputs=False, masks=None):
    """Deterministic training-only sample choice; masks enforce class coverage."""
    order = sorted(indices, key=lambda i: hashlib.sha256(f"{seed}:{records[i]['id']}".encode()).hexdigest())
    selected, seen = [], set()
    def key(i):
        return tuple(records[i]["features"]) if unique_inputs else records[i]["group"]
    if masks is not None:
        for c in range(masks.shape[1]):
            if any(masks[i, c].any() for i in selected):
                continue
            hit = next((i for i in order if key(i) not in seen and masks[i, c].any()), None)
            if hit is not None and len(selected) < n:
                selected.append(hit); seen.add(key(hit))
    for i in order:
        if len(selected) >= n:
            break
        if key(i) not in seen:
            selected.append(i); seen.add(key(i))
    return selected


def supervisor_pids(work):
    """Identify the owner of precisely work/run.lock, not arbitrary Python PIDs."""
    lock = work/"run.lock"
    if not lock.exists():
        return []
    st = lock.stat()
    expected = (os.major(st.st_dev), os.minor(st.st_dev), st.st_ino)
    candidates = []
    for line in Path("/proc/locks").read_text().splitlines():
        parts = line.split()
        if len(parts) < 6 or parts[1] == "->" or parts[1] != "FLOCK":
            continue
        try:
            major, minor, inode = parts[5].split(":")
            if (int(major,16), int(minor,16), int(inode)) != expected:
                continue
            pid = int(parts[4])
            args = Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")
            cmd = " ".join(args)
            if "rfbench" in cmd and "adaptive" in args and "rfbench.adaptive_worker" not in cmd:
                candidates.append((pid, Path(f"/proc/{pid}/stat").read_text().split(")",1)[1].split()[19], cmd))
        except (OSError, ValueError, IndexError):
            continue
    return candidates


class Run:
    def __init__(self, args):
        self.args = args
        self.root = args.root.expanduser().resolve()
        self.work = (args.work or self.root/"experiments_adaptive_v2").expanduser().resolve()
        self.index = read(self.work/"index.json")
        self.config = read(self.work/"config.json")
        self.splits = read(self.work/"splits.json")
        if not self.index.get("datasets") or not self.splits:
            raise ValueError("Readable index.json/splits.json required; specify --work")
        candidates = [args.code_dir] if args.code_dir else [
            self.root/"ReliefForgeBench_v2_5313536702", self.root/"ReliefForgeBench",
            *sorted(self.root.glob("ReliefForgeBench_v2_*"), reverse=True)]
        self.code = next((p.resolve() for p in candidates if p and (p/"rfbench/models.py").is_file()), None)
        if self.code is None:
            raise ValueError("rfbench source not found; specify --code-dir /path/to/ReliefForgeBench")
        self.out = self.root/"RESCUE"/datetime.now().astimezone().strftime("sanity_v2_%Y%m%d_%H%M%S_%f")
        self.out.mkdir(parents=True, exist_ok=False)
        self.logfile = (self.out/"report.txt").open("a", buffering=1)
        self.data, self.results, self.errors, self.basis_rows = {}, [], [], []
        sys.path.insert(0, str(self.code))
        self.torch = None
        self.log(VERSION+" — TRAINING/VALIDATION DIAGNOSTICS")
        self.log(f"Read: {self.work}\nSource: {self.code}\nWrite: {self.out}")
        self.log("No fitting or selection uses test/calibration labels. Existing test archives are only audited descriptively.")
        source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (self.code/"rfbench").glob("*.py")}
        write_json(self.out/"provenance.json", dict(version=VERSION, args=vars(args), config=self.config,
            code=str(self.code), source_hashes=source_hashes, split_hash=hashlib.sha256((self.work/"splits.json").read_bytes()).hexdigest(),
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))

    def log(self, message):
        text = time.strftime("[%H:%M:%S] ")+str(message)
        print(text, flush=True)
        self.logfile.write(text+"\n")

    def error(self, stage, error):
        self.errors.append(dict(stage=stage, error=f"{type(error).__name__}: {error}"))
        self.log(f"[ERROR] {stage}: {error}")
        (self.out/(stage.replace("/", "_")+"_error.txt")).write_text(traceback.format_exc())
        write_json(self.out/"errors.json", self.errors)

    def load(self, dataset, key="y"):
        token = (dataset, key)
        if token not in self.data:
            self.data[token] = np.stack([np.load(r["cache"], allow_pickle=False)[key]
                                        for r in self.index["datasets"][dataset]])
        return self.data[token]

    def split(self, block):
        return self.splits[block][self.args.fold]

    def stop_old(self):
        pids = supervisor_pids(self.work)
        if not pids:
            self.log("No live adaptive supervisor identified for this work directory.")
            return
        if not self.args.stop_old:
            self.log("Old supervisor is running. To stop it with checkpoint preservation use --stop-old.")
            if not self.args.audit_only:
                raise RuntimeError("Refusing concurrent diagnostic fits in the same GPU queue; use --stop-old")
            return
        for pid, start, cmd in pids:
            self.log(f"[STOP] verified rfbench supervisor PID={pid}: {cmd}")
            now = Path(f"/proc/{pid}/stat")
            if not now.exists() or now.read_text().split(")",1)[1].split()[19] != start:
                continue
            os.kill(pid, signal.SIGINT)
        deadline = time.monotonic()+120
        while supervisor_pids(self.work):
            if time.monotonic() > deadline:
                raise RuntimeError("Supervisor still holds run.lock after SIGINT; no force-kill was sent")
            self.log("Waiting for owned workers to checkpoint and supervisor to stop...")
            time.sleep(5)
        self.log("[STOPPED] original checkpointed queue can be resumed by its original command.")

    def lock_stopped_queue(self):
        import fcntl
        path = self.work/"run.lock"
        self.queue_lock = path.open("a+")
        try:
            fcntl.flock(self.queue_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("The original queue still holds run.lock. Stop its foreground terminal with Ctrl+C before diagnostic fits.") from error

    def torch_setup(self):
        if self.torch is None:
            import torch
            torch.set_num_threads(1)
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
            self.torch = torch
            self.models = importlib.import_module("rfbench.models")
            self.engine = importlib.import_module("rfbench.engine")
            self.log(f"Existing environment: torch={torch.__version__}; CPU threads=1; batch size=1 for images")
        return self.torch

    def device(self):
        torch = self.torch_setup()
        if self.args.device == "cpu" or not torch.cuda.is_available():
            if self.args.device == "cuda":
                raise RuntimeError("CUDA explicitly requested but unavailable")
            return "cpu"
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=5, check=True)
            total, free = map(float, r.stdout.splitlines()[0].split(","))
            need = self.args.gpu_start_gb*1024
            budget = min(self.args.gpu_cap_gb*1024, free-self.args.gpu_reserve_gb*1024-512)
            if free < need or budget < 768:
                if self.args.device == "cuda":
                    raise RuntimeError(f"GPU has only {free/1024:.2f} GiB free; reserve/admission prevents training")
                return "cpu"
            torch.cuda.set_per_process_memory_fraction(min(.90, budget/total), 0)
            self.log(f"GPU admission: free={free/1024:.2f} GiB, allocator cap={budget/1024:.2f} GiB, reserve={self.args.gpu_reserve_gb:g} GiB")
            return "cuda"
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            if self.args.device == "cuda":
                raise RuntimeError("GPU resource probe failed") from error
            return "cpu"

    def audit_basis(self):
        self.log("[AUDIT] spline reconstruction on TRAIN/VAL only")
        for dataset, block in (("micro", "micro"), ("ti", "ti")):
            if not self.index["datasets"].get(dataset) or block not in self.splits:
                continue
            records, yy = self.index["datasets"][dataset], self.load(dataset).astype(float)
            for part in ("train", "val"):
                ix = self.split(block)[part]
                y = yy[ix]
                groups = [records[i]["group"] for i in ix]
                for rank in sorted({int(self.config.get("rank",9)), 13, 32, 64}):
                    if rank > y.shape[-1]:
                        continue
                    p = projection(y, rank)
                    axes = tuple(range(1, y.ndim))
                    mse, zero = group_mean(((p-y)**2).mean(axes),groups), group_mean((y*y).mean(axes),groups)
                    row = dict(dataset=dataset, partition=part, rank=rank,
                        mae_um=group_mean(abs(p-y).mean(axes),groups), rmse_um=np.sqrt(mse),
                        retained_energy_pct=100*(1-mse/zero) if zero else float("nan"))
                    self.basis_rows.append(row)
                    self.log(f"  {dataset}/{part} rank={rank}: MAE={row['mae_um']:.4f} um, retained={row['retained_energy_pct']:.1f}%")
        write_csv(self.out/"basis_train_val.csv", self.basis_rows)

    def audit_ti(self):
        records = self.index["datasets"].get("ti", [])
        if not records or "ti" not in self.splits:
            return
        self.log("[AUDIT] repeated Ti process inputs (TRAIN only)")
        y = self.load("ti").astype(float)
        groups, rows = defaultdict(list), []
        for i in self.split("ti")["train"]:
            groups[tuple(records[i]["features"])].append(i)
        for values, ix in groups.items():
            if len(ix) < 2:
                continue
            center = y[ix].mean(0)
            row = dict(features=str(values), ids=" | ".join(records[i]["id"] for i in ix), count=len(ix),
                within_input_rmse_um=float(np.sqrt(((y[ix]-center)**2).mean())),
                pair_mae_um=float(abs(y[ix[0]]-y[ix[1]]).mean()),
                pair_corr=float(np.nanmean(shape_correlation(y[ix[0]], y[ix[1]]))))
            rows.append(row)
            self.log(f"  {row['ids']}: pair MAE={row['pair_mae_um']:.3f} um, corr={row['pair_corr']:.3f}")
        self.log(f"  {len(self.split('ti')['train'])} train profiles; {len(groups)} unique input vectors. Dispersion is descriptive, not a population noise bound.")
        write_csv(self.out/"ti_repeated_inputs.csv", rows)

    def audit_masks(self):
        records = self.index["datasets"].get("vision", [])
        if not records or "vision" not in self.splits:
            return
        self.log("[AUDIT] Groove foreground prevalence, original annotations, saved probabilities")
        masks = self.load("vision", "mask")
        rows = []
        for part in ("train", "val"):
            ix = self.split("vision")[part]
            for c, label in enumerate(("burr", "scratch")):
                m = masks[ix, c] > .5
                row = dict(partition=part, label=label, images=len(ix), positive_images=int(m.any((1,2)).sum()),
                           positive_pixels=int(m.sum()), foreground_pct=100*float(m.mean()))
                rows.append(row)
                self.log(f"  {part}/{label}: positive images={row['positive_images']}/{len(ix)}, foreground={row['foreground_pct']:.5f}%")
        write_csv(self.out/"mask_prevalence.csv",rows)
        archive = self.root/"VISION/Groove.tar.gz"
        ann_rows = []
        if archive.exists():
            decode = importlib.import_module("rfbench.data").decode_coco_mask
            allowed_sources = {records[i]["source"] for part in ("train", "val") for i in self.split("vision")[part]}
            reconstructed = defaultdict(lambda: np.zeros(masks.shape[1:],dtype=bool))
            with tarfile.open(archive, "r:gz") as tar:
                members = {m.name:m for m in tar.getmembers() if m.isfile()}
                for name in sorted(members):
                    if not name.endswith(".coco.json"):
                        continue
                    coco = json.load(tar.extractfile(members[name]))
                    images = {int(im["id"]): im for im in coco.get("images",[])}
                    categories = {int(c["id"]):c["name"] for c in coco.get("categories",[])}
                    for ann in coco.get("annotations", []):
                        im = images[int(ann["image_id"])]
                        source = (Path(name).parent/Path(im["file_name"])).as_posix()
                        if source not in members:
                            hits = [n for n in allowed_sources if Path(n).name == Path(im["file_name"]).name]
                            source = hits[0] if len(hits)==1 else source
                        if source not in allowed_sources:
                            continue
                        raw = decode(ann,int(im["height"]),int(im["width"]))
                        h,w = masks.shape[-2:]
                        small = np.asarray(Image.fromarray(raw.astype("uint8")).resize((w,h),Image.Resampling.NEAREST)) > 0
                        cls = ("s_burr","s_scratch").index(categories[int(ann["category_id"])])
                        reconstructed[source][cls] |= small
                        row = dict(source=source, annotation=ann.get("id"), label=categories[int(ann["category_id"])],
                            segmentation_present=bool(ann.get("segmentation")), raw_pixels=int(raw.sum()),
                            resized_pixels=int(small.sum()), vanished=bool(raw.any() and not small.any()))
                        ann_rows.append(row)
            vanished = sum(r["vanished"] for r in ann_rows)
            empty = sum(not r["segmentation_present"] for r in ann_rows)
            self.log(f"  TRAIN/VAL annotations={len(ann_rows)}, no segmentation={empty}, vanished after resize={vanished}")
            cache_rows = []
            for i,rec in enumerate(records):
                if rec["source"] in allowed_sources:
                    cache_rows.append(dict(id=rec["id"],source=rec["source"],
                        cache_matches_coco=bool(np.array_equal(masks[i]>.5,reconstructed[rec["source"]]))))
            write_csv(self.out/"mask_cache_audit.csv",cache_rows)
            mismatches = sum(not r["cache_matches_coco"] for r in cache_rows)
            self.log(f"  Cached mask / original COCO mismatches: {mismatches}/{len(cache_rows)}")
            if empty:
                self.log("  ATTENTION: annotations without segmentation were not converted into rectangle masks.")
        else:
            self.log("  Original archive unavailable; source annotation audit skipped.")
        write_csv(self.out/"source_mask_audit.csv",ann_rows)
        probability_rows = []
        plan = read(self.work/"plan.json")
        for job in plan.get("jobs",[]):
            if job["block"] != "vision" or int(job["fold"]) != self.args.fold:
                continue
            path = self.work/"runs"/job["id"]/"test.npz"
            if read(path.parent/"status.json").get("status") != "DONE" or not path.exists():
                continue
            with np.load(path,allow_pickle=False) as d:
                p,y = d["pred"],d["y"]>.5
            for c,label in enumerate(("burr","scratch")):
                z,t = p[:,c],y[:,c]
                row = dict(model=job["model"], partition="old_test_descriptive_only", label=label,
                    p50=float(np.quantile(z,.5)),p99=float(np.quantile(z,.99)),pmax=float(z.max()),
                    predicted_foreground_pct=100*float((z>.5).mean()),
                    prob_on_foreground=float(z[t].mean()) if t.any() else float("nan"),
                    prob_on_background=float(z[~t].mean()) if (~t).any() else float("nan"))
                probability_rows.append(row)
                self.log(f"  saved {job['model']}/{label}: predicted area={row['predicted_foreground_pct']:.6f}%, p99={row['p99']:.4f}, pmax={row['pmax']:.4f}")
        write_csv(self.out/"old_probability_audit.csv",probability_rows)

    def audit_bandwidth(self):
        records = self.index["datasets"].get("micro", [])
        if not records or "micro" not in self.splits:
            return
        self.log("[AUDIT] native-height rows versus height resampled to RGB resolution (TRAIN only)")
        tables = [self.root/"MicroTopo/dataset.csv", *sorted((self.root/"MicroTopo").glob("subset*.csv"))]
        metadata = {}
        for table in tables:
            if table.is_file():
                with table.open(encoding="utf-8-sig",newline="") as f:
                    for row in csv.DictReader(f):
                        metadata[Path(row["path_height"]).name] = row
        detrend = importlib.import_module("rfbench.data").detrend_map
        rows = []
        for i in choose(records,self.split("micro")["train"],self.args.audit_samples):
            rec = records[i]
            source = Path(rec.get("source", ""))
            row = metadata.get(source.name)
            if row is None or not source.is_file():
                continue
            raw = np.load(source,allow_pickle=False)
            z = raw.astype(float)*float(row["z_length_per_digit"])/1000
            if np.issubdtype(raw.dtype,np.unsignedinteger):
                z[raw==np.iinfo(raw.dtype).max] = np.nan
            z = detrend(z)
            y = self.load("micro")[i]
            h,w = self.load("micro","image")[i].shape[:2]
            native_rows = np.rint(np.linspace(.15,.85,y.shape[0])*(z.shape[0]-1)).astype(int)
            native = np.stack([np.interp(np.linspace(0,z.shape[1]-1,y.shape[-1]),np.arange(z.shape[1]),z[r]) for r in native_rows])
            resized = np.asarray(Image.fromarray(z.astype("float32")).resize((w,h),Image.Resampling.BILINEAR))
            small_rows = np.rint(np.linspace(.15,.85,y.shape[0])*(h-1)).astype(int)
            matched = np.stack([np.interp(np.linspace(0,w-1,y.shape[-1]),np.arange(w),resized[r]) for r in small_rows])
            finite = np.isfinite(matched)
            row_out = dict(id=rec["id"],group=rec["group"],cache_matches_native=bool(np.allclose(y,native,rtol=3e-5,atol=1e-4)),
                resampled_finite_fraction=float(finite.mean()),
                sampling_gap_mae_um=float(np.nanmean(abs(y-matched))),sampling_gap_rmse_um=float(np.sqrt(np.nanmean((y-matched)**2))),
                gap_over_target_rms=float(np.sqrt(np.nanmean((y-matched)**2))/max(np.sqrt((y*y).mean()),1e-9)))
            rows.append(row_out)
            self.log(f"  {rec['group']}: cache/native match={row_out['cache_matches_native']}, bandwidth gap={row_out['gap_over_target_rms']:.3f} RMS")
            np.savez_compressed(self.out/f"bandwidth_{rec['id']}.npz",native=y,rgb_resolution=matched)
        write_csv(self.out/"bandwidth_audit.csv",rows)
        if not rows:
            self.log("  Raw NPY metadata unavailable; this audit was skipped, not passed.")

    def evaluate(self, model, x, y, kind, device):
        torch = self.torch
        model.eval()
        predictions = []
        with torch.no_grad():
            for k in range(len(x)):
                result = model(x[k:k+1].to(device))
                if kind == "seg":
                    pred = result.sigmoid()
                elif kind == "micro":
                    pred = result[0]
                else:
                    pred = result @ self.process_basis.to(device).T
                predictions.append(pred.cpu())
        pred = torch.cat(predictions).numpy()
        truth = y.numpy()
        if kind == "seg":
            a,b = truth>.5,pred>.5
            pos = a.sum((2,3))>0
            total = a.sum((2,3))+b.sum((2,3))
            dice = np.divide(2*(a&b).sum((2,3)),total,out=np.full(total.shape,np.nan),where=total>0)
            value = float(np.mean(dice[pos])) if pos.any() else float("nan")
            metrics = dict(dice_positive=value,predicted_area_pct=100*float(b.mean()),score=value)
        else:
            reference = projection(truth, self.fit_rank)
            target_rms = max(float(np.sqrt((truth*truth).mean())),1e-9)
            projected_rms = max(float(np.sqrt((reference*reference).mean())),1e-9)
            metrics = dict(normalized_rmse=float(np.sqrt(((pred-truth)**2).mean())/target_rms),
                normalized_projection_rmse=float(np.sqrt(((pred-reference)**2).mean())/projected_rms),
                mae_normalized=float(abs(pred-truth).mean()),representation_floor=float(np.sqrt(((reference-truth)**2).mean())/target_rms))
            axes = tuple(range(1,truth.ndim))
            relative = np.sqrt(((pred-reference)**2).mean(axes))/np.maximum(np.sqrt((reference*reference).mean(axes)),1e-6)
            metrics["worst_projection_rmse"] = float(relative.max())
            metrics["score"] = metrics["worst_projection_rmse"]
        return pred, metrics

    def balanced_loss(self, logits, target):
        torch = self.torch
        raw = torch.nn.functional.binary_cross_entropy_with_logits(logits,target,reduction="none")
        axes = (0,2,3)
        pos,neg = target.sum(axes),(1-target).sum(axes)
        a = (raw*target).sum(axes)/pos.clamp_min(1)
        b = (raw*(1-target)).sum(axes)/neg.clamp_min(1)
        bce = torch.where(pos>0,.5*(a+b),b).mean()
        prob = logits.sigmoid()
        dice = 1-(2*(prob*target).sum(axes)+1)/(prob.sum(axes)+pos+1)
        return bce+(dice[pos>0].mean() if (pos>0).any() else 0)

    def fit(self, name, kind, ids, original=False, rank=64, force_cpu=False):
        torch = self.torch_setup()
        torch.manual_seed(self.args.seed)
        np.random.seed(self.args.seed)
        dataset = {"micro":"micro","ti":"ti","seg":"vision"}[kind]
        records = self.index["datasets"][dataset]
        if not ids:
            raise ValueError("No training observations available")
        assert set(ids) <= set(self.split(dataset)["train"]), "Sanity selection escaped train partition"
        self.fit_rank = min(rank, self.load(dataset,"mask" if kind=="seg" else "y").shape[-1])
        scale = 1.
        if kind == "seg":
            yy = self.load(dataset,"mask")[ids].astype("float32")
            if not (yy>.5).any():
                raise ValueError("Selected masks have no positive pixels; segmentation fit skipped")
            model = self.models.UNet(2)
        else:
            all_y = self.load(dataset).astype("float32")
            scale = max(float(np.median(np.sqrt((all_y[self.split(dataset)["train"]]**2).mean((-1,-2))))),1e-3)
            yy = all_y[ids]/scale
            model = (self.models.ProfileModel("ours0" if original else "no_uncertainty", yy.shape[-1],yy.shape[1],self.out,rank=self.fit_rank)
                     if kind=="micro" else self.models.ProcessMLP(len(records[0]["features"]),self.fit_rank))
        if kind == "ti":
            raw = np.array([r["features"] for r in records],dtype="float32")
            tr = self.split("ti")["train"]
            mean,sd = raw[tr].mean(0),raw[tr].std(0)
            xx = (raw[ids]-mean)/np.maximum(sd,1e-6)
            self.process_basis = torch.tensor(basis(self.fit_rank,yy.shape[-1]),dtype=torch.float32)
        else:
            xx = self.load(dataset,"image")[ids].transpose(0,3,1,2).astype("float32")/255
        x,y = torch.from_numpy(xx.copy()),torch.from_numpy(yy.copy())
        if kind=="ti":
            y = y.reshape(len(y),-1)
        device = "cpu" if kind=="ti" or force_cpu else self.device()
        model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(),lr=.003 if kind=="ti" else .001,weight_decay=0.)
        limit = self.args.process_steps if kind=="ti" else self.args.steps
        history = []
        self.log(f"[FIT] {name}: n={len(ids)}, device={device}, max_steps={limit}, max_seconds={self.args.max_seconds:g}; no augmentation")
        folder = self.out/name
        folder.mkdir(exist_ok=True)
        write_json(folder/"selection.json",dict(partition="train",indices=ids,ids=[records[i]["id"] for i in ids],scale_um=scale,
            original_loss=original,rank=self.fit_rank,initial_device=device,original_config=self.config))
        started = time.monotonic()
        pred, metrics = self.evaluate(model,x,y,kind,device)
        best_value = metrics["score"]
        best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        initial = dict(metrics)
        status = "LIMIT_REACHED"
        last_step = 0
        best_step = 0
        examples_seen = 0
        last_gpu_probe = time.monotonic()
        for step in range(1,limit+1):
            if time.monotonic()-started >= self.args.max_seconds:
                status = "TIME_LIMIT"; break
            if device=="cpu" and not force_cpu and kind!="ti" and self.args.device=="auto" and time.monotonic()-last_gpu_probe>=5:
                last_gpu_probe = time.monotonic()
                admission = self.device()
                if admission=="cuda":
                    model.to(admission)
                    for state in optimizer.state.values():
                        for key,value in state.items():
                            if torch.is_tensor(value):
                                state[key] = value.to(admission)
                    device = admission
                    self.log(f"[HANDOFF] {name}: CPU -> CUDA at optimizer step {step}")
            model.train()
            optimizer.zero_grad(set_to_none=True)
            indices = [None] if kind=="ti" else list(range(len(x)))
            step_loss = 0.
            try:
                for k in indices:
                    bx,by = (x.to(device),y.to(device)) if kind=="ti" else (x[k:k+1].to(device),y[k:k+1].to(device))
                    if kind=="seg":
                        logits = model(bx)
                        loss = self.engine.seg_loss(logits,by).mean() if original else self.balanced_loss(logits,by)
                    else:
                        if kind=="micro":
                            mu,var = model(bx)
                        else:
                            mu = model(bx) @ self.process_basis.to(device).T
                        if original:
                            loss = .5*((by-mu).square()/var+var.log()).mean()
                            if "nll_only" not in name:
                                loss = loss+float(self.config.get("smooth",1e-5))*torch.diff(mu,n=2,dim=-1).square().mean()*(yy.shape[-1]-1)**4
                        else:
                            loss = (mu-by).square().mean()
                            if kind=="micro" and "accum" in name:
                                loss = loss/by.square().mean().clamp_min(.05**2)
                    if not torch.isfinite(loss):
                        raise RuntimeError("Non-finite loss")
                    step_loss += float(loss.detach().cpu())/len(indices)
                    (loss/len(indices)).backward()
                    examples_seen += len(bx)
                    del bx,by,loss
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                optimizer.step()
            except torch.cuda.OutOfMemoryError:
                self.log(f"[GPU OOM] {name}: this fit will restart on CPU; other processes untouched")
                raise
            last_step = step
            if step == 1 or step%10 == 0 or step==limit:
                pred,metrics = self.evaluate(model,x,y,kind,device)
                history.append(dict(step=step,loss=step_loss,examples_seen=examples_seen,seconds=time.monotonic()-started,**metrics))
                current = metrics["score"]
                better = current>best_value if kind=="seg" else current<best_value
                if better:
                    best_value = current
                    best_step = step
                    best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                self.log(f"  {name} step={step}/{limit} loss={history[-1]['loss']:.5f} "
                         + (f"train Dice+={current:.3f}" if kind=="seg" else f"train rRMSE={metrics['normalized_rmse']:.3f}, to-basis={current:.3f}"))
                passed = current >= .90 if kind=="seg" else current <= .10
                if passed:
                    status = "PASSED"; break
        model.load_state_dict(best_state)
        pred,metrics = self.evaluate(model,x,y,kind,device)
        result = dict(name=name,kind=kind,samples=len(ids),status=status,steps=last_step,best_step=best_step,examples_seen=examples_seen,
            seconds=time.monotonic()-started,device=device,rank=self.fit_rank,**metrics)
        result.update({"initial_"+k:v for k,v in initial.items()})
        if kind!="seg":
            result["mae_um"] = metrics["mae_normalized"]*scale
        np.savez_compressed(folder/"training_predictions.npz",pred=pred*scale,y=y.numpy()*scale,indices=np.array(ids))
        torch.save(dict(model=best_state,diagnostic_training_only=True,result=result),folder/"diagnostic.pt")
        write_json(folder/"result.json",result)
        write_csv(folder/"learning_curve.csv",history)
        self.results.append(result)
        write_csv(self.out/"sanity_summary.csv",self.results)
        self.log(f"[{status}] {name}; {result['seconds']:.1f}s; these are training memorization scores")
        if not self.args.no_figures:
            self.plot_fit(folder,name,kind,xx,y.numpy()*scale,pred*scale,history)
        del model,optimizer,best_state,x,y,pred
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def plot_fit(self, folder, name, kind, images, truth, pred, history):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.family":"DejaVu Sans","font.size":14,"axes.labelsize":16,
            "axes.titlesize":18,"axes.titleweight":"bold","axes.labelweight":"bold",
            "figure.facecolor":BG,"axes.facecolor":PANEL,"axes.edgecolor":"black",
            "xtick.color":"black","ytick.color":"black","axes.labelcolor":"black"})
        if kind=="seg":
            fig,axes = plt.subplots(1,3,figsize=(15,5))
            colors = np.array([[.27,.12,.55],[.3,.75,.45]])
            for ax,mask,title in zip(axes,(None,truth[0]>.5,pred[0]>.5),("Training RGB","Measured mask","Predicted mask (0.5)")):
                rgb = images[0].transpose(1,2,0).copy()
                if mask is not None:
                    for c in range(2):
                        rgb[mask[c]] = .35*rgb[mask[c]]+.65*colors[c]
                ax.imshow(rgb); ax.set_title(title); ax.axis("off")
        else:
            fig,ax = plt.subplots(figsize=(11,4.8))
            target = truth[0] if kind=="ti" else truth[0,truth.shape[1]//2]
            estimate = pred[0] if kind=="ti" else pred[0,pred.shape[1]//2]
            oracle = projection(target[None],self.fit_rank)[0]
            ax.plot(target,color="black",linewidth=2,label="Measured training profile")
            ax.plot(oracle,color=plt.colormaps["viridis"](.68),linestyle="--",label="Fixed-basis reconstruction of target")
            ax.plot(estimate,color=plt.colormaps["viridis"](.12),linewidth=2,label="Memorized prediction")
            ax.set_xlabel("Prescribed sample index"); ax.set_ylabel("Height ($\\mu$m)")
            ax.grid(color=GRID,alpha=.7); ax.legend(fontsize=10)
        fig.suptitle("TRAINING SANITY — "+name,weight="bold",fontsize=19)
        fig.tight_layout()
        for ext in ("png","pdf"):
            fig.savefig(folder/("training_sanity."+ext),dpi=180,bbox_inches="tight",facecolor=BG)
        plt.close(fig)

    def old_unet_validation(self):
        """Threshold diagnostic uses VALIDATION only; never modifies saved predictions."""
        if not self.index["datasets"].get("vision") or "vision" not in self.splits:
            return
        folder = self.work/"runs"/f"vision__unet__f{self.args.fold}"
        if not (folder/"best.pt").is_file():
            self.log("Original U-Net best.pt unavailable; validation probability audit skipped.")
            return
        torch = self.torch_setup()
        device = self.device()
        model = self.models.UNet(2)
        state = torch.load(folder/"best.pt",map_location="cpu",weights_only=False)
        model.load_state_dict({k.removeprefix("core."):v for k,v in state["model"].items()},strict=True)
        model.to(device)
        ix = self.split("vision")["val"]
        x = torch.tensor(self.load("vision","image")[ix].transpose(0,3,1,2).astype("float32")/255)
        y = self.load("vision","mask")[ix]>.5
        model.eval()
        with torch.no_grad():
            p = torch.cat([model(a[None].to(device)).sigmoid().cpu() for a in x]).numpy()
        rows = []
        for threshold in (.05,.10,.20,.30,.40,.50,.70):
            for c,label in enumerate(("burr","scratch")):
                a,b = y[:,c],p[:,c]>threshold
                positive = a.any((1,2))
                denom = a.sum((1,2))+b.sum((1,2))
                dice = np.divide(2*(a&b).sum((1,2)),denom,out=np.full(len(ix),np.nan),where=denom>0)
                row = dict(partition="val",label=label,threshold=threshold,
                    dice_positive=float(np.mean(dice[positive])) if positive.any() else float("nan"),
                    predicted_foreground_pct=100*float(b.mean()),
                    empty_image_fp_rate=float(b[~positive].any((1,2)).mean()) if (~positive).any() else float("nan"))
                rows.append(row)
        write_csv(self.out/"old_unet_validation_thresholds.csv",rows)
        for label in ("burr","scratch"):
            valid = [r for r in rows if r["label"]==label and np.isfinite(r["dice_positive"])]
            if valid:
                best = max(valid,key=lambda r:r["dice_positive"])
                self.log(f"  Old U-Net VAL/{label}: best diagnostic Dice+={best['dice_positive']:.3f} at threshold={best['threshold']}; old test was not rescored")
        del model,state,x
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def sanity(self):
        jobs = []
        if self.index["datasets"].get("micro") and "micro" in self.splits:
            records = self.index["datasets"]["micro"]
            one,eight = [choose(records,self.split("micro")["train"],n,self.args.seed) for n in (1,8)]
            r = int(self.config.get("rank",9))
            jobs.extend([("micro_n1_original","micro",one,True,r),("micro_n1_mse9","micro",one,False,r),
                         ("micro_n8_original","micro",eight,True,r),("micro_n8_mse64","micro",eight,False,64)])
        if self.index["datasets"].get("ti") and "ti" in self.splits:
            records = self.index["datasets"]["ti"]
            for n in (1,8):
                ids = choose(records,self.split("ti")["train"],n,self.args.seed,unique_inputs=True)
                jobs.append((f"ti_n{n}_mse64","ti",ids,False,64))
        if self.index["datasets"].get("vision") and "vision" in self.splits:
            records = self.index["datasets"]["vision"]
            masks = self.load("vision","mask")
            one,eight = [choose(records,self.split("vision")["train"],n,self.args.seed,masks=masks) for n in (1,8)]
            jobs.extend([("vision_n1_original","seg",one,True,9),("vision_n8_original","seg",eight,True,9),
                         ("vision_n8_balanced","seg",eight,False,9)])
        if self.args.only:
            jobs = [j for j in jobs if j[1] in self.args.only]
        self.log(f"[PLAN] {len(jobs)} bounded training-only fits; maximum {self.args.max_seconds:g}s per fit")
        for name,kind,ids,original,rank in jobs:
            retry_cpu = False
            try:
                self.fit(name,kind,ids,original,rank)
            except Exception as error:
                if self.torch is not None and isinstance(error,self.torch.cuda.OutOfMemoryError):
                    self.log(f"[CPU RETRY] {name}: GPU admission/allocator budget was insufficient")
                    retry_cpu = True
                else:
                    self.error(name,error)
            gc.collect()
            if self.torch is not None and self.torch.cuda.is_available():
                self.torch.cuda.empty_cache()
            if retry_cpu:
                try:
                    self.fit(name,kind,ids,original,rank,force_cpu=True)
                except Exception as error:
                    self.error(name,error)

    def run(self):
        self.stop_old()
        if not self.args.audit_only:
            self.lock_stopped_queue()
        for label,func in (("basis",self.audit_basis),("ti_inputs",self.audit_ti),("masks",self.audit_masks),("bandwidth",self.audit_bandwidth)):
            try:
                func()
            except Exception as error:
                self.error(label,error)
        if not self.args.audit_only:
            self.sanity()
            try:
                self.old_unet_validation()
            except Exception as error:
                self.error("old_unet_validation",error)
        self.log("\nSUMMARY — training memorization only")
        for row in self.results:
            score = f"Dice+={row['dice_positive']:.3f}" if row["kind"]=="seg" else f"worst-object rRMSE-to-basis={row['worst_projection_rmse']:.3f}"
            self.log(f"  {row['name']}: {row['status']}; {score}; {row['steps']} steps")
        self.log("PASSED: every selected profile observation within 0.10 relative RMSE of fixed-basis target; masks mean positive-GT Dice >= 0.90.")
        self.log("TIME_LIMIT/LIMIT_REACHED are inconclusive optimization checks, not proof that prediction is impossible.")
        self.log("No full CV/pilot is launched automatically: first inspect these train/validation checks and sampling audit.")
        self.log(f"Errors: {len(self.errors)}\nOUTPUT: {self.out}")
        write_json(self.out/"completion.json",dict(version=VERSION,results=self.results,errors=self.errors,finished=True))
        self.logfile.close()
        if hasattr(self,"queue_lock"):
            self.queue_lock.close()
        return 2 if self.errors else 0


class FocusRun(Run):
    """Focused v2: warm-context GPU admission and native TRAIN-only defect crops."""
    def device(self):
        torch = self.torch_setup()
        if self.args.device=="cpu" or not torch.cuda.is_available():
            if self.args.device=="cuda":
                raise RuntimeError("CUDA explicitly requested but unavailable")
            return "cpu"
        def probe():
            r = subprocess.run(["nvidia-smi","-i","0","--query-gpu=memory.total,memory.free",
                                "--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=5,check=True)
            return tuple(map(float,r.stdout.splitlines()[0].split(",")))
        try:
            if not torch.cuda.is_initialized():
                total,free = probe()
                if free < self.args.gpu_start_gb*1024:
                    if self.args.device=="cuda":
                        raise RuntimeError("Cold CUDA context admission threshold not met")
                    return "cpu"
                torch.cuda.init()
            # Probe AFTER context initialization, and do not reserve its overhead twice.
            gc.collect()
            torch.cuda.empty_cache()
            total,free = probe()
            cap = min(self.args.gpu_cap_gb*1024,free-self.args.gpu_reserve_gb*1024)
            if cap < 512:
                if self.args.device=="cuda":
                    raise RuntimeError(f"Only {free/1024:.2f} GiB free after CUDA context; reserve prevents admission")
                return "cpu"
            torch.cuda.set_per_process_memory_fraction(min(.90,cap/total),0)
            self.log(f"GPU admission after context: free={free/1024:.2f} GiB, cap={cap/1024:.2f} GiB, reserve={self.args.gpu_reserve_gb:g} GiB")
            return "cuda"
        except (OSError,ValueError,subprocess.SubprocessError) as error:
            if self.args.device=="cuda":
                raise RuntimeError("GPU resource probe failed") from error
            return "cpu"

    def load(self,dataset,key="y"):
        crops = getattr(self,"active_crops",None)
        if dataset=="vision" and crops is not None and key in ("image","mask"):
            return crops[key]
        return super().load(dataset,key)

    def native_crops(self,ids,name):
        records = self.index["datasets"]["vision"]
        assert set(ids)<=set(self.split("vision")["train"])
        by_source = {records[i]["source"]:i for i in ids}
        size = self.args.patch_size
        crops = dict(image=np.zeros((len(records),size,size,3),dtype="uint8"),
                     mask=np.zeros((len(records),2,size,size),dtype="uint8"))
        rows,seen = [],set()
        decode = importlib.import_module("rfbench.data").decode_coco_mask
        archive = self.root/"VISION/Groove.tar.gz"
        if not archive.is_file():
            raise FileNotFoundError("Original Groove.tar.gz is required for native-resolution crop sanity")
        with tarfile.open(archive,"r:gz") as tar:
            members = {m.name:m for m in tar.getmembers() if m.isfile()}
            for name_in_tar in sorted(members):
                if not name_in_tar.endswith(".coco.json"):
                    continue
                coco = json.load(tar.extractfile(members[name_in_tar]))
                cats = {int(c["id"]):c["name"] for c in coco.get("categories",[])}
                anns = defaultdict(list)
                for ann in coco.get("annotations",[]):
                    anns[int(ann["image_id"])].append(ann)
                for item in coco.get("images",[]):
                    source = (Path(name_in_tar).parent/Path(item["file_name"])).as_posix()
                    if source not in by_source:
                        hits = [s for s in by_source if Path(s).name==Path(item["file_name"]).name
                                and Path(name_in_tar).parent in Path(s).parents]
                        if len(hits)!=1:
                            continue
                        source = hits[0]
                    i = by_source[source]
                    if i in seen:
                        raise ValueError(f"Ambiguous duplicate native image: {source}")
                    if source not in members:
                        raise FileNotFoundError(source)
                    image = np.asarray(Image.open(io.BytesIO(tar.extractfile(members[source]).read())).convert("RGB"))
                    h,w = image.shape[:2]
                    if h!=int(item["height"]) or w!=int(item["width"]):
                        raise ValueError(f"Native COCO/pixel dimensions mismatch: {source}")
                    mask = np.zeros((2,h,w),dtype="uint8")
                    for ann in anns.get(int(item["id"]),[]):
                        c = ("s_burr","s_scratch").index(cats[int(ann["category_id"])])
                        mask[c] |= decode(ann,h,w).astype("uint8")
                    present = np.flatnonzero(mask.any((1,2)))
                    if not len(present):
                        raise ValueError(f"No native foreground for selected TRAIN image: {source}")
                    # A deterministic TRAIN-GT-guided crop; never used for val/test inference.
                    rng = np.random.default_rng(self.args.seed+i)
                    c = int(present[ids.index(i)%len(present)])
                    py,px = np.nonzero(mask[c])
                    k = int(rng.integers(len(py)))
                    x0 = int(np.clip(px[k]-size//2,0,max(0,w-size)))
                    y0 = int(np.clip(py[k]-size//2,0,max(0,h-size)))
                    rgb = image[y0:y0+size,x0:x0+size]
                    target = mask[:,y0:y0+size,x0:x0+size]
                    dh,dw = size-rgb.shape[0],size-rgb.shape[1]
                    rgb = np.pad(rgb,((0,dh),(0,dw),(0,0)),mode="edge")
                    target = np.pad(target,((0,0),(0,dh),(0,dw)),mode="constant")
                    crops["image"][i],crops["mask"][i] = rgb,target
                    rows.append(dict(index=i,id=records[i]["id"],source=source,partition="train",
                        x0=x0,y0=y0,patch_size=size,native_width=w,native_height=h,
                        positive_burr=int(target[0].sum()),positive_scratch=int(target[1].sum()),
                        foreground_pct=100*float(target.any(0).mean())))
                    seen.add(i)
        if seen!=set(ids):
            raise ValueError(f"Unresolved native TRAIN crops: {sorted(set(ids)-seen)}")
        write_json(self.out/(name+"_native_crops.json"),rows)
        for row in rows:
            self.log(f"  native TRAIN crop {row['id']}: {size}x{size}, foreground={row['foreground_pct']:.3f}%")
        return crops

    def fit(self,name,kind,ids,original=False,rank=64,force_cpu=False):
        if kind=="seg":
            self.active_crops = self.native_crops(ids,name)
        try:
            return super().fit(name,kind,ids,original,rank,force_cpu)
        finally:
            self.active_crops = None

    def sanity(self):
        jobs = []
        if self.index["datasets"].get("micro") and "micro" in self.splits:
            records = self.index["datasets"]["micro"]
            one,eight = [choose(records,self.split("micro")["train"],n,self.args.seed) for n in (1,8)]
            jobs.extend([("micro_n1_nll_only","micro",one,True,int(self.config.get("rank",9))),
                         ("micro_n8_mse64_accum","micro",eight,False,64)])
        if self.index["datasets"].get("vision") and "vision" in self.splits:
            records = self.index["datasets"]["vision"]
            masks = self.load("vision","mask")
            positive_train = [i for i in self.split("vision")["train"] if masks[i].any()]
            for n in (1,8):
                ids = choose(records,positive_train,n,self.args.seed,masks=masks)
                if len(ids)!=n:
                    self.log(f"[NOTE] requested {n} independent TRAIN objects; only {len(ids)} available")
                jobs.append((f"vision_n{n}_native_balanced","seg",ids,False,9))
        if self.args.only:
            jobs = [j for j in jobs if j[1] in self.args.only]
        self.log(f"[FOCUSED PLAN] {len(jobs)} fits; accumulate gradients over all selected objects, memory microbatch=1")
        self.log("The native defect crops are TRAINING SANITY ONLY; they cannot be compared to old full-image test Dice.")
        for name,kind,ids,original,rank in jobs:
            retry = False
            try:
                self.fit(name,kind,ids,original,rank)
            except Exception as error:
                if self.torch is not None and isinstance(error,self.torch.cuda.OutOfMemoryError):
                    self.log(f"[CPU RETRY] {name}: allocator cap hit; preserving other processes")
                    retry = True
                else:
                    self.error(name,error)
            gc.collect()
            if self.torch is not None and self.torch.cuda.is_available():
                self.torch.cuda.empty_cache()
            if retry:
                try:
                    self.fit(name,kind,ids,original,rank,force_cpu=True)
                except Exception as error:
                    self.error(name,error)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("/home/tahiti/ReliefForge"))
    p.add_argument("--work",type=Path)
    p.add_argument("--code-dir",type=Path)
    p.add_argument("--fold",type=int,default=0)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--stop-old",action="store_true")
    p.add_argument("--audit-only",action="store_true")
    p.add_argument("--only",nargs="+",choices=("micro","seg"))
    p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    p.add_argument("--gpu-start-gb",type=float,default=3.)
    p.add_argument("--gpu-reserve-gb",type=float,default=1.5)
    p.add_argument("--gpu-cap-gb",type=float,default=1.)
    p.add_argument("--steps",type=int,default=400)
    p.add_argument("--process-steps",type=int,default=1000)
    p.add_argument("--max-seconds",type=float,default=240.)
    p.add_argument("--patch-size",type=int,default=128)
    p.add_argument("--audit-samples",type=int,default=8)
    p.add_argument("--no-figures",action="store_true")
    args = p.parse_args()
    if args.fold<0 or min(args.steps,args.process_steps,args.audit_samples)<1 or args.max_seconds<=0:
        p.error("fold must be nonnegative; step/sample counts and max-seconds must be positive")
    if min(args.gpu_start_gb,args.gpu_reserve_gb,args.gpu_cap_gb)<=0:
        p.error("GPU admission/reserve/cap must be positive")
    if args.patch_size<16:
        p.error("patch-size must be at least 16")
    try:
        return FocusRun(args).run()
    except KeyboardInterrupt:
        print("Interrupted. Existing benchmark files preserved; partial diagnostic outputs remain in RESCUE.",flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
