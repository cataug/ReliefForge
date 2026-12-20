import csv
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline
from scipy.signal import welch
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold, KFold

VERSION = "rfbench-1.0.0"


def log(message):
    print(time.strftime("[%H:%M:%S] ") + str(message), flush=True)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str,
                               allow_nan=False) + "\n")
    temp.replace(path)


def save_npz(path, **kwargs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".part"), "wb") as f:
        np.savez_compressed(f, **kwargs)
    path.with_suffix(".part").replace(path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


class Basis:
    def __init__(self, kind="bspline", rank=9, length=224):
        self.kind, self.rank, self.length = kind, rank, length
        x = np.linspace(-1, 1, length)
        if kind == "poly":
            self.B = np.polynomial.polynomial.polyvander(x, rank-1)
        elif kind == "cheb":
            self.B = np.polynomial.chebyshev.chebvander(x, rank-1)
        elif kind == "bspline":
            if rank < 4:
                raise ValueError("Cubic B-spline needs rank >= 4")
            t = np.r_[[-1.]*4, np.linspace(-1, 1, rank-2)[1:-1], [1.]*4]
            self.B = BSpline(t, np.eye(rank), 3)(x)
        elif kind == "pca":
            self.B = None
        else:
            raise ValueError(kind)

    def fit(self, y):
        if self.kind == "pca":
            r = min(self.rank, len(y), y.shape[-1])
            if r != self.rank:
                raise ValueError("Not enough training profiles for requested PCA rank")
            self.pca = PCA(r, svd_solver="full").fit(y)
        return self

    def encode(self, y, smooth=0.):
        if self.kind == "pca":
            return self.pca.transform(y)
        d = np.diff(self.B, n=2, axis=0)
        self.encoder = np.linalg.solve(self.B.T @ self.B + smooth*d.T @ d
                                      + 1e-9*np.eye(self.rank), self.B.T)
        return y @ self.encoder.T

    def decode(self, c):
        if self.kind == "pca":
            return self.pca.inverse_transform(c)
        return c @ self.B.T


def grouped_splits(records, n_folds, seed=42):
    groups = np.array([r["group"] for r in records])
    strata = np.array([r.get("stratum", "all") for r in records])
    unique = np.unique(groups)
    if len(unique) < max(9, n_folds*2):
        raise ValueError(f"Only {len(unique)} groups: insufficient for train/val/cal/test")
    sg = {g: strata[np.flatnonzero(groups == g)[0]] for g in unique}
    ustrata = np.array([sg[g] for g in unique])
    if min(np.unique(ustrata, return_counts=True)[1]) >= n_folds:
        outer = StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed)
        pairs = outer.split(np.zeros(len(unique)), ustrata, unique)
    else:
        pairs = KFold(n_folds, shuffle=True, random_state=seed).split(unique)
    output = []
    for fold, (outer_train, test) in enumerate(pairs):
        pool = unique[outer_train].copy()
        np.random.default_rng(seed+fold+100).shuffle(pool)
        n_cal = max(2, int(round(.15*len(pool))))
        n_val = max(2, int(round(.18*len(pool))))
        parts = dict(cal=pool[:n_cal], val=pool[n_cal:n_cal+n_val],
                     train=pool[n_cal+n_val:], test=unique[test])
        if len(parts["train"]) < 3:
            raise ValueError("Too few fitting groups after calibration/validation split")
        row = {k: np.flatnonzero(np.isin(groups, v)).tolist() for k, v in parts.items()}
        row["fold"] = fold
        sets = [set(groups[row[k]]) for k in ("train", "val", "cal", "test")]
        assert all(not sets[a] & sets[b] for a in range(4) for b in range(a))
        output.append(row)
    assert sorted(i for s in output for i in s["test"]) == list(range(len(records)))
    return output


def group_mean(values, groups):
    values = np.asarray(values, float)
    groups = np.asarray(groups)
    return float(np.mean([np.nanmean(values[groups == g]) for g in np.unique(groups)]))


def shape_metrics(y, pred, span_um=None, groove=False):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    if y.ndim == 1:
        y, pred = y[None], pred[None]
    mae = np.nanmean(abs(y-pred))
    rmse = np.sqrt(np.nanmean((y-pred)**2))
    yc, pc = y-y.mean(-1, keepdims=True), pred-pred.mean(-1, keepdims=True)
    out = dict(mae_um=float(mae), rmse_um=float(rmse),
               ra_error_um=float(np.mean(abs(abs(yc).mean(-1)-abs(pc).mean(-1)))),
               rq_error_um=float(np.mean(abs(np.sqrt((yc**2).mean(-1))
                                            -np.sqrt((pc**2).mean(-1))))),
               amplitude_error_um=float(np.mean(abs(np.ptp(y, axis=-1)-np.ptp(pred, axis=-1)))))
    if span_um is not None and span_um > 0:
        dx = span_um/(y.shape[-1]-1)
        out["gradient_mae"] = float(np.mean(abs(np.diff(y)/dx-np.diff(pred)/dx)))
        _, a = welch(yc, fs=1/dx, axis=-1, nperseg=min(64, y.shape[-1]))
        _, b = welch(pc, fs=1/dx, axis=-1, nperseg=min(64, y.shape[-1]))
        floor = max(float(a[..., 1:].mean())*1e-6, 1e-12)
        out["log_psd_mae"] = float(np.mean(abs(np.log10(a[..., 1:]+floor)
                                             -np.log10(b[..., 1:]+floor))))
    if groove:
        d, dh = np.maximum(-y.min(-1), 0), np.maximum(-pred.min(-1), 0)
        out["depth_error_um"] = float(np.mean(abs(d-dh)))
        if span_um:
            out["area_error_um2"] = float(np.mean(abs(
                np.trapz(np.maximum(-y, 0), dx=dx, axis=-1)
                -np.trapz(np.maximum(-pred, 0), dx=dx, axis=-1))))
            widths = [(z <= -.5*depth).sum(-1)*dx for z, depth in ((y, d[:, None]), (pred, dh[:, None]))]
            out["w50_error_um"] = float(np.mean(abs(widths[0]-widths[1])))
    return out


def scalar_q(y, groove=False):
    y = np.asarray(y)
    return np.maximum(-y.min(-1), 0).mean(-1) if groove else np.sqrt((y-y.mean(-1, keepdims=True))**2).mean(axis=(-1, -2))


def conformal_radius(y, pred, sd, groups, alpha=.1, floor=1e-3):
    scores = abs(np.asarray(y)-pred)/(np.asarray(sd)+floor)
    g = np.asarray(groups)
    grouped = np.array([scores[g == key].max() for key in np.unique(g)])
    rank = math.ceil((len(grouped)+1)*(1-alpha))
    return float(np.sort(grouped)[rank-1]) if rank <= len(grouped) else float("inf")


def csv_write(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
