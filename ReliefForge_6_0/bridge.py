"""CPU postprocessing for the Ti6Al4V LA 34-map ReliefForge Seg experiment."""

import os

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import sys, json, hashlib, struct, traceback, argparse, importlib
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NEW = ["local_otsu", "local_refine", "seg2_dp"]
KEY = ["id", "reader"]
MET = ["interval_iou", "within5", "edge_mae_um", "width_ae_um"]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def load_old(work):
    files = [work / "ti34/sections_1d.csv"] + [
        work / f"ti_oof/{m}/fold{i}/sections.csv"
        for m in ["unet", "geo"]
        for i in range(5)
    ]
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    require(len(d) == 612 and d.method.nunique() == 9, "Expected 612 historical rows")
    h = d[d.method == "mask"].set_index(KEY)
    o = d[d.method == "otsu"].set_index(KEY).loc[h.index]
    f = h.copy()
    f.loc[h.present == 0] = o.loc[h.present == 0]
    f["method"] = "fallback"
    return pd.concat([d, f.reset_index()], ignore_index=True)


def validate(d):
    d = d.copy()
    for c in ["present", "left_um", "right_um", *MET[::2], "width_ae_um"]:
        d[c] = pd.to_numeric(d[c].replace("", np.nan), errors="raise")
    require(d.present.isin([0, 1]).all(), "Invalid detection flag")
    ref = d[d.method == "mask"].set_index(KEY).sort_index()
    require(
        len(ref) == 68 and ref.index.is_unique and ref.group.nunique() == 17,
        "Bad historical keys",
    )
    for m, s in d.groupby("method"):
        v = s.set_index(KEY).sort_index()
        require(
            v[["group", "status"]]
            .astype(str)
            .equals(ref[["group", "status"]].astype(str)),
            f"{m}: mismatched section keys or ratings",
        )
    pos = d.status.eq("groove")
    found = pos & d.present.eq(1)
    d.loc[pos & ~found, "interval_iou"] = 0
    require(d.loc[pos, "interval_iou"].between(0, 1).all(), "Invalid positive IoU")
    for c in MET[2:]:
        require(np.isfinite(d.loc[found, c]).all() and (d.loc[found, c] >= 0).all(), c)
        d.loc[~found, c] = np.nan
    d["within5"] = (found & d.edge_mae_um.le(5)).astype(float)
    d.loc[~pos, MET] = np.nan
    return d


def summary(d, out):
    pos = d[d.status == "groove"]
    levels = ["method", "reader"]
    reader = pos.groupby(levels + ["group"])[MET].mean().groupby(levels).mean()
    for label, status in [("recall", "groove"), ("FPR", "absent")]:
        g = d[d.status == status].groupby(levels).present
        reader[label] = g.mean()
        reader[label + "_hits"] = g.sum()
        reader[label + "_n"] = g.size()
    reader.to_csv(out / "readers.csv")
    a = (
        reader.groupby("method")[MET + ["recall", "FPR"]]
        .mean()
        .sort_values("interval_iou", ascending=False)
    )
    require(
        np.allclose(
            a.loc[["mask", "otsu", "fallback"], "interval_iou"],
            [0.6549069663, 0.6882929332, 0.7603783569],
            atol=1e-7,
            rtol=0,
        ),
        "Historical IoU regression",
    )
    a.to_csv(out / "summary.csv")
    d.to_csv(out / "sections.csv", index=False)
    print(a.round(5).to_string())
    fig, ax = plt.subplots(1, 3, figsize=(10, 5), sharey=True, layout="constrained")
    for b, col, title in zip(
        ax,
        ["interval_iou", "edge_mae_um", "recall"],
        ["Interval IoU", "Edge MAE | detected (µm)", "Recall"],
    ):
        b.barh(
            a.index,
            a[col],
            color=[
                "#ce5131"
                if m == "seg2_dp"
                else "#147973"
                if m == "fallback"
                else "#476480"
                for m in a.index
            ],
        )
        b.set_title(title, fontsize=11)
        b.grid(axis="x", alpha=0.2)
        if col != "edge_mae_um":
            b.set_xlim(0, 1)
    ax[0].invert_yaxis()
    fig.suptitle("Ti6Al4V  /  reader averages  /  1D sections")
    for ext in ["pdf", "png"]:
        fig.savefig(out / ("comparison." + ext), dpi=240)
    plt.close(fig)
    return a


def paired(d, out):
    rng = np.random.default_rng(42)
    rows = []
    for base in sorted(set(d.method) - {"rf1_local"}):
        for metric in MET:
            s = (
                d[d.method.isin([base, "rf1_local"])]
                .pivot(index=["group", *KEY], columns="method", values=metric)
                .dropna()
            )
            g = s.groupby(level="group").mean()
            x = (g.rf1_local - g[base]).to_numpy()
            n = len(x)
            lo = hi = p = np.nan
            if n:
                lo, hi = np.quantile(rng.choice(x, (50000, n)).mean(1), [0.025, 0.975])
                sums = np.array([0.0])
                for v in x:
                    sums = np.r_[sums + v, sums - v]
                p = (abs(sums) >= abs(x.sum()) - 1e-10).mean()
            rows.append(
                [
                    base,
                    metric,
                    s.index.get_level_values("id").nunique(),
                    len(s),
                    n,
                    g.rf1_local.mean(),
                    g[base].mean(),
                    x.mean() if n else np.nan,
                    lo,
                    hi,
                    p,
                ]
            )
    t = pd.DataFrame(
        rows,
        columns="control metric sections reader_rows specimens hybrid baseline hybrid_minus_control lo hi p".split(),
    )
    order = t.p.fillna(1).sort_values().index
    t.loc[order, "holm"] = np.minimum(
        1,
        np.maximum.accumulate(
            t.p.fillna(1).loc[order].values * np.arange(len(t), 0, -1)
        ),
    )
    t.loc[t.p.isna(), "holm"] = np.nan
    t.to_csv(out / "paired.csv", index=False)
    print(
        t[t.control.isin(["fallback", "mask", "otsu"])].round(5).to_string(index=False)
    )


def native(src):
    sys.path.insert(0, str(src))
    try:
        mod = importlib.import_module("metrics")
    except ImportError:
        sys.path.insert(0, str(src.parent))
        mod = importlib.import_module("src.metrics")
    require(
        Path(mod.__file__).resolve() == (src / "metrics.py").resolve(),
        "Wrong metrics module",
    )
    return mod.section_scores


def inputs(root, run, records):
    counts = pd.read_csv(run / "maps.csv").set_index(
        ["map", "method"], verify_integrity=True
    )
    require(
        len(records) == len(set(r["id"] for r in records)) == 34 and len(counts) == 102,
        "Map count",
    )
    for r in records:
        uid = r["id"]
        b = (root / "Ti6Al4V/Surfaces/sur" / (uid + ".sur")).read_bytes()
        require(
            hashlib.sha256(b).hexdigest() == r["source_sha"]
            and b.startswith(b"DIGITAL SURF"),
            uid + " source hash",
        )
        bits, lo, hi, w, h, n, dx, dy, dz = struct.unpack_from("<hiiiii3f", b, 98)
        require(
            bits == 32
            and w * h == n
            and [h, w] == r["shape"]
            and np.allclose([dx, dy], [r["dx"], r["dy"]]),
            uid + " header",
        )
        z = np.frombuffer(b[-4 * n :], "<i4").reshape(h, w).astype(float)
        valid = (z >= lo) & (z <= hi)
        z[~valid] = np.nan
        z = (z - np.nanmedian(z)) * dz
        masks = {}
        for m in NEW:
            a = np.asarray(Image.open(run / uid / (m + ".png")))
            require(
                np.isin(a, [0, 1, 255]).all() and np.array_equal(a != 255, valid),
                uid + " " + m + " invalid pixels",
            )
            masks[m] = a == 1
            q = counts.loc[(uid, m)]
            require(
                q.foreground == masks[m].sum()
                and q.missing == (~valid).sum() == r["missing"],
                uid + " counts",
            )
        with np.load(run / uid / "directions.npz") as npz:
            require(
                np.array_equal((npz["V"] == 1) | (npz["H"] == 1), masks["seg2_dp"]),
                uid + " direction union",
            )
        yield r, z, valid, masks


def link(root, d, out):
    f = root / "ReliefForge_5_0"
    if not (f / "DATA/audit.csv").is_file() or not (f / "STATS/all_runs.csv").is_file():
        print("RF5 skipped: audit.csv or all_runs.csv unavailable")
        return
    a = pd.read_csv(f / "DATA/audit.csv", dtype=str)
    a = a[a.id.isin(d.id) & a.key.notna()].copy()
    a.to_csv(out / "rf5_id_candidates.csv", index=False)
    if a.empty:
        print("RF5: no exact id matches. No approximate join.")
        return
    a = a[
        a.id.str.rsplit("_", n=1).str[0].eq(a.map_id)
        & a.specimen.eq(a.id.str.split("_").str[0])
    ]
    require(not a.key.duplicated().any(), "Nonunique RF5 audit key")
    b = pd.read_csv(
        f / "STATS/all_runs.csv",
        dtype=str,
        usecols=[
            "key",
            "profile_id",
            "specimen",
            "method",
            "k",
            "stage",
            "mae_um",
            "geometry_error",
        ],
    )
    b = b.merge(
        a[["key", "id", "part", "specimen"]],
        on=["key", "specimen"],
        validate="many_to_one",
    )
    b = b[b.profile_id.eq(b.id)].rename(columns={"method": "fit_method"})
    joined = d[d.method.eq("seg2_dp")].merge(b, on="id")
    joined.to_csv(out / "rf5_associations.csv", index=False)
    print(
        "RF5 linked unique IDs:",
        joined.id.nunique(),
        " | archived fits only, no causal or coordinate equivalence assumed",
    )
