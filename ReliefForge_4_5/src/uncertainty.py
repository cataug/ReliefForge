"""Joint block refits. Keep failed selections distinct from zero amplitudes."""

import core as g
import moo
import measure as m
import joint as j
import numpy as np
import hashlib
from collections import Counter

SEED = 441218
REPS = 128
MODELS = ("joint", "bs5_positive", "conditional")


def stream(sid, part):
    return int.from_bytes(hashlib.sha256(f"{SEED}/{sid}/{part}".encode()).digest()[:8], "big")


def indices(n, B, seed):
    block = int(np.ceil(np.sqrt(n)))
    starts = np.random.default_rng(seed).integers(0, n, size=(B, int(np.ceil(n / block))))
    return ((starts[:, :, None] + np.arange(block)) % n).reshape(B, -1)[:, :n], block


def refit(x, p, h, sid, part, base, B=REPS, config=None):
    seed = stream(sid, part)
    idx, block = indices(len(p), B, seed)
    counts = Counter()
    arr = {k: np.full((B, len(j.FIELDS)), np.nan) for k in MODELS}
    all_z = np.empty((B, len(x)))
    # Recompute the column median and the support mask for every resample.
    for start in range(0, B, 32):
        mtx = p[idx[start : start + 32]]
        z = g.nanmed(mtx, axis=1)
        z[np.mean(np.isfinite(mtx), axis=1) < 0.5] = np.nan
        for b, v in enumerate(z, start):
            all_z[b] = v
            inner = (x >= base["left_um"] - 4) & (x <= base["right_um"] + 4)
            if np.isfinite(v[inner]).all():
                arr["conditional"][b] = j.vector(j.conditional(v, x, base))
            o = m.vary(x, v, 88, 0)
            counts[o["reason"]] += 1
            if not m.ok(o):
                continue
            co = np.array([o[k] for k in g.C_KEYS])
            arr["bs5_positive"][b] = j.vector(j.fromref(o, g.B @ co, co))
            cand = j.fit(x, v, h, o)["joint"]
            if cand["depth_um"] > 1e-10:
                arr["joint"][b] = j.vector(cand)
            else:
                counts["zero_joint"] += 1
    if config is not None:
        arr["moo"], arr["moo_native"] = moo.refit_selected(
            x, all_z, arr["bs5_positive"], arr["joint"], config
        )
    return arr, dict(
        id=sid,
        part=part,
        block=block,
        n_rows=len(p),
        reps=B,
        seed=str(seed),
        diagnostics=dict(counts),
    )


def summarise(arr, info):
    reps = info["reps"]
    ci = []
    representative = {}
    for key, mat in arr.items():
        if key == "moo_native":
            continue
        valid = np.isfinite(mat).all(1)
        values = mat[valid]
        n = len(values)
        rec = dict(
            id=info["id"],
            part=info["part"],
            method=key,
            n_valid=n,
            draws=reps,
            success=n / reps,
            usable=int(n >= 20),
            weak=int(n < 0.8 * reps),
        )
        if n >= 20:
            qs = np.quantile(values, [0.05, 0.5, 0.95], axis=0)
            for i, k in enumerate(j.FIELDS):
                for h, v in zip(["lo", "median", "hi"], qs[:, i]):
                    rec[h + "_" + k] = v
                rec["sd_" + k] = np.std(values[:, i], ddof=1)
            if key in ("joint", "bs5_positive"):
                pred = j.evaluate_median(values)
                pred["draw_index"] = int(np.flatnonzero(valid)[pred.pop("representative_index")])
                representative[key + "_rep"] = pred
        ci.append(rec)
    return ci, representative
