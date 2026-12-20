"""Fixed study cohorts. Machine outputs are computed before human comparison."""

import core as g
import math, hashlib
import numpy as np
from scipy.optimize import nnls

BASE = (88, 0)
SCENARIOS = [BASE] + [(b, k) for b in (80, 88, 96) for k in (-2, 0, 2) if (b, k) != BASE]
T = g.T
U = (1 + T) * 0.5
X = np.linspace(-87.0, 87.0, 349)
BERN = np.stack([math.comb(6, k) * U**k * (1 - U) ** (6 - k) for k in range(1, 6)], axis=1)
POLY = np.polynomial.polynomial.polyvander(T, 4)
GEO = ["left_um", "right_um", "width_um", "depth_um", "area_um2", *g.C_KEYS]


def digest(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def patch_for(r, z, h):
    arr = z if r["axis"] == "V" else z.T
    step, along = h["dx_um"], h["dy_um"]
    if r["axis"] == "H":
        step, along = along, step
    ii = np.arange(arr.shape[0])
    jj = np.arange(arr.shape[1])
    ii = ii[(ii * along >= r["start_um"]) & (ii * along <= r["stop_um"])]
    x = (jj - int(round(r["axis_um"] / step))) * step
    jj = jj[np.abs(x) <= 128]
    context = arr[np.ix_(ii, jj)]
    selected = ii[ii % 4 != 0]
    cols = jj[jj % 4 != 0]
    g.require(len(selected) == r["n_transects"] and len(selected) >= 4, r["id"] + " support")
    patch = arr[np.ix_(selected, cols)]
    return (
        x[cols],
        patch,
        step,
        selected,
        context,
        (x[jj[0]] - step / 2, x[jj[-1]] + step / 2, len(ii) * along),
    )


def median(patch):
    support = np.isfinite(patch).mean(0)
    v = g.nanmed(patch)
    v[support < 0.5] = np.nan
    return v, support


def vary(x, z, band, delta, mode="v42"):
    # Operate on a fixed set of raw pixels. Convert locations back to the original axis.
    u = x - delta
    res = dict(reason="missing_shoulders")
    ref = g.reference(u, z, band)
    if ref is None:
        return res
    plane, sigma = ref
    d = plane - z
    res.update(
        noise_um=sigma,
        ref_intercept_um=float(np.interp(0, x, plane)),
        ref_slope=(plane[-1] - plane[0]) / (x[-1] - x[0]),
    )
    if not np.isfinite(d[abs(u) <= 40]).all():
        return dict(res, reason="central_dropout")
    mg, reason = g.measure(u, g.fill(d), sigma, filtered=filter43(x, d, mode))
    if mg is None:
        return dict(res, reason=reason)
    geom, y = mg
    inside = (u >= geom["left_um"] - 4) & (u <= geom["right_um"] + 4)
    if not np.isfinite(d[inside]).all():
        return dict(res, reason="missing_inside")
    for k in ["left_um", "right_um", "minimum_x_um", "centre_um"]:
        geom[k] += delta
    return dict(res, **geom, reason="ok", curve=y)


def assert_same(new, old, key):
    g.require(new["reason"] == old["reason"], key + " status differs")
    if new["reason"] == "ok":
        for k in GEO:
            g.require(np.isclose(new[k], float(old[k]), rtol=1.0e-7, atol=1.0e-7), key + " " + k)


def grid(o):
    return o["left_um"] + U * o["width_um"]


def project(o, x, y=None):
    return np.interp(x, grid(o), o["curve"] if y is None else y, left=0, right=0)


def compact(o):
    return {k: v for k, v in o.items() if k != "curve"}


def accepted(vs):
    return [v for v in vs.values() if v["reason"] == "ok"]


def risk(vs, meta):
    valid = accepted(vs)
    base = vs[BASE]
    r = dict(
        meta, reason=base["reason"], admitted=len(valid), changed=int(0 < len(valid) < len(vs))
    )
    if len(valid) >= 2:
        for k in GEO:
            r["range_" + k] = np.ptp([v[k] for v in valid])
        vals = np.array([[v[k] for k in g.C_KEYS] for v in valid])
        r["max_pair_cmae_um"] = abs(vals[:, None, :] - vals[None, :, :]).mean(-1).max()
        if base["reason"] == "ok":
            r["max_pair_cmae_over_depth"] = r["max_pair_cmae_um"] / base["depth_um"]
            r["range_width_over_base"] = r["range_width_um"] / base["width_um"]
    return r


MODES = ("v42", "physical", "unsmoothed")
METHODS = ("bs5", "poly4", "bern6", "trace", "zero")


def filter43(x, d, mode):
    if mode == "v42":
        return None
    # Share the original round-off floor before zero crossings.
    d = np.where(np.abs(d) < 1e-10, 0.0, d)
    if mode == "unsmoothed":
        return g.fill(d)
    g.require(mode == "physical", "unknown filter")
    # Constant-preserving quadrature on the actual abscissae, including gaps in the scout grid.
    delta = x[:, None] - x[None, :]
    w = np.exp(-0.5 * (delta / 1.8) ** 2) * np.gradient(x)[None, :]
    w[abs(delta) > 4.5] = 0
    good = np.isfinite(d)
    w[:, ~good] = 0.0
    num = w @ np.where(good, d, 0.0)
    return np.divide(num, w.sum(1), out=g.fill(d), where=w.sum(1) > 0)


def ok(o):
    return o["reason"] == "ok"


def iou(a, b):
    if not (ok(a) and ok(b)):
        return None
    l, r = a["left_um"], a["right_um"]
    L, R = b["left_um"], b["right_um"]
    return float(max(0, min(r, R) - max(l, L)) / (max(r, R) - min(l, L)))


def bases(y):
    c = g.fit5(y)
    a = np.linalg.lstsq(POLY, y, rcond=None)[0]
    b = nnls(BERN, y)[0]
    return dict(
        bs5=(g.B @ c, c),
        poly4=(POLY @ a, a),
        bern6=(BERN @ b, b),
        trace=(y, None),
        zero=(np.zeros_like(y), None),
    )


def grade(s, t=0.5):
    if s["reason"] != "ok":
        return "UNRESOLVED"
    return (
        "STABLE"
        if all(
            s[k] is not None and s[k] >= t for k in ["support_iou", "halves_iou", "physical_iou"]
        )
        else "REVIEW"
    )
