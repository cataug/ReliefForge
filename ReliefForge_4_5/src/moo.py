"""Finite multi-objective selection within one observed source profile.

The selector is intentionally independent of experiment tables, other halves,
families and annotations. Arrays enter in physical coordinates in micrometres.
"""

import core as g
import measure as m
import joint as j
import numpy as np
from itertools import combinations
from functools import lru_cache
from scipy.interpolate import BSpline
from scipy.optimize import nnls
from math import comb

GEOMETRY = ("base", "mid", "joint")
BASES = ("ber3", "ber5", "ber7", "spl3", "spl5", "spl7")
PENALTIES = (0.0, 0.3, 3.0)
KEYS = ("F", "G", "S")
FULL = (0, 1, 2)
RULES = {
    "moo": FULL,
    "shape_only": (0,),
    "geometry_only": (1,),
    "stability_only": (2,),
    "no_shape": (1, 2),
    "no_geometry": (0, 2),
    "no_stability": (0, 1),
    "equal_sum": FULL,
    "fixed_bern5": FULL,
    "fixed_spl5": FULL,
    "base_geometry": FULL,
    "joint_geometry": FULL,
    "unpenalised": FULL,
}
FIXED = {"bern5_pen3": ("base", "ber5", 3.0), "spl5_pen3": ("base", "spl5", 3.0)}
EXTRA = [*RULES, *FIXED]
PARAMS = [(mode, b, lam) for mode in GEOMETRY for b in BASES for lam in PENALTIES]
FALLBACK = ("base", "ber5", 0.0)
CODES = [f"{mode}_{b}_{lam:g}" for mode, b, lam in PARAMS]
LIMIT = 0.01
# Six blocks; choose one of two complementary 3+3 subsets by keeping block 0.
SPLITS = [(0, *rest) for rest in combinations(range(1, 6), 2)]
MASKS = {
    rule: np.array(
        [
            {
                "fixed_bern5": b == "ber5",
                "fixed_spl5": b == "spl5",
                "base_geometry": mode == "base",
                "joint_geometry": mode == "joint",
                "unpenalised": lam == 0,
            }.get(rule, True)
            for mode, b, lam in PARAMS
        ]
    )
    for rule in RULES
}


@lru_cache(None)
def basis(name):
    n = int(name[-1])
    if name.startswith("ber"):
        u = m.U
        B = np.stack(
            [comb(n + 1, k) * u**k * (1 - u) ** (n + 1 - k) for k in range(1, n + 1)], axis=1
        )
    else:
        knots = np.r_[[-1.0] * 4, np.linspace(-1.0, 1.0, n)[1:-1], [1.0] * 4]
        B = BSpline(knots, np.eye(n + 2)[:, 1:-1], 3)(g.T)
    g.require(B.shape == (101, n) and np.min(B) >= 0 and not B[[0, -1]].any(), "Invalid basis")
    return B


@lru_cache(None)
def system(b, lam):
    B = basis(b)
    D = np.diff(B[::10], n=2, axis=0)
    A = np.vstack([B, np.sqrt(lam * 101 / 9) * D])
    return A, A.T @ A


def fit_many(y, b, lam):
    B = basis(b)
    mat = system(b, lam)[1]
    coef, _ = j.nnquad(np.broadcast_to(mat, (len(y), *mat.shape)), y @ B)
    return coef, coef @ B.T


def canonical(curves):
    H = g.B.T @ g.B
    return j.nnquad(np.broadcast_to(H, (len(curves), 5, 5)), curves @ g.B)[0]


def nondominated(y):
    # Rows are minimised. Ties remain on the same front.
    x = y[:, None, :]
    return ~np.any(np.all(x <= y[None, :, :], axis=2) & np.any(x < y[None, :, :], axis=2), axis=0)


def hypervolume(y):
    """Exact volume of the union of boxes [f/(0.1+f), 1]^3 by slicing."""
    if len(y) == 0:
        return 0.0
    z = y / (0.1 + y)
    z = z[nondominated(z)]
    X = np.unique(np.r_[z[:, 0], 1.0])
    ans = 0.0
    for left, right in zip(X, X[1:]):
        w = z[z[:, 0] <= left, 1:]
        w = w[np.argsort(w[:, 0])]
        area = np.diff(np.r_[w[:, 0], 1.0]) @ (1.0 - np.minimum.accumulate(w[:, 1]))
        ans += (right - left) * area
    return float(ans)


def choose(f, allowed):
    decisions = {}
    fallback = {}
    front = np.zeros(len(PARAMS), bool)
    regret = np.full(len(PARAMS), np.nan)
    for rule, cols in RULES.items():
        ids = np.flatnonzero(allowed & MASKS[rule])
        if not len(ids):
            default = (
                "joint" if rule == "joint_geometry" else "base",
                "spl5" if rule == "fixed_spl5" else "ber5",
                0.0,
            )
            decisions[rule] = PARAMS.index(default)
            fallback[rule] = 1
            continue
        v = f[ids][:, cols]
        ideal = v.min(0)
        r = (v - ideal) / (ideal + LIMIT)
        score = r.sum(1) if rule == "equal_sum" else r.max(1) + 0.01 * r.sum(1)
        if rule == "moo":
            efficient = nondominated(v)
            front[ids[efficient]] = True
            regret[ids] = score
            score[~efficient] = np.inf
        pick = int(ids[np.argmin(score)])
        decisions[rule] = pick
        fallback[rule] = 0
    for name, q in FIXED.items():
        decisions[name] = PARAMS.index(q)
        fallback[name] = 0
    return decisions, fallback, front, regret


def inner_sets(n):
    blocks = np.array_split(np.arange(n), 6)
    for take in SPLITS:
        train = np.concatenate([blocks[b] for b in take])
        test = np.concatenate([blocks[b] for b in range(6) if b not in take])
        yield train, test


def parameters(v):
    return np.array([v[k] for k in ("left_um", "right_um", "ref_intercept_um", "ref_slope")])


def trace(x, z, par):
    l, r, a, b = par
    depth = j.smooth_depth(x, z, dict(ref_intercept_um=a, ref_slope=b))
    y = g.normprofile(x, depth, l, r)
    y[[0, -1]] = 0.0
    return y


def design(x, z, o, adapt):
    a = parameters(o)
    b = parameters(adapt)
    p = np.stack([a, (a + b) * 0.5, b])
    curves = np.stack([o["curve"], trace(x, z, p[1]), trace(x, z, p[2])])
    return p, curves


def internal(x, p, h):
    obs = []
    accepted = []
    for i, parts in enumerate(inner_sets(len(p))):
        pair = []
        for idx in parts:
            z = m.median(p[idx])[0]
            o = m.vary(x, z, 88, 0)
            if not m.ok(o):
                break
            pair.append((z, o))
        if len(pair) == 2:
            accepted.append(i)
            for z, o in pair:
                obs.append((z, o, j.fit(x, z, h, o)["joint"]))
    return obs, accepted


def project(p, curves):
    """Linear interpolation of all curves on the common physical grid."""
    left = p[..., 0, None]
    width = p[..., 1, None] - left
    t = (m.X - left) / width * 100
    lower = np.clip(t.astype(int), 0, 99)
    w = t - lower
    y0 = np.take_along_axis(curves, lower, axis=2)
    y1 = np.take_along_axis(curves, lower + 1, axis=2)
    return np.where((t < 0) | (t > 100), 0.0, (1 - w) * y0 + w * y1)


def record(row, cfg, k, c, y, par, co):
    l, r, a, b = par
    return j.prediction(
        l,
        r,
        a,
        b,
        y,
        co,
        native=c,
        configuration=CODES[k],
        basis=cfg[1],
        geometry=cfg[0],
        penalty=cfg[2],
        **row,
    )


def score(prof):
    """Construct all fits on the source and paired inner train/test groups."""
    par = np.stack([t[0] for t in prof])
    Y = np.stack([t[1] for t in prof])
    n = len(Y)
    g.require(n % 2 == 1, "Unpaired internal split")
    # Use one batched convex solve per basis and penalty.
    native = []
    curves = []
    for b in BASES:
        for lam in PENALTIES:
            c, y = fit_many(Y.reshape(-1, 101), b, lam)
            native.append(c.reshape(n, 3, -1)[0])
            curves.append(y.reshape(n, 3, 101))
    y = np.stack(curves, axis=2).reshape(n, len(PARAMS), 101)
    geo = np.repeat(par, len(BASES) * len(PENALTIES), axis=1)
    common = canonical(y.reshape(-1, 101)).reshape(n, len(PARAMS), 5)
    native = [native[k][i] for i in range(3) for k in range(18)]
    height = y.max(-1)
    width = geo[:, :, 1] - geo[:, :, 0]
    area = width * y.sum(-1) / 100
    origH = Y[0, 0].max()
    origA = Y[0, 0].sum() / 100 * width[0, 0]
    ratioH = height[0] / origH
    ratioA = area[0] / origA
    guard = (ratioH >= 0.60) & (ratioH <= 1.40) & (ratioA >= 0.60) & (ratioA <= 1.40)
    v = np.full((len(PARAMS), 3), np.nan)
    if n >= 5:
        idx = np.arange(1, n)
        other = ((idx - 1) ^ 1) + 1
        H = np.maximum(0.1, Y[other, 0].max(-1))[:, None]
        W = width[other, 0, None]
        A = Y[other, 0].sum(-1, keepdims=True) * W / 100
        dif = abs(geo[idx] - geo[other, 0, None, :])
        edge = (dif[:, :, 0] + dif[:, :, 1]) * 0.5
        pred = project(geo[idx], y[idx])
        target = project(par[other, 0:1], Y[other, 0:1])
        F = np.mean(abs(pred - target), axis=-1) / H
        G = (
            (edge + abs(width[idx] - W)) / W
            + (dif[:, :, 2] + abs(height[idx] - Y[other, 0, None, :].max(-1))) / H
            + abs(area[idx] - A) / (W * H)
        ) / 5.0
        depth = np.maximum(0.1, (Y[idx, 0].max(-1) + Y[other, 0].max(-1)) * 0.5)[:, None]
        S = np.mean(abs(common[idx] - common[other]), axis=2) / depth
        v = np.stack([F.mean(0), G.mean(0), S.mean(0)], axis=1)
        g.require(np.isfinite(v).all() and (v >= 0).all(), "Nonfinite inner objective")
        # Ignore roundoff in ties between equivalent parameterisations.
        v = np.round(v, 12)
    return v, guard, ratioH, ratioA, geo[0], native, y[0], common[0]


def solve(x, p, h, z, o, joint, sid, part):
    inside, accepted = internal(x, p, h)
    designs = [design(x, z, o, joint)] + [design(x, q, r, s) for q, r, s in inside]
    v, guard, rh, ra, geo, co, y, c5 = score(designs)
    allowed = guard & (len(accepted) >= 2)
    picks, back, front, cost = choose(v, allowed)
    k = picks["moo"]
    active = v[front]
    hv = hypervolume(active)
    hvb = hypervolume(v[allowed & MASKS["fixed_bern5"]])
    hvs = hypervolume(v[allowed & MASKS["fixed_spl5"]])
    g.require(hv + 1.0e-10 >= max(hvb, hvs), "Hypervolume is inconsistent")
    g.require(back["moo"] or front[k], "Dominated selection")
    meta = dict(id=sid, part=part)
    detail = dict(
        cv_splits=len(accepted),
        fallback=back["moo"],
        front_size=int(front.sum()),
        n_valid_configs=int(allowed.sum()),
        hypervolume=hv,
        HV_bern5=hvb,
        HV_spl5=hvs,
        cv_used=accepted,
        **dict(zip(KEYS, v[k])),
    )
    for f, span in zip(KEYS, np.ptp(active, axis=0) if len(active) else [None] * 3):
        detail["range_" + f] = span
    sels = {}
    for rule, i in picks.items():
        extra = dict(reserve=back[rule])
        if rule == "moo":
            step = [0, 0.5, 1][i // 18]
            extra.update(
                detail,
                left_shift=joint["left_shift"] * step,
                right_shift=joint["right_shift"] * step,
                grid_n=joint["grid_n"],
                edge_limit=int(joint["edge_limit"] and step > 0),
                datum_shift_um=joint["datum_shift_um"] * step,
            )
        pred = record(extra, PARAMS[i], i, co[i], y[i], geo[i], c5[i])
        g.require(np.isfinite(y[i]).all() and np.min(y[i]) >= 0, "Nonphysical depth")
        sels[rule] = pred
    grid = []
    for i, (mode, b, lam) in enumerate(PARAMS):
        l, r, a, b0 = geo[i]
        grid.append(
            dict(
                meta,
                configuration=CODES[i],
                basis=b,
                geometry=mode,
                penalty=lam,
                **dict(zip(KEYS, v[i])),
                front=int(front[i]),
                eligible=int(allowed[i]),
                retained=int(guard[i]),
                selected=int(i == k),
                cost=cost[i],
                height_ratio=rh[i],
                area_ratio=ra[i],
                native=co[i],
                left_um=l,
                right_um=r,
                ref_intercept_um=a,
                ref_slope=b0,
                **dict(zip(g.C_KEYS, c5[i])),
            )
        )
    return sels, grid, PARAMS[k]


def refit_selected(x, allz, base, joint, config):
    """Conditional resampling. The selection rule is rerun only for genuinely separate halves."""
    mode, b, lam = config
    out = np.full_like(joint, np.nan)
    native = np.full((len(out), int(b[-1])), np.nan)
    w = GEOMETRY.index(mode) * 0.5
    ok = np.isfinite(base).all(1) & np.isfinite(joint).all(1)
    ii = np.flatnonzero(ok)
    if not len(ii):
        return out, native
    cols = [0, 1, 3, 4]
    par = (1 - w) * base[ii][:, cols] + w * joint[ii][:, cols]
    y = np.stack([trace(x, allz[t], q) for t, q in zip(ii, par)])
    weights, curves = fit_many(y, b, lam)
    common = canonical(curves)
    width = par[:, 1] - par[:, 0]
    depth = curves.max(1)
    ans = np.column_stack(
        [par[:, :2], width, par[:, 2:], depth, curves.sum(1) * width / 100, common]
    )
    out[ii[depth > 1e-10]] = ans[depth > 1e-10]
    native[ii[depth > 1e-10]] = weights[depth > 1e-10]
    return out, native


def restore(q):
    y = basis(q["basis"]) @ np.array(q["native"])
    return j.prediction(*parameters(q), y, [q[k] for k in g.C_KEYS])


def selftest():
    rng = np.random.default_rng(451218)
    y = np.abs(rng.normal(size=(13, 101)))
    y[0] = 0
    y[1, 10:95] = 0
    y[2] = np.exp(-1000 * (g.T - 0.6) ** 2)
    mx = 0.0
    for b in BASES:
        for lam in PENALTIES:
            arr = fit_many(y, b, lam)[0]
            joint = system(b, lam)[0]
            ref = np.array([nnls(joint, np.r_[r, np.zeros(9)])[0] for r in y])
            mx = max(mx, float(abs(ref - arr).max()))
    g.require(mx < 1e-7, "Basis NNLS failure")
    g.require(
        np.allclose(basis("ber5"), m.BERN) and np.allclose(basis("spl5"), g.B), "Basis identity"
    )
    for n in (23, 24, 29, 60):
        seen = set()
        for a, b in inner_sets(n):
            g.require(len(a) + len(b) == n and set(a).isdisjoint(b) and 0 in a, "Inner leakage")
            seen.add(tuple(a))
        g.require(len(seen) == 10, "Split count")
    q = np.array([[0.1, 0.1, 0.1], [0.3, 0.1, 0.1], [0.1, 0.1, 0.1], [0.3, 0.1, 0.02]])
    # Union of .5^3 and a .25 * .5 * (5/6-.5) extension.
    g.require(
        nondominated(q).tolist() == [True, False, True, True]
        and abs(hypervolume(q) - (0.125 + 0.25 * 0.5 / 3)) < 1e-12,
        "Front or HV test",
    )
    u = np.array([np.linspace(0.1, 2.0, 54), np.linspace(2.0, 0.1, 54), np.ones(54)]).T
    choices, back, mask, _ = choose(u, np.ones(54, dtype=bool))
    g.require(
        mask.all()
        and choices["shape_only"] == 0
        and choices["geometry_only"] == 53
        and choices["moo"] in [26, 27]
        and not back["moo"],
        "Conflict test",
    )
    g.require(choose(u, np.zeros(54, dtype=bool))[0]["moo"] == PARAMS.index(FALLBACK), "Fallback")
    return dict(
        status="PASS",
        basis_nnls=13 * 18,
        max_nnls_error=mx,
        splits_checked=40,
        analytic_volume=hypervolume(q),
        pareto_conflict=True,
    )
