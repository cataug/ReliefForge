"""Finite-support joint variable projection for Ti6Al4V, dimensions in micrometres."""

import core as g
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import nnls
import measure as m

KNOTS = [-1.0] * 4 + [-0.5, 0.0, 0.5] + [1.0] * 4
SPL = BSpline(KNOTS, np.eye(7)[:, 1:6], 3)
MOVE = np.array([(l, r) for l in range(-2, 3) for r in range(-2, 3)])
RIDGE = 1.0e-8
JOINT = ["fixed_both", "fixed_edges", "fixed_line", "joint"]
FIELDS = [
    "left_um",
    "right_um",
    "width_um",
    "ref_intercept_um",
    "ref_slope",
    "depth_um",
    "area_um2",
] + g.C_KEYS


def matvec(A, x):
    return (A @ x[..., None])[..., 0]


def nnquad(G, q):
    """Solve min c'Gc−2q'c, c>=0 in batches. Verify KKT. Fall back to Cholesky NNLS if necessary."""
    active = np.ones(q.shape, bool)
    remain = np.arange(len(q))
    c = np.zeros_like(q)
    tol = 1e-9 * (1 + np.max(np.abs(q), axis=1))
    I = np.eye(q.shape[1])
    for it in range(8):
        if not len(remain):
            break
        i = remain
        f = active[i]
        A = G[i] * f[:, :, None] * f[:, None, :] + (~f)[:, :, None] * I
        y = np.linalg.solve(A, (q[i] * f)[..., None])[..., 0]
        c[i] = np.maximum(y, 0.0)
        grad = matvec(G[i], c[i]) - q[i]
        neg = f & (y < 0.0)
        add = (~f) & (grad < -tol[i, None])
        active[i] = (f & ~neg) | add
        remain = i[(neg | add).any(1)]
    for i in remain:
        L = np.linalg.cholesky(G[i])
        c[i] = nnls(L.T, np.linalg.solve(L, q[i]))[0]
    grad = matvec(G, c) - q
    residual = np.maximum(np.maximum(-grad, 0), abs(grad) * (c > 1e-9)).max(axis=1)
    g.require((residual <= tol * 10).all() and (c >= 0).all(), "NNLS KKT failure")
    return c, residual


def prediction(L, R, a, b, curve, coef=None, **diag):
    curve = np.asarray(curve, float)
    if coef is None:
        coef = g.fit5(curve)
    d = dict(
        left_um=L,
        right_um=R,
        width_um=R - L,
        ref_intercept_um=a,
        ref_slope=b,
        depth_um=curve.max(),
        area_um2=g.integral(curve, g.T) * (R - L) * 0.5,
        curve=curve,
        **dict(zip(g.C_KEYS, coef)),
        **diag,
    )
    g.require(R > L and np.all(np.isfinite(curve)) and np.isfinite(a + b), "Bad prediction")
    return d


def fromref(o, y, co=None, **kw):
    return prediction(
        o["left_um"], o["right_um"], o["ref_intercept_um"], o["ref_slope"], y, co, **kw
    )


def smooth_depth(x, z, o):
    d = o["ref_intercept_um"] + o["ref_slope"] * x - z
    return g.smooth(
        g.fill(np.where(abs(d) < 1e-10, 0.0, d)),
        1.8 / np.median(np.diff(x)),
        mode="nearest",
        truncate=2.5,
    )


def design(x, z, h, o):
    L0, R0 = o["left_um"], o["right_um"]
    a, b = o["ref_intercept_um"], o["ref_slope"]
    tau = max(0.10, o["noise_um"], 0.02 * o["depth_um"])
    start, stop = L0 - 2 * h, R0 + 2 * h
    u = np.linspace(start, stop, 81)
    y = np.interp(u, x, smooth_depth(x, z, o))
    # Position-invariant fitting window. Limit the effect of high molten rims and external troughs.
    inside = np.minimum(u - L0, R0 - u)
    taper = np.clip(1 + inside / (2 * h), 0.05, 1)
    w = (stop - start) / (h * len(u)) * taper / (1 + (np.minimum(y, 0) / (2 * tau)) ** 2)
    M = np.column_stack([np.ones_like(u), u / 100])
    far = (np.abs(x) >= 88) & np.isfinite(z)
    P = np.column_stack([np.ones(far.sum()), x[far] / 100])
    outer = a + b * x[far] - z[far]
    wfar = 1 / (1 + (outer / (2 * tau)) ** 2)
    # Residual Bc - M delta - y; the two nuisance variables have no sign constraint.
    D = M.T @ (w[:, None] * M) + P.T @ (wfar[:, None] * P) + np.eye(2)
    d = -M.T @ (w * y) - P.T @ (wfar * outer)
    L, R = (np.asarray([L0, R0]) + MOVE * h).T
    feasible = (
        (L >= -87)
        & (R <= 87)
        & (R - L >= 9)
        & (L <= 10)
        & (R >= -10)
        & (L <= o["minimum_x_um"])
        & (R >= o["minimum_x_um"])
    )
    # Never extend a candidate through unobserved values.
    if not np.all(np.isfinite(z)):
        bad = x[~np.isfinite(z)]
        feasible &= ~((bad[None, :] >= L[:, None]) & (bad[None, :] <= R[:, None])).any(1)
    L, R, moves = L[feasible], R[feasible], MOVE[feasible]
    center = np.flatnonzero((moves == 0).all(1))
    g.require(len(center) == 1, "Original support missing")
    t = 2 * (u[None, :] - L[:, None]) / (R - L)[:, None] - 1
    B = SPL(np.clip(t, -1, 1))
    Bt = B.swapaxes(1, 2)
    G = Bt @ (w[None, :, None] * B) + RIDGE * np.eye(5)
    q = Bt @ (w * y)
    C = -(Bt @ (w[:, None] * M))
    penalty = tau**2 * np.sum(moves**2, 1)
    const = w @ (y**2) + wfar @ (outer**2)
    return (L, R, G, q, C, D, d, penalty, const, int(center[0]), moves)


def fit(x, z, h, o, ablations=False):
    L, R, G, q, C, D, d, penalty, const, center, moves = design(x, z, h, o)
    result = {}
    for fixed in [False, True] if ablations else [False]:
        if not fixed:
            inv = np.linalg.inv(D)
            H = G - (C @ inv) @ C.swapaxes(1, 2)
            v = q - C @ (inv @ d)
            offset = const - d @ (inv @ d)
        else:
            H, v, offset = G, q, const
        c, err = nnquad(H, v)
        score = offset + penalty + np.sum((matvec(H, c) - 2 * v) * c, 1)
        j = int(np.argmin(score))

        def pack(i):
            delta = np.zeros(2) if fixed else inv @ (d - C[i].T @ c[i])
            return prediction(
                L[i],
                R[i],
                o["ref_intercept_um"] + delta[0],
                o["ref_slope"] + delta[1] / 100,
                g.B @ c[i],
                c[i],
                objective=score[i],
                grid_n=len(L),
                left_shift=int(moves[i, 0]),
                right_shift=int(moves[i, 1]),
                max_kkt=float(err.max()),
                edge_limit=int(max(abs(moves[i])) == 2),
                datum_shift_um=delta[0],
            )

        result["fixed_line" if fixed else "joint"] = pack(j)
        if ablations:
            result["fixed_both" if fixed else "fixed_edges"] = pack(center)
            g.require(score[j] <= score[center] + 1e-8, "grid mismatch")
    if ablations:
        for alt in JOINT[:-1]:
            g.require(
                result["joint"]["objective"] <= result[alt]["objective"] + 1e-6, "nested objective"
            )
    return result


def conditional(z, x, pred):
    y = g.normprofile(x, smooth_depth(x, z, pred), pred["left_um"], pred["right_um"])
    y[[0, -1]] = 0.0
    co = g.fit5(y)
    return fromref(pred, g.B @ co, co)


def vector(p):
    return np.array([p[k] for k in FIELDS], float)


def unpack(t):
    return prediction(t[0], t[1], t[3], t[4], g.B @ t[-5:], t[-5:])


def evaluate_median(draws):
    # A representative refit, not a combination of incompatible marginal quantiles.
    curves = draws[:, -5:] @ g.B.T
    projected = np.array(
        [
            np.interp(m.X, r[0] + m.U * (r[1] - r[0]), y, left=0, right=0)
            for r, y in zip(draws, curves)
        ]
    )
    j = int(np.argmin(np.mean(abs(projected - np.median(projected, axis=0)), 1)))
    v = unpack(draws[j])
    v["representative_index"] = j
    return v
