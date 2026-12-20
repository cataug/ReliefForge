"""Matched controls. Legacy loops transcribed unchanged for regression against 4.1 and 4.2."""

import core as g
import moo
import numpy as np
from core import B, T, fit5, integral, require, nnls
from scipy.optimize import minimize, least_squares
from measure import BASE, BERN, POLY, project, grid, ok, bases
from joint import fromref

METHODS = [
    "zero",
    "trace101",
    "poly4",
    "bern6_free",
    "bern6_positive",
    "bs5_free",
    "bs5_positive",
    "bs5_area",
    "bs5_robust",
    "bs5_robust_area",
]
PRIMARY = METHODS[-1]
EXTRA = ["quadratic", "bs5_exact_area", "supergauss"]
FILTERS = ["physical", "unsmoothed"]
LEGACY = METHODS + EXTRA
REFITS = [mode + "_" + k for mode in FILTERS for k in ["bs5", "poly4", "bern6", "trace", "zero"]]
NEW = ["fixed_both", "fixed_edges", "fixed_line", "joint", "joint_rep", "bs5_positive_rep"]
OLD = LEGACY + REFITS + NEW
ALL = OLD + moo.EXTRA


def robust(Y, area):
    """Epigraph form. Normalisation leaves the optimum invariant. Abort on solver failure."""
    scale = float(Y.max())
    g.require(scale > 0, "Invalid zero-depth target")
    A = g.B
    Y = Y / scale
    if len(Y) == 1:
        aa = np.vstack([A, np.sqrt(area * len(T)) * A.mean(0)])
        yy = np.r_[Y[0], np.sqrt(area * len(T)) * Y.mean()]
        return nnls(aa, yy)[0] * scale

    def loss(c):
        r = c @ A.T - Y
        return np.mean(r * r, axis=1) + area * r.mean(1) ** 2

    def jac(c):
        r = c @ A.T - Y
        return 2 * ((r @ A) / len(T) + area * np.outer(r.mean(1), A.mean(0)))

    c0 = nnls(A, Y.mean(0))[0]
    sol = minimize(
        lambda a: a[-1],
        np.r_[c0, max(loss(c0))],
        jac=lambda a: np.r_[np.zeros(5), 1.0],
        method="SLSQP",
        bounds=[(0, None)] * 6,
        constraints=[
            dict(
                type="ineq",
                fun=lambda a: a[-1] - loss(a[:5]),
                jac=lambda a: np.column_stack([-jac(a[:5]), np.ones(len(Y))]),
            )
        ],
        options={"ftol": 1.0e-10, "maxiter": 250},
    )
    c = sol.x[:5]
    g.require(
        sol.success
        and max(loss(c)) <= sol.x[-1] + 1.0e-7
        and max(loss(c)) <= max(loss(c0)) + 1.0e-7,
        "minimax " + str(sol.message),
    )
    return c * scale


def fit(variants):
    o = variants[BASE]
    y = o["curve"]
    Y = np.stack(
        [y]
        + [
            project(v, grid(o))
            for key, v in variants.items()
            if key != BASE and v["reason"] == "ok"
        ]
    )
    result = {"zero": (np.zeros_like(y), []), "trace101": (y, y)}
    for label, B, positive in [
        ("poly4", POLY, False),
        ("bern6_free", BERN, False),
        ("bern6_positive", BERN, True),
        ("bs5_free", g.B, False),
        ("bs5_positive", g.B, True),
    ]:
        c = nnls(B, y)[0] if positive else np.linalg.lstsq(B, y, rcond=None)[0]
        result[label] = (B @ c, c)
    for label, n, area in [
        ("bs5_area", 1, 1.0),
        ("bs5_robust", len(Y), 0.0),
        (PRIMARY, len(Y), 1.0),
    ]:
        c = robust(Y[:n], area)
        result[label] = (g.B @ c, c)
    return result


def approximations(curve):
    """Fits on observed grooves. Compare five-dimensional descriptions on the same coordinate."""
    for order, label in ((2, "quadratic"), (4, "poly4")):
        a = np.polynomial.polynomial.polyfit(T, curve, order)
        yield label, a, np.polynomial.polynomial.polyval(T, a)
    c = np.linalg.lstsq(B, curve, rcond=None)[0]
    yield "BS5_free", c, B @ c
    c = fit5(curve)
    yield "BS5_positive", c, B @ c
    # Enforce the measured trapezoidal area. Exactness here is by construction.
    # Enumerate active sets of the five nonnegative amplitudes; no iterative solver.
    moments = B.sum(0) * (T[1] - T[0])
    mass = integral(curve, T)
    best = np.inf
    for b in range(1, 32):
        ids = np.flatnonzero([b & (1 << i) for i in range(5)])
        A = B[:, ids]
        v = moments[ids]
        mat = np.block([[A.T @ A, v[:, None]], [v[None, :], np.zeros((1, 1))]])
        beta = np.linalg.solve(mat, np.r_[A.T @ curve, mass])[:-1]
        if np.min(beta) < -1.0e-10:
            continue
        loss = np.sum((A @ beta - curve) ** 2)
        if loss < best:
            best = loss
            cc = np.zeros(5)
            cc[ids] = np.maximum(beta, 0.0)
    require(np.isfinite(best) and abs(integral(B @ cc, T) - mass) < 1e-6, "No feasible area fit")
    yield "BS5_area", cc, B @ cc

    def sgauss(v):
        amp, centre, half, exponent = v
        return amp * np.exp(-np.log(2) * abs((T - centre) / half) ** exponent)

    v = least_squares(
        lambda v: sgauss(v) - curve,
        [curve.max(), 0, 0.60, 2.0],
        bounds=([0, -0.8, 0.05, 0.6], [2 * curve.max() + 1, 0.8, 1.4, 12.0]),
        max_nfev=300,
    )
    require(v.success, "Super-Gaussian fit failed")
    yield "supergauss", v.x, sgauss(v.x)


def candidates(variants, filters):
    result = {}
    o = variants[BASE]
    if ok(o):
        for name, (curve, co) in fit(variants).items():
            result[name] = fromref(o, curve, native=co)
        for tag, co, curve in approximations(o["curve"]):
            name = {
                "quadratic": "quadratic",
                "BS5_area": "bs5_exact_area",
                "supergauss": "supergauss",
            }.get(tag)
            if name:
                result[name] = fromref(o, curve, native=co)
    for mode in FILTERS:
        v = filters[mode]
        if ok(v):
            for name, (curve, co) in bases(v["curve"]).items():
                result[mode + "_" + name] = fromref(v, curve, native=co)
    return result
