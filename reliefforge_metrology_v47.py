#!/usr/bin/env python3
from __future__ import annotations

import os

# Prevent BLAS oversubscription under multiprocessing.
for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

import argparse
import concurrent.futures as cf
import hashlib
import itertools
import json
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.interpolate import BSpline
from scipy.special import comb
from scipy.optimize import lsq_linear
from numpy.polynomial.chebyshev import chebvander

VERSION = "4.7.0"

BASES = ("polynomial", "chebyshev", "bernstein", "bspline")

EPS = 1e-12


# ============================================================
# IO
# ============================================================

def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")

    tmp.write_text(
        json.dumps(obj, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def stable_seed(value):
    return int(
        hashlib.sha256(str(value).encode()).hexdigest()[:8],
        16,
    )


def digest_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def integrate(y, x):
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))

    return float(np.trapz(y, x))


def as_mask(values):
    values = np.asarray(values)

    if values.dtype.kind in "biuf":
        return np.isfinite(values) & (values != 0)

    return np.isin(
        np.char.lower(values.astype(str)),
        ["1", "true", "yes"],
    )


# ============================================================
# PROFILE INPUT
#
# CSV:
# x,z,groove_mask
#
# Optional:
# reference_z
#
# NPZ:
# x, z, groove_mask
#
# Optional:
# reference_z
#
# x and z must use consistent physical units.
# One file = one cross-section.
# ============================================================

def load_profile(path):

    path = Path(path)

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)

        required = {"x", "z", "groove_mask"}

        if not required.issubset(df.columns):
            raise ValueError(
                f"Required CSV columns: {required}"
            )

        x = df["x"].to_numpy(float)
        z = df["z"].to_numpy(float)
        mask = as_mask(df["groove_mask"])

        reference = (
            df["reference_z"].to_numpy(float)
            if "reference_z" in df.columns
            else None
        )

    elif path.suffix.lower() == ".npz":

        with np.load(path, allow_pickle=False) as data:

            x = np.asarray(data["x"], float).ravel()
            z = np.asarray(data["z"], float).ravel()
            mask = as_mask(data["groove_mask"]).ravel()

            reference = (
                np.asarray(data["reference_z"], float)
                if "reference_z" in data
                else None
            )

    else:
        raise ValueError(f"Unsupported input: {path}")

    if not (x.ndim == z.ndim == mask.ndim == 1):
        raise ValueError("Expected one-dimensional arrays")

    if not (len(x) == len(z) == len(mask)):
        raise ValueError("Input lengths differ")

    if reference is not None:
        reference = np.broadcast_to(
            reference,
            x.shape,
        ).copy()

    valid = np.isfinite(x) & np.isfinite(z)

    if reference is not None:
        valid &= np.isfinite(reference)

    x = x[valid]
    z = z[valid]
    mask = mask[valid]

    if reference is not None:
        reference = reference[valid]

    order = np.argsort(x)

    x = x[order]
    z = z[order]
    mask = mask[order]

    if reference is not None:
        reference = reference[order]

    if np.any(np.diff(x) <= 0):
        raise ValueError(
            "Duplicate or non-increasing coordinates"
        )

    if len(x) < 20:
        raise ValueError("Too few valid measurements")

    indices = np.flatnonzero(mask)

    if len(indices) < 12:
        raise ValueError("Too few groove measurements")

    if np.any(np.diff(indices) != 1):
        raise ValueError(
            "Multiple groove components: "
            "export separate cross-sections"
        )

    return x, z, mask, reference


# ============================================================
# ROBUST REFERENCE SURFACE
# ============================================================

def robust_line(x, z, iterations=20):

    x0 = float(np.mean(x))
    sx = max(float(np.ptp(x)), EPS)

    X = np.column_stack(
        [np.ones(len(x)), (x - x0) / sx]
    )

    w = np.ones(len(x))

    for _ in range(iterations):

        sw = np.sqrt(w)

        c = np.linalg.lstsq(
            X * sw[:, None],
            z * sw,
            rcond=None,
        )[0]

        residual = z - X @ c

        mad = np.median(
            np.abs(residual - np.median(residual))
        )

        sigma = max(1.4826 * mad, EPS)

        w = np.minimum(
            1.0,
            1.345 * sigma /
            np.maximum(np.abs(residual), EPS),
        )

    def predict(xx):
        return c[0] + c[1] * (xx - x0) / sx

    return predict


def prepare_profile(path, polarity="valley"):

    x, z, mask, reference = load_profile(path)

    idx = np.flatnonzero(mask)

    left = np.flatnonzero(
        (~mask) & (x < x[idx[0]])
    )

    right = np.flatnonzero(
        (~mask) & (x > x[idx[-1]])
    )

    if reference is None:

        if min(len(left), len(right)) < 3:
            raise ValueError(
                "Reference surface unavailable: "
                "need shoulders on both sides"
            )

        # Use local shoulders, not distant surface regions.
        n = max(3, len(idx) // 4)

        shoulders = np.concatenate(
            [left[-n:], right[:n]]
        )

        predict = robust_line(
            x[shoulders],
            z[shoulders],
        )

        reference = predict(x)

    sign = 1.0 if polarity == "valley" else -1.0

    depth = sign * (reference - z)

    gx = x[mask]
    gd = depth[mask]

    if np.max(gd) <= EPS:
        raise ValueError(
            "No positive material removal detected"
        )

    # Retain negative measurement residuals in shape fitting.
    # Only physical geometry uses nonnegative removal.
    H = float(np.max(gd))

    return {
        "x": x,
        "z": z,
        "mask": mask,
        "reference": reference,
        "depth": depth,
        "gx": gx,
        "gd": gd,
        "H": H,
    }


# ============================================================
# PHYSICAL METROLOGY
# ============================================================

def crossing(x0, x1, y0, y1, threshold):

    dy = y1 - y0

    if abs(dy) < EPS:
        return float((x0 + x1) / 2)

    t = np.clip(
        (threshold - y0) / dy,
        0.0,
        1.0,
    )

    return float(x0 + t * (x1 - x0))


def geometry(x, y, threshold):

    x = np.asarray(x, float)
    y = np.maximum(np.asarray(y, float), 0.0)

    H = float(np.max(y))
    A = integrate(y, x)

    # Width measured at the same absolute depth threshold
    # for measured and reconstructed profiles.
    above = np.flatnonzero(y >= threshold)

    if len(above) == 0:
        W = 0.0
        L = R = float(x[np.argmax(y)])

    else:

        i, j = int(above[0]), int(above[-1])

        L = float(x[i])
        R = float(x[j])

        if i > 0:
            L = crossing(
                x[i-1], x[i],
                y[i-1], y[i],
                threshold,
            )

        if j < len(x) - 1:
            R = crossing(
                x[j], x[j+1],
                y[j], y[j+1],
                threshold,
            )

        W = max(R - L, 0.0)

    centroid = (
        integrate(x * y, x) / A
        if A > EPS
        else float(np.mean(x))
    )

    return {
        "H": H,
        "W": float(W),
        "A": float(A),
        "centroid": float(centroid),
        "left": L,
        "right": R,
    }


def relative_errors(pred, ref):

    return np.asarray([
        abs(pred[k] - ref[k]) /
        max(abs(ref[k]), EPS)
        for k in ("H", "W", "A")
    ])


# ============================================================
# BASIS FACTORY
# ============================================================

def basis_matrix(t, family, rank):

    t = np.clip(np.asarray(t, float), 0.0, 1.0)

    if family == "polynomial":

        return np.vander(
            2 * t - 1,
            N=rank,
            increasing=True,
        )

    if family == "chebyshev":

        return chebvander(
            2 * t - 1,
            rank - 1,
        )

    if family == "bernstein":

        degree = rank - 1

        return np.column_stack([
            comb(degree, j)
            * t**j
            * (1 - t)**(degree-j)
            for j in range(rank)
        ])

    if family == "bspline":

        degree = min(3, rank - 1)
        n_internal = rank - degree - 1

        internal = np.linspace(
            0, 1, n_internal + 2
        )[1:-1]

        knots = np.concatenate([
            np.zeros(degree + 1),
            internal,
            np.ones(degree + 1),
        ])

        return BSpline(
            knots,
            np.eye(rank),
            degree,
            extrapolate=False,
        )(t)

    raise ValueError(f"Unknown basis: {family}")


def curvature_operator(family, rank, n=256):

    t = np.linspace(0, 1, n)

    B = basis_matrix(t, family, rank)

    dt = t[1] - t[0]

    D = np.diff(B, n=2, axis=0) / dt**2

    return D / np.sqrt(len(D))


def quadrature_weights(x):

    dx = np.diff(x)

    w = np.empty(len(x))

    w[0] = dx[0] / 2
    w[-1] = dx[-1] / 2

    w[1:-1] = (
        dx[:-1] + dx[1:]
    ) / 2

    return w / np.sum(w)


# ============================================================
# REGULARIZED FITTING
# ============================================================

def build_solver(B, D, w, lam):

    sw = np.sqrt(w)

    X = np.vstack([
        B * sw[:, None],
        np.sqrt(lam) * D,
    ])

    P = np.linalg.pinv(X, rcond=1e-11)

    # Mapping from observed profile to coefficients.
    M = P[:, :len(B)] * sw[None, :]

    return M, X


def fit_coefficients(
    B, D, y, w, lam,
    family, nonnegative=False,
):

    M, X = build_solver(B, D, w, lam)

    bounded = (
        nonnegative and
        family in ("bernstein", "bspline")
    )

    if bounded:

        rhs = np.concatenate([
            np.sqrt(w) * y,
            np.zeros(len(D)),
        ])

        result = lsq_linear(
            X,
            rhs,
            bounds=(0, np.inf),
            method="trf",
            max_iter=100,
        )

        if not result.success:
            raise RuntimeError(
                "Bounded least-squares failed"
            )

        c = result.x

    else:
        c = M @ y

    return c, M, X, bounded


# ============================================================
# BLOCK WILD BOOTSTRAP
#
# Retains spatially correlated residual perturbations.
# This is conditional uncertainty, not full instrument
# calibration uncertainty.
# ============================================================

def bootstrap_signs(n, repeats, block, rng):

    nblocks = int(np.ceil(n / block)) + 1

    signs = rng.choice(
        [-1.0, 1.0],
        size=(nblocks, repeats),
    )

    expanded = np.repeat(
        signs,
        block,
        axis=0,
    )

    out = np.empty((n, repeats))

    offsets = rng.integers(
        0, block, size=repeats
    )

    for j in range(repeats):

        start = int(offsets[j])

        out[:, j] = expanded[
            start:start+n, j
        ]

    return out


def bootstrap_coefficients(
    B, D, c, y, w, lam,
    M, X, bounded, signs,
):

    fitted = B @ c

    residual = y - fitted

    residual -= np.sum(w * residual)

    Y = (
        fitted[:, None]
        + residual[:, None] * signs
    )

    if not bounded:
        return M @ Y

    out = np.empty(
        (len(c), Y.shape[1])
    )

    for j in range(Y.shape[1]):

        rhs = np.concatenate([
            np.sqrt(w) * Y[:, j],
            np.zeros(len(D)),
        ])

        fit = lsq_linear(
            X,
            rhs,
            bounds=(0, np.inf),
            max_iter=100,
        )

        if not fit.success:
            raise RuntimeError(
                "Bootstrap bounded fit failed"
            )

        out[:, j] = fit.x

    return out


# ============================================================
# OBJECTIVE FUNCTIONS
# ============================================================

def evaluate_candidate(
    x, y, ref, threshold,
    family, rank, lam,
    signs, nonnegative,
):

    H = ref["H"]

    t = (x - x[0]) / (x[-1] - x[0])

    yn = y / H

    w = quadrature_weights(x)

    B = basis_matrix(t, family, rank)

    D = curvature_operator(
        family, rank
    )

    c, M, X, bounded = fit_coefficients(
        B, D, yn, w, lam,
        family, nonnegative,
    )

    # Dense grid for physical geometry.
    xd = np.linspace(
        x[0], x[-1], 1024
    )

    td = (
        (xd - x[0]) /
        (x[-1] - x[0])
    )

    Bd = basis_matrix(
        td, family, rank
    )

    raw = B @ c

    pred = np.maximum(raw, 0.0)

    pred_dense = np.maximum(
        Bd @ c, 0.0
    ) * H

    geo = geometry(
        xd, pred_dense, threshold
    )

    errors = relative_errors(
        geo, ref
    )

    shape = float(np.sqrt(
        np.sum(w * (yn - pred)**2)
    ))

    geom_error = float(np.sqrt(
        np.mean(errors**2)
    ))

    C = bootstrap_coefficients(
        B, D, c, yn, w, lam,
        M, X, bounded, signs,
    )

    cov = np.atleast_2d(
        np.cov(C, ddof=1)
    )

    # Basis-invariant propagated coefficient uncertainty.
    var_profile = np.einsum(
        "ij,jk,ik->i",
        B, cov, B,
    )

    uncertainty = float(np.sqrt(
        np.sum(
            w * np.maximum(var_profile, 0)
        )
    ))

    # Raw coefficient uncertainty, supplementary only.
    raw_uncertainty = float(
        np.sqrt(max(np.trace(cov), 0))
    )

    # Quantify negative predictions before physical clipping.
    negative_mass = integrate(
        np.maximum(-(Bd @ c), 0),
        xd,
    ) * H

    negative_fraction = (
        negative_mass /
        max(ref["A"], EPS)
    )

    # Bootstrap metrological robustness.
    boot_geom = []

    for j in range(C.shape[1]):

        yy = np.maximum(
            Bd @ C[:, j], 0
        ) * H

        gg = geometry(
            xd, yy, threshold
        )

        boot_geom.append(
            relative_errors(gg, ref)
        )

    boot_geom = np.asarray(boot_geom)

    q95 = np.quantile(
        boot_geom, 0.95, axis=0
    )

    rmse = shape * H

    mae = float(
        np.sum(
            w * np.abs(y - pred * H)
        )
    )

    row = {
        "basis": family,
        "rank": int(rank),
        "lambda": float(lam),
        "shape_error": shape,
        "geometry_error": geom_error,
        "coefficient_uncertainty": uncertainty,
        "raw_coefficient_uncertainty": raw_uncertainty,
        "delta_H": float(errors[0]),
        "delta_W": float(errors[1]),
        "delta_A": float(errors[2]),
        "q95_H": float(q95[0]),
        "q95_W": float(q95[1]),
        "q95_A": float(q95[2]),
        "H": geo["H"],
        "W": geo["W"],
        "A": geo["A"],
        "centroid": geo["centroid"],
        "MAE": mae,
        "RMSE": rmse,
        "negative_fraction": float(
            negative_fraction
        ),
        "condition_number": float(
            np.linalg.cond(X)
        ),
        "compression_ratio": float(
            len(x) / rank
        ),
        "coefficients": json.dumps(
            c.tolist()
        ),
        "covariance": json.dumps(
            cov.tolist()
        ),
        "is_quartic_baseline": (
            family == "polynomial"
            and rank == 5
            and lam == 0
        ),
    }

    return row


# ============================================================
# CONSTRAINT DOMINATION AND PARETO
# ============================================================

OBJECTIVES = [
    "shape_error",
    "geometry_error",
    "coefficient_uncertainty",
]


def pareto_mask(values):

    values = np.asarray(values, float)

    keep = np.ones(len(values), dtype=bool)

    for i in range(len(values)):

        dominated = (
            np.all(values <= values[i], axis=1)
            & np.any(values < values[i], axis=1)
        )

        if np.any(dominated):
            keep[i] = False

    return keep


def apply_constraints(
    df, tolerances,
    negative_limit=0.01,
    robust=False,
):

    cols = (
        ["q95_H", "q95_W", "q95_A"]
        if robust
        else ["delta_H", "delta_W", "delta_A"]
    )

    e = df[cols].to_numpy(float)

    tol = np.asarray(tolerances, float)

    violation = np.maximum(
        e / tol - 1.0,
        0.0,
    ).sum(axis=1)

    violation += np.maximum(
        df["negative_fraction"].to_numpy()
        / negative_limit - 1.0,
        0.0,
    )

    feasible = violation <= 1e-12

    front = np.zeros(len(df), dtype=bool)

    idx = np.flatnonzero(feasible)

    if len(idx):

        front[idx] = pareto_mask(
            df.iloc[idx][OBJECTIVES]
            .to_numpy(float)
        )

    return feasible, front, violation


def select_compromise(df, front):

    idx = np.flatnonzero(front)

    if not len(idx):
        return None

    F = df.iloc[idx][OBJECTIVES].to_numpy()

    lo = F.min(axis=0)
    hi = F.max(axis=0)

    scaled = (
        (F - lo) /
        np.maximum(hi - lo, EPS)
    )

    score = np.sqrt(
        np.mean(scaled**2, axis=1)
    )

    return int(idx[np.argmin(score)])


def select_compact(
    df, feasible,
    shape_slack=0.10,
):

    idx = np.flatnonzero(feasible)

    if not len(idx):
        return None

    f = df.iloc[idx].copy()

    best = f["shape_error"].min()

    f = f[
        f["shape_error"]
        <= best * (1 + shape_slack) + EPS
    ]

    f = f.sort_values([
        "rank",
        "coefficient_uncertainty",
        "geometry_error",
        "shape_error",
    ])

    return int(f.index[0])


# ============================================================
# PER-PROFILE EXPERIMENT
# ============================================================

def profile_task(job):

    started = time.monotonic()

    path = Path(job["path"])
    out = Path(job["out"])
    cfg = job["config"]

    out.mkdir(
        parents=True, exist_ok=True
    )

    done_path = out / "DONE.json"

    if done_path.exists():
        return {
            "status": "SKIPPED",
            "profile": path.name,
        }

    try:

        data = prepare_profile(
            path,
            cfg["polarity"],
        )

        x = data["gx"]
        y = data["gd"]

        threshold = (
            cfg["width_threshold"]
            * data["H"]
        )

        ref = geometry(
            x, y, threshold
        )

        if min(
            ref["H"], ref["W"], ref["A"]
        ) <= EPS:

            raise ValueError(
                "Degenerate reference geometry"
            )

        rng = np.random.default_rng(
            stable_seed(job["profile_id"])
            ^ cfg["seed"]
        )

        block = max(
            2,
            int(np.ceil(
                len(x) * cfg["block_fraction"]
            )),
        )

        signs = bootstrap_signs(
            len(x),
            cfg["bootstrap"],
            block,
            rng,
        )

        candidates = list(
            itertools.product(
                cfg["bases"],
                cfg["ranks"],
                cfg["lambdas"],
            )
        )

        # Always include the original quartic baseline.
        baseline = (
            "polynomial", 5, 0.0
        )

        if baseline not in candidates:
            candidates.append(baseline)

        rows = []
        failures = []

        for family, rank, lam in candidates:

            if rank >= len(x):
                continue

            try:

                row = evaluate_candidate(
                    x, y, ref, threshold,
                    family, rank, lam,
                    signs,
                    cfg["nonnegative"],
                )

                if not np.all(np.isfinite([
                    row[k] for k in OBJECTIVES
                ])):
                    raise ValueError(
                        "Nonfinite objective"
                    )

                rows.append(row)

            except Exception as exc:

                failures.append({
                    "basis": family,
                    "rank": rank,
                    "lambda": lam,
                    "error": str(exc),
                })

        if not rows:
            raise RuntimeError(
                "All candidates failed"
            )

        df = pd.DataFrame(rows)

        # Unconstrained Pareto front: ablation.
        df["pareto_unconstrained"] = pareto_mask(
            df[OBJECTIVES].to_numpy()
        )

        feasible, front, violation = (
            apply_constraints(
                df,
                cfg["tolerances"],
                cfg["negative_limit"],
            )
        )

        df["feasible"] = feasible
        df["pareto"] = front
        df["constraint_violation"] = violation

        robust_f, robust_p, _ = (
            apply_constraints(
                df,
                cfg["tolerances"],
                cfg["negative_limit"],
                robust=True,
            )
        )

        df["robust_feasible"] = robust_f
        df["robust_pareto"] = robust_p

        selected = select_compromise(
            df, front
        )

        compact = select_compact(
            df, feasible
        )

        robust_selected = select_compromise(
            df, robust_p
        )

        unconstrained = select_compromise(
            df,
            df["pareto_unconstrained"]
            .to_numpy(),
        )

        stability_only = int(
            df["coefficient_uncertainty"]
            .idxmin()
        )

        baseline_idx = np.flatnonzero(
            df["is_quartic_baseline"]
            .to_numpy()
        )

        baseline_idx = (
            int(baseline_idx[0])
            if len(baseline_idx)
            else None
        )

        choices = {
            "quartic": baseline_idx,
            "stability_only": stability_only,
            "unconstrained_moo": unconstrained,
            "metrology_moo": selected,
            "metrology_compact": compact,
            "metrology_robust": robust_selected,
        }

        # No fallback to infeasible solutions.
        # Minimum-violation solution is diagnostic only.
        least_violation = int(
            np.argmin(violation)
        )

        selected_rows = []

        for method, idx in choices.items():

            if idx is None:

                selected_rows.append({
                    "method": method,
                    "available": False,
                    "feasible": False,
                })

                continue

            row = df.iloc[idx].to_dict()

            row["method"] = method
            row["available"] = True

            selected_rows.append(row)

        sensitivity = []

        for eps in cfg["sensitivity"]:

            f, p, v = apply_constraints(
                df,
                [eps] * 3,
                cfg["negative_limit"],
            )

            idx = select_compromise(
                df, p
            )

            row = {
                "epsilon": float(eps),
                "n_feasible": int(f.sum()),
                "n_pareto": int(p.sum()),
                "feasible_fraction": float(
                    np.mean(f)
                ),
                "minimum_violation": float(
                    np.min(v)
                ),
                "available": idx is not None,
            }

            if idx is not None:

                row.update({
                    k: df.iloc[idx][k]
                    for k in [
                        "basis",
                        "rank",
                        "lambda",
                        *OBJECTIVES,
                        "delta_H",
                        "delta_W",
                        "delta_A",
                    ]
                })

            sensitivity.append(row)

        df.to_csv(
            out / "candidates.csv",
            index=False,
        )

        df[df["pareto"]].to_csv(
            out / "pareto.csv",
            index=False,
        )

        pd.DataFrame(
            selected_rows
        ).to_csv(
            out / "selected.csv",
            index=False,
        )

        pd.DataFrame(
            sensitivity
        ).to_csv(
            out / "sensitivity.csv",
            index=False,
        )

        atomic_json(
            out / "failures.json",
            failures,
        )

        atomic_json(
            out / "reference.json",
            {
                **ref,
                "width_threshold": threshold,
                "n_points": len(x),
                "block_length": block,
                "source": str(path),
                "profile_id": job["profile_id"],
            },
        )

        # Save measured and reconstructed profiles.
        xd = np.linspace(
            x[0], x[-1], 1024
        )

        td = (
            (xd - x[0]) /
            (x[-1] - x[0])
        )

        arrays = {
            "x_full": data["x"],
            "z_full": data["z"],
            "reference_full": data["reference"],
            "mask": data["mask"],
            "x": x,
            "depth": y,
            "x_dense": xd,
        }

        for method, idx in choices.items():

            if idx is None:
                continue

            r = df.iloc[idx]

            c = np.asarray(
                json.loads(r["coefficients"])
            )

            B = basis_matrix(
                td,
                r["basis"],
                int(r["rank"]),
            )

            arrays[method] = (
                np.maximum(B @ c, 0)
                * ref["H"]
            )

        np.savez_compressed(
            out / "profiles.npz",
            **arrays,
        )

        summary = {
            "status": "DONE",
            "profile": path.name,
            "profile_id": job["profile_id"],
            "n_candidates": len(df),
            "n_failures": len(failures),
            "n_feasible": int(feasible.sum()),
            "n_pareto": int(front.sum()),
            "n_robust_feasible": int(
                robust_f.sum()
            ),
            "selected": selected,
            "compact": compact,
            "least_violation_index": (
                least_violation
            ),
            "elapsed_sec": (
                time.monotonic() - started
            ),
        }

        atomic_json(
            done_path, summary
        )

        return summary

    except Exception as exc:

        error = {
            "status": "FAILED",
            "profile": path.name,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }

        atomic_json(
            out / "FAILED.json",
            error,
        )

        return error


# ============================================================
# DISCOVERY
# ============================================================

def discover_profiles(folder):

    folder = Path(folder)

    if not folder.exists():
        raise FileNotFoundError(folder)

    paths = sorted(
        p for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in (
            ".csv", ".npz"
        )
    )

    accepted = []
    rejected = []

    for path in paths:

        try:
            load_profile(path)
            accepted.append(path)

        except Exception as exc:

            rejected.append({
                "path": str(path),
                "error": str(exc),
            })

    return accepted, rejected


def make_config(args):

    if args.mode == "smoke":

        ranks = [3, 5, 8]

        lambdas = [
            0.0, 1e-6, 1e-3
        ]

        bootstrap = 16

    else:

        ranks = [
            3, 4, 5, 6, 8,
            10, 12, 16,
        ]

        lambdas = [
            0.0,
            1e-10,
            1e-8,
            1e-6,
            1e-5,
            1e-4,
            1e-3,
            1e-2,
            1e-1,
            1.0,
        ]

        bootstrap = 128

    if args.bootstrap is not None:
        bootstrap = args.bootstrap

    return {
        "version": VERSION,
        "mode": args.mode,
        "bases": list(BASES),
        "ranks": ranks,
        "lambdas": lambdas,
        "bootstrap": bootstrap,
        "tolerances": [
            args.eps_h,
            args.eps_w,
            args.eps_a,
        ],
        "sensitivity": [
            0.01, 0.02, 0.05, 0.10
        ],
        "width_threshold": (
            args.width_threshold
        ),
        "negative_limit": (
            args.negative_limit
        ),
        "block_fraction": (
            args.block_fraction
        ),
        "polarity": args.polarity,
        "nonnegative": args.nonnegative,
        "seed": args.seed,
    }


# ============================================================
# GLOBAL SCHEDULER
# ============================================================

def run_experiments(args):

    cfg = make_config(args)

    paths, rejected = discover_profiles(
        args.input
    )

    if not paths:

        print(
            "No compatible groove profiles found.",
            flush=True,
        )

        for r in rejected[:20]:
            print(r, flush=True)

        raise SystemExit(2)

    if args.mode == "smoke":
        paths = paths[:args.limit or 6]

    elif args.limit:
        paths = paths[:args.limit]

    signature = hashlib.sha256(
        json.dumps(
            cfg, sort_keys=True
        ).encode()
    ).hexdigest()[:12]

    root = (
        Path(args.root)
        / "METROLOGY_V47"
        / signature
    )

    root.mkdir(
        parents=True, exist_ok=True
    )

    atomic_json(
        root / "protocol.json",
        cfg,
    )

    atomic_json(
        root / "rejected_inputs.json",
        rejected,
    )

    jobs = []

    for path in paths:

        rel = str(
            path.relative_to(
                Path(args.input)
            )
        )

        content_hash = digest_file(path)

        pid = hashlib.sha256(
            (
                rel + content_hash
            ).encode()
        ).hexdigest()[:16]

        jobs.append({
            "path": str(path),
            "profile_id": pid,
            "out": str(
                root / "RUNS" / pid
            ),
            "config": cfg,
        })

    atomic_json(
        root / "manifest.json",
        jobs,
    )

    total = len(jobs)

    pending = [
        j for j in jobs
        if not (
            Path(j["out"]) / "DONE.json"
        ).exists()
    ]

    done = total - len(pending)
    failed = 0
    skipped = done

    workers = min(
        args.workers,
        os.cpu_count() or 1,
    )

    started = time.monotonic()

    print("=" * 80)
    print(
        f"ReliefForge {VERSION} | "
        "Metrology-Constrained MOO"
    )
    print("=" * 80)
    print(f"[ROOT] {root}")
    print(f"[INPUT] {args.input}")
    print(f"[PROFILES] {total}")
    print(f"[REJECTED INPUTS] {len(rejected)}")
    print(f"[RESUME] {done}")
    print(f"[WORKERS] {workers}")
    print(f"[BOOTSTRAP] {cfg['bootstrap']}")
    print(f"[TOLERANCES] {cfg['tolerances']}")
    print(
        "[GRID] "
        f"{len(cfg['bases']) * len(cfg['ranks']) * len(cfg['lambdas'])}"
        " candidates/profile"
    )
    print("[GPU] Not required")
    print("=" * 80, flush=True)

    def update_status():

        atomic_json(
            root / "STATUS.json",
            {
                "total": total,
                "done": done,
                "failed": failed,
                "skipped": skipped,
                "remaining": (
                    total - done - failed
                ),
                "elapsed_sec": (
                    time.monotonic() - started
                ),
            },
        )

    update_status()

    with cf.ProcessPoolExecutor(
        max_workers=workers
    ) as executor:

        queue = iter(pending)
        active = {}

        def submit_one():

            try:
                job = next(queue)
            except StopIteration:
                return

            future = executor.submit(
                profile_task, job
            )

            active[future] = job

        for _ in range(workers):
            submit_one()

        while active:

            completed, _ = cf.wait(
                active,
                timeout=15,
                return_when=cf.FIRST_COMPLETED,
            )

            if not completed:

                elapsed = (
                    time.monotonic() - started
                )

                print(
                    f"[HEARTBEAT] "
                    f"{done + failed}/{total} "
                    f"active={len(active)} "
                    f"elapsed={elapsed/60:.1f}m",
                    flush=True,
                )

                continue

            for future in completed:

                job = active.pop(future)

                try:
                    result = future.result()

                except Exception as exc:

                    result = {
                        "status": "FAILED",
                        "profile": job["path"],
                        "error": str(exc),
                    }

                status = result["status"]

                if status in (
                    "DONE", "SKIPPED"
                ):
                    done += 1
                else:
                    failed += 1

                elapsed = (
                    time.monotonic() - started
                )

                completed_now = (
                    done + failed - skipped
                )

                rate = (
                    completed_now /
                    max(elapsed, EPS)
                )

                remaining = (
                    total - done - failed
                )

                eta = (
                    remaining /
                    max(rate, EPS) / 60
                )

                print(
                    f"[{done + failed}/{total}] "
                    f"{status} "
                    f"{result.get('profile')} | "
                    f"feasible="
                    f"{result.get('n_feasible', '-')} "
                    f"pareto="
                    f"{result.get('n_pareto', '-')} "
                    f"robust="
                    f"{result.get('n_robust_feasible', '-')} "
                    f"failed={failed} "
                    f"ETA={eta:.1f}m",
                    flush=True,
                )

                if status == "FAILED":
                    print(
                        result.get("error"),
                        flush=True,
                    )

                update_status()
                submit_one()

    collect_statistics(root)

    print(
        f"[FINISHED] done={done} "
        f"failed={failed} "
        f"root={root}",
        flush=True,
    )


# ============================================================
# STATISTICS
# ============================================================

def collect_statistics(root):

    root = Path(root)

    stats = root / "STATS"

    stats.mkdir(
        parents=True, exist_ok=True
    )

    manifest_path = root / "manifest.json"

    if not manifest_path.exists():
        raise FileNotFoundError(
            manifest_path
        )

    manifest = json.loads(
        manifest_path.read_text()
    )

    tables = {
        "candidates": [],
        "selected": [],
        "sensitivity": [],
    }

    summaries = []

    for job in manifest:

        folder = Path(job["out"])

        if not (
            folder / "DONE.json"
        ).exists():
            continue

        pid = job["profile_id"]

        summaries.append(
            json.loads(
                (folder / "DONE.json")
                .read_text()
            )
        )

        for name in tables:

            file = folder / f"{name}.csv"

            if not file.exists():
                continue

            df = pd.read_csv(file)

            df["profile_id"] = pid
            df["source"] = job["path"]

            tables[name].append(df)

    for name, frames in tables.items():

        if frames:

            df = pd.concat(
                frames,
                ignore_index=True,
            )

            df.to_csv(
                stats / f"{name}.csv",
                index=False,
            )

    pd.DataFrame(summaries).to_csv(
        stats / "profiles_summary.csv",
        index=False,
    )

    if not tables["selected"]:
        return

    selected = pd.concat(
        tables["selected"],
        ignore_index=True,
    )

    records = []

    for method, group in selected.groupby(
        "method"
    ):

        valid = group[
            group["available"] == True
        ]

        row = {
            "method": method,
            "n_profiles": len(group),
            "n_available": len(valid),
            "coverage": (
                len(valid) / len(group)
            ),
            "feasible_rate_all": float(
                group["feasible"]
                .fillna(False).mean()
            ),
        }

        for metric in [
            *OBJECTIVES,
            "delta_H",
            "delta_W",
            "delta_A",
            "rank",
            "MAE",
            "RMSE",
            "compression_ratio",
        ]:

            if metric not in valid:
                continue

            values = (
                valid[metric]
                .dropna().to_numpy(float)
            )

            if not len(values):
                continue

            row[f"{metric}_median"] = float(
                np.median(values)
            )

            row[f"{metric}_q25"] = float(
                np.quantile(values, 0.25)
            )

            row[f"{metric}_q75"] = float(
                np.quantile(values, 0.75)
            )

        records.append(row)

    summary = pd.DataFrame(records)

    summary.to_csv(
        stats / "method_summary.csv",
        index=False,
    )

    print(
        "\n[STATISTICS]\n",
        summary[
            [
                "method",
                "n_profiles",
                "n_available",
                "coverage",
                "feasible_rate_all",
            ]
        ].to_string(index=False),
        flush=True,
    )


# ============================================================
# SYNTHETIC UNIT TEST PROFILES
#
# These are for implementation checks only.
# Never mix with real experimental results.
# ============================================================

def create_demo(folder):

    folder = Path(folder)

    folder.mkdir(
        parents=True, exist_ok=True
    )

    rng = np.random.default_rng(42)

    x = np.linspace(-60, 60, 301)

    mask = np.abs(x) <= 30

    t = x / 30

    shapes = {
        "parabolic": (
            12 * np.maximum(1 - t*t, 0)
        ),
        "quartic": (
            12 * np.maximum(1 - t*t, 0)**2
        ),
        "asymmetric": (
            12 * np.maximum(1 - t*t, 0)
            * (1 + 0.35*t)
        ),
        "flat_bottom": (
            12 * np.maximum(
                1 - np.abs(t)**6, 0
            )
        ),
    }

    reference = 0.015 * x + 0.5

    for name, depth in shapes.items():

        z = (
            reference - depth
            + rng.normal(0, 0.08, len(x))
        )

        pd.DataFrame({
            "x": x,
            "z": z,
            "groove_mask": mask.astype(int),
            "reference_z": reference,
        }).to_csv(
            folder / f"{name}.csv",
            index=False,
        )

    print(
        f"[DEMO] {folder}",
        flush=True,
    )


# ============================================================
# CLI
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    sub = parser.add_subparsers(
        dest="command",
        required=True,
    )

    run = sub.add_parser("run")

    run.add_argument(
        "--root",
        default="/home/tahiti/ReliefForge",
    )

    run.add_argument(
        "--input", required=True
    )

    run.add_argument(
        "--mode",
        choices=["smoke", "full"],
        default="full",
    )

    run.add_argument(
        "--workers",
        type=int, default=8,
    )

    run.add_argument(
        "--limit",
        type=int, default=0,
    )

    run.add_argument(
        "--bootstrap",
        type=int, default=None,
    )

    for name in (
        "eps-h", "eps-w", "eps-a"
    ):

        run.add_argument(
            f"--{name}",
            type=float,
            default=0.05,
        )

    run.add_argument(
        "--width-threshold",
        type=float, default=0.05,
    )

    run.add_argument(
        "--negative-limit",
        type=float, default=0.01,
    )

    run.add_argument(
        "--block-fraction",
        type=float, default=0.05,
    )

    run.add_argument(
        "--polarity",
        choices=["valley", "peak"],
        default="valley",
    )

    run.add_argument(
        "--nonnegative",
        action="store_true",
    )

    run.add_argument(
        "--seed",
        type=int, default=42,
    )

    inspect = sub.add_parser("inspect")

    inspect.add_argument(
        "--input", required=True
    )

    stats = sub.add_parser("stats")

    stats.add_argument(
        "--experiment", required=True
    )

    demo = sub.add_parser("demo")

    demo.add_argument(
        "--output", required=True
    )

    args = parser.parse_args()

    if args.command == "run":

        if args.workers < 1:
            parser.error("workers must be >= 1")

        if args.bootstrap is not None:
            if args.bootstrap < 2:
                parser.error(
                    "bootstrap must be >= 2"
                )

        if min(
            args.eps_h,
            args.eps_w,
            args.eps_a,
            args.negative_limit,
            args.block_fraction,
        ) <= 0:
            parser.error(
                "Tolerances must be positive"
            )

        if not (
            0 < args.width_threshold < 1
        ):
            parser.error(
                "width threshold must be in (0,1)"
            )

        run_experiments(args)

    elif args.command == "inspect":

        accepted, rejected = (
            discover_profiles(args.input)
        )

        print(
            f"[ACCEPTED] {len(accepted)}"
        )

        for p in accepted[:30]:
            print(f"  OK {p}")

        print(
            f"[REJECTED] {len(rejected)}"
        )

        for r in rejected[:30]:
            print(
                f"  SKIP {r['path']} "
                f"| {r['error']}"
            )

    elif args.command == "stats":

        collect_statistics(
            args.experiment
        )

    elif args.command == "demo":

        create_demo(args.output)


if __name__ == "__main__":
    main()
