from pathlib import Path
import os

for var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS"
):
    os.environ[var] = "1"

import argparse
import hashlib
import itertools
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from scipy.interpolate import (
    BSpline, PchipInterpolator
)
from scipy.optimize import least_squares
from scipy.integrate import trapezoid
from scipy.special import eval_legendre, eval_chebyt

ROOT = Path("/home/tahiti/ReliefForge/ReliefForge_5_0")
DATA = ROOT / "DATA"
RUNS = ROOT / "RUNS"
STATS = ROOT / "STATS"
FIGURES = ROOT / "FIGURES"

EPS = 1e-10
GRID = np.linspace(0, 1, 257)

METHODS = [
    "polynomial",
    "chebyshev",
    "legendre",
    "fourier",
    "dct",
    "bspline",
    "adaptive_bspline",
    "pchip",
    "adaptive_pchip",
    "rbf",
    "beta",
    "rf5"
]

OBJECTIVES = [
    "shape_error",
    "geometry_error",
    "robustness_error",
    "complexity"
]


def seed_of(*args):
    s = "|".join(map(str, args))
    return int(hashlib.sha256(
        s.encode()
    ).hexdigest()[:8], 16)


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(
        obj, ensure_ascii=False, indent=2
    ))
    tmp.replace(path)


def load_profile(key):
    with np.load(DATA / f"{key}.npz") as f:
        return {k: f[k] for k in f.files}


def geometry(x, y):
    x = np.asarray(x)
    y = np.maximum(np.asarray(y), 0)

    h = float(np.max(y))
    w = float(x[-1] - x[0])
    a = float(trapezoid(y, x))

    centroid = float(
        trapezoid(x * y, x) / max(a, EPS)
    )

    return np.array([h, w, a, centroid])


def complexity(method, k):
    # Includes two physical domain coordinates.
    if method in ("adaptive_pchip", "rf5"):
        return 2 * k - 2 + 2
    if method == "adaptive_bspline":
        return k + max(k - 4, 0) + 2
    if method == "rbf":
        return 3 * k + 2
    if method == "beta":
        return 3 + 2
    return k + 2


def model_dim(method, k):
    return complexity(method, k) - 2


def ordered_knots(v):
    # Positive intervals guarantee ordered knots.
    a = np.r_[np.clip(v, -5, 5), 0.]
    a = np.exp(a - np.max(a))
    a /= a.sum()
    return np.r_[0., np.cumsum(a)]


def basis(method, u, k):
    u = np.asarray(u)
    t = 2 * u - 1

    if method == "polynomial":
        return np.column_stack([
            t ** j for j in range(k)
        ])

    if method == "chebyshev":
        return np.column_stack([
            eval_chebyt(j, t) for j in range(k)
        ])

    if method == "legendre":
        return np.column_stack([
            eval_legendre(j, t) for j in range(k)
        ])

    if method == "dct":
        return np.column_stack([
            np.cos(np.pi * j * u)
            for j in range(k)
        ])

    if method == "fourier":
        cols = [np.ones_like(u)]
        j = 1
        while len(cols) < k:
            cols.append(np.sin(2 * np.pi * j * u))
            if len(cols) < k:
                cols.append(np.cos(2 * np.pi * j * u))
            j += 1
        return np.column_stack(cols)

    raise ValueError(method)


def spline_eval(u, c, internal):
    knots = np.r_[
        np.zeros(4),
        internal,
        np.ones(4)
    ]
    return BSpline(
        knots, c, 3, extrapolate=False
    )(np.clip(u, 0, 1))


def predict(method, k, p, u):
    u = np.clip(np.asarray(u), 0, 1)

    if method in (
        "polynomial", "chebyshev",
        "legendre", "fourier", "dct"
    ):
        y = basis(method, u, k) @ p

    elif method == "bspline":
        internal = np.linspace(
            0, 1, k - 2
        )[1:-1]
        y = spline_eval(u, p, internal)

    elif method == "adaptive_bspline":
        c = p[:k]
        internal = ordered_knots(p[k:])[1:-1]
        y = spline_eval(u, c, internal)

    elif method == "pchip":
        y = PchipInterpolator(
            np.linspace(0, 1, k), p
        )(u)

    elif method == "adaptive_pchip":
        c = p[:k]
        knots = ordered_knots(p[k:])
        y = PchipInterpolator(knots, c)(u)

    elif method == "rf5":
        c = p[:k]
        knots = ordered_knots(p[k:])
        y = PchipInterpolator(knots, c)(u)

    elif method == "rbf":
        a = p[:k]
        c = p[k:2*k]
        s = np.exp(p[2*k:])
        y = np.exp(
            -0.5 * (
                (u[:, None] - c[None, :])
                / s[None, :]
            ) ** 2
        ) @ a

    elif method == "beta":
        amp, aa, bb = p
        a, b = np.exp(aa), np.exp(bb)
        v = np.clip(u, EPS, 1-EPS)
        mode = a / (a + b)

        logy = (
            a * np.log(v / mode)
            + b * np.log((1-v) / (1-mode))
        )
        y = amp * np.exp(logy)
        y[(u == 0) | (u == 1)] = 0

    else:
        raise ValueError(method)

    return np.maximum(y, 0)


def initialize(method, k, u, q):
    if method in (
        "polynomial", "chebyshev",
        "legendre", "fourier", "dct"
    ):
        p = np.linalg.lstsq(
            basis(method, u, k), q, rcond=None
        )[0]
        return (
            np.clip(p, -100, 100),
            np.full(k, -100.),
            np.full(k, 100.)
        )

    if method == "beta":
        return (
            np.array([1., 0., 0.]),
            np.array([0., -3., -3.]),
            np.array([3., 4., 4.])
        )

    if method == "rbf":
        return (
            np.r_[
                np.full(k, 1./k),
                np.linspace(0, 1, k),
                np.full(k, np.log(0.2))
            ],
            np.r_[
                np.zeros(k),
                np.zeros(k),
                np.full(k, -5.)
            ],
            np.r_[
                np.full(k, 3.),
                np.ones(k),
                np.full(k, 1.)
            ]
        )

    c = np.interp(
        np.linspace(0, 1, k), u, q
    )
    c = np.clip(c, 0, 3)

    if method == "adaptive_bspline":
        n = max(k - 4, 0)
    elif method in ("adaptive_pchip", "rf5"):
        n = k - 2
    else:
        n = 0

    return (
        np.r_[c, np.zeros(n)],
        np.r_[np.zeros(k), np.full(n, -5.)],
        np.r_[np.full(k, 3.), np.full(n, 5.)]
    )


def fit_model(
    method, k, u, q,
    geometry_weight=0.,
    smooth_weight=0.,
    seed=0,
    budget=150
):
    rng = np.random.default_rng(seed)

    p0, lo, hi = initialize(method, k, u, q)

    target_h = max(float(q.max()), EPS)
    target_a = max(float(trapezoid(q, u)), EPS)

    def residual(p):
        pred = predict(method, k, p, u)
        dense = predict(method, k, p, GRID)

        parts = [
            (pred - q) / np.sqrt(len(q))
        ]

        if geometry_weight > 0:
            g = np.array([
                (dense.max() - target_h) / target_h,
                (trapezoid(dense, GRID) - target_a)
                / target_a
            ])
            parts.append(
                np.sqrt(geometry_weight) * g
            )

        if smooth_weight > 0:
            curvature = np.diff(dense, n=2)
            parts.append(
                np.sqrt(smooth_weight)
                * curvature * len(GRID)
            )

        return np.concatenate(parts)

    # Same residual-evaluation limit for every fit.
    if seed != 0:
        p0 = np.clip(
            p0 + rng.normal(0, 0.02, len(p0)),
            lo + EPS, hi - EPS
        )

    result = least_squares(
        residual,
        p0,
        bounds=(lo, hi),
        max_nfev=budget,
        ftol=1e-7,
        xtol=1e-7,
        gtol=1e-7
    )

    return result.x, int(result.nfev)


def evaluate(u, q, pred, dense, H, W):
    q = np.asarray(q)
    pred = np.asarray(pred)

    error = pred - q

    a_true = trapezoid(q, u)
    a_pred = trapezoid(dense, GRID)

    h_true = q.max()
    h_pred = dense.max()

    eh = abs(h_pred - h_true) / max(h_true, EPS)
    ea = abs(a_pred - a_true) / max(a_true, EPS)

    return {
        "shape_error": float(np.sqrt(np.mean(error**2))),
        "mae_um": float(np.mean(np.abs(error)) * H),
        "rmse_um": float(np.sqrt(np.mean(error**2)) * H),
        "max_error_um": float(np.max(np.abs(error)) * H),
        "depth_error": float(eh),
        "area_error": float(ea),
        "geometry_error": float((eh + ea) / 2),
        "depth_pred_um": float(h_pred * H),
        "area_pred_um2": float(a_pred * H * W),
        "width_um": float(W),
        "roughness": float(
            np.mean(np.diff(dense, n=2)**2)
        )
    }


def robustness(
    method, k, u, q, p,
    gw, sw, sigma, seed,
    repeats=3, budget=100
):
    rng = np.random.default_rng(seed)
    base = predict(method, k, p, GRID)

    errors = []

    for j in range(repeats):
        perturbed = np.maximum(
            q + rng.normal(0, sigma, len(q)), 0
        )

        pp, _ = fit_model(
            method, k, u, perturbed,
            gw, sw,
            seed=seed+j+1,
            budget=budget
        )

        yp = predict(method, k, pp, GRID)

        errors.append(
            np.sqrt(np.mean((yp-base)**2))
        )

    return float(np.mean(errors))


def admissible(method, k, n):
    if method in ("bspline", "adaptive_bspline"):
        if k < 4:
            return False

    if method == "beta" and k != 3:
        return False

    return model_dim(method, k) < n


def task_key(task):
    return hashlib.sha256(
        json.dumps(
            task, sort_keys=True
        ).encode()
    ).hexdigest()[:24]


def run_task(task):
    stage = task["stage"]
    tid = task_key(task)
    out = RUNS / stage / f"{tid}.json"

    if out.exists():
        old = json.loads(out.read_text())
        if old.get("status") == "DONE":
            return "SKIP", tid

    start = time.perf_counter()

    try:
        d = load_profile(task["key"])

        u = d["u"].astype(float)
        q = d["q"].astype(float)

        H = float(d["H"])
        W = float(d["W"])

        sigma = float(d["noise_um"]) / H

        method = task["method"]
        k = task["k"]
        gw = task.get("gw", 0.)
        sw = task.get("sw", 0.)
        seed = task["seed"]
        budget = task["budget"]

        rng = np.random.default_rng(seed)

        fit_u = u.copy()
        fit_q = q.copy()

        if stage == "E55":
            fit_q = np.maximum(
                fit_q + rng.normal(
                    0, task["noise"] * sigma, len(q)
                ), 0
            )

        if stage == "E56":
            # Simulated localization perturbation.
            # Actual rater boundaries are evaluated separately.
            left = task["left"]
            right = task["right"]

            xx = d["original_x_um"]
            yy = d["signed_depth_um"]
            valid = d["valid"].astype(bool)

            l = int(d["left_index"]) + left
            r = int(d["right_index"]) + right

            l = max(0, l)
            r = min(len(xx)-1, r)

            if r-l < 4:
                raise ValueError("Degenerate perturbed ROI")

            idx = np.arange(l, r+1)
            idx = idx[valid[idx]]

            if len(idx) < 5:
                raise ValueError("Insufficient ROI support")

            xl, xr = xx[idx[0]], xx[idx[-1]]
            fit_u = (xx[idx]-xl) / (xr-xl)
            fit_q = np.maximum(yy[idx], 0) / H

        if stage == "E58":
            # Within-profile held-out observations.
            # Not independent longitudinal A/B sections.
            test = np.arange(
                1 + task["fold"], len(u)-1, 3
            )
            train = np.setdiff1d(
                np.arange(len(u)), test
            )

            if len(test) == 0:
                raise ValueError("Empty held-out set")

            fit_u = u[train]
            fit_q = q[train]

        if not admissible(method, k, len(fit_u)):
            atomic_json(out, {
                **task,
                "status": "INELIGIBLE",
                "reason": "parameter_count"
            })
            return "INELIGIBLE", tid

        p, nfev = fit_model(
            method, k, fit_u, fit_q,
            gw, sw, seed, budget
        )

        pred = predict(method, k, p, u)
        dense = predict(method, k, p, GRID)

        if stage == "E56":
            # Evaluate in the original physical coordinates.
            original_x = d["x_um"]

            def physical_predict(x):
                uu = (x-xl)/(xr-xl)
                inside = (uu >= 0) & (uu <= 1)
                result = np.zeros_like(uu)
                result[inside] = predict(
                    method, k, p, uu[inside]
                )
                return result

            pred = physical_predict(original_x)
            dense = physical_predict(
                original_x[0] + GRID * W
            )

        metrics = evaluate(
            u, q, pred, dense, H, W
        )

        if stage == "E58":
            metrics["heldout_rmse_um"] = float(
                np.sqrt(np.mean(
                    (pred[test]-q[test])**2
                )) * H
            )

        if stage in ("E53", "E54", "E57"):
            rob = robustness(
                method, k, fit_u, fit_q, p,
                gw, sw, sigma,
                seed_of(task["key"], seed, "rob"),
                repeats=task.get("repeats", 3),
                budget=budget
            )
        else:
            rob = None

        result = {
            **task,
            **metrics,
            "status": "DONE",
            "task_id": tid,
            "complexity": complexity(method, k),
            "free_shape_parameters": model_dim(method, k),
            "robustness_error": rob,
            "coefficients": p.tolist(),
            "prediction": dense.tolist(),
            "nfev": nfev,
            "elapsed_sec": time.perf_counter()-start
        }

        atomic_json(out, result)
        return "DONE", tid

    except Exception as exc:
        atomic_json(out, {
            **task,
            "status": "FAILED",
            "error": str(exc),
            "traceback": traceback.format_exc()
        })
        return "FAILED", tid


def make_plan(mode):
    manifest = pd.read_csv(DATA / "manifest.csv")

    if mode == "smoke":
        manifest = manifest.iloc[[0, -1]]
        ks = [3, 4]
        seeds = [0]
        weights = [0., 1.]
        smooths = [0.]
        budget = 60
        repeats = 1
    else:
        ks = list(range(2, 11))
        seeds = [0, 11, 23]
        weights = [0., 0.1, 1., 10.]
        smooths = [0., 0.001, 0.01]
        budget = 150
        repeats = 3

    plan = []

    for row in manifest.to_dict("records"):
        key = row["key"]
        n = int(row["n_points"])

        for method, k, seed in itertools.product(
            METHODS, ks, seeds
        ):
            if not admissible(method, k, n):
                continue

            base = {
                "key": key,
                "profile_id": row["id"],
                "specimen": row["specimen"],
                "method": method,
                "k": k,
                "seed": seed,
                "budget": budget,
                "repeats": repeats,
                "gw": 0.,
                "sw": 0.
            }

            plan.append({**base, "stage": "E50"})

            if method in (
                "bspline", "adaptive_bspline",
                "pchip", "adaptive_pchip", "rf5"
            ):
                plan.append({**base, "stage": "E51"})

            for gw in weights:
                plan.append({
                    **base, "stage": "E52", "gw": gw
                })

            for gw, sw in itertools.product(
                weights, smooths
            ):
                plan.append({
                    **base,
                    "stage": "E53",
                    "gw": gw,
                    "sw": sw
                })

            plan.append({
                **base, "stage": "E54",
                "gw": 1., "sw": 0.001
            })

            for noise in [0.5, 1., 2., 4.]:
                plan.append({
                    **base, "stage": "E55",
                    "noise": noise,
                    "gw": 1.
                })

            for left, right in [
                (-1, 1), (1, -1),
                (-2, 2), (2, -2),
                (1, 1), (-1, -1)
            ]:
                plan.append({
                    **base, "stage": "E56",
                    "left": left, "right": right,
                    "gw": 1.
                })

            plan.append({
                **base, "stage": "E57",
                "gw": 1.
            })

            for fold in range(3):
                plan.append({
                    **base, "stage": "E58",
                    "fold": fold, "gw": 1.
                })

    return plan


def run(mode, workers, stages):
    plan = make_plan(mode)

    if stages:
        plan = [
            t for t in plan if t["stage"] in stages
        ]

    atomic_json(
        ROOT / f"plan_{mode}.json", plan
    )

    print(
        f"[PLAN] mode={mode} "
        f"tasks={len(plan)} workers={workers}",
        flush=True
    )

    pending = []

    for task in plan:
        p = RUNS / task["stage"] / (
            task_key(task) + ".json"
        )

        if p.exists():
            status = json.loads(
                p.read_text()
            ).get("status")

            if status in ("DONE", "INELIGIBLE"):
                continue

        pending.append(task)

    done = len(plan)-len(pending)
    failed = 0
    start = time.perf_counter()

    print(
        f"[RESUME] completed={done} "
        f"pending={len(pending)}",
        flush=True
    )

    with ProcessPoolExecutor(
        max_workers=workers
    ) as executor:

        futures = {
            executor.submit(run_task, t): t
            for t in pending
        }

        for future in as_completed(futures):
            task = futures[future]

            try:
                status, tid = future.result()
            except Exception:
                status = "FAILED"

            done += 1
            failed += int(status == "FAILED")

            elapsed = time.perf_counter()-start
            rate = (
                done-(len(plan)-len(pending))
            ) / max(elapsed, EPS)

            eta = (len(plan)-done) / max(rate, EPS)

            print(
                f"[{status}] "
                f"{done}/{len(plan)} "
                f"({100*done/max(len(plan),1):.2f}%) "
                f"{task['stage']} "
                f"{task['profile_id']} "
                f"{task['method']} "
                f"k={task['k']} "
                f"failed={failed} "
                f"ETA={eta/60:.1f}min",
                flush=True
            )


def pareto_mask(values):
    values = np.asarray(values, dtype=float)
    n = len(values)
    keep = np.ones(n, dtype=bool)

    for i in range(n):
        dominated = (
            np.all(values <= values[i], axis=1)
            & np.any(values < values[i], axis=1)
        )
        keep[i] = not np.any(dominated)

    return keep


def collect():
    records = []

    for p in RUNS.glob("E*/*.json"):
        obj = json.loads(p.read_text())
        records.append(obj)

    return pd.DataFrame(records)


def statistics():
    STATS.mkdir(exist_ok=True)

    df = collect()

    if df.empty:
        raise RuntimeError("No experiment results")

    df.to_csv(STATS / "all_runs.csv", index=False)

    good = df[df["status"] == "DONE"].copy()

    if good.empty:
        raise RuntimeError("No successful runs")

    print("\n========== STATUS ==========")
    print(pd.crosstab(df.stage, df.status))

    metrics = [
        "shape_error",
        "mae_um",
        "rmse_um",
        "depth_error",
        "area_error",
        "geometry_error",
        "complexity",
        "elapsed_sec"
    ]

    summary = good.groupby(
        ["stage", "method", "complexity"]
    )[metrics].agg(["mean", "median", "std", "count"])

    summary.to_csv(STATS / "summary.csv")

    # Pareto front is constructed separately per profile.
    front = []

    moo = good[good.stage == "E53"].dropna(
        subset=OBJECTIVES
    )

    for key, group in moo.groupby("key"):
        mask = pareto_mask(
            group[OBJECTIVES].to_numpy()
        )
        front.append(group.loc[mask])

    if front:
        pd.concat(front).to_csv(
            STATS / "pareto_fronts.csv",
            index=False
        )

    # Predefined illustrative admissibility thresholds.
    # Must be justified by metrology before publication.
    selected = []

    for key, group in good[
        good.stage == "E54"
    ].groupby("key"):

        eligible = group[
            (group.shape_error <= 0.05)
            & (group.depth_error <= 0.05)
            & (group.area_error <= 0.05)
            & (group.robustness_error <= 0.05)
        ]

        if len(eligible):
            best = eligible.sort_values([
                "complexity", "shape_error"
            ]).iloc[0].to_dict()

            best["admissible"] = True
        else:
            best = group.sort_values([
                "geometry_error", "shape_error"
            ]).iloc[0].to_dict()

            best["admissible"] = False

        selected.append(best)

    if selected:
        pd.DataFrame(selected).to_csv(
            STATS / "minimal_representations.csv",
            index=False
        )

    # Aggregate first by specimen to avoid counting
    # repeated optimizer runs as independent samples.
    specimen = good.groupby([
        "stage", "method", "complexity", "specimen"
    ])[[m for m in metrics if m != "complexity"]].median().reset_index()

    specimen.to_csv(
        STATS / "specimen_summary.csv",
        index=False
    )

    print("\n========== SUMMARY ==========")
    print(
        good.groupby("stage").size().to_string()
    )
    print("Successful runs:", len(good))
    print("Specimens:", good.specimen.nunique())
    print("Statistics:", STATS)


def status():
    df = collect()

    if df.empty:
        print("No runs")
        return

    print(pd.crosstab(df.stage, df.status))

    for p in sorted(ROOT.glob("plan_*.json")):
        plan = json.loads(p.read_text())
        completed = 0

        for t in plan:
            f = RUNS / t["stage"] / (
                task_key(t)+".json"
            )
            if f.exists():
                s = json.loads(f.read_text()).get(
                    "status"
                )
                completed += int(
                    s in ("DONE", "INELIGIBLE")
                )

        print(
            f"{p.name}: {completed}/{len(plan)} "
            f"({100*completed/max(len(plan),1):.2f}%)"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "command",
        choices=["run", "plan", "stats", "status"]
    )

    parser.add_argument(
        "--mode",
        choices=["smoke", "full"],
        default="smoke"
    )

    parser.add_argument(
        "--workers", type=int, default=8
    )

    parser.add_argument(
        "--stages", nargs="*", default=[]
    )

    args = parser.parse_args()

    if args.command == "run":
        run(args.mode, args.workers, args.stages)

    elif args.command == "plan":
        plan = make_plan(args.mode)

        if args.stages:
            plan = [
                t for t in plan
                if t["stage"] in args.stages
            ]

        print(
            pd.DataFrame(plan)
            .groupby("stage").size().to_string()
        )
        print("TOTAL:", len(plan))

    elif args.command == "stats":
        statistics()

    elif args.command == "status":
        status()
