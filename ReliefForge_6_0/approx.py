import numpy as np
from scipy import interpolate as si, special, optimize, fft
from scipy.spatial.distance import cdist


def basis(name, x, k):
    t = (x + 1) / 2
    if name == "poly":
        return np.vander(x, k, increasing=True)
    if name == "leg":
        return np.polynomial.legendre.legvander(x, k - 1)
    if name == "cheb":
        return np.polynomial.chebyshev.chebvander(x, k - 1)
    if name == "bern":
        j = np.arange(k)
        return (
            special.comb(k - 1, j) * t[:, None] ** j * (1 - t[:, None]) ** (k - 1 - j)
        )
    if name == "spline":
        return si.BSpline(
            np.r_[np.zeros(3), np.linspace(0, 1, k - 2), np.ones(3)], np.eye(k), 3
        )(t)
    if name == "rbf":
        return np.exp(-(((t[:, None] - np.linspace(0, 1, k)) * k * 0.7) ** 2))
    if name == "dct":
        return np.cos(np.pi * t[:, None] * np.arange(k))
    if name == "fourier":
        return np.column_stack(
            [np.ones(len(x))]
            + [
                fun(2 * np.pi * t * j)
                for j in range(1, (k + 1) // 2)
                for fun in (np.sin, np.cos)
            ]
        )
    raise KeyError(name)


def props(p, y):
    err = p - y
    h = max(y.max(), 1e-8)
    d = abs(p.max() - y.max()) / h
    a = abs(p.sum() - y.sum()) / max(y.sum(), 1e-8)
    return dict(
        mae=np.mean(abs(err)),
        rmse=np.sqrt(np.mean(err**2)),
        nrmse=np.sqrt(np.mean(err**2)) / h,
        maxae=max(abs(err)),
        depth_error=d,
        area_error=a,
        geometry=(d + a) / 2,
        r2=1 - err @ err / max(1e-9, np.sum((y - y.mean()) ** 2)),
        spectral=np.linalg.norm(abs(fft.rfft(p)) - abs(fft.rfft(y)))
        / max(1e-8, np.linalg.norm(fft.rfft(y))),
    )


def candidates(y, wide=False):
    x = np.linspace(-1, 1, len(y))
    for name in (
        "poly leg cheb bern spline rbf dct fourier".split()
        if wide
        else ["leg", "bern", "spline"]
    ):
        ks = (
            range(3, 14)
            if name in ["poly", "cheb", "leg"]
            else [5, 7, 9, 13, 17, 25, 33, 49, 64]
        )
        if not wide:
            ks = [5, 9]
        for k in ks:
            if (
                k > len(y)
                or (k % 2 == 0 and name == "fourier")
                or (name == "bern" and k > 17)
            ):
                continue
            B = basis(name, x, k)
            for lam in [0, 0.01] if name in ("spline", "bern") else [0]:
                reg = np.diff(np.eye(k), 2, axis=0)
                c = np.linalg.lstsq(
                    np.vstack([B, np.sqrt(lam) * reg]),
                    np.r_[y, np.zeros(k - 2)],
                    rcond=None,
                )[0]
                yield name, k, lam, np.maximum(B @ c, 0), c
    if not wide:
        return
    for k in [5, 9, 13]:
        if k > len(y):
            continue
        for kind in ["pchip", "adaptive_spline"]:
            j = [0, len(y) - 1]
            while len(j) < k:
                e = abs(np.interp(x, x[j], y[j]) - y)
                e[j] = -1
                j = sorted(j + [int(e.argmax())])
            F = si.PchipInterpolator if kind == "pchip" else si.CubicSpline
            yield (
                kind,
                2 * k - 2,
                0,
                np.maximum(F(x[j], y[j])(x), 0),
                np.r_[x[j][1:-1], y[j]],
            )
    for family in ["gaussian", "asym", "super", "mix2", "mix3", "mix4", "mix5"]:

        def func(c):
            if family.startswith("mix"):
                return sum(
                    h * np.exp(-(((x - u) / w) ** 2)) for h, u, w in c.reshape(-1, 3)
                )
            return c[0] * np.exp(
                -(
                    abs(
                        (x - c[1])
                        / (np.where(x < c[1], c[2], c[3]) if family == "asym" else c[2])
                    )
                    ** (c[3] if family == "super" else 2)
                )
            )

        m = int(family[-1]) if family.startswith("mix") else 1
        start = (
            sum(([y.max() / m, u, 0.4] for u in np.linspace(-0.6, 0.6, m) if m > 1), [])
            if m > 1
            else [y.max(), 0, 0.5]
        )
        lb = [0, -1, 0.01] * m
        ub = [max(1, 2 * y.max()), 1, 3] * m
        if family in ("asym", "super"):
            start += [1]
            lb += [0.1]
            ub += [8]
        c = optimize.least_squares(
            lambda c: func(c) - y, start, bounds=(lb, ub), max_nfev=60
        ).x
        yield family, len(c), 0, func(c), c
    try:
        import pywt
    except ImportError:
        return
    coef = pywt.wavedec(y, "haar")
    for k in [4, 8, 16]:
        a = pywt.coeffs_to_array(coef)
        ids = np.argsort(abs(a[0]))[-k:]
        c = np.zeros_like(a[0])
        c[ids] = a[0][ids]
        yield (
            "haar",
            2 * len(ids),
            0,
            np.maximum(
                0,
                pywt.waverec(
                    pywt.array_to_coeffs(c, a[1], output_format="wavedec"), "haar"
                )[: len(y)],
            ),
            np.r_[ids, c[ids]],
        )


def choose(y, wide=False):
    pool = []
    for name, k, lam, p, c in candidates(y, wide):
        d = props(p, y)
        d.update(
            method=name,
            k=k,
            lam=lam,
            stability=np.mean(abs(np.diff(p, 2))) / (y.max() + 1e-8),
            compression=len(y) / k,
        )
        pool.append((d, p, c))
    A = np.array(
        [
            [d["nrmse"], d["geometry"], d["stability"], d["k"] / len(y)]
            for d, p, c in pool
        ]
    )

    def pick(j=None, con=True):
        w = np.array([1.0, 0.6, 0.1, 0.04])
        if j is not None:
            w[j] = 0
        ok = np.array(
            [max(d["depth_error"], d["area_error"]) <= 0.1 for d, _, _ in pool]
        )
        return np.argmin(A @ w + ((~ok) * 1e3 if con and ok.any() else 0))

    return pool, dict(
        full=pick(),
        no_shape=pick(0),
        no_geometry=pick(1, False),
        no_roughness=pick(2),
        no_complexity=pick(3),
        unconstrained=pick(con=False),
    )


def front(F):
    return np.array([not np.any(np.all(F <= v, 1) & np.any(F < v, 1)) for v in F])


def moo(y, seed, budget=240):
    # Joint left/right offsets, discrete basis and order, log10 regularizer
    rng = np.random.default_rng(seed)
    y = y / max(y.max(), 1e-8)
    n = len(y)
    x = np.arange(n)
    noise = rng.normal(size=n) * 0.02

    def objective(t):
        a, b = np.rint(t[:2] * 0.12 * n).astype(int)
        b = n - 1 - b
        j = np.arange(a, b + 1)
        k = min(len(j), 5 + 2 * int(t[3] * 3.999))
        name = ["leg", "bern", "spline"][int(t[2] * 2.999)]
        B = basis(name, np.linspace(-1, 1, len(j)), k)
        R = np.diff(np.eye(k), 2, axis=0)
        A = np.linalg.solve(
            B.T @ B + 10 ** (t[4] * 5 - 4) * R.T @ R + 1e-8 * np.eye(k), B.T
        )
        c = A @ y[j]
        p = np.zeros(n)
        p[j] = np.maximum(B @ c, 0)
        return [
            np.mean(abs(p - y)),
            (abs(p.sum() / max(1e-8, y.sum()) - 1) + abs(p.max() - 1) + 1 - len(j) / n)
            / 3,
            np.linalg.norm(A @ noise[j]) / np.sqrt(k),
            k / n,
        ]

    methods = [
        "shape",
        "sum",
        "weighted",
        "tchebycheff",
        "epsilon",
        "DE",
        "constrained",
    ]
    outputs = {}
    for m in methods:
        w = (
            rng.dirichlet(np.ones(4))
            if m == "weighted"
            else np.array([0.5, 0.3, 0.15, 0.05])
        )
        pop = rng.random((24, 5))
        fs = []
        for i in range(budget):
            j = i % 24
            if i >= 24:
                if m == "DE":
                    a, b, c = pop[rng.choice(24, 3, replace=False)]
                    v = np.clip(a + 0.55 * (b - c), 0, 1)
                else:
                    v = np.clip(
                        pop[j] + rng.normal(size=5) * 0.24 * (1 - i / budget), 0, 1
                    )
            else:
                v = pop[j]
            f = np.array(objective(v))
            loss = {
                "shape": f[0],
                "sum": f.mean(),
                "weighted": w @ f,
                "tchebycheff": max(w * f),
                "epsilon": f[0] + 10 * max(0, f[1] - 0.1),
                "DE": w @ f,
                "constrained": max(w * f) + 10 * max(0, f[1] - 0.1),
            }[m]
            if i < 24:
                fs.append(loss)
            elif loss < fs[j]:
                pop[j] = v
                fs[j] = loss
            outputs.setdefault(m, []).append((v.copy(), f))
    try:
        from pymoo.core.problem import Problem
        from pymoo.optimize import minimize
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.algorithms.moo.nsga3 import NSGA3
        from pymoo.algorithms.moo.moead import MOEAD
        from pymoo.algorithms.moo.spea2 import SPEA2
        from pymoo.algorithms.moo.sms import SMSEMOA

        dirs = np.random.default_rng(42).dirichlet(np.ones(4), 24)

        class P(Problem):
            def __init__(self):
                super().__init__(n_var=5, n_obj=4, xl=0, xu=1)

            def _evaluate(self, X, out, *args, **kw):
                out["F"] = np.array([objective(v) for v in X])
                outputs.setdefault(label, []).extend(zip(X.copy(), out["F"].copy()))

        for alg in [
            NSGA2(pop_size=24),
            NSGA3(ref_dirs=dirs),
            MOEAD(ref_dirs=dirs, n_neighbors=8),
            SPEA2(pop_size=24),
            SMSEMOA(pop_size=24),
        ]:
            label = type(alg).__name__
            minimize(P(), alg, ("n_eval", budget), seed=seed, verbose=False)
    except ImportError:
        pass
    F = {m: np.array([f for v, f in vals[:budget]]) for m, vals in outputs.items()}
    allf = np.unique(np.vstack(list(F.values())), axis=0)
    ref = allf[front(allf)]
    cap = np.maximum(np.max(allf, 0) * 1.01, 1e-6)
    points = rng.random((4096, 4)) * cap
    for m, f in F.items():
        ids = np.flatnonzero(front(f))
        nd = f[ids]
        hit = np.zeros(len(points), bool)
        for v in nd:
            hit |= (v <= points).all(1)
        for choice, loss in [
            ("balanced", nd @ np.array([0.5, 0.3, 0.15, 0.05])),
            ("compact", nd[:, 3] + 10 * np.maximum(0, nd[:, 1] - 0.1)),
            ("constrained", nd[:, 0] + 10 * np.maximum(0, nd[:, 1] - 0.1)),
        ]:
            j = ids[loss.argmin()]
            yield dict(
                method=m,
                selection=choice,
                seed=seed,
                evals=len(f),
                hv_fraction=hit.mean(),
                igd_plus=np.mean(
                    [np.linalg.norm(np.maximum(0, nd - r), axis=1).min() for r in ref]
                ),
                feasible=np.mean(f[:, 1] <= 0.1),
                first_feasible=next(
                    (i + 1 for i, a in enumerate(f) if a[1] <= 0.1), np.nan
                ),
                shape=f[j, 0],
                geometry=f[j, 1],
                stability=f[j, 2],
                complexity=f[j, 3],
                solution=str(outputs[m][j][0].tolist()),
            )
