from surface import *
from approx import choose, props, moo, basis
import pandas as pd, time, json, itertools, resource, sys
from pathlib import Path
from functools import lru_cache
from scipy import stats
from PIL import ImageDraw


@lru_cache(2)
def background(f):
    return load(Path(f))[0]


def write_mask(path, m, ok):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.where(ok, m, 255).astype("uint8")).save(path)


def real(f, out, quick):
    f = Path(f)
    z, dx, dy = load(f)
    ok = np.isfinite(z)
    angle, aniso = orient(fill(z))
    name = f.stem + "_" + sha(f)[:10]
    base = dict(
        file=str(f),
        uid=name,
        sha=sha(f),
        dx=dx,
        dy=dy,
        valid=ok.mean(),
        angle=angle,
        anisotropy=aniso,
        roughness=np.nanstd(z),
        unit="um" if f.suffix.lower() == ".sur" else "robust_scale",
    )
    t = time.perf_counter()
    for m in [
        "full",
        "single",
        "horizontal",
        "no_reference",
        "no_local",
        "no_confidence",
        "no_refine",
        "no_filter",
    ]:
        a = segment(z, m)
        dt = time.perf_counter() - t
        if m == "full":
            write_mask(out / "MASKS" / (name + ".png"), a, ok)
            candidate = gated(a)
            write_mask(out / "STRICT" / (name + ".png"), candidate, ok)
            yield dict(
                **base,
                method="strict",
                seconds=time.perf_counter() - t,
                foreground=candidate.sum() / ok.sum(),
                components=nd.label(candidate)[1],
            )
            low = segment(z, factor=1.2)
            high = segment(z, factor=0.8)
            write_mask(out / "UNCERTAINTY" / (name + ".png"), low ^ high, ok)
        yield dict(
            **base,
            method=m,
            seconds=dt,
            foreground=a.sum() / ok.sum(),
            components=nd.label(a)[1],
            disagreement=(low ^ high).sum() / ok.sum() if m == "full" else np.nan,
        )
        t = time.perf_counter()
    if not quick:
        for m, a in classical(z):
            dt = time.perf_counter() - t
            yield dict(
                **base,
                method=m,
                seconds=dt,
                foreground=(a & ok).sum() / ok.sum(),
                components=nd.label(a & ok)[1],
            )
            t = time.perf_counter()


def stress(z, t, a, meta, i):
    rng = np.random.default_rng(i)
    for key, vals in [
        ("noise", [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]),
        ("holes", [0.01, 0.05, 0.1, 0.2, 0.4]),
        ("impulse", [0.001, 0.005, 0.01, 0.02, 0.05]),
        ("blur", [0.5, 1, 2, 4]),
        ("rotation", [15, 30, 45, 60, 90]),
        ("tilt", [0.5, 1, 2, 5]),
        ("scale", [2, 4, 8]),
        ("reference", [0.01, 0.02, 0.05, 0.1]),
        ("combined", [1]),
    ]:
        for v in vals:
            b = z.copy()
            y = t.copy()
            h = meta["depth"]
            if key == "noise":
                b += rng.normal(0, h * v, b.shape)
            if key == "holes":
                b[rng.random(b.shape) < v] = np.nan
            if key == "impulse":
                b += (rng.random(b.shape) < v) * rng.choice([-h, h], b.shape)
            if key == "blur":
                b = nd.gaussian_filter(b, v)
            if key == "rotation":
                b = nd.rotate(b, v, reshape=False, cval=np.nan, order=1)
                y = nd.rotate(y, v, reshape=False, order=0)
            if key == "tilt":
                b += np.arange(len(b)) * np.tan(np.deg2rad(v))
            if key == "scale":
                b = nd.zoom(nd.zoom(b, 1 / v, order=1), v, order=1)
            if key == "reference":
                b += h * v * np.cos(np.linspace(-np.pi, np.pi, len(b)))
            if key == "combined":
                b = nd.gaussian_filter(b, 1) + rng.normal(0, h * 0.1, b.shape)
                b[rng.random(b.shape) < 0.1] = np.nan
            yield dict(stress=key, level=v, **score(segment(b), y, np.isfinite(b)))


def refs(z, a, t):
    y, x = np.indices(z.shape) / len(z)
    for m in [
        "linear",
        "poly",
        "robust",
        "ransac",
        "loess",
        "closing",
        "rolling",
        "quantile",
        "spline",
        "adaptive",
    ]:
        B = np.stack([x * 0 + 1, x, y, x * y, x * x, y * y], 2).reshape(-1, 6)
        if m == "linear":
            B = B[:, :3]
        if m in ["linear", "poly", "robust", "ransac"]:
            ok = np.ones(z.size, bool)
            v = z.ravel()
            if m == "ransac":
                rng = np.random.default_rng(42)

                def trial():
                    j = rng.choice(len(v), 12, replace=False)
                    return abs(v - B @ np.linalg.lstsq(B[j], v[j], rcond=None)[0])

                r = min([trial() for _ in range(32)], key=lambda u: np.median(u))
                ok = r <= 2 * scale(r)
            for _ in range(5 if m == "robust" else 1):
                u = B @ np.linalg.lstsq(B[ok], v[ok], rcond=None)[0]
                ok = abs(v - u) < 2 * scale(v - u)
            ref = u.reshape(z.shape)
        if m == "loess":
            # symmetric local linear smoother on a regular grid, interior
            w = np.maximum(0, 1 - abs(np.arange(-18, 19) / 18) ** 3) ** 3
            w /= w.sum()
            ref = nd.convolve1d(nd.convolve1d(z, w, 0), w, 1)
        if m == "closing":
            ref = nd.grey_closing(z, size=33)
        if m == "rolling":
            try:
                from skimage.restoration import rolling_ball
            except ImportError:
                continue
            ref = -rolling_ball(-z, radius=14)
        if m == "quantile":
            ref = nd.percentile_filter(z, 70, size=15)
        if m == "spline":
            from scipy.interpolate import RectBivariateSpline

            u = np.arange(len(z))
            j = u[4::8]
            ref = RectBivariateSpline(j, j, nd.median_filter(z, 7)[np.ix_(j, j)])(u, u)
        if m == "adaptive":
            ref = nd.gaussian_filter(fill(np.where(segment(z), np.nan, z)), 2)
        yield dict(
            method=m,
            mae=abs(ref - a).mean(),
            inside_mae=abs(ref[t] - a[t]).mean() if t.any() else np.nan,
        )


def interval(m):
    lab, n = nd.label(m)
    if not n:
        return None
    ids = max((np.where(lab == i)[0] for i in range(1, n + 1)), key=len)
    return ids[0], ids[-1] + 1


def profile(z, l, r):
    a = z[max(0, l - 10) : l]
    b = z[r : r + 10]
    if (
        min(len(a), len(b)) < 3
        or r - l < 6
        or not np.isfinite(z[max(0, l - 10) : r + 10]).all()
    ):
        return
    ref = np.interp(
        np.arange(l, r),
        [l - (len(a) + 1) / 2, r + (len(b) - 1) / 2],
        [np.median(a), np.median(b)],
    )
    return np.maximum(ref - z[l:r], 0)


def endtoend(z, t, a, preds):
    y = len(z) // 2
    if not t[y].any():
        return
    gt = (a - z)[y]
    truth = interval(t[y])
    for m, p in dict(oracle=t, **preds).items():
        span = interval(p[y])
        q = profile(z[y], *span) if span else None
        for fit in ["quartic", "spline", "bern", "adaptive", "constrained"]:
            dest = np.zeros_like(gt)
            good = q is not None and q.max() > 0
            if good:
                if fit == "quartic":
                    pool, choice = choose(q)
                j = {
                    "quartic": 0,
                    "spline": next(
                        i for i, v in enumerate(pool) if v[0]["method"] == "spline"
                    ),
                    "bern": next(
                        i for i, v in enumerate(pool) if v[0]["method"] == "bern"
                    ),
                    "adaptive": choice["unconstrained"],
                    "constrained": choice["full"],
                }[fit]
                dest[slice(*span)] = pool[j][1]
            yield dict(
                method=m,
                fit=fit,
                usable=int(good),
                width_ae_px=abs(
                    (span[1] - span[0] if span else 0) - (truth[1] - truth[0])
                ),
                **props(dest, gt),
            )


def sim(i, bg, quick):
    z, t, a, meta = synth(i, background(bg) if bg else None)
    ctx = dict(case=i, domain="injection" if bg else "synthetic", background=bg, **meta)
    pred = {}
    for m in (
        [
            "full",
            "otsu",
            "single",
            "no_confidence",
            "no_filter",
            "horizontal",
            "no_reference",
            "no_local",
            "no_refine",
        ]
        if i < 200
        else ["full", "otsu"]
    ):
        pred[m] = segment(z, m)
    pred["strict"] = gated(pred["full"])
    if i < (2 if quick else 100):
        pred.update(dict(classical(z)))
    for m, p in pred.items():
        yield dict(
            kind="simulation",
            **ctx,
            method=m,
            detected=int(p.any()),
            **score(p, t, extra=i < 200),
        )
    if i < (3 if quick else 200):
        for d in stress(z, t, a, meta, i):
            yield dict(kind="stress", **ctx, **d)
        for d in refs(z, a, t):
            yield dict(kind="reference", **ctx, **d)
        for d in endtoend(z, t, a, pred):
            yield dict(kind="propagation", **ctx, **d)
        for f, r in itertools.product([0.75, 1, 1.25], [0.5, 1, 1.5]):
            yield dict(
                kind="sweep",
                **ctx,
                factor=f,
                radius=r,
                **score(segment(z, factor=f, radius=r), t),
            )


def profiles(f, run, quick):
    z, dx, dy = load(f)
    table = pd.read_csv(run / f.stem / "edges.csv")
    table = table[(table.near_crossing == 0) & (table.one_sided == 0)]
    for d in table.sample(frac=1, random_state=42).itertuples():
        v = d.direction == "V"
        step = dx if v else dy
        l, r = np.rint(np.array([d.left_um, d.right_um]) / step + 0.5).astype(int)
        row = (z if v else z.T)[d.index]
        if (
            r - l < 13
            or l < 20
            or r > len(row) - 20
            or not np.isfinite(row[l - 20 : r + 20]).all()
        ):
            continue
        y = profile(row, l, r)
        if y is None or y.max() < 1e-6:
            continue
        yield (
            row,
            l,
            r,
            dict(
                uid=f.stem,
                group=f.stem.split("_")[0],
                track=d.track,
                direction=d.direction,
                row=d.index,
                step=step,
            ),
        )


def fits(f, run, quick):
    for idx, (row, l, r, ctx) in enumerate(
        itertools.islice(profiles(f, run, quick), 2 if quick else 24)
    ):
        y = profile(row, l, r)
        pool, ch = choose(y, True)
        for j, (d, p, c) in enumerate(pool):
            yield dict(kind="basis", **ctx, **d, coef=json.dumps(c.tolist()))
        for m, j in ch.items():
            yield dict(kind="ablation", **ctx, variant=m, **pool[j][0])
        for shift in [1, 2, 3, 5, 10]:
            for dl, dr in [(-1, 1), (1, -1), (1, 1), (-1, -1)]:
                u, v = l + shift * dl, r + shift * dr
                q = profile(row, u, v)
                out = np.zeros_like(y)
                if q is not None:
                    b, c = choose(q)
                    p = b[c["full"]][1]
                    out[max(l, u) - l : min(r, v) - l] = p[
                        max(l, u) - u : min(r, v) - u
                    ]
                yield dict(
                    kind="perturb",
                    **ctx,
                    shift=shift,
                    dl=dl,
                    dr=dr,
                    usable=int(q is not None),
                    drift=np.mean(abs(out - pool[ch["full"]][1])),
                    **props(out, y),
                )
        if idx == 0:
            for seed in range(1 if quick else 10):
                for d in moo(y, seed, 48 if quick else 240):
                    yield dict(kind="moo", **ctx, **d)
        # Compare odd/even transverse samples on a common normalized coordinate grid
        rng = np.random.default_rng(42 + idx)
        x = np.linspace(-1, 1, len(y))
        B = basis("leg", x, 5)
        A = np.linalg.pinv(B[::2])
        c = A @ y[::2]
        target = np.linalg.pinv(B[1::2]) @ y[1::2]
        res = y[::2] - B[::2] @ c
        for m in ["bootstrap", "block", "mc", "boundary", "delta"]:
            if m == "delta":
                sd = np.sqrt((A * A).sum(1)) * np.std(res, ddof=1)
            elif m == "boundary":
                cs = []
                for a, b in itertools.product(range(-2, 3), repeat=2):
                    q = profile(row, l + a, r + b)
                    cs.append(
                        np.linalg.lstsq(
                            basis("leg", np.linspace(-1, 1, len(q)), 5), q, rcond=None
                        )[0]
                    )
                sd = np.std(cs, axis=0)
            else:
                ids = rng.integers(len(res), size=(128, len(res)))
                if m == "block":
                    ids = (
                        np.repeat(ids[:, ::3], 3, 1)[:, : len(res)]
                        + np.arange(len(res)) % 3
                    ) % len(res)
                noise = res[ids] if m != "mc" else rng.normal(0, np.std(res), ids.shape)
                sd = np.std(noise @ A.T, 0)
            yield dict(
                kind="uncertainty",
                **ctx,
                method=m,
                residual=json.dumps(abs(c - target).tolist()),
                sd=json.dumps(sd.tolist()),
                joint_coverage=int(np.all(abs(c - target) <= 1.96 * sd)),
                avg_width=3.92 * sd.mean(),
            )


def calibrate(d):
    rows = []
    for m, g in d.groupby("method"):
        for name, h in g.groupby("group"):
            train = g[g.group != name]

            def noncon(t):
                return np.max(
                    np.array(t.residual.map(json.loads).tolist())
                    / np.maximum(np.array(t.sd.map(json.loads).tolist()), 1e-7),
                    1,
                )

            if train.empty:
                continue
            scores = (
                pd.Series(noncon(train), index=train.index)
                .groupby(train.group)
                .max()
                .sort_values()
                .values
            )
            level = int(np.ceil(0.90 * (len(scores) + 1)))
            if level > len(scores):
                continue
            q = scores[level - 1]
            rows.append(
                dict(
                    method=m,
                    group=name,
                    cal_groups=len(scores),
                    q=q,
                    simultaneous=int(max(noncon(h)) <= q),
                    width=np.mean(
                        np.maximum(np.array(h.sd.map(json.loads).tolist()), 1e-7)
                    )
                    * 2
                    * q,
                )
            )
    return pd.DataFrame(rows)
