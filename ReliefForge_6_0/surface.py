import numpy as np, struct, hashlib, re
from scipy import ndimage as nd
from scipy.sparse.csgraph import maximum_flow
from PIL import Image


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def load(f):
    if f.suffix.lower() == ".sur":
        b = f.read_bytes()
        bits, lo, hi, w, h, n, dx, dy, dz = struct.unpack_from("<hiiiii3f", b, 98)
        if not (
            b.startswith(b"DIGITAL SURF")
            and bits == 32
            and w * h == n
            and min(dx, dy, dz) > 0
        ):
            raise ValueError(f)
        z = np.frombuffer(b[-4 * n :], "<i4").reshape(h, w).astype(float)
        z[(z < lo) | (z > hi)] = np.nan
        return (z - np.nanmedian(z)) * dz, dx, dy
    z = np.load(f, allow_pickle=False)
    if z.ndim != 2:
        raise ValueError(f)
    bad = (z == np.iinfo(z.dtype).max) if z.dtype.kind == "u" else ~np.isfinite(z)
    z = z.astype(float)
    z[bad] = np.nan
    return (z - np.nanmedian(z)) / scale(z), 1.0, 1.0


def scale(z):
    return max(float(np.nanmedian(abs(z - np.nanmedian(z)))) * 1.4826, 1e-8)


def fill(z):
    ok = np.isfinite(z)
    if not ok.any():
        raise ValueError("no observed pixels")
    return (
        z
        if ok.all()
        else z[
            tuple(
                nd.distance_transform_edt(
                    ~ok, return_distances=False, return_indices=True
                )
            )
        ]
    )


def otsu(z):
    h, b = np.histogram(z, 128)
    p = h.cumsum()[:-1]
    q = (h * b[:-1]).cumsum()
    return b[
        1
        + np.argmax(
            (q[:-1] * h.sum() - q[-1] * p) ** 2 / np.maximum(p * (h.sum() - p), 1)
        )
    ]


def orient(z):
    y, x = np.gradient(nd.gaussian_filter(z, 1))
    v = np.mean((x + 1j * y) ** 2)
    return float((90 + np.angle(v) * 90 / np.pi) % 180), float(
        abs(v) / (np.mean(x * x + y * y) + 1e-12)
    )


def clean(m, minimum):
    c, n = nd.label(m, np.ones((3, 3)))
    keep = np.bincount(c.ravel()) >= minimum
    keep[0] = False
    return keep[c]


def segment(z, mode="full", factor=1.0, radius=1.0):
    valid = np.isfinite(z)
    a = fill(z)
    if mode == "otsu":
        return valid & (a < otsu(a[valid]))
    if mode == "flat":
        a = np.full_like(a, np.median(a))
    noise = max(scale(np.diff(a, axis=1)), scale(np.diff(a, axis=0))) * 0.707
    best = np.zeros_like(a)
    votes = np.zeros(a.shape, np.uint8)
    for r in [8] if mode == "single" else [4, 10, 22]:
        r = max(2, int(r * radius))
        size = 2 * r + 1
        ref = nd.maximum_filter1d(a, size, axis=1)
        ref = nd.minimum_filter1d(ref, size, axis=1)
        if mode != "horizontal":
            v = nd.minimum_filter1d(nd.maximum_filter1d(a, size, axis=0), size, axis=0)
            ref = np.maximum(ref, v)
        if mode == "no_reference":
            ref = nd.uniform_filter(a, size)
        d = nd.gaussian_filter(ref - a, 0.8)
        m = nd.uniform_filter(d, 2 * size + 1)
        std = np.sqrt(np.maximum(0, nd.uniform_filter(d * d, 2 * size + 1) - m * m))
        score = (d - 0.52 * m) / (noise + 0.42 * std + 1e-9)
        if mode == "no_local":
            score = d / (noise + 0.42 * np.std(d) + 1e-9)
        votes += score > 1.75 * factor
        best = np.maximum(best, score)
    seed = (best > 2.65 * factor) & valid
    candidate = (best > 1.45 * factor) & valid
    if mode != "no_confidence":
        seed &= votes >= (1 if mode == "single" else 2)
    m = nd.binary_propagation(seed, mask=candidate)
    if mode == "no_refine":
        m = seed
    if mode == "no_filter":
        return m & valid
    lab, n = nd.label(m, np.ones((3, 3)))
    keep = np.zeros(n + 1, bool)
    for k, s in enumerate(nd.find_objects(lab), 1):
        if max(x.stop - x.start for x in s) < 10:
            continue
        y, x = np.where(lab[s] == k)
        if len(y) < 24:
            continue
        u, w = np.linalg.eigvalsh(np.cov(x, y))
        keep[k] = (w + 1) / (u + 1) > 2.0 or len(x) > 180
    return keep[lab] & valid


def classical(z):
    a = fill(z)
    d = nd.uniform_filter(a, 41) - a
    s = np.sqrt(
        np.maximum(0, nd.uniform_filter(d * d, 31) - nd.uniform_filter(d, 31) ** 2)
    )
    yield "otsu", segment(z, "otsu")
    yield "local_threshold", d > nd.uniform_filter(d, 31) + 0.75 * s
    yield "adaptive_gaussian", d > nd.gaussian_filter(d, 6) + 0.6 * s
    yield "niblack", d > nd.uniform_filter(d, 31) + 0.2 * s
    b = (a - a.min()) / (np.ptp(a) + 1e-9)
    sd = np.sqrt(
        np.maximum(0, nd.uniform_filter(b * b, 31) - nd.uniform_filter(b, 31) ** 2)
    )
    yield "sauvola", b < nd.uniform_filter(b, 31) * (1 + 0.2 * (sd / 0.5 - 1))
    bh = nd.grey_closing(a, size=23) - a
    yield "blackhat", bh > otsu(bh)
    h = np.max([nd.gaussian_laplace(a, r) * r * r for r in [1, 2, 4, 8]], axis=0)
    yield "multiscale_log", h > otsu(h)
    y, x = np.gradient(nd.gaussian_filter(a, 2))
    yy, yx = np.gradient(y)
    xx = np.gradient(x)[1]
    h = xx + yy + np.hypot(xx - yy, 2 * yx)
    yield "hessian", h > otsu(h)
    f = np.maximum.reduce(
        [
            nd.gaussian_filter(a, (i, j), order=o)
            for i, j, o in [(5, 2, (0, 2)), (2, 5, (2, 0))]
        ]
    )
    yield "directional", f > otsu(f)
    marker = np.zeros(a.shape, np.int32)
    marker[d <= 0] = 1
    marker[d > np.percentile(d, 94)] = 2
    g = np.hypot(x, y)
    yield (
        "watershed",
        nd.watershed_ift(np.uint8(255 * g / (g.max() + 1e-9)), marker) == 2,
    )
    yield "graph_cut", cut(d / (s + scale(d)))
    try:
        from skimage import filters, feature, segmentation
    except ImportError:
        return
    for name in ["frangi", "sato"]:
        v = getattr(filters, name)(b, sigmas=[1, 2, 4], black_ridges=True)
        yield name, v > otsu(v)
    yield (
        "canny_fill",
        nd.binary_fill_holes(nd.binary_closing(feature.canny(b), iterations=2)),
    )
    yield (
        "chan_vese",
        segmentation.chan_vese(b, max_num_iter=50, init_level_set="checkerboard"),
    )
    v = np.maximum.reduce(
        [abs(filters.gabor(b, 0.09, theta=t)[0]) for t in np.arange(6) * np.pi / 6]
    )
    yield "gabor", v > otsu(v)


def cut(x):
    from scipy.sparse import coo_matrix

    # Graph cut on a bounded coarse grid, exact integer capacities
    k = max(1, int(np.ceil(max(x.shape) / 192)))
    a = x[::k, ::k]
    n = a.size
    i = np.arange(n).reshape(a.shape)
    u = np.r_[i[:-1].ravel(), i[:, :-1].ravel()]
    v = np.r_[i[1:].ravel(), i[:, 1:].ravel()]
    c = np.full(len(u), 18)
    g = coo_matrix(
        (
            np.r_[c, c, np.clip(100 * a.ravel(), 0, 500), np.full(n, 55)].astype(
                np.int32
            ),
            (
                np.r_[u, v, np.full(n, n), i.ravel()],
                np.r_[v, u, i.ravel(), np.full(n, n + 1)],
            ),
        ),
        shape=(n + 2, n + 2),
    ).tocsr()
    from scipy.sparse.csgraph import breadth_first_order

    res = g - maximum_flow(g, n, n + 1).flow
    res.eliminate_zeros()
    p = breadth_first_order(res, n, return_predecessors=False)
    return np.isin(i, p).repeat(k, 0).repeat(k, 1)[: x.shape[0], : x.shape[1]]


def score(m, t, ok=None, extra=False):
    if ok is None:
        ok = np.ones_like(t, bool)
    m = m & ok
    t = t & ok
    tp = (t & m).sum()
    fp = (m & ~t).sum()
    fn = (t & ~m).sum()
    tn = ok.sum() - tp - fp - fn

    def div(x, y):
        return float(x / y) if y else np.nan

    r = dict(
        iou=div(tp, tp + fp + fn),
        dice=div(2 * tp, 2 * tp + fp + fn),
        precision=div(tp, tp + fp),
        recall=div(tp, tp + fn),
        fpr=div(fp, tn + fp),
        specificity=div(tn, tn + fp),
        mcc=div(
            float(tp) * tn - float(fp) * fn,
            np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)),
        ),
        observed=ok.mean(),
    )
    r["balanced_accuracy"] = (r["recall"] + r["specificity"]) / 2
    if extra and m.any() and t.any():
        a = m ^ nd.binary_erosion(m)
        b = t ^ nd.binary_erosion(t)
        x = nd.distance_transform_edt(~a)[b]
        y = nd.distance_transform_edt(~b)[a]
        p, q = (x <= 2).mean(), (y <= 2).mean()
        r.update(
            hd95_px=np.percentile(np.r_[x, y], 95),
            assd_px=np.mean(np.r_[x, y]),
            boundary_f1=div(2 * p * q, p + q) if p + q else 0,
        )
        try:
            from skimage.morphology import skeletonize

            p = t[skeletonize(m)].mean()
            q = m[skeletonize(t)].mean()
            r["cldice"] = div(2 * p * q, p + q) if p + q else 0
        except ImportError:
            pass
    return r


shapes = "gauss super V U trapezoid asym double spline interrupted crossing".split()


def synth(i, bg=None, n=128):
    rng = np.random.default_rng(600000 + i)
    y, x = np.mgrid[:n, :n] - n / 2
    angle = rng.uniform(0, np.pi)
    u = x * np.cos(angle) + y * np.sin(angle)
    v = y * np.cos(angle) - x * np.sin(angle)
    w = rng.choice([3, 5, 8, 12, 16, 24, 32])
    h = rng.choice([0.25, 0.5, 1, 2, 4, 8, 16])
    r = (u - 4 * np.sin(v / 18)) / (w / 2)
    t = np.abs(r)
    k = i % 10
    q = [
        np.exp(-3 * t * t),
        np.exp(-3 * t**4),
        1 - t,
        np.sqrt(np.maximum(0, 1 - t * t)),
        np.minimum(1, 3 * (1 - t)),
        (1 - t) * (1 + 0.8 * r),
        (0.35 + 0.65 * np.sin(4 * r) ** 2) * (1 - t**2),
        np.interp(r, [-1, -0.7, -0.3, 0, 0.4, 0.7, 1], [0, 0.4, 1, 0.65, 0.82, 0.3, 0]),
        (1 - t) * (abs(v) > 9),
        np.maximum(1 - t, 1 - abs(v) / (w / 2)),
    ][k]
    q = np.where((t < 1) | (k == 9), np.maximum(q, 0), 0)
    if i % 23 == 0:
        q *= 0
    if bg is None:
        a = (
            0.002 * x
            + 0.001 * y
            + rng.normal(0, 0.15, x.shape)
            + nd.gaussian_filter(rng.normal(size=x.shape), 3)
        )
    else:
        z = fill(bg)
        j, l = [rng.integers(0, b - n + 1) for b in z.shape]
        a = z[j : j + n, l : l + n].copy()
    return (
        a - h * q,
        q > 0,
        a,
        dict(
            shape=shapes[k],
            width_px=w,
            depth=h,
            angle=angle * 180 / np.pi,
            negative=int(not q.any()),
        ),
    )


def gated(m):
    lab, n = nd.label(m, np.ones((3, 3)))
    keep = np.zeros(n + 1, bool)
    for k, s in enumerate(nd.find_objects(lab), 1):
        a, b = [v.stop - v.start for v in s]
        if max(a, b) < max(16, 0.18 * min(m.shape)):
            continue
        y, x = np.where(lab[s] == k)
        if len(y) < 2:
            continue
        v = np.linalg.eigvalsh(np.cov(x, y))
        keep[k] = (v[1] + 1) / (v[0] + 1) > 3 or (
            len(y) > 0.03 * m.size and len(y) < 0.62 * a * b
        )
    return keep[lab]
