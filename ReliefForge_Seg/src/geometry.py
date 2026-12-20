"""Geometry and classical controls at native resolution. Training labels are not inputs here."""

import math

import numpy as np
from scipy import ndimage as nd
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.special import expit
from skimage.filters import threshold_otsu
from skimage.morphology import skeletonize
from skimage.segmentation import watershed

from base import check


def nanmed(x):
    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="All-NaN slice encountered", category=RuntimeWarning
        )
        return np.nanmedian(x, axis=0)


def fill(x):
    ok = np.isfinite(x)
    i = np.arange(len(x))
    return np.interp(i, i[ok], x[ok]) if ok.any() else np.zeros(len(x))


def robust(x):
    return np.clip(x / max(1e-8, np.percentile(abs(x), 95)), -2, 2)


def detect(z, dx, pitch=300.0):
    """Only scout transects (every fourth longitudinal position). No analysed rows."""
    scout = z[::4]
    p = fill(nanmed(scout))
    low = smooth(p, 3 / dx) - smooth(p, 45 / dx)
    e = abs(robust(low))
    missing = (~np.isfinite(scout)).mean(0)
    if np.max(missing) > 0.08:
        e = e + 1.6 * missing
    # Prefer broad bands of high local roughness, including raised double rims.
    delta = np.abs(np.diff(scout, axis=1, prepend=scout[:, :1]))
    noise = fill(nanmed(delta))
    energy = smooth(
        e + np.clip((noise - np.median(noise)) / max(0.05, np.percentile(noise, 94)), 0, 1.8) * 0.7,
        7 / dx,
    )
    co = np.arange(len(p)) * dx

    def roll(u):
        return np.interp(u, co, energy, left=np.nan, right=np.nan)

    ph = np.arange(0, pitch, 1.0)
    centers = ph[:, None] + pitch * np.arange(-1, math.ceil(co[-1] / pitch) + 1)
    # Symmetric energy contrast about a putative track axis.
    kern = smooth(energy, 35 / dx) - smooth(energy, 85 / dx)
    scores = np.nanmean(np.interp(centers, co, kern, left=np.nan, right=np.nan), axis=1)
    phase = ph[scores.argmax()]
    best = []
    for c in phase + pitch * np.arange(-1, math.ceil(co[-1] / pitch) + 1):
        if c < 0 or c > co[-1]:
            continue
        shifts = np.arange(-14, 15)
        u = c + shifts
        profile = smooth(low, 3 / dx)
        ss = np.interp(u, co, robust(profile)) + 0.35 * (shifts / 14) ** 2
        # The local trough should lie between roughly symmetric raised edges.
        side = np.arange(5, 75, 3)
        f = roll(u[:, None] + side)
        g = roll(u[:, None] - side)
        v = np.isfinite(f + g)
        sym = np.nansum(abs(f - g), axis=1) / np.maximum(1, v.sum(1))
        ref = u[(ss + 1.5 * sym).argmin()]
        best.append(round(float(np.clip(ref, 0, co[-1])), 2))
    return best, float(phase), float((scores.max() - np.median(scores)) / (1e-6 + scores.std()))


def norm(z, ok):
    if not ok.any():
        return np.zeros(z.shape, "f4")
    a, b = np.percentile(z[ok], [2, 98])
    return np.clip((z - a) / max(b - a, 1e-7), 0, 1).astype("f4")


def filled(z):
    v = np.isfinite(z)
    if v.all():
        return z
    check(v.any(), "No valid measurements")
    return z[tuple(nd.distance_transform_edt(~v, return_distances=False, return_indices=True))]


def flatten(z):
    v = np.isfinite(z)
    y, x = np.indices(v.shape, dtype="f4")
    ix = (slice(None, None, 4),) * 2
    pts = v[ix]
    if pts.sum() < 4:
        return filled(z)
    P = np.stack([x[ix][pts], y[ix][pts], np.ones(pts.sum())], axis=1)
    a, b, c = np.linalg.lstsq(P, z[ix][pts], rcond=None)[0]
    return (filled(z) - a * x - b * y - c).astype("f4")


def retain(m, size):
    labs, n = nd.label(m, np.ones((3, 3)))
    counts = np.bincount(labs.ravel())
    counts[0] = 0
    return counts[labs] >= size


def boundary(m):
    return m & ~nd.binary_erosion(m)


def fields(m, valid):
    m = np.asarray(m, bool) & valid
    b = boundary(m) & ~nd.binary_dilation(~valid)
    c = skeletonize(np.ascontiguousarray(m))
    dist = nd.distance_transform_edt(m).astype("f4")
    # axial direction, modulo pi; NaN in the background
    gy, gx = np.gradient(nd.gaussian_filter(dist, 1.3))
    g = lambda a: nd.gaussian_filter(a, 3)
    u = g(gx * gx - gy * gy)
    v = g(2 * gx * gy)
    theta = (0.5 * np.arctan2(v, u) + np.pi / 2) % np.pi
    theta[~m | ((u * u + v * v) < 1.0e-10)] = np.nan
    return dict(boundary=b, centerline=c, distance_px=dist, theta_rad=theta.astype("f4"))


def frangi(f):
    r = np.zeros_like(f)
    for s in (2.0, 5.0, 10.0):
        a, b, c = [s * s * nd.gaussian_filter(f, s, order=k) for k in [(2, 0), (0, 2), (1, 1)]]
        e = np.hypot(a - b, 2 * c)
        lo = (a + b - e) * 0.5
        hi = (a + b + e) * 0.5
        S = lo * lo + hi * hi
        gamma = max(1e-14, float(0.5 * S.max()))
        v = np.exp(-2 * (lo / np.maximum(hi, 1.0e-8)) ** 2) * (-np.expm1(-S / gamma))
        r = np.maximum(r, np.where((hi > 0) & (abs(lo) < hi), v, 0))
    return r


def otsu(x, v):
    a = x[v]
    return (
        float(threshold_otsu(a)) if a.size and np.ptp(a) > 1e-8 else float(a[0]) if a.size else 0.0
    )


def controls(f, v):
    t = nd.gaussian_filter(f, 1.25)
    d = nd.gaussian_filter(t, 18) - t
    mad = float(np.median(abs(d[v] - np.median(d[v])))) * 1.4826
    loc = np.sqrt(np.maximum(0, nd.gaussian_filter(d * d, 18)))
    a = (d > np.maximum(0.65 * loc, max(1e-7, 0.75 * mad))) & v
    fg = retain((d > np.maximum(loc, max(mad * 1.6, 1.0e-7))) & v, 10)
    markers = (v & (d <= 0)).astype("i4")
    markers[fg] = 2
    wt = watershed(nd.gaussian_gradient_magnitude(t, 1.5), markers, mask=v) == 2 if fg.any() else fg
    r = frangi(f)
    return dict(otsu=(t < otsu(t, v)) & v, adaptive=a, watershed=wt, frangi=(r > otsu(r, v)) & v)


def general(f, v):
    # No pitch prior on non-laser surfaces. Optical dark-line hypotheses require review.
    t = nd.gaussian_filter(f, 1.25)
    scores = []
    for s in (6, 15, 32):
        d = nd.gaussian_filter(t, s) - t
        loc = np.sqrt(np.maximum(0, nd.gaussian_filter(d * d, s)))
        scores.append(np.clip(d / np.maximum(loc, max(np.median(loc[v]) * 0.65, 1e-6)), 0, 3))
    s = np.maximum.reduce(scores)
    r = frangi(f)
    q = 0.64 * np.minimum(s / 1.65, 1) + 0.36 * np.minimum(
        r / max(np.percentile(r[v], 98), 1.0e-5), 1
    )
    return retain((q > 0.57) & v, 30), np.where(v, q, 0).astype("f4")


def directional(z, dx, dy, context=True):
    """Infer one family of tracks. Columns are transverse. Pixels without evidence stay negative."""
    h, w = z.shape
    valid = np.isfinite(z)
    out = np.zeros_like(z, "u2")
    score = np.zeros_like(z, "f4")
    if not valid[::4].any():
        return out, score, []
    centres, phase, contrast = detect(z, dx)
    xx = np.arange(w) * dx
    tracks = []
    for i, axis in enumerate(centres, 1):
        col = np.flatnonzero(abs(xx - axis) <= 134)
        x = xx[col] - axis
        radii = [min(88.0, float((side * x).max() - 12 * dx)) for side in (-1, 1)]
        if min(radii) < 42:
            continue
        patch = z[:, col]
        ok = valid[:, col]
        # Smooth only observed values, separately along/across. Never label imputed pixels.
        sig = (max(1.0, 9 / dy) if context else 0.0, max(0.65, 1.9 / dx))
        filt = lambda b: nd.gaussian_filter(b.astype("f4"), sig, mode="nearest")
        weight = filt(ok)
        sm = filt(np.where(ok, patch, 0)) / np.maximum(weight, 0.001)
        sides = [(x * side >= r0) & (x * side <= 129) for side, r0 in zip((-1, 1), radii)]

        def shoulder(s):
            a = sm[:, s]
            valid_side = weight[:, s] >= 0.55
            return nanmed(np.where(valid_side, a, np.nan).T), valid_side.sum(1)

        l, nl = shoulder(sides[0])
        r, nr = shoulder(sides[1])
        good = (nl >= 5) & (nr >= 5)
        l, r = np.nan_to_num(l), np.nan_to_num(r)
        xl, xr = [np.median(x[s]) for s in sides]
        ref = l[:, None] + (r - l)[:, None] * ((x - xl) / (xr - xl))
        d = (ref - sm).astype("f4")
        outer = sides[0] | sides[1]
        noise = 1.4826 * nanmed(np.where(weight[:, outer] > 0.55, abs(d[:, outer]), np.nan).T)
        noise = np.maximum(np.nan_to_num(noise, nan=1e6), 0.055)
        # One dominant basin per row and axis, no connecting across invalid points.
        search = (abs(x) < 40)[None, :] & ok & (weight > 0.53)
        peak = np.argmax(
            np.where(search, d - 0.18 * noise[:, None] * (x[None, :] / 27) ** 2, -np.inf), 1
        )
        height = d[np.arange(h), peak]
        good &= search.any(1) & (height > np.maximum(1.75 * noise, 0.10))
        floor = np.maximum(0.55 * noise, 0.075 * height)
        basin = (
            (d > floor[:, None]) & (abs(x)[None, :] < min(85, min(radii))) & (weight > 0.50) & ok
        )
        bad = np.cumsum(~basin, axis=1)
        match = basin & (bad == bad[np.arange(h), peak, None])
        width = match.sum(1) * dx
        good &= (width >= 5) & (width <= 155)
        if context:
            # The long filter may extend a track into an actual interruption.
            # Require local evidence without longitudinal averaging near the deepest point.
            quick = lambda a: smooth(a.astype("f4"), sig[1], axis=1, mode="nearest")
            local = quick(np.where(ok, patch, 0)) / np.maximum(quick(ok), 0.001)
            centre = (abs(x[None, :] - x[peak, None]) <= max(3.0, dx)) & match
            short = nanmed(np.where(centre, ref - local, np.nan).T)
            good &= short >= np.maximum(1.65 * noise, 0.35 * height)
            support = nd.uniform_filter1d(good.astype("f4"), max(3, round(16 / dy)), mode="nearest")
            good &= support >= 0.35
        mask = match & good[:, None]
        if context:
            # Drop isolated lateral spikes. Never fill gaps.
            consensus = nd.uniform_filter1d(
                mask.astype("f4"), max(3, round(14 / dy)), axis=0, mode="nearest"
            )
            mask = retain(mask & (consensus >= 0.38), max(5, round(40 / (dx * dy))))
        q = expit((d / np.maximum(noise[:, None], 0.01) - 0.2) * 1.6) * expit(
            height[:, None] / noise[:, None] - 1
        )
        score[:, col] = np.maximum(score[:, col], np.where(mask, np.maximum(0.51, q), 0))
        out[:, col] = np.where(mask, i, out[:, col])
        tracks.append((i, float(axis), float(contrast), int(mask.sum())))
    return out, score, tracks


def propose(z, a, dx, dy, ti, all_controls=True):
    v = np.isfinite(z) if z is not None else np.ones(a.shape[:2], bool)
    f = (
        flatten(z)
        if z is not None
        else (a.astype("f4") @ np.array([0.299, 0.587, 0.114], "f4")) / 255.0
    )
    check(min(f.shape) >= 16, "Image too small")
    ctrl = controls(f, v) if all_controls else {}
    generic, q = general(f, v)
    tracks = {}
    if ti:
        V, pv, tv = directional(z, dx, dy)
        H, ph, th = directional(z.T, dy, dx)
        H = H.T
        m = (V > 0) | (H > 0)
        q = np.maximum(pv, ph.T)
        tracks = dict(V=tv, H=th)
        if all_controls:
            ctrl["no_grid"] = generic
            ctrl["no_longitudinal"] = (directional(z, dx, dy, False)[0] > 0) | (
                directional(z.T, dy, dx, False)[0].T > 0
            )
    else:
        m = generic
        V = np.zeros(f.shape, "u2")
        H = V.copy()
    m &= v
    # q is an evidence score, not a probability.
    data = dict(
        valid=v,
        mask=m,
        vertical=V,
        horizontal=H,
        evidence=q,
        components=nd.label(m, np.ones((3, 3)))[0].astype("i4"),
        **fields(m, v),
        **ctrl,
    )
    return data, tracks, norm(f, v)


def profile_exports(d, tracks, z, dx, dy):
    """Non-overlapping 20-row pieces of detected tracks, excluding orthogonal crossings."""
    for axis, ls in tracks.items():
        vert = axis == "V"
        arr, ids, orth, step, along = (
            (z, d["vertical"], d["horizontal"], dx, dy)
            if vert
            else (z.T, d["horizontal"].T, d["vertical"].T, dy, dx)
        )
        for k, axis_um, _, _ in ls:
            xx = np.arange(arr.shape[1]) * step
            idx = np.flatnonzero(abs(xx - axis_um) <= 128)
            x = xx[idx]
            for a in range(0, len(ids), 20):
                take = slice(a, a + 20)
                m = ids[take][:, idx] == k
                keep = m.any(1) & ~(orth[take][:, idx] > 0).any(1)
                if keep.sum() < 6:
                    continue
                typical = m[keep].mean(0) >= 0.50
                lab, n = nd.label(typical)
                if not n:
                    continue
                groove = lab == np.bincount(lab)[1:].argmax() + 1
                j = np.flatnonzero(groove)
                l, r = j[0], j[-1]
                if r - l < 2:
                    continue
                y = nanmed(arr[take][:, idx][keep])
                left = (x < axis_um - 88) & np.isfinite(y)
                right = (x > axis_um + 88) & np.isfinite(y)
                if min(left.sum(), right.sum()) < 5 or not np.isfinite(y[groove]).all():
                    continue
                slope = (np.median(y[right]) - np.median(y[left])) / (
                    np.median(x[right]) - np.median(x[left])
                )
                ref = np.median(y[left]) + slope * (x - np.median(x[left]))
                depth = np.maximum(0, ref[j] - y[j])
                if depth.max() <= 0:
                    continue
                area = ((depth[1:] + depth[:-1]) * 0.5).sum() * step
                meta = dict(
                    direction=axis,
                    track=k,
                    start_index=a,
                    n_rows=int(keep.sum()),
                    left_um=float(x[l]),
                    right_um=float(x[r]),
                    width_um=float(x[r] - x[l]),
                    depth_um=float(depth.max()),
                    area_um2=float(area),
                )
                good = np.isfinite(y)
                yield (
                    meta,
                    dict(
                        x=x[good],
                        z=y[good],
                        reference_z=ref[good],
                        groove_mask=groove[good],
                        rows=np.flatnonzero(keep) + a,
                    ),
                )
