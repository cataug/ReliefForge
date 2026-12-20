"""ReliefForge 4.5. Selected v4.2 extraction routines, CPU only, lengths in micrometres."""

import os

for k in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
]:
    os.environ[k] = "1"
import contextlib, csv, hashlib, io, json, math, resource, signal, struct, time, warnings
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import nnls
from scipy.ndimage import gaussian_filter1d as smooth

PITCH = 300.0
T = np.linspace(-1.0, 1.0, 101)
C_KEYS = ["c%d_um" % i for i in range(1, 6)]


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pack(obj):
    if isinstance(obj, dict):
        return {str(k): pack(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [pack(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return pack(obj.tolist())
    if isinstance(obj, np.generic):
        return pack(obj.item())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def write(p, s):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + ".part")
    t.write_text(s, encoding="utf-8")
    t.replace(p)


def js(p, d):
    write(p, json.dumps(pack(d), ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def rows(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def table(p, rs, cols=None):
    rs = list(rs)
    s = io.StringIO()
    cols = cols or list(dict.fromkeys(k for r in rs for k in r))
    require(cols, f"Empty table {p}")
    w = csv.DictWriter(s, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for r in rs:
        w.writerow(
            {
                k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                for k, v in pack(r).items()
            }
        )
    write(p, s.getvalue())


def groups(rs, key):
    d = defaultdict(list)
    for r in rs:
        d[key(r) if callable(key) else r[key]].append(r)
    return dict(sorted(d.items()))


def mad(y):
    return 1.4826 * np.median(abs(y - np.median(y)))


def integral(y, x):
    return float(((y[1:] + y[:-1]) * np.diff(x)).sum() * 0.5)


def read_sur(p):
    h = p if isinstance(p, bytes) else p.read_bytes()
    label = "<verified bytes>" if isinstance(p, bytes) else str(p)[:80]
    require(
        h[:12] == b"DIGITAL SURF" and len(h) > 512, f"Expected uncompressed Digital Surf {label}"
    )
    nobj, vers, typ = struct.unpack_from("<3H", h, 14)
    bits = struct.unpack_from("<H", h, 98)[0]
    lo, hi, nx, ny, n, dx, dy, dz = struct.unpack_from("<5i3f", h, 100)
    extra = sum(struct.unpack_from("<2H", h, 334))
    units = [h[i : i + 16].split(b"\0")[0].strip() for i in (180, 196, 212)]
    require(
        nobj == 1
        and typ == 2
        and bits == 32
        and nx * ny == n
        and min(nx, ny) > 5
        and len(h) == 512 + extra + 4 * n
        and min(dx, dy, dz) > 0
        and all(u in (b"\xe6m", b"\xb5m", b"um") for u in units),
        f"Unsupported SUR variant or units {label}: {nobj, vers, typ, bits, units, nx, ny}",
    )
    v = np.frombuffer(h, "<i4", count=n, offset=512 + extra).reshape(ny, nx)
    bad = (v < lo) | (v > hi)
    require((~bad).any(), f"All missing {label}")
    z = (v.astype(float) - lo) * dz
    z[bad] = np.nan
    return z, dict(
        dx_um=dx,
        dy_um=dy,
        dz_um=dz,
        nx=nx,
        ny=ny,
        missing=int(bad.sum()),
        missing_pct=float(100 * bad.mean()),
        sentinels=np.unique(v[bad]).tolist(),
        zmin_digit=lo,
        zmax_digit=hi,
        header_bytes=512 + extra,
    )


def nanmed(z, axis=0):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        return np.nanmedian(z, axis=axis)


def fill(v):
    ok = np.isfinite(v)
    i = np.arange(v.size)
    require(ok.any(), "Entire line missing")
    return np.interp(i, i[ok], v[ok])


def robust(a):
    s = np.percentile(abs(a), 95)
    return np.clip(a / max(s, 1e-8), -2, 2)


def detect(z, dx, pitch=PITCH):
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


def basis(t):
    return BSpline(np.r_[[-1.0] * 4, [-0.5, 0, 0.5], [1.0] * 4], np.eye(7), 3)(np.clip(t, -1, 1))[
        :, 1:-1
    ]


B = basis(T)


def fit5(y):
    return nnls(B, y)[0]


def measures(y, w):
    return float(y.max()), float(w), integral(y, T) * w * 0.5


def normprofile(x, d, l, r):
    return np.maximum(0, np.interp((T + 1) * 0.5 * (r - l) + l, x, d))


def reference(x, z, band=88):
    bands = [(x * side >= band) & np.isfinite(z) for side in (-1, 1)]
    if min(m.sum() for m in bands) < 6:
        return None

    def line(ms):
        a, b = [(np.median(x[m]), np.median(z[m])) for m in ms]
        slope = (b[1] - a[1]) / (b[0] - a[0])
        return a[1] + slope * (x - a[0])

    plane = line(bands)
    m = bands[0] | bands[1]
    sigma = mad((z - plane)[m])
    clean = [b & (abs(z - plane) <= max(0.1, 3 * sigma)) for b in bands]
    if min(b.sum() for b in clean) >= 5:
        plane = line(clean)
    return plane, mad((z - plane)[m])


def measure(x, d, noise=0.0, qc=True, filtered=None):
    """d = local reference minus height, positive into the material. d has no NaNs."""
    d = np.where(abs(d) < 1.0e-10, 0.0, d)
    g = (
        smooth(d, 1.8 / np.median(np.diff(x)), mode="nearest", truncate=2.5)
        if filtered is None
        else filtered
    )
    search = np.flatnonzero(abs(x) <= 36)
    k = search[np.argmax(g[search])]
    depth = g[k]
    if depth <= max(0.10, (1.8 if qc else 0.0) * noise):
        return None, "no_resolved_depression"

    def edge(step):
        i = k
        while 0 <= i + step < len(x) and g[i + step] > 0:
            i += step
        if not (0 <= i + step < len(x)):
            return None
        # Refine the zero crossing on the unsmoothed samples. A zero plateau is a boundary.
        j = k
        while 0 <= j + step < len(x) and d[j + step] > 0:
            j += step
        if 0 <= j + step < len(x) and abs(x[j] - x[i]) <= 7 and d[j] > 0:
            return x[j] + (x[j + step] - x[j]) * d[j] / (d[j] - d[j + step])
        return x[i] + (x[i + step] - x[i]) * g[i] / (g[i] - g[i + step])

    l, r = edge(-1), edge(1)
    if l is None or r is None or l < -87 or r > 87:
        return None, "no_two_edges"
    if r - l < 9:
        return None, "too_narrow"
    if not (l <= 10 and r >= -10):
        return None, "off_axis"
    curve = normprofile(x, g, l, r)
    curve[[0, -1]] = 0.0
    c = fit5(curve)
    geo = dict(zip(["depth_um", "width_um", "area_um2"], measures(curve, r - l)))
    geo.update(
        left_um=l,
        right_um=r,
        centre_um=(l + r) / 2,
        minimum_x_um=x[k],
        ridge_um=max(0.0, -g[abs(x) <= 86].min()),
        **dict(zip(C_KEYS, c)),
    )
    return (geo, curve), "ok"


def scan_segments(name, z, h, manual=None):
    dx = h["dx_um"]
    dy = h["dy_um"]
    axes = {}
    meta = []
    for axis, arr, step in [("V", z, dx), ("H", z.T, dy)]:
        centers, phase, quality = detect(arr, step)
        override = manual is not None and (name, axis) in manual
        if override:
            centers = manual[name, axis]
        require(
            all(0 <= c < step * arr.shape[1] for c in centers)
            and all(t - s >= 258 for s, t in zip(centers, centers[1:])),
            "Invalid or overlapping track windows " + name,
        )
        axes[axis] = centers
        meta.append(
            dict(
                map_id=name,
                axis=axis,
                centres_um=" ".join("%g" % v for v in centers),
                source="manual" if override else "scout",
                phase_um=phase,
                contrast_z=quality,
            )
        )
    found = []
    for axis, arr, step, along, other in [("V", z, dx, dy, "H"), ("H", z.T, dy, dx, "V")]:
        # Only non-scout pixels in both directions. No resampling through a masked region.
        u = np.arange(arr.shape[0]) * along
        cuts = axes[other]
        for k, c in enumerate(axes[axis]):
            mid = int(round(c / step))
            idx = np.arange(arr.shape[1])
            x = (idx - mid) * step
            okx = (abs(x) <= 128) & (idx % 4 != 0)
            for j, (a, b) in enumerate(zip(cuts, cuts[1:])):
                L = max(0.0, a + 88)
                R = min(u[-1], b - 88.0)
                if R - L < 75:
                    continue
                ii = np.flatnonzero((u >= L) & (u <= R) & (np.arange(len(u)) % 4 != 0))
                row = dict(
                    id=f"{name}_{axis}{k + 1}s{j + 1}",
                    map_id=name,
                    specimen=name.split("_")[0],
                    axis=axis,
                    track=k + 1,
                    part=j + 1,
                    axis_um=mid * step,
                    start_um=L,
                    stop_um=R,
                    n_transects=len(ii),
                )
                patch = arr[np.ix_(ii, np.flatnonzero(okx))]
                support = np.mean(np.isfinite(patch), axis=0)
                v = nanmed(patch)
                v[support < 0.50] = np.nan
                rec = section(row, x[okx], v, support)
                found.append(rec)
    return meta, found


def section(row, x, z, support):
    r = dict(row, reason="missing_shoulders")
    obj = {"row": r, "x": x, "z": z, "support": support}
    out = reference(x, z)
    if out is None:
        return obj
    plane, sigma = out
    d = plane - z
    obj.update(d=d, plane=plane)
    central = abs(x) <= 40
    r.update(
        noise_um=sigma,
        min_support=float(support[central].min()),
        ref_intercept_um=float(np.interp(0, x, plane)),
        ref_slope=(plane[-1] - plane[0]) / (x[-1] - x[0]),
    )
    if np.any(~np.isfinite(d[central])):
        r["reason"] = "central_dropout"
        return obj
    mg, reason = measure(x, fill(d), sigma)
    if mg is not None:
        geo, curve = mg
        in_groove = (x >= geo["left_um"] - 4) & (x <= geo["right_um"] + 4)
        if not np.isfinite(d[in_groove]).all():
            reason = "missing_inside"
        else:
            r.update(geo)
            obj["curve"] = curve
    r["reason"] = reason
    return obj


def peak():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2)


@contextlib.contextmanager
def alarm(seconds):
    def timeout(*_):
        raise TimeoutError(f"Exceeded {seconds}s")

    old = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
