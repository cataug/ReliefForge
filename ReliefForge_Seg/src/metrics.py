"""Metrics with explicit missing/negative conventions."""

from collections import defaultdict

import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from base import REF, check, rows, summary
from geometry import boundary


def ratio(a, b):
    return float(a / b) if b else None


def harmonic(a, b):
    return 2 * a * b / (a + b) if a + b else 0.0


def pair_dist(a, b):
    if not a.any() or not b.any():
        return None
    x = np.argwhere(a)
    y = np.argwhere(b)
    return cKDTree(y).query(x)[0], cKDTree(x).query(y)[0]


def parts(a, b):
    # For threshold > 0.5 matches are uniquely one-to-one. Components are not track instances.
    p, n = nd.label(a, np.ones((3, 3)))
    q, m = nd.label(b, np.ones((3, 3)))
    ok = (p > 0) & (q > 0)
    idx, cnt = np.unique(p[ok].astype("i8") * (m + 1) + q[ok], return_counts=True)
    i, j = np.divmod(idx, m + 1)
    iou = cnt / (np.bincount(p.ravel())[i] + np.bincount(q.ravel())[j] - cnt)
    keep = iou > 0.5
    return dict(
        component_F1=ratio(2 * keep.sum(), n + m),
        component_matched_IoU=summary(iou[keep].tolist()),
        n_pred_components=int(n),
        n_ref_components=int(m),
    )


def score(pred, label, valid=None):
    check(pred.shape == label.shape, "Mask shape mismatch")
    v = label != 255
    if valid is not None:
        v &= valid
    check(v.any(), "No labelled pixels")
    p = np.asarray(pred, bool) & v
    t = (label == 1) & v
    P, T, I = map(int, [p.sum(), t.sum(), (p & t).sum()])
    s = dict(
        valid=int(v.sum()),
        positive=T,
        predicted=P,
        tp=I,
        dice=ratio(2 * I, P + T),
        iou=ratio(I, P + T - I),
        precision=ratio(I, P),
        recall=ratio(I, T),
        fp_empty=int(P > 0) if not T else None,
        **parts(p, t),
    )
    near = ~nd.binary_dilation(~v, iterations=2)
    a, b = boundary(p) & near, boundary(t) & near
    dist = pair_dist(a, b)
    s.update(boundary_F1_2px=0.0 if a.any() or b.any() else None, HD95_px=None, ASSD_px=None)
    if dist:
        d, e = dist
        s.update(
            boundary_F1_2px=float(harmonic((d <= 2).mean(), (e <= 2).mean())),
            HD95_px=float(max(np.percentile(d, 95), np.percentile(e, 95))),
            ASSD_px=float((d.mean() + e.mean()) / 2),
        )
    x = skeletonize(p)
    y = skeletonize(t)
    s["clDice"] = float(harmonic(t[x].mean(), p[y].mean())) if P * T else (0.0 if P + T else None)
    dd = pair_dist(x, y)
    s["centre_distance_px"] = float((dd[0].mean() + dd[1].mean()) / 2) if dd else None
    return s


def sampled(r, m, v, dx, dy):
    if r["axis"] == "H":
        m, v, dx, dy = m.T, v.T, dy, dx
    y = np.arange(m.shape[0])
    y = y[(y * dy >= float(r["start_um"])) & (y * dy <= float(r["stop_um"])) & (y % 4 != 0)]
    x = np.arange(m.shape[1])
    coord = (x - round(float(r["axis_um"]) / dx)) * dx
    hits = v[y].sum(0)
    use = (hits >= len(y) * 0.50) & (abs(coord) <= 112)
    a = ((m[y] & v[y]).sum(0) >= 0.50 * hits) & use
    regions = nd.find_objects(nd.label(a)[0])
    options = []
    for (sl,) in regions:
        u = coord[sl]
        am = np.min(abs(u))
        if am <= 36 and len(u) >= 3:
            options.append((am, -len(u), float(u[0] - dx / 2), float(u[-1] + dx / 2)))
    return min(options)[2:] if options else None


def section_scores(map_id, group, methods, v, dx, dy):
    out = []
    for q in rows(REF / "sections.csv"):
        if q["map_id"] != map_id:
            continue
        for model, m in methods.items():
            spans = sampled(q, m, v, dx, dy)
            rr = dict(
                id=q["id"],
                group=group,
                reader=q["reader"],
                status=q["status"],
                method=model,
                present=int(bool(spans)),
                left_um=spans[0] if spans else None,
                right_um=spans[1] if spans else None,
                interval_iou=None,
                edge_mae_um=None,
                width_ae_um=None,
            )
            if q["status"] == "groove":
                a, b = float(q["left_um"]), float(q["right_um"])
                rr["interval_iou"] = 0.0
                if spans:
                    l, r = spans
                    rr.update(
                        interval_iou=max(0, min(r, b) - max(l, a)) / (max(r, b) - min(l, a)),
                        edge_mae_um=0.5 * (abs(l - a) + abs(r - b)),
                        width_ae_um=abs((r - l) - (b - a)),
                    )
            out.append(rr)
    return out


def aggregates(data, keys):
    out = []
    for reader, model in sorted(set((r["reader"], r["method"]) for r in data)):
        entries = [r for r in data if r["reader"] == reader and r["method"] == model]
        pos = [r for r in entries if r["status"] == "groove"]
        neg = [r for r in entries if r["status"] == "absent"]
        row = dict(
            reader=reader,
            method=model,
            positive=len(pos),
            detected=sum(r["present"] for r in pos),
            absent=len(neg),
            fp_absent=sum(r["present"] for r in neg),
            excluded=len(entries) - len(pos) - len(neg),
        )
        for k in keys:
            g = defaultdict(list)
            for r in pos:
                if r[k] is not None:
                    g[r["group"]].append(r[k])
            row[k] = summary([np.mean(v) for v in g.values()])
            row[k + "_groups"] = len(g)
        out.append(row)
    return out


def grouped(records):
    out = []
    for domain, task, method in sorted({(r["domain"], r["task"], r["method"]) for r in records}):
        rr = [r for r in records if (r["domain"], r["task"], r["method"]) == (domain, task, method)]
        a = dict(
            domain=domain,
            task=task,
            method=method,
            images=len(rr),
            groups=len({r["group"] for r in rr}),
            empty_ref=sum(r["positive"] == 0 for r in rr),
        )
        for key in [
            "dice",
            "iou",
            "precision",
            "recall",
            "fp_empty",
            "clDice",
            "boundary_F1_2px",
            "HD95_px",
            "ASSD_px",
            "centre_distance_px",
            "component_F1",
            "component_matched_IoU",
            "dice_positive",
        ]:
            g = defaultdict(list)
            for r in rr:
                x = r.get(key) if key != "dice_positive" else (r["dice"] if r["positive"] else None)
                if x is not None:
                    g[r["group"]].append(x)
            a[key] = summary([np.mean(v) for v in g.values()])
            a[key + "_groups"] = len(g)
        out.append(a)
    return out
