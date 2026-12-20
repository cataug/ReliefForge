"""Common reporting and group-disjoint protocols."""

import numpy as np
from PIL import Image

from base import check, digest, item
from data import maskfile


def label(root, r, labels=None):
    d = item(root, r)
    key = r["id"]
    found = (
        []
        if not labels
        else [
            (t, labels / (key + "." + t + ".png"))
            for t in ("independent", "corrected")
            if (labels / (key + "." + t + ".png")).is_file()
        ]
    )
    if "kind" in r:
        found.append((r["kind"], d / "human.png"))
    check(len(found) <= 1, "Conflicting masks " + key)
    return found[0] if found else (None, None)


def folds(rr, scheme="group", k=5, seed=42, held=None):
    # Stable allocation: all modalities from one group stay together.
    check(len({r["id"] for r in rr}) == len(rr), "duplicate ID in split")
    vis = bool(rr) and rr[0]["domain"] == "vision"
    check(
        not any((r["domain"] == "vision") != vis for r in rr),
        "Do not mix defect targets and grooves",
    )
    if vis:
        check(scheme == "group", "VISION uses the supplied split")
        train = [r for r in rr if r["split"] == "train"]
        test = [r for r in rr if r["split"] == "val"]
        gs = sorted({r["group"] for r in train}, key=lambda g: digest((str(seed) + g).encode()))
        v = set(gs[: max(1, len(gs) // 5)])
        sets = [
            ([r for r in train if r["group"] not in v], [r for r in train if r["group"] in v], test)
        ]
    elif scheme == "domain":
        check(held, "Specify --held")
        source = [r for r in rr if r["domain"] != held]
        gs = sorted({r["group"] for r in source}, key=lambda g: digest((str(seed) + g).encode()))
        v = set(gs[: max(1, len(gs) // 5)])
        sets = [
            (
                [r for r in source if r["group"] not in v],
                [r for r in source if r["group"] in v],
                [r for r in rr if r["domain"] == held],
            )
        ]
    else:
        keys = sorted({r[scheme] for r in rr}, key=lambda g: digest((str(seed) + g).encode()))
        check("" not in keys and len(keys) >= 3, "Need >=3 known groups/families")
        n = len(keys) if scheme == "family" else min(k, len(keys))
        check(n >= 3, "Need >=3 folds")
        assign = {g: i % n for i, g in enumerate(keys)}
        sets = []
        for i in range(n):
            te = [r for r in rr if assign[r[scheme]] == i]
            va = [r for r in rr if assign[r[scheme]] == (i + 1) % n]
            tr = [r for r in rr if assign[r[scheme]] not in (i, (i + 1) % n)]
            sets.append((tr, va, te))
    for tr, va, te in sets:
        check(tr and va and te, "Empty split")
        for f in ("group", "pixel_hash", "rgb_hash"):
            gs = [{r.get(f) for r in t if r.get(f)} for t in (tr, va, te)]
            check(not (gs[0] & gs[1] or gs[1] & gs[2] or gs[0] & gs[2]), "Split overlap in " + f)
    return sets


def targets(root, r, labels=None, weak=False, valid=None):
    d = item(root, r)
    if r["domain"] == "vision":
        if r["split"] == "inference":
            return "none", None
        return "coco", np.load(d / "targets.npy", allow_pickle=False)
    kind, p = label(root, r, labels)
    if kind:
        if valid is None:
            valid = np.asarray(Image.open(d / "valid.png")) > 0
        m = maskfile(p, valid.shape)
        m[~valid] = 255
        return kind, m[None]
    if weak and r["domain"] in ["ti", "micro"] and r.get("has_z"):
        m = np.array(Image.open(d / "draft.png"))
        # Do not reward uncertain background next to a pseudo boundary.
        from scipy.ndimage import binary_dilation

        m[(m == 0) & binary_dilation(m == 1, iterations=2)] = 255
        return "weak", m[None]
    return "none", None


def check_labels(rr, folder):
    if not folder:
        return
    check(folder.is_dir(), "Missing --labels folder")
    allowed = {
        r["id"] + "." + kind + ".png"
        for r in rr
        if r["domain"] != "vision"
        for kind in ("independent", "corrected")
    }
    for p in folder.glob("*.png"):
        check(p.name in allowed, "Unrecognised mask: " + p.name)
