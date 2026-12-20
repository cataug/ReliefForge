"""Score additional independent masks against already frozen predictions. Never train here."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from base import (
    ROOT,
    arrayfile,
    check,
    index,
    item,
    lock,
    log,
    read,
    safe_plan,
    seal,
    sha,
    source_id,
    table,
    verify,
)
from experiment import check_labels, targets
from metrics import grouped, score
from run import METHODS


def paired(rows, key, method, ref, seed=89):
    """Pair on image, average inside specimen, then resample whole groups."""
    look = {(r["id"], r["method"]): r for r in rows}
    pairs = defaultdict(list)
    for (i, k), r in look.items():
        b = look.get((i, ref))
        if k == method and b and r[key] is not None and b[key] is not None:
            pairs[r["group"]].append(r[key] - b[key])
    d = np.array([np.mean(pairs[k]) for k in sorted(pairs)])
    if not len(d):
        return None
    n = len(d)
    g = np.random.default_rng(seed)
    mean = float(d.mean())
    st = dict(
        method=method,
        ref=ref,
        n_images=sum(map(len, pairs.values())),
        n_groups=n,
        metric=key,
        delta=mean,
    )
    if n < 2:
        return st
    lo, hi = np.percentile(g.choice(d, (5000, n), replace=True).mean(1), [2.5, 97.5])
    if n <= 17:
        t = np.arange(1 << n)[:, None]
        signs = 1 - 2 * ((t >> np.arange(n)) & 1)
        p = float((np.abs(signs @ d / n) >= abs(mean) - 1e-12).mean())
    else:
        vals = np.concatenate([np.abs(g.choice([-1, 1], (500, n)) @ d / n) for _ in range(40)])
        p = float((np.sum(vals >= abs(mean) - 1e-12) + 1) / (len(vals) + 1))
    return dict(st, lo95=float(lo), hi95=float(hi), p=p)


def holm(rr):
    order = sorted([q for q in rr if "p" in q], key=lambda r: r["p"])
    top = 0
    for j, r in enumerate(order):
        top = max(top, min(1, r["p"] * (len(order) - j)))
        r["holm"] = top
    return rr


def evaluate(a):
    root = a.run
    verify(root)
    recs = read(root / "records.json")
    check_labels(recs, a.labels)
    plan = dict(
        inputs=sha(root / "FILES.sha256"),
        code=source_id(),
        labels=index(a.labels) if a.labels else None,
        models=[],
    )
    predictions = {}
    for folder in a.trained:
        verify(folder)
        p = read(folder / "plan.json")
        check(p.get("input") == plan["inputs"], "Expected training output for this same frozen run")
        plan["models"].append(sha(folder / "FILES.sha256"))
        for split in folder.glob("*/fold*/plan.json"):
            fold = read(split)
            test = fold["splits"]["test"]
            for key in test:
                name = fold["cfg"]["model"]
                j = (key, name)
                check(j not in predictions, "Duplicate out-of-fold prediction")
                predictions[j] = split.parent / "predictions" / key / "groove.png"
    allrows = []
    partials = []
    for r in recs:
        if r["domain"] == "vision":
            continue
        kind, y = targets(root, r, a.labels)
        if kind != "independent" or not (y != 255).any():
            continue
        d = arrayfile(item(root, r) / "geometry.npz")
        alg = {m: d[m] for m in METHODS if m in d}
        for (i, name), p in predictions.items():
            if i == r["id"]:
                alg[name] = np.array(Image.open(p)) == 1
        for model, m in alg.items():
            vals = score(m, y[0], d["valid"])
            allrows.append(
                dict(
                    domain=r["domain"],
                    id=r["id"],
                    method=model,
                    group=r["group"] or r["id"],
                    task="groove",
                    **vals,
                )
            )
    check(
        allrows,
        "No independent 2D reference masks. Corrected drafts cannot be scored as independent.",
    )
    for d in sorted(set(r["domain"] for r in allrows)):
        subset = [r for r in allrows if r["domain"] == d]
        for c in sorted({r["method"] for r in subset} - {"mask"}):
            t = paired(subset, "dice", "mask", c)
            if t:
                partials.append(dict(domain=d, **t))
    with lock(a.out):
        safe_plan(a.out, plan)
        if (a.out / "FILES.sha256").exists():
            verify(a.out)
            return
        table(a.out / "summary.csv", grouped(allrows))
        table(a.out / "images.csv", allrows)
        if partials:
            table(a.out / "paired.csv", holm(partials))
        seal(a.out)
        verify(a.out)
        log("EVAL PASS", len(allrows), "rows")


if __name__ == "__main__":
    c = argparse.ArgumentParser()
    c.add_argument("--run", type=Path, default=ROOT / "work" / "run01")
    c.add_argument("--labels", type=Path)
    c.add_argument("--trained", type=Path, nargs="*", default=[])
    c.add_argument("--out", type=Path, required=True)
    a = c.parse_args()
    check(not a.out.resolve().is_relative_to(a.run.resolve()), "Choose a new folder")
    evaluate(a)
