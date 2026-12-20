"""Generate an offline atlas for verified full-resolution Ti masks and (optionally) OOF predictions."""

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from base import (
    ROOT,
    arrayfile,
    atomic,
    check,
    item,
    lock,
    log,
    png,
    read,
    rows,
    safe_plan,
    seal,
    sha,
    table,
    verify,
)
from evaluate import holm, paired
from metrics import aggregates
from run import METHODS

NAMES = dict(
    mask="Проекция на локальную опору",
    unet="U-Net",
    geo="U-Net с геометрией",
    edge="U-Net с границами",
    unetpp="U-Net++",
    deeplab="DeepLabV3+",
    segformer="SegFormer",
    adaptive="Локальный порог",
    frangi="Гессиан",
    watershed="Водораздел",
    no_grid="Без решётки",
    no_longitudinal="Без продольной обработки",
    otsu="Оцу",
)


def b64(b):
    return base64.b64encode(b).decode("ascii")


def build(root, nn, out):
    verify(root)
    rr = [r for r in read(root / "records.json") if r["domain"] == "ti"]
    check(rr, "Need Ti6Al4V")
    extra = {}
    metrics = rows(root / "sections_1d.csv")
    for r in metrics:
        for k in ("present", "interval_iou", "edge_mae_um", "width_ae_um"):
            r[k] = float(r[k]) if r[k] != "" else None
    if nn:
        verify(nn)
        cfg = read(nn / "plan.json")
        check(
            cfg["input"] == sha(root / "FILES.sha256") and cfg["domains"] == ["ti"],
            "Use a Ti-only model run matching this preparation",
        )
        for name in cfg["models"]:
            u = {}
            for i in cfg["which"]:
                d = nn / name / ("fold%d" % i)
                verify(d)
                for k in read(d / "plan.json")["splits"]["test"]:
                    check(k not in u, "Duplicate test id")
                    u[k] = d / "predictions" / k / "groove.png"
                metrics.extend(read(d / "evaluation.json")["sections"])
            check(set(u) == {r["id"] for r in rr}, "Atlas requires full out-of-fold coverage")
            extra[name] = u
    titles = ["mask", "otsu", *extra, *METHODS[2:]]
    panels = []
    for r in rr:
        q = item(root, r)
        d = arrayfile(q / "geometry.npz")
        m = {k: d[k] for k in METHODS}
        for name, u in extra.items():
            m[name] = np.array(Image.open(u[r["id"]])) == 1
        shapes = {k: [b64(png(mask.astype("u1") * 255)), int(mask.sum())] for k, mask in m.items()}
        panels.append(
            dict(
                key=r["id"],
                group=r["group"],
                family=r["family"],
                img=b64((q / "view.png").read_bytes()),
                valid=b64((q / "valid.png").read_bytes()),
                n=int(d["valid"].sum()),
                count=r["n_profiles"],
                layers=shapes,
                dx=r["dx"],
            )
        )
    summary = aggregates(metrics, ["interval_iou", "edge_mae_um", "width_ae_um"])
    comps = []
    for reader in ["A", "B"]:
        pos = [r for r in metrics if r["reader"] == reader and r["status"] == "groove"]
        for left, right in [("mask", "otsu"), ("mask", "no_longitudinal"), ("geo", "unet")]:
            for key in ["interval_iou", "edge_mae_um"]:
                t = paired(pos, key, left, right)
                if t:
                    comps.append(dict(reader=reader, **t))
    with lock(out):
        safe_plan(
            out,
            dict(
                root=sha(root / "FILES.sha256"),
                nn=sha(nn / "FILES.sha256") if nn else None,
                script=sha(__file__),
                template=sha(ROOT / "compare.html"),
            ),
        )
        if (out / "FILES.sha256").exists():
            verify(out)
            return
        table(out / "comparison.csv", summary)
        table(out / "all_sections.csv", metrics)
        if comps:
            table(out / "paired.csv", holm(comps))
        data = dict(images=panels, title={k: NAMES[k] for k in titles}, rows=summary)
        atomic(
            out / "RFSeg_Atlas34.html",
            (ROOT / "compare.html")
            .read_text("utf8")
            .replace("/*DATA*/{}", json.dumps(data, ensure_ascii=False, allow_nan=False)),
        )
        seal(out)
        verify(out)
        log("Atlas ready", out)


if __name__ == "__main__":
    c = argparse.ArgumentParser()
    c.add_argument("--run", type=Path, default=ROOT / "work" / "run01")
    c.add_argument("--trained", type=Path)
    c.add_argument("--out", type=Path, required=True)
    a = c.parse_args()
    check(not a.out.resolve().is_relative_to(a.run.resolve()), "Keep output outside the inputs")
    build(a.run, a.trained, a.out)
