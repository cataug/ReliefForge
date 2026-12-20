"""Optional SAM 1 baseline, automatically prompted from classical components only."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage as nd

from base import (
    arrayfile,
    check,
    index,
    item,
    js,
    lock,
    pic,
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
from train import choose_device


def prompts(d, n=24):
    lab, count = nd.label(d["mask"], np.ones((3, 3)))
    areas = np.bincount(lab.ravel())
    boxes = nd.find_objects(lab)
    p = []
    for i in np.argsort(-areas[1:], kind="stable")[:n] + 1:
        if areas[i] < 30:
            continue
        y, x = boxes[i - 1]
        a = np.where(lab[y, x] == i, d["distance_px"][y, x], -1)
        v, u = np.unravel_index(a.argmax(), a.shape)
        box = [
            max(0, x.start - 5),
            max(0, y.start - 5),
            min(lab.shape[1] - 1, x.stop + 4),
            min(lab.shape[0] - 1, y.stop + 4),
        ]
        p.append(dict(box=box, point=[int(x.start + u), int(y.start + v)]))
    return p


def main():
    from segment_anything import SamPredictor, sam_model_registry

    c = argparse.ArgumentParser()
    c.add_argument("--run", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--checkpoint", type=Path, required=True)
    c.add_argument("--type", choices=["vit_b", "vit_l", "vit_h"], default="vit_b")
    c.add_argument("--device", choices=["auto", "cuda", "cpu"], default="cpu")
    c.add_argument("--gpu-gib", type=float, default=5)
    c.add_argument("--labels", type=Path)
    a = c.parse_args()
    verify(a.run)
    rr = read(a.run / "records.json")
    check_labels(rr, a.labels)
    check(not a.out.resolve().is_relative_to(a.run.resolve()), "Use a separate folder")
    device = choose_device(a.device, a.gpu_gib)
    model = sam_model_registry[a.type](checkpoint=None)
    model.load_state_dict(
        torch.load(a.checkpoint, map_location="cpu", weights_only=True), strict=True
    )
    pred = SamPredictor(model.eval().to(device))
    with lock(a.out):
        safe_plan(
            a.out,
            dict(
                checkpoint=sha(a.checkpoint),
                input=sha(a.run / "FILES.sha256"),
                model=a.type,
                device=device,
                code=source_id(),
                labels=index(a.labels) if a.labels else None,
            ),
        )
        if (a.out / "FILES.sha256").exists():
            verify(a.out)
            return
        results = []
        prom = {}
        for r in rr:
            if r["domain"] == "vision":
                continue
            q = item(a.run, r)
            d = arrayfile(q / "geometry.npz")
            valid = d["valid"]
            m = np.zeros_like(valid)
            pred.set_image(np.array(Image.open(q / "view.png").convert("RGB")))
            prom[r["id"]] = prompts(d)
            for s in prom[r["id"]]:
                masks, scores, _ = pred.predict(
                    point_coords=np.array([s["point"]]),
                    point_labels=np.array([1]),
                    box=np.asarray(s["box"]),
                    multimask_output=True,
                )
                m |= masks[np.argmax(scores)]
            m &= valid
            pic(a.out / (r["id"] + ".png"), np.where(valid, m, 255).astype("u1"))
            kind, y = targets(a.run, r, a.labels)
            if kind == "independent" and (y != 255).any():
                results.append(
                    dict(
                        id=r["id"],
                        domain=r["domain"],
                        group=r["group"] or r["id"],
                        task="groove",
                        method="SAM_auto",
                        **score(m, y[0], valid),
                    )
                )
        check(prom, "No groove inputs")
        js(a.out / "prompts.json", prom)
        if results:
            table(a.out / "scores.csv", results)
            table(a.out / "summary.csv", grouped(results))
        seal(a.out)
        verify(a.out)


if __name__ == "__main__":
    main()
