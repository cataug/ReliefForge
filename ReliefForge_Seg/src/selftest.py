"""Small tests on known signals and a generated COCO file. No research labels are created here."""

import argparse
import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np

from base import ROOT, log, pic, png, seal, sha, table, verify

sys.path.insert(0, str(ROOT / "tests"))
from synthetic import make

from data import scan_extra, scan_micro, stream_vision
from evaluate import holm, paired
from experiment import folds
from geometry import propose
from metrics import score
from run import METHODS, prep_one, report, validate


def fixtures(folder):
    rng = np.random.default_rng(411)
    t = folder / "VISION" / "Groove.tar.gz"
    t.parent.mkdir(parents=True, exist_ok=True)
    from pycocotools import mask as cm

    def add(f, name, b):
        m = tarfile.TarInfo(name)
        m.size = len(b)
        f.addfile(m, io.BytesIO(b))

    with tarfile.open(t, "w:gz") as f:
        for split, n in [("train", 6), ("val", 2), ("inference", 1)]:
            j = dict(
                images=[],
                annotations=[],
                categories=[dict(id=11, name="s_scratch"), dict(id=3, name="s_burr")],
            )
            for i in range(n):
                im = rng.integers(10, 95, (80, 96, 3), dtype="u1")
                name = f"a{i}.png"
                j["images"].append(dict(id=i, file_name=name, width=96, height=80))
                im[14:22, 12:53] = 190
                add(f, "Groove/" + split + "/images/" + name, png(im))
                if split == "inference":
                    continue
                j["annotations"].append(
                    dict(
                        id=i * 2,
                        image_id=i,
                        category_id=3,
                        segmentation=[[12, 14, 53, 14, 53, 22, 12, 22]],
                        iscrowd=0,
                    )
                )
                m = np.zeros((80, 96), "u1")
                m[28:64, 60:63] = 1
                rle = cm.encode(np.asfortranarray(m))
                rle["counts"] = rle["counts"].decode()
                j["annotations"].append(
                    dict(id=2 * i + 1, image_id=i, category_id=11, segmentation=rle, iscrowd=0)
                )
            add(f, "Groove/" + split + "/annotations.json", json.dumps(j).encode())
    d = folder / "MicroTopo"
    d.mkdir()
    rs = []
    for i in range(6):
        name = "case" + str(i)
        col = d / (name + "_RGB.npy")
        height = d / (name + "_height.npy")
        z = rng.integers(130, 150, (80, 96), dtype="u4")
        z[:, 29:43] -= 90
        a = np.repeat(z.astype("u1")[..., None], 3, 2)
        np.save(col, a)
        np.save(height, z)
        m = np.zeros(z.shape, "u1")
        m[:, 29:43] = 1
        m[:4] = 255
        pic(d / (name + ".png"), m)
        rs.append(
            dict(
                domain="micro",
                id=name,
                group="sample" + str(i),
                family="family" + str(i // 2),
                registered=1,
                eligible=1,
                height=str(height.relative_to(folder)),
                rgb=str(col.relative_to(folder)),
                mask="MicroTopo/" + name + ".png",
                kind="independent",
            )
        )
    z = folder / "ZnSe"
    z.mkdir()
    for i in range(4):
        a = rng.integers(60, 200, (80, 96, 3), dtype="u1")
        a[25:40] = 15
        m = np.zeros((80, 96), "u1")
        m[25:40] = 1
        pic(z / f"sem{i}.png", a)
        pic(z / f"mask{i}.png", m)
        rs.append(
            dict(
                domain="znse",
                id=f"Zn{i}",
                group=f"sem{i}",
                family="",
                registered=0,
                eligible=1,
                height="",
                rgb=f"ZnSe/sem{i}.png",
                mask=f"ZnSe/mask{i}.png",
                kind="independent",
            )
        )
    table(folder / "seg_inputs.csv", rs)
    return t


class Test(unittest.TestCase):
    def test_artificial(self):
        for tilt in (0.0, 0.025):
            z, truth = make(slope=tilt)
            d, _, _ = propose(z, None, 1.65, 1.65, True)
            s = {k: round(score(d[k], truth, d["valid"])["dice"], 5) for k in METHODS}
            log("SYNTHETIC ONLY", tilt, s)
            self.assertGreater(s["mask"], 0.85)
            self.assertTrue(((d["vertical"] > 0) & (d["horizontal"] > 0)).any())
            self.assertFalse(d["mask"][~d["valid"]].any())
            self.assertFalse(d["vertical"][140:155, 75:95].any())

    def test_flat(self):
        a = np.ones((512, 512), "f4")
        d, _, _ = propose(a, None, 1.64, 1.64, True)
        self.assertFalse(d["mask"].any())

    def test_metrics(self):
        a = np.zeros((40, 60), "u1")
        a[10:20, 3:8] = 1
        a[17:25, 30:39] = 1
        a[0] = 255
        s = score(a > 0, a)
        for k in ["dice", "iou", "component_F1", "clDice", "boundary_F1_2px"]:
            self.assertEqual(s[k], 1.0)
        self.assertEqual(s["HD95_px"], 0)
        z = np.zeros_like(a)
        self.assertIsNone(score(z, z)["dice"])
        self.assertEqual(score(z, a)["dice"], 0)
        self.assertEqual(score(a == 1, z)["fp_empty"], 1)
        self.assertIsNone(score(z, a)["ASSD_px"])

    def test_groups(self):
        r = [
            dict(id=str(j), group=str(j // 2), family=str(j // 4), domain="ti", pixel_hash=str(j))
            for j in range(34)
        ]
        for scheme in ["family", "group"]:
            f = folds(r, scheme)
            self.assertEqual(
                sorted(t["id"] for _, _, te in f for t in te), sorted(t["id"] for t in r)
            )
            for tr, va, te in f:
                self.assertFalse({x[scheme] for x in tr + va} & {x[scheme] for x in te})
        r[0]["pixel_hash"] = r[2]["pixel_hash"] = "leak"
        with self.assertRaises(ValueError):
            folds(r, k=17)

    def test_pairs(self):
        r = [
            dict(id=str(k), group=str(k // 2), method=m, dice=float(m == "a"))
            for k in range(8)
            for m in "ab"
        ]
        q = paired(r, "dice", "a", "b")
        self.assertEqual(q["p"], 0.125)
        self.assertEqual(q["n_groups"], 4)
        self.assertEqual(holm([q, dict(q)])[0]["holm"], 0.25)

    def test_formats(self):
        with tempfile.TemporaryDirectory() as tp:
            p = Path(tp)
            t = fixtures(p)
            a = scan_micro(p / "MicroTopo", [])
            self.assertEqual(len(a), 6)
            self.assertFalse(any(x["registered"] for x in a))
            r = scan_extra(p / "seg_inputs.csv", ["micro", "znse"])
            self.assertEqual(len(r), 10)
            v = list(stream_vision(t, [], True))
            self.assertEqual(len(v), 9)
            self.assertEqual(int(v[0][2][0].sum()), 328)
            self.assertEqual(int(v[0][2][1].sum()), 108)
            self.assertTrue((v[-1][2] == 255).all())
            self.assertEqual(len(folds([j[0] for j in v])), 1)
            out = p / "run"
            out.mkdir()
            q, _ = prep_one(out, r[0], 60)
            m = out / "items" / q["id"] / "draft.png"
            old = sha(m)
            m.write_bytes(b"changed")
            q, state = prep_one(out, r[0], 60)
            self.assertEqual(state, "done")
            self.assertEqual(sha(m), old)
            _, state = prep_one(out, r[0], 60)
            self.assertEqual(state, "reuse")
            report(out, [q], [], None)
            seal(out)
            validate(out)
            m.write_bytes(b"damaged")
            with self.assertRaises(ValueError):
                verify(out)

    def test_neural(self):
        if not NEURAL:
            self.skipTest("Explicit option --neural to test torch")
        import torch

        from net import gf, infer, loss, model

        torch.set_num_threads(1)
        for name in ["unet", "geo", "edge", "deeplab", "unetpp", "segformer"]:
            c = 1 if name in ["geo", "edge"] else 2
            net = model(name, c)
            x = torch.rand(2, 9, 96, 96)
            y = torch.zeros(2, c, 96, 96)
            y[:, :, 16:21, :] = 1
            y[:, :, 9, :] = 255
            aux = torch.from_numpy(np.stack([gf(a[0].numpy()) for a in y]))
            L = loss(net(x), y, x, aux, name)
            L.backward()
            z = infer(net, x.numpy()[0][:, :70, :91], 96, "cpu", c)
            self.assertEqual(z.shape, (c, 70, 91))
            self.assertTrue(torch.isfinite(L))
            self.assertGreater(
                sum(float(p.grad.abs().sum()) for p in net.parameters() if p.grad is not None), 0
            )
            log("Forward/backward/tiling", name)

    def test_sam(self):
        if not SAM:
            self.skipTest(
                "Explicit option --sam checks automatic prompt API without pretrained weights"
            )
        import torch
        from segment_anything import SamPredictor, sam_model_registry

        from sam_auto import prompts

        torch.set_num_threads(2)
        d = dict(mask=np.zeros((64, 64), bool), distance_px=np.ones((64, 64)))
        d["mask"][10:38, 35:42] = True
        p = prompts(d)
        self.assertEqual(len(p), 1)
        predictor = SamPredictor(sam_model_registry["vit_b"](checkpoint=None).eval())
        predictor.set_image(np.zeros((64, 64, 3), dtype="u1"))
        v = p[0]
        masks, _, _ = predictor.predict(
            point_coords=np.array([v["point"]]),
            point_labels=np.array([1]),
            box=np.asarray(v["box"]),
            multimask_output=True,
        )
        self.assertEqual(masks.shape, (3, 64, 64))


if __name__ == "__main__":
    c = argparse.ArgumentParser()
    c.add_argument("--neural", action="store_true")
    c.add_argument("--sam", action="store_true")
    a = c.parse_args()
    NEURAL = a.neural
    SAM = a.sam
    unittest.main(argv=[sys.argv[0]], verbosity=2)
