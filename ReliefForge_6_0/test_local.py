from domains import *
from tempfile import TemporaryDirectory
import bridge


def test():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        out = root / "out"
        (out / "STATS").mkdir(parents=True)
        a = root / "abc_height.npy"
        b = root / "abc_rgb.npy"
        z = synth(3)[0]
        g = np.uint8(np.clip(z * 12 + 100, 0, 255))
        np.save(a, z)
        np.save(b, np.repeat(g[..., None], 3, 2))
        prep_micro(root, out, [a], [b], True)
        assert len(pd.read_csv(out / "STATS/pair_screen.csv")) == 1
        f = root / "Groove.tar.gz"
        with tarfile.open(f, "w:gz") as archive:
            for j, part in enumerate(["train", "val", "inference"]):
                data = dict(
                    images=[dict(id=1, width=128, height=128, file_name="a.png")],
                    annotations=[
                        dict(
                            image_id=1,
                            category_id=1,
                            segmentation=[[1, 1, 1, 20, 20, 20, 20, 1]],
                        )
                    ]
                    if j < 2
                    else [],
                    categories=[
                        dict(id=1, name="s_burr"),
                        dict(id=2, name="s_scratch"),
                    ],
                )
                buffer = io.BytesIO()
                Image.fromarray(g + j).save(buffer, format="PNG")
                for nm, raw in [
                    ("a.png", buffer.getvalue()),
                    ("coco.json", json.dumps(data).encode()),
                ]:
                    inf = tarfile.TarInfo(part + "/" + nm)
                    inf.size = len(raw)
                    archive.addfile(inf, io.BytesIO(raw))
        vision(f, out, True)
        assert len(pd.read_csv(out / "STATS/defects.csv")) == 2
        assert not segment(np.ones((48, 48))).any()
        assert len(list(sim(4, a, True))) > 0
        assert np.isclose(score(g > 50, g > 50)["iou"], 1.0)
        assert np.isclose(score(g > 50, g > 50)["dice"], 1.0)
        d = bridge.load_old(
            Path(__file__).resolve().parent.parent / "ReliefForge_Seg/work"
        )
        d = bridge.validate(
            pd.concat([d, d[d.method == "mask"].assign(method="rf1_local")])
        )
        bridge.paired(d, out)
        t = pd.read_csv(out / "paired.csv")
        assert len(t) == 40 and t[t.control == "mask"].p.min() == 1
        assert len(list(sim(0, a, True))) > 0
        print("PASS: fixture checks")


if __name__ == "__main__":
    test()
