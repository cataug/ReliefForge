import numpy as np, pandas as pd
from PIL import Image, ImageDraw
from surface import load
from pathlib import Path
import html


def review(out):
    stats = out / "STATS"
    p = stats / "maps.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    folder = out / "PREVIEWS"
    folder.mkdir(exist_ok=True)
    links = []
    for r in d[d.method == "full"].itertuples():
        f = Path(r.file)
        if not f.exists():
            continue
        z, _, _ = load(f)
        lo, hi = np.nanpercentile(z, [1, 99])
        a = np.uint8(np.clip((np.nan_to_num(z) - lo) / max(1e-10, hi - lo), 0, 1) * 255)
        base = np.stack([a] * 3, -1)
        base[~np.isfinite(z)] = [130, 79, 156]
        w = 320
        h = round(w * z.shape[0] / z.shape[1])
        img = Image.new("RGB", (4 * w, h + 35), "#FAF8F2")
        dr = ImageDraw.Draw(img)
        for j, (k, title, col) in enumerate(
            [
                ("", "Height", None),
                ("MASKS", "Detected", [0, 193, 166]),
                ("STRICT", "Long components", [232, 133, 35]),
                ("UNCERTAINTY", "Threshold disagreement", [228, 62, 88]),
            ]
        ):
            view = base.copy()
            if col:
                m = np.asarray(Image.open(out / k / (r.uid + ".png"))) == 1
                view[m] = view[m] * 0.32 + np.array(col) * 0.68
            img.paste(Image.fromarray(view).resize((w, h)), (j * w, 35))
            dr.text((j * w + 6, 10), title, fill="black")
        name = "PREVIEWS/" + r.sha[:20] + ".jpg"
        img.save(out / name, quality=91)
        links.append(
            f'<h3>{html.escape(f.name)} &nbsp; {r.foreground:.2%} assigned</h3><img loading="lazy" width="100%" src="{name}">'
        )
    (out / "surfaces.html").write_text(
        '<meta charset=utf-8><body style="background:#faf8f2;font:17px sans-serif"><h1>Automatic proposals</h1><p>Purple = missing. Disagreement is sensitivity, not a probability.</p>'
        + "".join(links)
    )
    if (stats / "conditional_real.csv").exists() and (
        stats / "conditional_real.csv"
    ).stat().st_size > 10:
        df = pd.read_csv(stats / "conditional_real.csv")
        q = (
            df.groupby(["method", "fit", "group"])[
                ["mae", "area_error", "depth_error", "usable"]
            ]
            .mean()
            .groupby(["method", "fit"])
            .mean()
        )
        q.to_csv(stats / "conditional_summary.csv")


if __name__ == "__main__":
    import sys

    review(Path(sys.argv[1]))
