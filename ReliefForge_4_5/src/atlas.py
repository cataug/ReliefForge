"""Offline inspection, comparison with other estimators and pointwise resampled bands."""

import core as g
import moo
import measure as m
import numpy as np
from pathlib import Path
import json


def render(folder, data, actual, manual, decisions, bands):
    rows = []
    profiles = {v["id"]: v for v in data["profiles"] if v["part"] == "full"}
    estimates = g.groups([e for e in data["estimates"] if e["part"] == "full"], "id")
    patches = {v["id"]: v for v in data["patches"]}
    configs = g.groups([v for v in data["grid"] if v["part"] == "full"], "id")
    for r in actual:
        s = r["id"]
        p = profiles[s]
        row = dict(
            s=r,
            id=s,
            img=patches[s],
            x=np.round(p["x_um"], 5),
            z=np.round(np.array(p["z_um"], float), 5),
            wave=decisions.get(s),
            manual=[manual[s, k] for k in "AB" if (s, k) in manual],
        )
        if s in bands:
            curves = {}
            for e in estimates[s]:
                v = {
                    k: e[k]
                    for k in [
                        "left_um",
                        "right_um",
                        "width_um",
                        "area_um2",
                        "depth_um",
                        "ref_intercept_um",
                        "ref_slope",
                        *g.C_KEYS,
                    ]
                }
                curves[e["method"]] = dict(v, y=np.round(m.project(e, m.X), 6))
            points = []
            for q in configs[s]:
                v = moo.restore(q)
                info = {
                    k: q[k]
                    for k in [
                        "basis",
                        "penalty",
                        "configuration",
                        "geometry",
                        "F",
                        "G",
                        "S",
                        "eligible",
                        "front",
                        "selected",
                    ]
                }
                obj = dict(m.compact(v), y=np.round(v["curve"], 6))
                points.append(dict(**info, profile=obj))
            row.update(
                candidates=points,
                curves=curves,
                lo=np.round(bands[s][0], 6),
                hi=np.round(bands[s][2], 6),
            )
        rows.append(row)
    rows.sort(key=lambda r: (r["id"] != "LA-11_ii_V2s1", r["id"]))
    raw = json.dumps(g.pack(rows), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    template = Path(__file__).with_name("atlas.html").read_text(encoding="utf-8")
    g.write(
        folder / "RF45_Atlas.html", template.replace("/*RECORDS*/", raw.replace("<", "\\u003c"))
    )
