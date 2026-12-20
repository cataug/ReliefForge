"""Validation, agreement and post hoc sensitivity of the 34 returned pairs.
Review data enter here, strictly after calculating automatic measurements.
"""

import core as g
import json
import numpy as np
from measure import digest
from inputdata import ROOT, REF

CATEGORIES = ["groove", "absent", "missing", "ambiguous"]
SEED = 431218
NBOOT = 20000
FIVE = ["left_um", "right_um", "width_um", "depth_um", "area_um2"]
ERRORS = FIVE + ["ref_intercept_um", "ref_slope"] + g.C_KEYS
APP = ROOT / "annotations"


def validate(p, role, code, cases):
    def nodups(pairs):
        g.require(len(dict(pairs)) == len(pairs), "Duplicate key in JSON")
        return dict(pairs)

    d = json.loads(
        p.read_text(encoding="utf-8-sig"),
        object_pairs_hook=nodups,
        parse_constant=lambda k: g.require(False, k),
    )
    g.require(
        d["order"] == role and d["rater"] == code and d["format"] == "rf42-ratings-1",
        "Wrong role or schema",
    )
    g.require(d["dataset"] == g.read(REF / "source_check.json")["source_4_2"], "Data tag mismatch")
    rr = d["ratings"]
    g.require(set(cases) == set(rr) and len(rr) == 34, "First series ID set mismatch")
    for key, r in rr.items():
        g.require(
            set(r) == {"marks", "note", "status"}
            and type(r["note"]) == str
            and len(r["note"]) <= 400
            and r["status"] in CATEGORIES,
            "Rating schema",
        )
        m = r["marks"]
        if r["status"] != "groove":
            g.require(m == [], key + " unexpected marks")
            continue
        x, z = cases[key]["x_um"], cases[key]["z_um"]
        g.require(
            isinstance(m, list) and len(m) == 4 and all(type(i) is int for i in m),
            key + " mark type",
        )
        a, l, u, b = m
        g.require(0 <= a < l < l + 1 < u < b < len(x), key + " order")
        g.require(
            z[a] is not None and z[b] is not None and None not in z[l : u + 1],
            key + " missing heights",
        )
        g.require(
            any(
                z[a] + (z[b] - z[a]) * (x[j] - x[a]) / (x[b] - x[a]) > z[j] + 1e-6
                for j in range(l + 1, u)
            ),
            key + " no raw dip",
        )
    return rr


def manual(o, marks):
    a, l, u, b = marks
    x, z = np.array(o["x_um"]), np.array(o["z_um"], float)
    slope = (z[b] - z[a]) / (x[b] - x[a])
    c = z[a] - slope * x[a]
    raw = c + slope * x - z
    smooth = g.smooth(g.fill(raw), 1.8 / np.median(np.diff(x)), mode="nearest", truncate=2.5)
    y = g.normprofile(x, smooth, x[l], x[u])
    y[[0, -1]] = 0.0
    depth, width, area = g.measures(y, x[u] - x[l])
    co = g.fit5(y)
    return dict(
        curve=y,
        anchor_left_um=x[a],
        anchor_right_um=x[b],
        left_um=x[l],
        right_um=x[u],
        width_um=width,
        ref_intercept_um=c,
        ref_slope=slope,
        depth_um=depth,
        area_um2=area,
        raw_peak_um=raw[l : u + 1].max(),
        smoothed_peak_signed_um=smooth[l : u + 1].max(),
        effective_positive_fraction=(smooth[l : u + 1] > 0).mean(),
        derived_status="DEGENERATE" if depth <= 1e-10 or area <= 1e-10 else "OK",
        **dict(zip(g.C_KEYS, co)),
    )


def first_wave(profiles):
    groups = g.groups(profiles, "map_id")
    wave = [min(vals, key=lambda r: digest("one/" + r["blind_id"])) for vals in groups.values()]
    g.require(len(wave) == 34 and len({r["specimen"] for r in wave}) == 17, "Wave coverage")
    return {r["blind_id"]: r for r in wave}
