"""Standard-library replay from exported tables. Does not import numerical solver code."""

from pathlib import Path
from statistics import fmean
from collections import defaultdict
import csv, math, json, sys, hashlib


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def sha(f):
    m = hashlib.sha256()
    with f.open("rb") as fp:
        for x in iter(lambda: fp.read(1 << 20), b""):
            m.update(x)
    return m.hexdigest()


def manifest(path):
    return {
        f.relative_to(path).as_posix(): sha(f)
        for f in sorted(path.rglob("*"))
        if f.is_file() and f != path / "FILES.sha256"
    }


def index(path):
    return "".join(d + "  " + k + "\n" for k, d in manifest(path).items())


def eq(x, y, name):
    require(math.isclose(float(x), float(y), abs_tol=1e-7, rel_tol=1e-7), f"{name}: {x} != {y}")


def grid(r):
    l = float(r["left_um"])
    w = float(r["width_um"])
    right = float(r["right_um"])
    eq(right - l, w, "width")
    y = json.loads(r["curve"])
    require(len(y) == 101 and w > 0, "profile shape")
    a = []
    for i in range(-174, 175):
        x = i * 0.5
        if x < l or x > l + w:
            a.append(0.0)
        else:
            t = 100 * (x - l) / w
            j = max(0, min(99, int(t)))
            a.append(y[j] + (y[j + 1] - y[j]) * (t - j))
    return a


def balanced(v):
    by = defaultdict(list)
    for k, x in v:
        by[k].append(x)
    return fmean(map(fmean, by.values()))


def pareto(root):
    decisions = {(r["id"], r["part"]): r for r in rows(root / "selection.csv")}
    group = defaultdict(list)
    for r in rows(root / "candidate_objectives.csv"):
        group[r["id"], r["part"]].append(r)
    require(set(group) == set(decisions) and len(group) == 500, "Grid missing")
    n = 0
    for pair, data in group.items():
        d = decisions[pair]
        require(len(data) == len({r["configuration"] for r in data}) == 54, "Grid")
        chosen = [r for r in data if int(r["selected"])]
        require(len(chosen) == 1 and chosen[0]["configuration"] == d["configuration"], "Decision")
        for k in ["left_um", "right_um", "ref_intercept_um", "ref_slope"] + [
            "c%d_um" % j for j in range(1, 6)
        ]:
            eq(chosen[0][k], d[k], "Different values")
        for r in data:
            guard = all(0.6 <= float(r[k]) <= 1.4 for k in ("height_ratio", "area_ratio"))
            require(
                int(r["eligible"]) == (guard and int(d["cv_splits"]) >= 2), "Invalid eligibility"
            )
        pool = [r for r in data if int(r["eligible"])]
        if not pool:
            require(int(d["fallback"]) and d["configuration"] == "base_ber5_0", "Reserve")
            require(not any(int(r["front"]) for r in data), "Empty Pareto front")
            continue
        n += 1
        require(not int(d["fallback"]), "Unneeded reserve")
        f = [tuple(float(r[k]) for k in "FGS") for r in pool]
        ideal = list(map(min, zip(*f)))
        front = []
        for i, v in enumerate(f):
            keep = not any(
                a <= v[0] and b <= v[1] and c <= v[2] and (a < v[0] or b < v[1] or c < v[2])
                for a, b, c in f
            )
            require(keep == int(pool[i]["front"]), "Wrong Pareto flag")
            gains = [(x - y) / (0.01 + y) for x, y in zip(v, ideal)]
            cost = max(gains) + 0.01 * sum(gains)
            eq(cost, pool[i]["cost"], "Cost")
            if keep:
                front.append((cost, i))
        require(len(front) == int(d["front_size"]), "Front count")
        require(pool[min(front)[1]]["configuration"] == d["configuration"], "MOO decision")
    return n


def geom_metric(p, y):
    width = float(y["width_um"])
    height = max(0.1, float(y["depth_um"]))

    def err(k):
        return abs(float(p[k]) - float(y[k]))

    return fmean(
        [
            0.5 * (err("left_um") + err("right_um")) / width,
            err("width_um") / width,
            err("ref_intercept_um") / height,
            err("depth_um") / height,
            err("area_um2") / (height * width),
        ]
    )


def table_checks(root):
    targets = {(r["id"], r["part"]): r for r in rows(root / "profiles.csv") if r["reason"] == "ok"}
    require(len(targets) == 500, "Eligible profiles")
    tg = {k: grid(v) for k, v in targets.items()}
    require(len(list((root / "draws").glob("*.npz"))) == 34, "Draw file count")
    scores = {
        (r["id"], r["part"], r["method"]): r
        for r in rows(root / "scores.csv")
        if r["target"] == "transfer"
    }
    verify = defaultdict(dict)
    seen = set()
    for r in rows(root / "estimates.csv"):
        if r["part"] == "full":
            continue
        sid, part, name = r["id"], r["part"], r["method"]
        key = (sid, part, name)
        if key not in scores:
            continue
        require(key not in seen, "Duplicate prediction")
        seen.add(key)
        opp = (sid, "A" if part == "B" else "B")
        v = fmean(abs(u - v) for u, v in zip(grid(r), tg[opp]))
        geo = geom_metric(r, targets[opp])
        eq(v, scores[key]["mae_fixed_um"], key)
        eq(geo, scores[key]["geom_rel"], key)
        co = [float(r["c%d_um" % i]) for i in range(1, 6)]
        verify[name, sid][part] = v, geo, co
    require(len(seen) == len(scores), "Missing score")
    pairs = {}
    for (name, sid), directions in verify.items():
        if len(directions) != 2:
            continue
        (a, b, u), (c, d, v) = directions.values()
        instability = fmean(abs(x - y) for x, y in zip(u, v))
        for part in ("A", "B"):
            eq(instability, scores[sid, part, name]["instability_um"], "Stability")
        pairs[name, sid] = (0.5 * (a + c), 0.5 * (b + d), instability)
    methods = sorted({k[0] for k in pairs})
    common = set.intersection(*[{sid for tag, sid in pairs if tag == nm} for nm in methods])
    require(len(methods) == 44 and len(common) == 139, "Comparison cohort")
    totals = 0
    for r in rows(root / "point_summary.csv"):
        if r["target"] != "transfer":
            continue
        block = [
            (sid.split("_")[0], v)
            for (tag, sid), v in pairs.items()
            if tag == r["method"] and (r["cohort"] != "all_common" or sid in common)
        ]
        require(len(block) == int(r["n_ids"]), "Group denominator")
        for i, metric in enumerate(["mae_fixed_um", "geom_rel", "instability_um"]):
            eq(balanced([(sp, v[i]) for sp, v in block]), r[metric], r["method"])
        totals += 1
    require(totals == 122, "Summary count")
    folds = list(rows(root / "lofo_folds.csv"))
    require(len(folds) == 6 and sum(int(d["n_ids"]) for d in folds) == 142, "LOFO folds")
    for f in folds:
        require(
            set(json.loads(f["train_specimens"])).isdisjoint(json.loads(f["test_specimens"])),
            "LOFO overlap",
        )
    checks = list(rows(root / "tests.csv"))
    for cohort, count in [("primary", 99), ("all_common", 129)]:
        rr = sorted([r for r in checks if r["cohort"] == cohort], key=lambda t: float(t["p"]))
        require(len(rr) == count, "Test family count")
        running = 0.0
        for i, r in enumerate(rr):
            running = max(running, min(1.0, (count - i) * float(r["p"])))
            eq(running, r["p_holm"], "Holm")
    return len(methods), len(seen), len(pairs), totals, len(common)


def replay(root, frozen=True):
    if frozen:
        require(
            index(root) == (root / "FILES.sha256").read_text(encoding="utf-8"),
            "Changed, missing or extra results",
        )
    summary = read(root / "summary.json")
    geom = list(rows(root / "geometry.csv"))
    require(
        len(geom) == len(set(r["id"] for r in geom)) == 284
        and len(set(r["map_id"] for r in geom)) == 34,
        "Windows",
    )
    require(
        sum(r["reason"] == "ok" for r in geom) == 168
        and len(list(rows(root / "ratings.csv"))) == 34,
        "Eligibility",
    )
    for r in geom:
        if r["reason"] != "ok":
            require(not r["left_um"] and not r["c1_um"], "Missing result filled in")
        else:
            for k in [
                "left_um",
                "right_um",
                "width_um",
                "ref_intercept_um",
                "ref_slope",
                "depth_um",
                "area_um2",
            ] + [f"c{i}_um" for i in range(1, 6)]:
                require(
                    float(r["lo_" + k]) <= float(r["median_" + k]) <= float(r["hi_" + k]),
                    "Quantiles",
                )
    methods, seen, pairs, totals, common = table_checks(root)
    n_pareto = pareto(root)
    require(n_pareto + summary["n_fallback"] == 500, "Decision count")
    calibration = {}
    for r in rows(root / "calibration_folds.csv"):
        family = r["held_out_family"]
        require(family not in json.loads(r["train_families"]), "Calibration leakage")
        require(
            not set(json.loads(r["train_specimens"])) & set(json.loads(r["test_specimens"])),
            "Group leakage",
        )
        calibration[r["method"], family] = r
    checks = defaultdict(list)
    for r in rows(root / "predictive_bounds.csv"):
        lo, hi, y = [json.loads(r[k]) for k in ("lower", "upper", "truth")]
        both = int(all(x - 1e-10 <= t <= u + 1e-10 for x, u, t in zip(lo, hi, y)))
        eq(both, r["coef_all5"], "box")
        require(
            r["specimen"] in json.loads(calibration[r["method"], r["family"]]["test_specimens"]),
            "Family",
        )
        width = fmean(t - l for l, t in zip(lo, hi))
        score = fmean(u - l + 20 * max(l - v, v - u, 0) for l, u, v in zip(lo, hi, y))
        eq(width, r["coef_width_um"], "span")
        eq(score, r["coef_interval_score_um"], "score")
        checks[r["method"]].append((r["specimen"], both))
    for r in rows(root / "predictive_summary.csv"):
        eq(balanced(checks[r["method"]]), r["coef_all5"], "coverage")
    require(
        len(checks) == 9 and all(len(v) == 284 for v in checks.values()) and len(calibration) == 54,
        "Calibration count",
    )
    eq(summary["draws"], 64000, "draws")
    require((root / "RF45_Atlas.html").stat().st_size > 100000, "Atlas missing")
    return dict(
        status="PASS",
        methods=methods,
        pareto_choices=n_pareto,
        fallback=500 - n_pareto,
        n_directional=seen,
        paired_scores=pairs,
        transfer_summaries=totals,
        common=common,
        calibrated_boxes=sum(map(len, checks.values())),
        atol=1.0e-7,
        rtol=1.0e-7,
    )


if __name__ == "__main__":
    print(json.dumps(replay(Path(sys.argv[1])), indent=2))
