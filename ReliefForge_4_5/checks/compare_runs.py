"""Numerical cross-check of RF 4.5 runs, independent of paths and elapsed time."""

import csv, hashlib, json, math, sys
from pathlib import Path
from itertools import zip_longest
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(a, b):
    a, b = [p / "results" if (p / "results").is_dir() else p for p in (a, b)]
    env, tol = [], 1e-7
    report = dict(
        status="PASS",
        atol=tol,
        rtol=tol,
        envs=env,
        csv_count=0,
        identical_csv=[],
        different_bytes={},
        npz_count=0,
        arrays=0,
        array_elements=0,
        max_array_abs_delta=0.0,
    )

    def need(ok, what):
        if not ok:
            raise ValueError(what)

    def read(q):
        return json.loads(q.read_text(encoding="utf-8"))

    def inv(p, mask):
        return {f.relative_to(p) for f in p.glob(mask)}

    def equal(x, y, where, info):
        if x == y:
            return
        if isinstance(x, str) and isinstance(y, str) and x[:1] in ["[", "{"] and x[:1] == y[:1]:
            return equal(json.loads(x), json.loads(y), where, info)
        if isinstance(x, list) and isinstance(y, list):
            need(len(x) == len(y), where)
            for i, j in zip(x, y):
                equal(i, j, where, info)
        elif isinstance(x, dict) and isinstance(y, dict):
            need(x.keys() == y.keys(), where)
            for k, v in x.items():
                equal(v, y[k], where + "/" + k, info)
        else:
            need(not isinstance(x, bool) and not isinstance(y, bool), where)
            try:
                u, v = float(x), float(y)
            except (TypeError, ValueError):
                raise ValueError(where + " label differs")
            need(math.isclose(u, v, abs_tol=tol, rel_tol=tol), f"{where} {u} vs {v}")
            if abs(u - v) > info.get("max_abs_delta", 0.0):
                info.update(max_abs_delta=abs(u - v), field=where)

    for p in (a, b):
        for line in (p / "FILES.sha256").read_text().splitlines():
            h, name = line.split("  ", 1)
            need(sha(p / name) == h, "checksum " + name)
        need(read(p / "verification.json")["status"] == "PASS", "verification")
        env.append(read(p / "runtime.json")["env"])
    names = inv(a, "*.csv")
    need(names == inv(b, "*.csv") and len(names) == 30, "CSV inventory")
    report["csv_count"] = len(names)
    for k in sorted(names):
        if sha(a / k) == sha(b / k):
            report["identical_csv"].append(k.name)
            continue
        info = {}
        with (
            (a / k).open(encoding="utf-8", newline="") as fa,
            (b / k).open(encoding="utf-8", newline="") as fb,
        ):
            ra, rb = csv.reader(fa), csv.reader(fb)
            header = next(ra)
            need(header == next(rb), str(k))
            for n, (x, y) in enumerate(zip_longest(ra, rb), 2):
                if x == y:
                    continue
                need(x and y and len(x) == len(y) == len(header), str(k))
                for key, u, v in zip(header, x, y):
                    if u != v:
                        equal(u, v, f"{k}/{n}/{key}", info)
        report["different_bytes"][k.name] = info
    for name in [
        "verification.json",
        "summary.json",
        "pilot.json",
        "draw_layout.json",
        "selection_summary.json",
        "held_out_summary.json",
    ]:
        equal(read(a / name), read(b / name), name, report.setdefault("json_checks", {}))
    for k in ["source_sha256", "reference_hashes", "protocol_sha256", "version"]:
        need(read(a / "runtime.json")[k] == read(b / "runtime.json")[k], k)
    draws = inv(a, "draws/*.npz")
    need(draws == inv(b, "draws/*.npz") and len(draws) == 34, "draws inventory")
    for f in sorted(draws):
        report["npz_count"] += 1
        with np.load(a / f, allow_pickle=False) as x, np.load(b / f, allow_pickle=False) as y:
            need(set(x.files) == set(y.files), str(f))
            for key in x.files:
                u, v = x[key], y[key]
                need(
                    u.dtype == v.dtype
                    and u.shape == v.shape
                    and np.allclose(u, v, atol=tol, rtol=tol, equal_nan=True),
                    key,
                )
                report["arrays"] += 1
                report["array_elements"] += u.size
                t = np.abs(u - v)
                report["max_array_abs_delta"] = max(
                    report["max_array_abs_delta"], float(t[np.isfinite(t)].max(initial=0))
                )
    return report


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("compare_runs.py RUN1 RUN2")
    print(json.dumps(compare(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
