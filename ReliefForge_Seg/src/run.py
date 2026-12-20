"""CPU workflow. Each item is atomic and independently verifiable."""

import argparse
import base64
import json
import resource
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

from base import (
    ROOT,
    alarm,
    arrayfile,
    atomic,
    check,
    digest,
    ident,
    index,
    item,
    js,
    lock,
    log,
    npz,
    pic,
    read,
    runtime,
    safe_plan,
    seal,
    sha,
    source_id,
    table,
    verify,
)
from data import (
    IMG,
    add_file,
    load,
    maskfile,
    record,
    scan_extra,
    scan_micro,
    scan_ti,
    stream_vision,
)
from experiment import check_labels, folds, targets
from geometry import profile_exports, propose
from metrics import aggregates, grouped, score, section_scores

METHODS = ["mask", "otsu", "adaptive", "watershed", "frangi", "no_grid", "no_longitudinal"]


def ready(path):
    if not (path / "FILES.sha256").is_file():
        return False
    try:
        verify(path)
    except ValueError:
        return False
    return True


def prep_one(root, r, timeout, vis=None):
    path = item(root, r)
    if ready(path):
        return read(path / "meta.json"), "reuse"
    tmp = path.with_name("." + path.name + ".working")
    for d in [path, tmp]:
        if d.exists():
            shutil.rmtree(d)
    tmp.mkdir(parents=True)
    t = time.perf_counter()
    with alarm(timeout):
        if vis is None:
            a, z, x, y = load(r)
        else:
            a, target = vis
            z = None
            x = y = 1
            np.save(tmp / "targets.npy", target, allow_pickle=False)
            check(a.ndim == 3 and target.shape == (2,) + a.shape[:2], "Vision shape")
        ti = r["domain"] == "ti"
        meta = dict(
            r, dx=x, dy=y, has_z=z is not None, has_rgb=a is not None, tracks={}, n_profiles=0
        )
        if a is not None:
            pic(tmp / "rgb.png", a)
            meta["rgb_hash"] = digest(a.tobytes())
        if vis is not None:
            v = np.ones(a.shape[:2], bool)
            overlay = a.copy()
            for k, c in enumerate([[255, 121, 32], [50, 227, 234]]):
                overlay[target[k] == 1] = c
            meta.update(
                pixel_hash=meta["rgb_hash"],
                labelled=r["split"] != "inference",
                burr_px=int((target[0] == 1).sum()),
                scratch_px=int((target[1] == 1).sum()),
            )
            pic(tmp / "overlay.png", overlay)
        else:
            d, tracks, f = propose(z, a, x, y, ti, all_controls=True)
            v = d["valid"]
            m = d["mask"]
            meta.update(
                tracks=tracks,
                foreground=int(m.sum()),
                components=int(d["components"].max()),
                pixel_hash=digest(z.tobytes()) if z is not None else meta["rgb_hash"],
            )
            if z is not None:
                d["z"] = z
            npz(tmp / "geometry.npz", **d)
            pic(tmp / "draft.png", np.where(v, m, 255).astype("u1"))
            gray = (f * 255).astype("u1")
            base = np.repeat(gray[..., None], 3, axis=-1) if z is not None else a.copy()
            base[~v] = [165, 65, 112]
            pic(tmp / "view.png", base)
            overlay = base.copy()
            overlay[m] = 0.72 * base[m] + 0.28 * np.array([17, 198, 188])
            overlay[d["boundary"]] = [0, 255, 190]
            overlay[d["centerline"]] = [255, 190, 40]
            pic(tmp / "overlay.png", overlay)
            if "kind" in r:
                mm = maskfile(r["mask"], v.shape)
                mm[~v] = 255
                pic(tmp / "human.png", mm)
            if ti:
                ps = []
                for j, (info, arr) in enumerate(profile_exports(d, tracks, z, x, y)):
                    key = f"{r['id']}_{info['direction']}{info['track']}_{info['start_index']:03d}"
                    ps.append(dict(id=key, **info))
                    npz(tmp / "profiles" / (key + ".npz"), **arr)
                meta["n_profiles"] = len(ps)
                if ps:
                    table(tmp / "sections.csv", ps)
        pic(tmp / "valid.png", v.astype("u1") * 255)
        meta.update(
            shape=list(v.shape),
            missing=int((~v).sum()),
            seconds=round(time.perf_counter() - t, 5),
            peak_rss_MiB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2),
        )
        js(tmp / "meta.json", meta)
        seal(tmp)
        tmp.replace(path)
        return meta, "done"


def finddir(src, names):
    if not src.is_dir():
        return None
    return next(
        (
            d
            for d in sorted(src.iterdir())
            if d.is_dir() and d.name.lower().replace("-", "").replace("_", "") in names
        ),
        None,
    )


def discover(a):
    src = a.data.resolve()
    check(src.exists(), "--data not found " + str(src))
    dom = set(a.domains)
    rr = []
    notes = []
    ext = a.inputs or (src / "seg_inputs.csv" if (src / "seg_inputs.csv").is_file() else None)
    if ext:
        rr.extend(scan_extra(ext.resolve(), dom))
    if "ti" in dom:
        ti = scan_ti(src, allow_subset=a.subset or not a.require_ti)
        if ti and not a.subset:
            check(len(ti) == 34, "Incomplete Ti6Al4V set, use --subset explicitly")
        rr += ti
    if "micro" in dom and not any(r["domain"] == "micro" for r in rr):
        d = a.micro or finddir(src, {"microtopo", "microtopography"})
        if d:
            check(d.is_dir(), "Bad --micro path")
            rr.extend(scan_micro(d, notes))
            notes.append(
                "Micro: filenames and equal dimensions are not registration or group evidence. Supply seg_inputs.csv to enable training."
            )
    if "znse" in dom and not any(r["domain"] == "znse" for r in rr):
        d = a.znse or finddir(src, {"znse"})
        if d:
            check(d.is_dir(), "Bad --znse path")
            for p in sorted(d.rglob("*")):
                if p.suffix.lower() not in IMG or any(
                    w in str(p.relative_to(d)).lower()
                    for w in ["mask", "label", "annot", "augment", "ground_truth"]
                ):
                    continue
                key = (
                    "ZN_"
                    + ident(p.stem)[:40]
                    + "_"
                    + digest(p.relative_to(d).as_posix().encode())[:10]
                )
                r = record("znse", key, eligible=False)
                add_file(r, "rgb", p)
                rr.append(r)
            notes.append(
                "ZnSe: auto-discovery enables preview only. Supply original image groups and mask paths in CSV."
            )
    vision = None
    if "vision" in dom:
        p = a.vision or src / "VISION" / "Groove.tar.gz"
        if a.vision:
            check(p.is_file(), "Bad --vision path")
        if p.is_file():
            vision = p.resolve()
    check(rr or vision, "No inputs. Pass --data /home/tahiti/ReliefForge or use --inputs.")
    check(len({r["id"] for r in rr}) == len(rr), "Duplicate id")
    if a.limit:
        rr = rr[: a.limit]
    return rr, vision, notes


def validate(root, full=True):
    verify(root)
    records = read(root / "records.json")
    check(len(records) > 0 and len({r["id"] for r in records}) == len(records), "Inventory")
    for r in records:
        q = item(root, r)
        verify(q)
        check(r == read(q / "meta.json"), "metadata mismatch")
        if not full:
            continue
        if r["domain"] == "vision":
            t = np.load(q / "targets.npy", allow_pickle=False)
            check(
                t.shape == (2, *r["shape"]) and np.isin(t, [0, 1, 255]).all(), "COCO mask invalid"
            )
            check((r["split"] == "inference") == bool((t == 255).all()), "Unlabelled split")
            continue
        d = arrayfile(q / "geometry.npz")
        v = d["valid"]
        m = d["mask"]
        check(all(x.shape == tuple(r["shape"]) for x in d.values()), "Native alignment")
        if "z" in d:
            check(np.array_equal(np.isfinite(d["z"]), v), "Invalid heights")
        check(not (m & ~v).any() and int(m.sum()) == r["foreground"], "Foreground invalid")
        check(
            np.array_equal(np.array(Image.open(q / "draft.png")), np.where(v, m, 255)),
            "PNG mismatch",
        )
        check(not (d["centerline"] & ~m).any() and not (d["boundary"] & ~m).any(), "Bad structure")
        if r["domain"] == "ti":
            check(
                np.array_equal((d["vertical"] > 0) | (d["horizontal"] > 0), m),
                "Invalid directional layers",
            )
            files = list((q / "profiles").glob("*.npz"))
            check(len(files) == r["n_profiles"], "profiles missing")
            for p in files:
                s = arrayfile(p)
                x = s["x"]
                check(
                    np.all(np.diff(x) > 0)
                    and all(
                        np.isfinite(s[k]).all() and s[k].shape == x.shape
                        for k in ["z", "reference_z", "groove_mask"]
                    )
                    and s["groove_mask"].any(),
                    "Invalid section",
                )
    s = read(root / "summary.json")
    check(s["total"] == len(records), "Count mismatch")
    return records


def make_review(root, rr, name="Review.html"):
    def b64(p):
        return base64.b64encode(p.read_bytes()).decode("ascii")

    a = []
    for r in rr:
        q = item(root, r)
        a.append([r["id"], b64(q / "view.png"), b64(q / "draft.png"), r["missing"]])
    if a:
        doc = (ROOT / "src/review.html").read_text("utf8")
        atomic(root / name, doc.replace("/*DATA*/[]", json.dumps(a)))


def report(root, rr, notes, labels):
    js(root / "records.json", rr)
    table(root / "manifest.csv", [{k: v for k, v in r.items() if k != "tracks"} for r in rr])
    if labels:
        check_labels(rr, labels)
    sections = []
    masks = []
    ti = []
    template = []
    spectra = []
    for r in rr:
        domain = r["domain"]
        q = item(root, r)
        if domain == "vision":
            continue
        if domain in ("micro", "znse"):
            template.append(
                {
                    k: r.get(k, "")
                    for k in "domain id group family rgb height mask kind registered eligible invalid dx_um dy_um dz_um".split()
                }
            )
        d = arrayfile(q / "geometry.npz")
        alg = {k: d[k] for k in METHODS if k in d}
        for name, m in alg.items():
            spectra.append(
                dict(id=r["id"], method=name, pixels=int(m.sum()), valid=int(d["valid"].sum()))
            )
        if domain == "ti":
            ti.append(r)
            sections += section_scores(r["id"], r["group"], alg, d["valid"], r["dx"], r["dy"])
        kind, y = targets(root, r, labels, False, d["valid"])
        if kind == "independent" and (y != 255).any():
            for method, m in alg.items():
                masks.append(
                    dict(
                        id=r["id"],
                        domain=domain,
                        task="groove",
                        method=method,
                        group=r["group"] or r["id"],
                        **score(m, y[0], d["valid"]),
                    )
                )
    if template:
        for t in template:
            for k in ["registered", "eligible"]:
                t[k] = int(t[k])
        table(root / "seg_inputs.template.csv", template)
    if spectra:
        table(root / "areas.csv", spectra)
    if sections:
        table(root / "sections_1d.csv", sections)
        table(
            root / "summary_1d.csv",
            aggregates(sections, ["interval_iou", "edge_mae_um", "width_ae_um"]),
        )
    if masks:
        table(root / "metrics_2d.csv", masks)
        table(root / "summary_2d.csv", grouped(masks))
    if len(set(r["group"] for r in ti)) >= 3:
        for key in ["group", "family"]:
            if len({r[key] for r in ti}) < 3:
                continue
            sets = folds(ti, key)
            js(
                root / (key + "_splits.json"),
                [
                    {k: [r["id"] for r in s] for k, s in zip(("train", "val", "test"), z)}
                    for z in sets
                ],
            )
    make_review(root, ti)
    for domain in ["micro", "znse"]:
        extra = [r for r in rr if r["domain"] == domain]
        for offset in range(0, len(extra), 12):
            make_review(
                root, extra[offset : offset + 12], f"Review_{domain}_{offset // 12:03d}.html"
            )
    vis = [r for r in rr if r["domain"] == "vision"]
    if vis:
        by = defaultdict(set)
        for r in vis:
            by[r["pixel_hash"]].add(r["split"])
        overlaps = sum(len(a) > 1 for a in by.values())
        notes.append(
            f"VISION duplicate image hashes spanning splits: {overlaps}. Overlap train/val will block training."
        )
    counts = {d: sum(r["domain"] == d for r in rr) for d in ("ti", "micro", "znse", "vision")}
    summary = dict(
        total=len(rr),
        counts=counts,
        ti_specimens=len({r["group"] for r in ti}),
        ti_profiles=sum(r["n_profiles"] for r in ti),
        independent_groove_masks=len({r["id"] for r in masks}),
        ti_empty=sum(r["foreground"] == 0 for r in ti),
        ti_unobserved=sum(r["missing"] for r in ti),
        notes=notes,
        environment=runtime(),
    )
    js(root / "summary.json", summary)
    s = ["ReliefForge Seg | full-resolution inputs"] + [
        f"{k} = {v}" for k, v in summary.items() if k not in ["environment", "notes"]
    ]
    s += [
        "No independent 2D groove scores without pixel labels. Section results are 1D only.",
        "Draft mask: foreground 1, background 0, unobserved 255.",
    ] + notes
    atomic(root / "SUMMARY.txt", "\n".join(s) + "\n")
    log("\n".join(s[:9]))


def run(a):
    rr, vision, notes = discover(a)
    root = a.out.resolve()
    check(a.labels is None or a.labels.is_dir(), "Missing --labels folder")
    check(
        a.labels is None or not root.is_relative_to(a.labels.resolve()),
        "Keep output separate from human labels",
    )
    plan = dict(
        version="1.0",
        records=rr,
        vision=str(vision) if vision else None,
        vision_sha=sha(vision) if vision else None,
        limit=a.limit,
        include_inference=a.inference,
        labels=index(a.labels) if a.labels else None,
        environment=runtime(),
        source=source_id(),
    )
    with lock(root):
        safe_plan(root, plan)
        if (root / "FILES.sha256").exists():
            validate(root)
            log("REUSE verified complete run")
            return
        done = []

        def accept(res):
            r, state = res
            done.append(r)
            log(len(done), r["id"], state, round(r["seconds"], 2), "s", r["peak_rss_MiB"], "MiB")
            with (root / "jobs.jsonl").open("a") as f:
                f.write(json.dumps(dict(id=r["id"], status=state, at=time.time())) + "\n")

        if rr:
            accept(prep_one(root, rr[0], a.timeout))
            js(
                root / "micro.json",
                dict(
                    id=done[0]["id"], seconds=done[0]["seconds"], peak_MiB=done[0]["peak_rss_MiB"]
                ),
            )
            with ProcessPoolExecutor(a.jobs) as ex:
                futures = {ex.submit(prep_one, root, r, a.timeout): r["id"] for r in rr[1:]}
                for job in as_completed(futures):
                    try:
                        accept(job.result())
                    except Exception:
                        log("FAILED", futures[job])
                        raise
        if vision:
            for i, (r, rgb, y) in enumerate(stream_vision(vision, notes, a.inference)):
                if a.limit and i >= a.limit:
                    break
                check(r["id"] not in {q["id"] for q in rr}, "ID collision")
                accept(prep_one(root, r, a.timeout, (rgb, y)))
        check(done, "Empty run")
        report(root, sorted(done, key=lambda r: r["id"]), notes, a.labels)
        seal(root)
        validate(root)
        log("VERIFY PASS", root)


def main():
    c = argparse.ArgumentParser()
    c.add_argument("action", choices=["run", "verify", "inventory", "status"])
    c.add_argument("--out", type=Path, default=ROOT / "work" / "run01")
    c.add_argument("--data", type=Path, default=ROOT.parent)
    for k in ["micro", "vision", "znse", "inputs", "labels"]:
        c.add_argument("--" + k, type=Path)
    c.add_argument(
        "--domains",
        nargs="+",
        choices=["ti", "micro", "vision", "znse"],
        default=["ti", "micro", "vision", "znse"],
    )
    c.add_argument("--require-ti", action="store_true")
    c.add_argument("--subset", action="store_true")
    c.add_argument("--inference", action="store_true")
    c.add_argument("--limit", type=int, default=0)
    c.add_argument("--jobs", type=int, default=2)
    c.add_argument("--timeout", type=int, default=180)
    a = c.parse_args()
    check(1 <= a.jobs <= 12 and a.timeout > 0 and a.limit >= 0, "Invalid jobs, timeout or limit")
    if a.action == "verify":
        log("VERIFY PASS", len(validate(a.out)), "records")
    elif a.action == "inventory":
        rr, vision, notes = discover(a)
        log(Counter(r["domain"] for r in rr), "VISION", vision)
        if vision:
            counts = Counter()
            for r, _, y in stream_vision(vision, notes, a.inference):
                counts[r["split"]] += 1
            log(counts)
        for n in notes:
            log(n)
    elif a.action == "status":
        log(
            "Units with checksum files",
            len(list((a.out / "items").glob("*/FILES.sha256"))),
            "Frozen",
            (a.out / "FILES.sha256").exists(),
        )
        if (a.out / "SUMMARY.txt").is_file():
            print((a.out / "SUMMARY.txt").read_text())
    else:
        run(a)


if __name__ == "__main__":
    main()
