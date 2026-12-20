"""Optional training, out-of-fold export, and inference. Requires torch>=2.6. Does not download weights."""

import argparse
import random
import resource
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from base import (
    ROOT,
    alarm,
    check,
    index,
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
from experiment import check_labels, folds, targets
from geometry import fields
from metrics import aggregates, grouped, score, section_scores
from net import Patches, compatible, infer, loss, model, sample

ARCH = ["unet", "geo", "edge", "unetpp", "deeplab", "segformer"]


def save_checkpoint(path, d):
    tmp = path.with_suffix(".part")
    torch.save(d, tmp)
    tmp.replace(path)


def restore(p, device):
    return torch.load(p, map_location=device, weights_only=True)


def rgb_only(x):
    y = x.clone()
    y[:, 3:7] = 0
    y[:, 8] = 0
    return y


def choose_device(name, limit):
    if name == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        if free / 2**30 >= limit + 1.5:
            torch.cuda.set_per_process_memory_fraction(min(limit * 2**30 / total, 1.0))
            log("CUDA allocator limit", limit, "GiB")
            return "cuda"
        log("CUDA headroom insufficient for requested limit and 1.5 GiB reserve.")
    check(
        name == "auto",
        "CUDA unavailable or insufficient headroom. Use --device cpu or reduce --gpu-gib.",
    )
    return "cpu"


def setseed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def labelled(root, records, cfg, labels):
    # Only access labels on the requested side of an already frozen split.
    out = []
    for r in records:
        typ, y = targets(root, r, labels, cfg["weak"])
        if y is None or not (y != 255).any():
            continue
        pos = np.flatnonzero((y == 1).any(axis=(1, 2))).tolist()
        out.append(dict(r, positive_classes=pos, supervision=typ))
    return out


def fit(root, train, cfg, labels, folder, device):
    seed = cfg["seed"]
    setseed(seed)
    rng = np.random.default_rng(seed)
    batch = Patches(root, train, cfg, labels)
    net = model(cfg["model"], cfg["n"]).to(device)
    teacher = model(cfg["model"], 1).to(device) if cfg["mode"] == "distill" else None
    pars = list(net.parameters()) + (list(teacher.parameters()) if teacher is not None else [])
    opt = torch.optim.AdamW(pars, lr=cfg["lr"], weight_decay=1.0e-4)
    last = folder / "last.pt"
    start = 0
    history = []
    if last.exists():
        d = restore(last, device)
        check(d["cfg"] == cfg, "Checkpoint config mismatch")
        net.load_state_dict(d["state"])
        if teacher is not None:
            teacher.load_state_dict(d["teacher"])
        opt.load_state_dict(d["opt"])
        start = d["step"]
        rng.bit_generator.state = d["rng"]
        torch.set_rng_state(d["torch_rng"].cpu())
        if device == "cuda":
            torch.cuda.set_rng_state(d["cuda_rng"].cpu())
        history = d["history"]
        log("RESUME", start)
    net.train()
    t = time.time()
    for i in range(start + 1, cfg["steps"] + 1):
        x, y, a = batch.batch(rng, cfg["batch"], device)
        opt.zero_grad(set_to_none=True)
        s = net(rgb_only(x) if teacher is not None else x)
        L = loss(s, y, x if teacher is None else rgb_only(x), a, cfg["model"])
        if teacher is not None:
            q = teacher(x)
            v = (y != 255).float()
            kd = F.binary_cross_entropy_with_logits(
                s[:, :1] / 2, (q[:, :1].detach() / 2).sigmoid(), reduction="none"
            )
            L = L + loss(q, y, x, a, cfg["model"]) + 0.4 * (kd * v).sum() / v.sum().clamp_min(1)
        check(torch.isfinite(L).item(), "Non-finite training loss")
        L.backward()
        torch.nn.utils.clip_grad_norm_(pars, 3.0, error_if_nonfinite=True)
        opt.step()
        history.append(float(L.detach()))
        if i == 1 or i % 50 == 0 or i == cfg["steps"]:
            log(
                cfg["model"],
                i,
                "/",
                cfg["steps"],
                "loss",
                round(history[-1], 5),
                "time",
                round(time.time() - t, 1),
                "s",
            )
            save_checkpoint(
                last,
                dict(
                    cfg=cfg,
                    state=net.state_dict(),
                    teacher=teacher.state_dict() if teacher is not None else None,
                    step=i,
                    opt=opt.state_dict(),
                    rng=rng.bit_generator.state,
                    torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state() if device == "cuda" else None,
                    history=history,
                ),
            )
    js(folder / "loss.json", history)
    return net


def calibrate(root, va, cfg, labels, net, device):
    grid = np.array([0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.98, 0.99])
    tally = np.zeros((cfg["n"], len(grid), 3), "i8")
    used = []
    for r in va:
        kind, y = targets(root, r, labels, False)
        if kind not in ["independent", "coco"]:
            continue
        x = sample(root, r, cfg["mode"], deploy=True)[0]
        p = infer(net, x, cfg["tile"], device, cfg["n"])
        used.append(r["id"])
        for j in range(len(p)):
            v = y[j] != 255
            t = y[j] == 1
            for i, cut in enumerate(grid):
                b = (p[j] >= cut) & v
                tally[j, i] += [(b & t).sum(), b.sum(), t.sum()]
    thresholds = []
    for r in tally:
        crit = 2 * r[:, 0] / np.maximum(1, r[:, 1] + r[:, 2])
        thresholds.append(
            float(grid[np.flatnonzero(crit == crit.max())[-1]]) if crit.max() > 0 else 0.5
        )
    return dict(thresholds=thresholds, used=used, counts=tally.tolist(), grid=grid.tolist())


def export(root, te, cfg, labels, net, device, thr, folder, testing=True):
    metric = []
    one = []
    logrows = []
    for r in te:
        x = sample(root, r, cfg["mode"], deploy=True)[0]
        t = time.perf_counter()
        z = infer(net, x, cfg["tile"], device, cfg["n"], extra=True)
        elapsed = time.perf_counter() - t
        p = z[: cfg["n"]]
        # RGB-only student receives no height, even for postprocessing at inference.
        valid = (
            x[8] > 0
            if (cfg["mode"] == "height" or (cfg["mode"] in ["auto", "fusion"] and r["has_z"]))
            else np.ones(r["shape"], bool)
        )
        kind, y = targets(root, r, labels, False) if testing else ("none", None)
        for j, task in enumerate(cfg["tasks"]):
            mask = (p[j] >= thr[j]) & valid
            q = folder / "predictions" / r["id"]
            s = np.clip(p[j], 1e-6, 1 - 1.0e-6)
            entropy = -(s * np.log2(s) + (1 - s) * np.log2(1 - s))
            payload = dict(prob=p[j], entropy=entropy, valid=valid)
            if task == "groove":
                payload.update(fields(mask, valid))
                if cfg["model"] in ("geo", "edge"):
                    payload["edge_prob"] = 1 / (1 + np.exp(-np.clip(z[1], -60, 60)))
                    if cfg["model"] == "geo":
                        payload["axis_prob"] = 1 / (1 + np.exp(-np.clip(z[2], -60, 60)))
                        payload["learned_distance_px"] = 16 / (1 + np.exp(-np.clip(z[3], -60, 60)))
                        payload["learned_orientation_rad"] = 0.5 * np.arctan2(z[5], z[4])
            npz(q / (task + ".npz"), **payload)
            pic(q / (task + ".png"), np.where(valid, mask, 255).astype("u1"))
            detail = dict(
                id=r["id"], group=r["group"], domain=r["domain"], task=task, method=cfg["model"]
            )
            logrows.append(
                dict(**detail, foreground=int(mask.sum()), seconds=elapsed, reference=kind)
            )
            if kind in ("coco", "independent") and np.any((y[j] != 255) & valid):
                metric.append(dict(**detail, **score(mask, y[j], valid)))
            if testing and r["domain"] == "ti":
                one.extend(
                    section_scores(
                        r["id"], r["group"], {cfg["model"]: mask}, valid, r["dx"], r["dy"]
                    )
                )
    table(folder / "inference.csv", logrows)
    if metric:
        table(folder / "pixel.csv", metric)
        table(folder / "pixel_summary.csv", grouped(metric))
    if one:
        table(folder / "sections.csv", one)
        table(
            folder / "section_summary.csv",
            aggregates(one, ["interval_iou", "edge_mae_um", "width_ae_um"]),
        )
    return metric, one


def run_fold(root, triplet, cfg, labels, folder, device, seconds):
    tr, va, te = triplet
    with lock(folder), alarm(seconds):
        plan = dict(
            cfg=cfg,
            splits={k: [r["id"] for r in s] for k, s in zip(["train", "val", "test"], triplet)},
        )
        safe_plan(folder, plan)
        if (folder / "FILES.sha256").exists():
            verify(folder)
            return read(folder / "evaluation.json")
        training = labelled(root, tr, cfg, labels)
        check(
            training,
            "No labels in train. For a technical run use --weak only with Ti or eligible Micro-Topo.",
        )
        table(
            folder / "training.csv",
            [
                dict(
                    id=r["id"],
                    group=r["group"],
                    label=r["supervision"],
                    positive=r["positive_classes"],
                )
                for r in training
            ],
        )
        log("TRAIN", len(training), "VAL", len(va), "TEST", len(te), folder.name)
        started = time.time()
        net = fit(root, training, cfg, labels, folder, device)
        cal = calibrate(root, va, cfg, labels, net, device)
        js(folder / "calibration.json", cal)
        save_checkpoint(
            folder / "model.pt", dict(cfg=cfg, state=net.state_dict(), thresholds=cal["thresholds"])
        )
        mm, ss = export(root, te, cfg, labels, net, device, cal["thresholds"], folder)
        stats = dict(
            pixel=mm,
            sections=ss,
            seconds=time.time() - started,
            rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            gpu_MiB=torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None,
        )
        js(folder / "evaluation.json", stats)
        (folder / "last.pt").unlink(missing_ok=True)
        seal(folder)
        verify(folder)
        return stats


def main():
    c = argparse.ArgumentParser()
    c.add_argument("action", choices=["train", "predict", "benchmark"])
    c.add_argument("--run", type=Path, default=ROOT / "work" / "run01")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--labels", type=Path)
    c.add_argument("--models", choices=ARCH, nargs="+")
    c.add_argument(
        "--domains", choices=["ti", "znse", "micro", "vision"], nargs="+", default=["ti"]
    )
    c.add_argument("--mode", choices=["height", "rgb", "auto", "fusion", "distill"], default="auto")
    c.add_argument("--scheme", choices=["group", "family", "domain"], default="group")
    c.add_argument("--held", choices=["ti", "micro", "znse"])
    c.add_argument("--folds", type=int, default=5)
    c.add_argument("--fold", type=int)
    c.add_argument("--steps", type=int, default=600)
    c.add_argument("--batch", type=int, default=4)
    c.add_argument("--tile", type=int, default=192)
    c.add_argument("--lr", type=float, default=0.0006)
    c.add_argument("--seed", type=int, default=42)
    c.add_argument("--device", choices=["cpu", "auto", "cuda"], default="auto")
    c.add_argument("--gpu-gib", type=float, default=3.0)
    c.add_argument("--timeout", type=int, default=10800)
    c.add_argument("--weak", action="store_true")
    c.add_argument("--checkpoint", type=Path)
    c.add_argument("--split", choices=["train", "val", "inference", "all"], default="all")
    a = c.parse_args()
    root = a.run.resolve()
    check(
        a.steps >= 1
        and a.batch > 0
        and a.tile >= 64
        and a.tile % 32 == 0
        and a.lr > 0
        and a.timeout > 0
        and a.gpu_gib > 0,
        "Invalid training parameters",
    )
    torch.set_num_threads(1)
    verify(root)
    allrec = read(root / "records.json")
    check_labels(allrec, a.labels)
    rr = [r for r in allrec if r["domain"] in a.domains]
    vis = "vision" in a.domains
    check(
        (not vis or a.domains == ["vision"]) and set(a.domains) == {r["domain"] for r in rr},
        "Missing data or incompatible tasks",
    )
    device = choose_device(a.device, a.gpu_gib)
    out = a.out.resolve()
    check(not out.is_relative_to(root), "Keep output outside sealed data directory")
    if a.action == "predict":
        check(a.checkpoint is not None, "--checkpoint required")
        weights = restore(a.checkpoint, device)
        cfg = weights["cfg"]
        check(vis == (cfg["n"] == 2), "Mismatched task")
        net = model(cfg["model"], cfg["n"])
        net.load_state_dict(weights["state"])
        net.to(device)
        rr = [r for r in rr if (a.split == "all" or r.get("split") == a.split)]
        check(
            rr and all(compatible(r, cfg["mode"], True) for r in rr), "No compatible inference data"
        )
        with lock(out), alarm(a.timeout):
            safe_plan(
                out,
                dict(
                    checkpoint=sha(a.checkpoint),
                    records=sha(root / "FILES.sha256"),
                    ids=[r["id"] for r in rr],
                    code=source_id(),
                ),
            )
            if (out / "FILES.sha256").exists():
                verify(out)
                return
            export(root, rr, cfg, None, net, device, weights["thresholds"], out, False)
            seal(out)
            verify(out)
        return
    rr = [
        r
        for r in rr
        if (r["domain"] in ["ti", "vision"] or r.get("eligible", False))
        and r.get("split") != "inference"
    ]
    check(
        set(a.domains) == {r["domain"] for r in rr},
        "Need verified groups and eligibility via seg_inputs.csv",
    )
    check(
        all(compatible(r, a.mode) for r in rr), "Missing modality or registration. See README_RU.md"
    )
    if a.mode == "rgb" and not vis:
        check(
            all(not r["has_z"] or r.get("registered") for r in rr),
            "RGB labels from height need confirmed registration",
        )
    check(not (vis and a.weak), "Use COCO targets for VISION")
    tasks = ["s_burr", "s_scratch"] if vis else ["groove"]
    sets = folds(rr, a.scheme, a.folds, a.seed, a.held)
    which = list(range(len(sets))) if a.fold is None else [a.fold]
    check(all(0 <= i < len(sets) for i in which), "Unknown fold")
    names = a.models or (
        ["unet", "unetpp", "deeplab", "segformer"] + ([] if vis else ["edge", "geo"])
        if a.action == "benchmark"
        else ["unet" if vis else "geo"]
    )
    check(not (vis and set(names) & {"geo", "edge"}), "Do not impose groove axes on defects")
    check(len(set(names)) == len(names), "Duplicate model")
    if set(names) - {"geo", "edge", "unet"}:
        check(a.batch >= 2, "Use batch >=2 for BatchNorm")
    plan = dict(
        version="1.0",
        models=names,
        scheme=a.scheme,
        domains=a.domains,
        held=a.held,
        mode=a.mode,
        steps=a.steps,
        lr=a.lr,
        batch=a.batch,
        tile=a.tile,
        weak=a.weak,
        seed=a.seed,
        device=device,
        torch=str(torch.__version__),
        environment=runtime(),
        n=len(tasks),
        tasks=tasks,
        code=source_id(),
        input=sha(root / "FILES.sha256"),
        labels=index(a.labels) if a.labels else None,
        folds=a.folds,
        which=which,
    )
    with lock(out):
        safe_plan(out, plan)
        if (out / "FILES.sha256").exists():
            verify(out)
            log("REUSE verified run")
            return
        allm = []
        alls = []
        for i in which:
            for name in names:
                cfg = dict(plan, model=name, fold=i, seed=a.seed + i)
                d = run_fold(
                    root, sets[i], cfg, a.labels, out / name / ("fold%d" % i), device, a.timeout
                )
                allm += d["pixel"]
                alls += d["sections"]
        if allm:
            table(out / "summary_2d.csv", grouped(allm))
            table(out / "per_image.csv", allm)
        if alls:
            table(
                out / "summary_1d.csv",
                aggregates(alls, ["interval_iou", "edge_mae_um", "width_ae_um"]),
            )
        js(
            out / "status.json",
            dict(
                fits=len(names) * len(which),
                pixel_scores=len(allm),
                section_comparisons=len(alls),
                device=device,
            ),
        )
        seal(out)
        verify(out)
        log("TRAINING PASS", read(out / "status.json"))


if __name__ == "__main__":
    main()
