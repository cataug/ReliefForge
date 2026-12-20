#!/usr/bin/env python3
"""Read-only ReliefForge status and qualitative plots from saved held-out predictions.

status needs only the Python standard library. qual needs numpy, matplotlib, Pillow.
No training, checkpoint loading, CUDA initialization or experiment-file updates.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import textwrap
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


LABELS = {
    "micro": "MicroTopo: RGB -> profile", "ti": "Ti: process -> profile",
    "vision": "Groove: defect segmentation", "representation": "Profile reconstruction",
    "znse_image": "ZnSe: image -> profile", "znse_process": "ZnSe: process -> profile",
    "paired": "ZnSe: uncertainty transfer",
}
BG, AX_BG, GRID = "#FAF8F2", "#F4F1E8", "#D8D3C5"
STYLE_SOURCE = "https://github.com/cataug/fractional-lora-unlearning/blob/main/FIGURES/build_figures.py"


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {} if default is None else default


def find_work(root, explicit=None):
    if explicit:
        work = Path(explicit).expanduser().resolve()
        if not (work / "plan.json").is_file():
            raise ValueError(f"No plan.json in {work}")
        return work
    for name in ("experiments_adaptive_v2", "experiments_v1", "experiments_cpu_v1"):
        work = root / name
        if (work / "plan.json").is_file():
            return work
    raise ValueError("No experiment plan found; specify --work")


def has_outputs(folder):
    metrics = folder / "test_metrics.csv"
    prediction = folder / "test.npz"
    if not metrics.is_file() or metrics.stat().st_size == 0 or not prediction.is_file():
        return False
    try:
        with zipfile.ZipFile(prediction) as z:
            return {"pred.npy", "y.npy", "indices.npy", "variance.npy"} <= set(z.namelist())
    except (OSError, zipfile.BadZipFile):
        return False


def live_worker(pid, job_id):
    if not pid:
        return None
    try:
        cmd = Path(f"/proc/{int(pid)}/cmdline").read_bytes().decode(errors="replace")
        return "rfbench.adaptive_worker" in cmd and job_id in cmd
    except (OSError, ValueError):
        return False


def snapshot(work):
    plan = read_json(work / "plan.json")
    if not isinstance(plan.get("jobs"), list):
        raise ValueError("plan.json has no jobs list")
    rows = []
    for job in plan["jobs"]:
        folder = work / "runs" / job["id"]
        status = read_json(folder / "status.json")
        state = status.get("status", "BLOCKED" if "blocked" in job else "QUEUED")
        if state == "DONE" and not has_outputs(folder):
            state = "DONE_MISSING_FILES"
        if state == "RUNNING" and live_worker(status.get("pid"), job["id"]) is False:
            state = "STALE_RUNNING"
        rows.append(dict(job=job, folder=folder, status=status, state=state,
                         progress=read_json(folder / "progress.json")))
    return plan, rows


def status_text(work):
    plan, rows = snapshot(work)
    counts = Counter(r["state"] for r in rows)
    blocks = defaultdict(Counter)
    models = defaultdict(Counter)
    for r in rows:
        j = r["job"]
        blocks[j["block"]][r["state"]] += 1
        models[(j["block"], j["model"])][r["state"]] += 1
    total = len(rows)
    blocked = counts["BLOCKED"]
    ready = total - blocked
    done = counts["DONE"]
    lines = ["ReliefForge — saved experiment status", f"Work: {work}",
             f"Scheduled tasks: {total}; blocked: {blocked}; available: {ready}",
             f"DONE with prediction/metrics files: {done}/{ready} "
             + (f"({100 * done / ready:.1f}%)" if ready else ""),
             "States: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())), "",
             "BLOCK                     ALL  DONE   RUN QUEUE  FAIL BLOCK OTHER"]
    for block, c in sorted(blocks.items()):
        other = sum(c.values()) - sum(c[k] for k in ("DONE", "RUNNING", "QUEUED", "FAILED", "BLOCKED"))
        lines.append(f"{block:25s} {sum(c.values()):4d} {c['DONE']:5d} {c['RUNNING']:5d} "
                     f"{c['QUEUED']:5d} {c['FAILED']:5d} {c['BLOCKED']:5d} {other:5d}")
        lines.append("  " + LABELS.get(block, block))
    lines += ["", "MODEL / FOLDS OR MEMBERS: DONE / SCHEDULED"]
    for (block, model), c in sorted(models.items()):
        lines.append(f"  {block:17s} {model:24s} {c['DONE']:2d}/{sum(c.values()):2d}")
    lines += ["", "ACTIVE / REQUIRING ATTENTION"]
    for r in rows:
        if r["state"] in ("RUNNING", "STALE_RUNNING", "FAILED", "DONE_MISSING_FILES", "YIELDED", "RETRY_CPU", "INTERRUPTED"):
            s, q = r["status"], r["progress"]
            detail = (f"device={s.get('device', q.get('device', '?'))} "
                      f"stage={q.get('stage', '?')} epoch={q.get('epoch', '?')}/{q.get('epochs', '?')}")
            lines.append(f"  {r['state']}: {r['job']['id']} {detail}")
            if s.get("reason"):
                lines.append("    " + s["reason"])
    complete = [r["status"] for r in rows if r["state"] == "DONE"]
    fits = sum(int(s.get("model_fits", 0)) for s in complete)
    aux = sum(int(s.get("auxiliary_cpu_fits", 0)) for s in complete)
    lines += ["", f"Recorded model fits in completed tasks: {fits}; auxiliary CPU controls: {aux}.",
              "A scheduled task may include a small hyperparameter grid; derived ensembles add no training.",
              "Task percentage is not elapsed-time percentage. File presence is not an accuracy audit."]
    index = read_json(work / "index.json")
    for name, records in index.get("datasets", {}).items():
        if records:
            lines.append(f"Data {name}: {len(records)} observations, {len({r['group'] for r in records})} groups")
    return "\n".join(lines), plan, rows


def plotting_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 16, "axes.titlesize": 20,
        "axes.labelsize": 18, "xtick.labelsize": 15, "ytick.labelsize": 15,
        "legend.fontsize": 12, "figure.titlesize": 22, "axes.linewidth": 1.,
        "lines.linewidth": 2.2, "axes.edgecolor": "black", "text.color": "black",
        "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
        "figure.facecolor": BG, "axes.facecolor": AX_BG,
    })
    return plt


def style_axis(ax, title="", xlabel="", ylabel="", grid=True):
    ax.set_facecolor(AX_BG)
    if grid:
        ax.grid(True, color=GRID, linewidth=.8, alpha=.7)
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(1.)
    ax.set_title(title, weight="bold", pad=12)
    ax.set_xlabel(xlabel, labelpad=8, weight="bold")
    ax.set_ylabel(ylabel, labelpad=8, weight="bold")


def save_figure(fig, path, dpi):
    for ext in ("png", "pdf"):
        target = path.with_suffix("." + ext)
        fig.savefig(target, dpi=dpi, bbox_inches="tight", facecolor=BG)
        print("[SAVED]", target, flush=True)


def progress_figure(rows, out, plt, dpi):
    import numpy as np
    blocks = defaultdict(Counter)
    for r in rows:
        state = r["state"]
        key = state if state in ("DONE", "RUNNING", "QUEUED", "BLOCKED") else "REVIEW"
        blocks[r["job"]["block"]][key] += 1
    fig, ax = plt.subplots(figsize=(13, max(4., .8 * len(blocks) + 1.5)))
    names = sorted(blocks)
    colors = dict(DONE=plt.colormaps["viridis"](.58), RUNNING=plt.colormaps["viridis"](.30),
                  QUEUED=plt.colormaps["viridis"](.88), BLOCKED="#BDB9AE", REVIEW="#C78065")
    left = np.zeros(len(names))
    for state in ("DONE", "RUNNING", "QUEUED", "BLOCKED", "REVIEW"):
        width = np.array([blocks[name][state] for name in names])
        ax.barh(range(len(names)), width, left=left, color=colors[state], alpha=.78,
                edgecolor="black", linewidth=.8, label=state)
        for i, n in enumerate(width):
            if n:
                ax.text(left[i] + n / 2, i, str(n), ha="center", va="center", weight="bold", fontsize=13)
        left += width
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    style_axis(ax, "Experimental task status", "Scheduled tasks", "")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncol=5, fontsize=11)
    fig.tight_layout()
    save_figure(fig, out / "00_progress", dpi)
    plt.close(fig)


def predictions(folder):
    import numpy as np
    with np.load(folder / "test.npz", allow_pickle=False) as f:
        data = {k: f[k] for k in ("pred", "y", "variance", "indices")}
    if data["pred"].shape != data["y"].shape or data["variance"].shape != data["y"].shape:
        raise ValueError(f"Prediction/target/variance shapes disagree: {folder}")
    if len(data["indices"]) != len(data["pred"]) or len(set(map(int, data["indices"]))) != len(data["indices"]):
        raise ValueError(f"Invalid prediction indices: {folder}")
    if not all(np.isfinite(data[k]).all() for k in ("pred", "y", "variance")) or (data["variance"] < 0).any():
        raise ValueError(f"Invalid numerical predictions: {folder}")
    data["lookup"] = {int(i): k for k, i in enumerate(data["indices"])}
    return data


def model_label(name):
    return {"ours0": "Ours: member 0", "ours1": "Ours: member 1", "ours2": "Ours: member 2",
            "ensemble": "Image ensemble", "unet": "U-Net", "da2": "DA2-S", "da3": "DA3-S",
            "gpr": "GPR", "svr": "SVR", "xgb": "XGBoost", "rf": "Random forest",
            "ridge": "Ridge", "mlp": "MLP + B-spline", "segformer": "SegFormer-B0",
            "no_uncertainty": "Without uncertainty", "no_smooth": "Without smoothness"}.get(name, name)


def load_block(rows, block, requested_fold, max_models, ensemble_members):
    import numpy as np
    completed = [r for r in rows if r["state"] == "DONE" and r["job"]["block"] == block]
    if not completed:
        return None
    available = sorted({r["job"]["fold"] for r in completed})
    fold = available[0] if requested_fold is None else requested_fold
    selected = [r for r in completed if r["job"]["fold"] == fold]
    runs = {r["job"]["model"]: dict(data=predictions(r["folder"]), source=str(r["folder"] / "test.npz")) for r in selected}
    members = [f"ours{k}" for k in range(ensemble_members)]
    if ensemble_members > 1 and all(name in runs for name in members):
        ds = [runs[name]["data"] for name in members]
        if not all(np.array_equal(d["indices"], ds[0]["indices"]) and np.allclose(d["y"], ds[0]["y"]) for d in ds):
            raise ValueError("Ensemble members do not share held-out observations")
        mu = np.stack([d["pred"] for d in ds])
        runs["ensemble"] = dict(data=dict(pred=mu.mean(0), y=ds[0]["y"], indices=ds[0]["indices"],
            variance=np.mean([d["variance"] for d in ds], axis=0) + mu.var(0), lookup=ds[0]["lookup"]),
            source="derived for plotting from " + "; ".join(runs[name]["source"] for name in members))
    if block in ("micro", "znse_image"):
        order = ["ensemble", "ours0", "unet", "da3", "da2", "no_uncertainty", "no_smooth", "ours1", "ours2"]
    elif block == "vision":
        order = ["segformer", "unet"]
    else:
        order = ["proxy_full", "pgnn", "gpr", "svr", "xgb", "mlp", "ridge", "rf", "mean"]
    names = [n for n in order if n in runs] + sorted(set(runs) - set(order))
    if "ensemble" in names:
        names = [n for n in names if not n.startswith("ours")]
    if not names:
        return None
    names = names[:max_models]
    shared = set.intersection(*(set(runs[n]["data"]["lookup"]) for n in names))
    return fold, names, runs, shared


def measured_map(root, record, expected, length):
    import numpy as np
    source = Path(record.get("source", ""))
    if not source.is_file() or source.suffix != ".npy":
        return None
    row = None
    folder = root / "MicroTopo"
    for table in [folder / "dataset.csv"] + sorted(folder.glob("subset*.csv")):
        if not table.is_file():
            continue
        with table.open(encoding="utf-8-sig", newline="") as f:
            row = next((r for r in csv.DictReader(f) if Path(r.get("path_height", "")).name == source.name), None)
        if row:
            break
    if not row:
        return None
    raw = np.load(source, allow_pickle=False)
    z = raw.astype(np.float64) * float(row["z_length_per_digit"]) / 1000
    if np.issubdtype(raw.dtype, np.unsignedinteger):
        z[raw == np.iinfo(raw.dtype).max] = np.nan
    yy, xx = np.mgrid[:z.shape[0], :z.shape[1]]
    valid = np.isfinite(z)
    if valid.mean() < .95:
        return None
    step = max(1, z.size // 30000)
    a = np.c_[xx[valid][::step], yy[valid][::step], np.ones(valid.sum())[::step]]
    c = np.linalg.lstsq(a, z[valid][::step], rcond=None)[0]
    z = (z - c[0] * xx - c[1] * yy - c[2]).astype("float32")
    pos = [.5] if len(expected) == 1 else np.linspace(.15, .85, len(expected))
    target = np.stack([np.interp(np.linspace(0, z.shape[1] - 1, length), np.arange(z.shape[1]),
                                  z[int(round(p * (z.shape[0] - 1)))]) for p in pos])
    if not np.allclose(target, expected, rtol=1e-4, atol=1e-4):
        print("[WARN] Raw height differs from archived target; raw map omitted:", record["id"])
        return None
    return z


def profile_figure(root, block, fold, record, index, names, runs, out, plt, args):
    import numpy as np
    first = runs[names[0]]["data"]
    truth = first["y"][first["lookup"][index]]
    if truth.ndim != 2:
        raise ValueError("Expected profiles with shape (paths, samples)")
    path = truth.shape[0] // 2 if args.path_index is None else args.path_index
    if not 0 <= path < truth.shape[0]:
        raise ValueError("--path-index outside available paths")
    span = record.get("span_um")
    x = np.linspace(0, span, truth.shape[-1]) if span else np.linspace(-1, 1, truth.shape[-1])
    xlabel = "Lateral position ($\\mu$m)" if span else "Normalized lateral coordinate"
    image = None
    cache = Path(record["cache"])
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as f:
            if "image" in f:
                image = f["image"]
    height = measured_map(root, record, truth, truth.shape[-1]) if block == "micro" else None
    if image is not None:
        fig, axes = plt.subplots(1, 3, figsize=(21, 6.4), gridspec_kw={"width_ratios": [1, 1, 1.65]})
        pos = .5 if truth.shape[0] == 1 else float(np.linspace(.15, .85, truth.shape[0])[path])
        axes[0].imshow(image, extent=(0, 1, 1, 0), aspect="auto")
        for color, width in (("black", 4.), (plt.colormaps["viridis"](.92), 2.2)):
            axes[0].axhline(pos, color=color, linewidth=width)
        axes[0].set_xticks([]); axes[0].set_yticks([])
        style_axis(axes[0], f"Input RGB: path {path + 1}/{truth.shape[0]}", grid=False)
        error_ax, curve_ax = axes[1], axes[2]
        if height is not None:
            stride = max(1, int(np.ceil(max(height.shape) / 700)))
            low, high = np.nanpercentile(height, [1, 99])
            im = error_ax.imshow(height[::stride, ::stride], cmap="viridis", extent=(0, 1, 1, 0),
                                 aspect="auto", vmin=low, vmax=high)
            error_ax.axhline(pos, color="black", linewidth=1.6)
            error_ax.set_xticks([]); error_ax.set_yticks([])
            style_axis(error_ax, "Measured relative height", grid=False)
            bar = fig.colorbar(im, ax=error_ax, fraction=.045, pad=.035)
            bar.set_label("Height ($\\mu$m)", fontsize=15)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6.4))
        curve_ax, error_ax = axes
    title = "Measured and reconstructed profile" if block == "representation" else "Measured and predicted profile"
    style_axis(curve_ax, title, xlabel, "Height ($\\mu$m)")
    curve_ax.plot(x, truth[path], color="black", linewidth=3., label="Measured", zorder=8)
    if height is None:
        style_axis(error_ax, "Absolute profile error", xlabel, "Absolute error ($\\mu$m)")
    metrics = []
    for k, name in enumerate(names):
        data = runs[name]["data"]
        row = data["lookup"][index]
        if data["y"][row].shape != truth.shape or not np.allclose(data["y"][row], truth, atol=1e-4, rtol=1e-4):
            raise ValueError("Methods do not share the same measured reference")
        mean, variance = data["pred"][row], data["variance"][row]
        mae = float(np.mean(abs(mean[path] - truth[path])))
        color = plt.colormaps["viridis"]([.16, .40, .64, .86][k % 4])
        curve_ax.plot(x, mean[path], color=color, linewidth=2.5 if k == 0 else 2.,
                      linestyle=["-", "--", "-.", ":"][k % 4], label=f"{model_label(name)}: {mae:.3g} $\\mu$m")
        if k == 0 and (name == "ensemble" or name.startswith("ours") or name.startswith("proxy")):
            sd = np.sqrt(variance[path])
            curve_ax.fill_between(x, mean[path] - sd, mean[path] + sd, color=color, alpha=.15,
                                  label="$\\pm 1\\sigma$ spread (uncalibrated)")
        if height is None:
            error_ax.plot(x, abs(mean[path] - truth[path]), color=color,
                          linestyle=["-", "--", "-.", ":"][k % 4], label=model_label(name))
        metrics.append(dict(block=block, fold=fold, id=record["id"], group=record["group"], model=name,
                            path_index=path, selected_path_mae_um=mae,
                            all_paths_mae_um=float(np.mean(abs(mean - truth))), source=runs[name]["source"]))
    curve_ax.legend(loc="best", framealpha=.95, edgecolor="black", fontsize=11)
    title = LABELS.get(block, block) + " | specimen: " + str(record["group"])
    fig.suptitle(textwrap.fill(title, 105), weight="bold", fontsize=20)
    fig.tight_layout(rect=(0, 0, 1, .90), w_pad=2.1)
    name = f"{block}_f{fold}_{record['id']}"
    name = "".join(c if c.isalnum() or c in "_-" else "_" for c in name)
    save_figure(fig, out / name, args.dpi)
    plt.close(fig)
    return metrics


def segmentation_figure(fold, record, index, names, runs, out, plt, dpi):
    import numpy as np
    from matplotlib.patches import Patch
    with np.load(record["cache"], allow_pickle=False) as f:
        image = f["image"].astype(float) / 255
    first = runs[names[0]]["data"]
    target = first["y"][first["lookup"][index]] > .5
    fig, axes = plt.subplots(1, 2 + len(names), figsize=(6 * (2 + len(names)), 6.5))
    palette = [plt.colormaps["viridis"](.25)[:3], plt.colormaps["viridis"](.85)[:3]]
    def overlay(mask):
        result = image.copy()
        for c, color in enumerate(palette):
            result[mask[c]] = .45 * result[mask[c]] + .55 * np.array(color)
        return result
    axes[0].imshow(image); axes[0].set_title("Input RGB", weight="bold")
    axes[1].imshow(overlay(target)); axes[1].set_title("Annotated defects", weight="bold")
    rows = []
    for ax, name in zip(axes[2:], names):
        d = runs[name]["data"]; row = d["lookup"][index]
        if not np.array_equal(d["y"][row] > .5, target):
            raise ValueError("Segmentation references differ between models")
        pred = d["pred"][row] > .5
        ax.imshow(overlay(pred))
        values = []
        for c, label in enumerate(("burr", "scratch")):
            denominator = int(target[c].sum() + pred[c].sum())
            dice = float(2 * (target[c] & pred[c]).sum() / denominator) if denominator else None
            if dice is not None: values.append(dice)
            rows.append(dict(block="vision", fold=fold, id=record["id"], group=record["group"],
                             model=name, category=label, dice=dice, source=runs[name]["source"]))
        score = f"Dice={np.mean(values):.3f}" if values else "No foreground in reference/prediction"
        ax.set_title(model_label(name) + "\n" + score, weight="bold", fontsize=18)
    for ax in axes:ax.set_xticks([]);ax.set_yticks([])
    fig.legend(handles=[Patch(facecolor=c, label=n, edgecolor="black", alpha=.65) for c, n in zip(palette, ("Burr", "Scratch"))],
               loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Groove — held-out defect segmentation", weight="bold")
    fig.tight_layout(rect=(0, .08, 1, .90))
    save_figure(fig, out / f"vision_f{fold}_{record['id']}", dpi)
    plt.close(fig)
    return rows


def qualitative(root, work, args):
    import numpy as np
    plt = plotting_style()
    text, plan, rows = status_text(work)
    index = read_json(work / "index.json")
    config = read_json(work / "config.json")
    base = Path(args.out).expanduser().resolve() if args.out else root / "QUALITATIVE"
    base.mkdir(parents=True, exist_ok=True)
    out = base / datetime.now().astimezone().strftime("run_%Y%m%d_%H%M%S_%f")
    out.mkdir()
    (out / "STATUS.txt").write_text(text + "\n")
    progress_figure(rows, out, plt, args.dpi)
    selected, metrics, errors = [], [], []
    for block in args.blocks:
        try:
            loaded = load_block(rows, block, args.fold, args.max_models,
                                int(config.get("ensemble_members", 3)))
            if loaded is None:
                print(f"[SKIP] {block}: no completed held-out predictions yet")
                continue
            fold, names, runs, candidates = loaded
            job = next(j for j in plan["jobs"] if j["block"] == block)
            records = index["datasets"][job["dataset"]]
            order = sorted(candidates, key=lambda i: hashlib.sha256(f"{args.seed}:{records[i]['id']}".encode()).digest())
            seen = set()
            for idx in order:
                rec = records[idx]
                if rec["group"] in seen:continue
                seen.add(rec["group"])
                if block == "vision":
                    data = segmentation_figure(fold, rec, idx, names[:2], runs, out, plt, args.dpi)
                else:
                    data = profile_figure(root, block, fold, rec, idx, names, runs, out, plt, args)
                metrics.extend(data)
                selected.append(dict(block=block, fold=fold, id=rec["id"], group=rec["group"], models=names))
                if len(seen) >= args.samples:break
        except Exception as error:
            errors.append(f"{block}: {type(error).__name__}: {error}")
            print("[WARN]", errors[-1])
    if metrics:
        fields = list(dict.fromkeys(k for r in metrics for k in r))
        with (out / "sample_metrics.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fields); writer.writeheader(); writer.writerows(metrics)
    provenance = dict(work=str(work), selection="SHA256(seed:sample_id), distinct specimen groups; no error-based selection",
        seed=args.seed, selected=selected, errors=errors, style_source=STYLE_SOURCE,
        note="Archived test predictions only; no inference or training. Spread is not a calibrated interval.")
    (out / "selection.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")
    (out / "README.txt").write_text(
        "Qualitative plots from saved held-out predictions. No training was run.\n"
        "Specimens are selected deterministically by ID, independently of prediction error.\n"
        "Curve MAE is for the displayed scanline, not the complete benchmark.\n"
        "The height image is measured, not a predicted full height map.\n"
        "Its color range clips the lowest/highest 1% only for display contrast.\n"
        "The pipeline predicts profiles; no full predicted surface is invented.\n"
        "Bands show uncalibrated pointwise +/-1 sigma, not a guaranteed coverage level.\n"
        "Profile reconstruction and process prediction are different tasks.\n"
        "Snapshot status files may change while training continues.\n"
    )
    print("\n[OUTPUT]", out, flush=True)
    print(f"Qualitative samples: {len(selected)}; see STATUS.txt, selection.json and sample_metrics.csv.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", nargs="?", choices=["status", "qual"], default="status")
    p.add_argument("--root", type=Path, default=Path("/home/tahiti/ReliefForge"))
    p.add_argument("--work", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--samples", type=int, default=2)
    p.add_argument("--blocks", nargs="+", default=["micro", "ti", "vision"])
    p.add_argument("--fold", type=int)
    p.add_argument("--max-models", type=int, default=4)
    p.add_argument("--path-index", type=int)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dpi", type=int, default=240)
    args = p.parse_args()
    root = args.root.expanduser().resolve()
    work = find_work(root, args.work)
    if args.command == "status":
        print(status_text(work)[0], flush=True)
    else:
        if args.samples < 1 or not 1 <= args.max_models <= 4:
            raise ValueError("--samples must be positive; --max-models must be 1..4")
        # This utility never imports torch or initializes CUDA.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[name] = "1"
        if hasattr(os, "setpriority"):
            try:os.setpriority(os.PRIO_PROCESS, 0, 19)
            except OSError:pass
        qualitative(root, work, args)


if __name__ == "__main__":
    main()
