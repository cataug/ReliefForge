#!/usr/bin/env python3
"""Read-only diagnostics of completed ReliefForge held-out predictions.

No Torch/checkpoints/training. Dependencies: NumPy; SciPy for fixed-basis diagnostics.
Writes only to ROOT/STATS/<timestamp>. Test diagnostics must not select hyperparameters.
"""
import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
try:
    os.nice(19)
except OSError:
    pass
import numpy as np


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {} if default is None else default


def gm(values, groups):
    values, groups = np.asarray(values, float), np.asarray(groups, str)
    means = []
    for group in np.unique(groups):
        a = values[groups == group]
        a = a[np.isfinite(a)]
        if len(a):
            means.append(float(a.mean()))
    return float(np.mean(means)) if means else float("nan")


def vector_metrics(y, p):
    axes = tuple(range(1, y.ndim))
    yc, pc = y-y.mean(-1, keepdims=True), p-p.mean(-1, keepdims=True)
    yr, pr = np.sqrt((yc*yc).mean(axes)), np.sqrt((pc*pc).mean(axes))
    corr_den = np.sqrt((yc*yc).sum(-1)*(pc*pc).sum(-1))
    corr = np.divide((yc*pc).sum(-1), corr_den,
                     out=np.full_like(corr_den, np.nan), where=corr_den > 1e-12)
    # Average valid paths per observation; constant predictions have undefined correlation.
    valid = np.isfinite(corr)
    corr_obs = np.divide(np.nansum(corr, axis=1), valid.sum(1),
                         out=np.full(len(y), np.nan), where=valid.sum(1) > 0)
    ratio = np.divide(pr, yr, out=np.full(len(y), np.nan), where=yr > 1e-9)
    ya, pa = np.ptp(y, axis=-1).mean(1), np.ptp(p, axis=-1).mean(1)
    amp = np.divide(pa, ya, out=np.full(len(y), np.nan), where=ya > 1e-9)
    return dict(mae=np.abs(y-p).mean(axes), mse=((y-p)**2).mean(axes),
                rq_ratio=ratio, amp_ratio=amp, corr=corr_obs,
                corr_valid=valid.mean(1), flat=np.where(np.isfinite(ratio), ratio < .1, np.nan),
                mae0=np.abs(y).mean(axes), mse0=(y*y).mean(axes))


def write_csv(path, rows):
    if rows:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fields)
            w.writeheader()
            w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/home/tahiti/ReliefForge"))
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    work = args.work
    if work is None:
        work = next((root/n for n in ("experiments_adaptive_v2", "experiments_v1", "experiments_cpu_v1")
                     if (root/n/"plan.json").is_file()), root/"experiments_adaptive_v2")
    work = work.expanduser().resolve()
    plan, index, splits, config = (read(work/n) for n in ("plan.json", "index.json", "splits.json", "config.json"))
    if not plan.get("jobs") or not index.get("datasets"):
        raise SystemExit("No readable plan.json/index.json; use --work PATH")
    config = config or plan.get("config", {})
    out = root/"STATS"/datetime.now().astimezone().strftime("diagnostics_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    lines, issues, observations, basis_rows, audit_rows = [], [], [], [], []
    def emit(text=""):
        print(text, flush=True)
        lines.append(str(text))
    emit("ReliefForge: saved held-out prediction diagnostics")
    emit(f"Work: {work}")
    emit("All profile errors are in micrometres; observations are averaged within groups first.")
    emit("Test diagnostics describe results. Use training/validation data for subsequent model choices.")
    emit("CONFIG: " + ", ".join(f"{k}={config.get(k, '?')}" for k in
         ("size", "length", "rank", "smooth", "epochs", "patience", "foundation_tune")))
    jobs = plan["jobs"]
    states = Counter()
    completed = []
    for job in jobs:
        folder = work/"runs"/job["id"]
        status = read(folder/"status.json")
        state = status.get("status", "BLOCKED" if "blocked" in job else "QUEUED")
        states[state] += 1
        if state == "DONE":
            completed.append((job, folder))
    emit("STATES: " + ", ".join(f"{k}={v}" for k, v in sorted(states.items())))
    by_block = defaultdict(lambda: defaultdict(dict))
    cache_y = {}
    def targets(dataset):
        if dataset not in cache_y:
            values = []
            for rec in index["datasets"][dataset]:
                with np.load(rec["cache"], allow_pickle=False) as f:
                    values.append(f["y"].astype(float))
            cache_y[dataset] = np.stack(values)
        return cache_y[dataset]
    def load_run(job, folder, label=None):
        block, fold = job["block"], int(job["fold"])
        records = index["datasets"][job.get("dataset", "micro" if block == "representation" else block)]
        with np.load(folder/"test.npz", allow_pickle=False) as f:
            y, p, ix = f["y"].astype(float), f["pred"].astype(float), f["indices"]
            v = f["variance"] if "variance" in f else None
        if y.shape != p.shape or len(ix) != len(y) or len(y) == 0:
            raise ValueError("invalid prediction/target shapes")
        if not np.issubdtype(ix.dtype, np.integer) or len(set(map(int, ix))) != len(ix):
            raise ValueError("invalid or duplicate sample indices")
        if ix.min() < 0 or ix.max() >= len(records) or not np.isfinite(y).all() or not np.isfinite(p).all():
            raise ValueError("out-of-range indices or non-finite profiles")
        if v is not None and (v.shape != y.shape or not np.isfinite(v).all() or (v < 0).any()):
            raise ValueError("invalid saved variance")
        order = np.argsort(ix)
        ix, y, p = ix[order], y[order], p[order]
        ss = splits.get(block, [])
        if len(ss) > fold and set(map(int, ix)) != set(ss[fold]["test"]):
            raise ValueError("saved test indices differ from splits.json")
        if block != "vision":
            dataset = job.get("dataset", "micro" if block == "representation" else block)
            if not np.allclose(targets(dataset)[ix], y, rtol=3e-5, atol=1e-4):
                raise ValueError("saved targets differ from cached measured profiles")
        elif y.min() < 0 or y.max() > 1 or p.min() < 0 or p.max() > 1:
            raise ValueError("segmentation masks/probabilities outside [0,1]")
        baseline = next(iter(by_block[block][fold].values()), None)
        if baseline is not None and (not np.array_equal(ix, baseline["ix"]) or
                                      not np.allclose(y, baseline["y"], rtol=3e-5, atol=1e-4)):
            raise ValueError("models disagree on held-out identities/targets")
        by_block[block][fold][label or job["model"]] = dict(ix=ix, y=y, p=p, records=records, job=job)
    for job, folder in completed:
        try:
            load_run(job, folder)
            if job["model"] == "unet" and job["block"] != "vision":
                for label in ("mean_image", "ridge_image"):
                    control = folder/"controls"/label
                    if (control/"test.npz").is_file():
                        load_run(job, control, label)
        except (OSError, KeyError, ValueError, IndexError) as error:
            issues.append(f"{job['id']}: {error}")
    for block, folds in by_block.items():
        emit(f"\n[{block}] " + ("RECONSTRUCTION FROM OBSERVED TEST CURVES; not prediction" if block == "representation" else "PREDICTION"))
        for fold, models in sorted(folds.items()):
            members = [f"ours{k}" for k in range(int(config.get("ensemble_members", 3)))]
            if len(members) > 1 and all(m in models for m in members):
                models["ensemble"] = dict(models[members[0]], p=np.mean([models[m]["p"] for m in members], axis=0))
            first = next(iter(models.values()))
            records, ix, y = first["records"], first["ix"], first["y"]
            ss = splits.get(block, [])
            split = ss[fold] if len(ss) > fold else {}
            if not split:
                issues.append(f"{block}/f{fold}: split metadata unavailable; group overlap not verified")
            group_sets = {part: {records[i]["group"] for i in split.get(part, [])}
                          for part in ("train", "val", "cal", "test")}
            overlaps = [(a, b) for a in group_sets for b in group_sets if a < b and group_sets[a] & group_sets[b]]
            if overlaps:
                issues.append(f"{block}/f{fold}: GROUP LEAKAGE {overlaps}")
            audit_rows.append(dict(block=block, fold=fold, **{k+"_groups": len(v) for k,v in group_sets.items()},
                                   overlap_pairs=str(overlaps), prediction_rows=len(ix)))
            emit(f"  f{fold}: test={len(ix)} observations/{len({records[i]['group'] for i in ix})} groups; "
                 + " ".join(f"{k}={len(v)}" for k,v in group_sets.items())
                 + (f"; overlap={len(overlaps)}" if split else "; overlap=UNKNOWN"))
            if block != "vision":
                models["ZERO"] = dict(first, p=np.zeros_like(y))
                if split.get("train"):
                    dataset = first["job"].get("dataset", "micro" if block == "representation" else block)
                    train = split["train"]
                    counts = Counter(records[i]["group"] for i in train)
                    avg = np.average(targets(dataset)[train], axis=0, weights=[1/counts[records[i]["group"]] for i in train])
                    models["TRAIN_MEAN"] = dict(first, p=np.broadcast_to(avg, y.shape))
                for name, data in models.items():
                    metrics = vector_metrics(data["y"], data["p"])
                    for k, idx in enumerate(data["ix"]):
                        rec = records[int(idx)]
                        observations.append(dict(block=block, fold=fold, model=name, id=rec["id"], group=rec["group"],
                                                 stratum=rec.get("stratum", ""), process=rec.get("process", ""),
                                                 **{key: float(val[k]) for key,val in metrics.items()}))
                # Fixed L2 projection uses held-out GT ONLY as a representation diagnostic.
                if block != "representation":
                    try:
                        from scipy.interpolate import BSpline
                        n = y.shape[-1]
                        for rank in sorted({int(config.get("rank", 9)), 32, 64}):
                            if not 4 <= rank <= n:
                                continue
                            knots = np.r_[[-1.]*4, np.linspace(-1,1,rank-2)[1:-1], [1.]*4]
                            basis = BSpline(knots, np.eye(rank), 3)(np.linspace(-1,1,n))
                            reconstruction = (y @ np.linalg.pinv(basis).T) @ basis.T
                            mm = vector_metrics(y, reconstruction)
                            gg = [records[i]["group"] for i in ix]
                            mse0 = gm(mm["mse0"], gg)
                            basis_rows.append(dict(block=block, fold=fold, rank=rank,
                                mae_um=gm(mm["mae"], gg), rmse_um=np.sqrt(gm(mm["mse"], gg)),
                                explained_energy=1-gm(mm["mse"], gg)/mse0 if mse0 else float("nan")))
                    except ImportError:
                        issues.append("SciPy missing: fixed-basis reconstruction diagnostics skipped")
            else:
                for name, data in models.items():
                    for k, idx in enumerate(ix):
                        truth, pred = data["y"][k] > .5, data["p"][k] > .5
                        row = dict(block=block, fold=fold, model=name, id=records[int(idx)]["id"], group=records[int(idx)]["group"])
                        dices, ious = [], []
                        for c, label in enumerate(("burr", "scratch")):
                            a, b = truth[c], pred[c]
                            inter, union, total = (a & b).sum(), (a | b).sum(), a.sum()+b.sum()
                            dice = float(2*inter/total) if total else float("nan")
                            iou = float(inter/union) if union else float("nan")
                            row["dice_"+label], row["iou_"+label] = dice, iou
                            row["dice_positive_"+label] = dice if a.any() else float("nan")
                            row["empty_fp_"+label] = float(b.any()) if not a.any() else float("nan")
                            if np.isfinite(dice):
                                dices.append(dice); ious.append(iou)
                        row.update(dice=float(np.mean(dices)) if dices else float("nan"),
                                   iou=float(np.mean(ious)) if ious else float("nan"))
                        observations.append(row)
        # Show comparisons only on common completed folds; a f0 model cannot outrank a full CV model here.
        coverage = defaultdict(set)
        for fold, models in folds.items():
            for model in models:
                coverage[model].add(fold)
        common = set.intersection(*coverage.values()) if coverage else set()
        emit("  COMPARISON ON COMMON COMPLETED FOLDS: " + ",".join(map(str, sorted(common))))
        selected = [r for r in observations if r["block"] == block and r["fold"] in common]
        summary = []
        for model in coverage:
            rr = [r for r in selected if r["model"] == model]
            if not rr:
                continue
            # Group identifiers are scoped by fold; no averaging labels across unrelated partitions.
            gg = [f"{r['fold']}:{r['group']}" for r in rr]
            get = lambda key: gm([r.get(key, float('nan')) for r in rr], gg)
            base = dict(block=block, model=model, folds=",".join(map(str,sorted(common))),
                        observations=len(rr), groups=len(set(gg)))
            if block == "vision":
                base.update(dice=get("dice"), iou=get("iou"), dice_positive_burr=get("dice_positive_burr"),
                            dice_positive_scratch=get("dice_positive_scratch"), empty_fp_burr=get("empty_fp_burr"),
                            empty_fp_scratch=get("empty_fp_scratch"))
            else:
                zero = get("mae0")
                base.update(mae_um=get("mae"), rmse_um=np.sqrt(get("mse")),
                            skill0_pct=100*(1-get("mae")/zero) if zero else float("nan"),
                            corr=get("corr"), corr_valid=get("corr_valid"), rq_ratio=get("rq_ratio"),
                            amp_ratio=get("amp_ratio"), flat_pct=100*get("flat"))
            summary.append(base)
        if block != "vision":
            emit("  MODEL                    MAE      RMSE  skill0%    corr   RqRatio  AmpRatio   flat%")
            for r in sorted(summary, key=lambda a:a["mae_um"]):
                emit(f"  {r['model']:23s} {r['mae_um']:8.4f} {r['rmse_um']:8.4f} {r['skill0_pct']:8.1f} "
                     f"{r['corr']:7.3f} {r['rq_ratio']:9.3f} {r['amp_ratio']:9.3f} {r['flat_pct']:7.1f}")
        else:
            emit("  MODEL                       Dice     IoU  Dice+burr Dice+scratch  FPempty_b FPempty_s")
            for r in sorted(summary, key=lambda a:-a["dice"]):
                emit(f"  {r['model']:24s} {r['dice']:7.3f} {r['iou']:7.3f} {r['dice_positive_burr']:10.3f} "
                     f"{r['dice_positive_scratch']:13.3f} {r['empty_fp_burr']:10.3f} {r['empty_fp_scratch']:9.3f}")
        write_csv(out/(block+"_summary.csv"), summary)
    if basis_rows:
        emit("\nFIXED-BASIS GT RECONSTRUCTION (diagnostic, uses measured test curve; NOT a predictor)")
        emit("  BLOCK           FOLD RANK       MAE      RMSE  retained-energy%")
        for row in basis_rows:
            emit(f"  {row['block']:15s} {row['fold']:4d} {row['rank']:4d} {row['mae_um']:9.4f} "
                 f"{row['rmse_um']:9.4f} {100*row['explained_energy']:17.1f}")
    emit("\nREADING: skill0% > 0 beats the zero profile; < 0 loses to zero.")
    emit("RqRatio/AmpRatio near 1 preserve magnitude; near 0 indicate collapsed variation.")
    emit("corr measures spatial shape agreement; NaN means constant/undefined. flat%: RqRatio < 0.1.")
    emit("Low GT reconstruction energy indicates a basis bottleneck; good reconstruction with poor predictions indicates a learning/input issue.")
    emit("MicroTopo RGB downsampling and the true height profiles have different spatial bandwidths; inspect fine peaks with this limitation in mind.")
    emit("Split/target checks verify internal consistency, not physical calibration or RGB-height registration.")
    emit("\nISSUES: " + str(len(issues)))
    for issue in issues:
        emit("  " + issue)
    write_csv(out/"per_observation.csv", observations)
    write_csv(out/"basis_reconstruction.csv", basis_rows)
    write_csv(out/"split_audit.csv", audit_rows)
    (out/"report.txt").write_text("\n".join(lines)+"\n")
    (out/"issues.json").write_text(json.dumps(issues, ensure_ascii=False, indent=2)+"\n")
    print(f"\nSAVED: {out}", flush=True)


if __name__ == "__main__":
    main()
