import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from .core import csv_write, log


def read_csv(path):
    with open(path,newline="") as f:return list(csv.DictReader(f))


def numeric(value):
    try:
        x=float(value)
        return x if np.isfinite(x) else None
    except (TypeError,ValueError):return None


def bootstrap(values,seed=42,repeats=2000):
    a=np.asarray(values,float)
    if len(a)<2:return (float(a.mean()),float(a.mean()))
    rng=np.random.default_rng(seed)
    sample=a[rng.integers(0,len(a),size=(repeats,len(a)))].mean(-1)
    return tuple(map(float,np.percentile(sample,[2.5,97.5])))


def report(work):
    work=Path(work)
    statuses=[]
    collections=defaultdict(list)
    for path in sorted((work/"runs").glob("*/status.json")):
        status=json.loads(path.read_text())
        statuses.append(dict(job=path.parent.name,**{k:v for k,v in status.items() if not isinstance(v,(dict,list))}))
        if status.get("status")!="DONE":continue
        metrics=path.parent/"test_metrics.csv"
        if metrics.is_file():
            job=status["job"]
            collections[(job["block"],job["model"])].extend(read_csv(metrics))
            for control in (path.parent/"controls").glob("*/test_metrics.csv"):
                collections[(job["block"],control.parent.name)].extend(read_csv(control))
    output=work/"reports"
    output.mkdir(exist_ok=True)
    csv_write(output/"run_status.csv",statuses)
    summaries,group_values=[],{}
    risk=[]
    diagnostics=[]
    for (block,model),rows in sorted(collections.items()):
        metrics=[k for k in rows[0] if k not in ("id","group","stratum")]
        for metric in metrics:
            groups=defaultdict(list)
            for row in rows:
                value=numeric(row.get(metric))
                if value is not None:groups[row["group"]].append(value)
            if not groups:continue
            g={k:float(np.mean(v)) for k,v in groups.items()}
            values=np.array(list(g.values()))
            lo,hi=bootstrap(values)
            summaries.append(dict(block=block,model=model,metric=metric,mean=float(values.mean()),
                median=float(np.median(values)),ci95_low=lo,ci95_high=hi,groups=len(g)))
            group_values[(block,model,metric)]=g
        if "mae_um" in rows[0]:
            gg=defaultdict(list)
            for row in rows:
                a,b=numeric(row.get("mae_um")),numeric(row.get("uncertainty_um"))
                if a is not None and b is not None:gg[row["group"]].append((a,b))
            means=np.array([np.mean(v,axis=0) for v in gg.values()])
            if len(means)>2:
                order=np.argsort(means[:,1])
                errors=means[order,0]
                corr=float(spearmanr(means[:,0],means[:,1]).statistic) if np.std(means[:,1])>1e-12 and np.std(means[:,0])>1e-12 else None
                cumulative=np.cumsum(errors)/np.arange(1,len(errors)+1)
                diagnostics.append(dict(block=block,model=model,groups=len(means),
                    spearman_uncertainty_error=corr,aurc_mae_um=float(cumulative.mean())))
                for keep in (1.,.75,.5,.25):
                    n=max(1,int(np.ceil(keep*len(errors))))
                    risk.append(dict(block=block,model=model,coverage=keep,risk_mae_um=float(errors[:n].mean()),groups=n))
    csv_write(output/"summary.csv",summaries)
    csv_write(output/"risk_coverage.csv",risk)
    csv_write(output/"uncertainty_diagnostics.csv",diagnostics)
    contrasts=[]
    for (block,model,metric),a in group_values.items():
        if model not in ("ensemble","proxy_full") or metric!="mae_um":continue
        for (bb,baseline,mm),b in group_values.items():
            if bb!=block or mm!=metric or baseline==model or baseline.startswith("ours"):continue
            common=sorted(set(a)&set(b))
            delta=np.array([a[g]-b[g] for g in common])
            if not len(delta):continue
            lo,hi=bootstrap(delta)
            contrasts.append(dict(block=block,method=model,baseline=baseline,metric=metric,
                difference=float(delta.mean()),ci95_low=lo,ci95_high=hi,paired_groups=len(common),
                interpretation="negative favours method; interval unadjusted"))
    csv_write(output/"paired_differences.csv",contrasts)
    intervals=[]
    corruptions=[]
    for path in sorted((work/"runs").glob("*/status.json")):
        s=json.loads(path.read_text())
        if s.get("status")!="DONE":continue
        j=s["job"]
        ip=path.parent/"intervals.csv"
        if ip.exists():
            for row in read_csv(ip):intervals.append(dict(block=j["block"],model=j["model"],fold=j["fold"],**row))
        for cp in path.parent.glob("corrupt_*.csv"):
            for row in read_csv(cp):corruptions.append(dict(block=j["block"],model=j["model"],fold=j["fold"],corruption=cp.stem,**row))
    csv_write(output/"intervals_all.csv",intervals)
    buckets=defaultdict(list)
    for row in intervals:buckets[(row["block"],row["model"],row["alpha"])].append(row)
    calibration=[]
    for (block,model,alpha),rr in buckets.items():
        finite=all(r["finite"]=="True" for r in rr)
        by_group=defaultdict(list)
        for r in rr:by_group[r["group"]].append(r["covered"]=="True")
        calibration.append(dict(block=block,model=model,alpha=alpha,finite=finite,
            group_coverage=float(np.mean([all(v) for v in by_group.values()])) if finite else None,
            observation_coverage=float(np.mean([r["covered"]=="True" for r in rr])) if finite else None,
            mean_width_um=float(np.mean([float(r["width_um"]) for r in rr])) if finite else None,
            groups=len(by_group)))
    csv_write(output/"calibration_summary.csv",calibration)
    csv_write(output/"corruptions_all.csv",corruptions)
    counts=defaultdict(int)
    for s in statuses:counts[s["status"]]+=1
    lines=["# ReliefForge Bench results", "", f"Run status: {dict(counts)}", "",
        "Scores aggregate measurements within physical groups before aggregation across groups.",
        "Confidence intervals use a paired cluster bootstrap over out-of-fold groups.",
        "Incomplete folds are partial results. BLOCKED and FAILED jobs are not successful experiments.",
        "Ra/Rq describe fixed-window 1D profiles, not ISO-certified surface parameters.",
        "Representation scores reconstruct observed profiles and are not prospective prediction scores.",
        "Intervals with insufficient calibration groups are marked non-finite and are not scored as calibrated coverage.",
        "", "| Block | Model | MAE (um) | 95% CI | Groups |", "|---|---|---:|---|---:|"]
    for row in summaries:
        if row["metric"]=="mae_um":
            lines.append(f"| {row['block']} | {row['model']} | {row['mean']:.4f} | [{row['ci95_low']:.4f}, {row['ci95_high']:.4f}] | {row['groups']} |")
    (output/"REPORT.md").write_text("\n".join(lines)+"\n")
    make_figures(output,summaries,risk)
    log(f"Report: {output/'REPORT.md'}")
    return dict(counts)


def make_figures(output,summary,risk):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":13,"axes.labelweight":"bold","axes.titleweight":"bold",
        "axes.edgecolor":"black","xtick.color":"black","ytick.color":"black",
        "figure.facecolor":"#FAF8F2","axes.facecolor":"#FCF8F1","savefig.facecolor":"#FAF8F2"})
    for block in sorted({r["block"] for r in summary}):
        rows=[r for r in summary if r["block"]==block and r["metric"]=="mae_um" and not r["model"].startswith("ours")]
        if not rows:continue
        rows.sort(key=lambda r:r["mean"])
        fig,ax=plt.subplots(figsize=(8,max(3.5,.45*len(rows))))
        colors=plt.colormaps["viridis"](np.linspace(.2,.85,len(rows)))
        for i,r in enumerate(rows):
            ax.barh(i,r["mean"],color=colors[i],alpha=.65,edgecolor="black",linewidth=.8)
            ax.plot([r["ci95_low"],r["ci95_high"]],[i,i],color="black",linewidth=1.6)
        ax.set_yticks(range(len(rows)),[r["model"] for r in rows])
        ax.set_xlabel("Profile MAE (um)")
        ax.set_title(block)
        ax.invert_yaxis()
        ax.grid(axis="x",alpha=.15)
        fig.tight_layout()
        fig.savefig(output/f"{block}_mae.png",dpi=180)
        fig.savefig(output/f"{block}_mae.pdf")
        plt.close(fig)
    for block in sorted({r["block"] for r in risk}):
        fig,ax=plt.subplots(figsize=(7,4.5))
        models=sorted({r["model"] for r in risk if r["block"]==block and not r["model"].startswith("ours")})
        for k,model in enumerate(models):
            rows=sorted([r for r in risk if r["block"]==block and r["model"]==model],key=lambda r:r["coverage"])
            ax.plot([r["coverage"] for r in rows],[r["risk_mae_um"] for r in rows],"o-",label=model,
                    color=plt.colormaps["viridis"]((k+.5)/max(len(models),1)))
        ax.set_xlabel("Retained specimen fraction")
        ax.set_ylabel("Profile MAE (um)")
        ax.legend(fontsize=9)
        ax.grid(alpha=.15)
        fig.tight_layout()
        fig.savefig(output/f"{block}_risk_coverage.png",dpi=180)
        plt.close(fig)
