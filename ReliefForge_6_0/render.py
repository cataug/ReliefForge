from pathlib import Path
import pandas as pd, numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def report(out):
    stats = out / "STATS"
    figs = out / "FIGURES"
    figs.mkdir(exist_ok=True)
    data = {p.stem: pd.read_csv(p) for p in stats.glob("*.csv") if p.stat().st_size > 5}
    for k in ["summary", "paired", "sections"]:
        f = out / f"SECTIONS/{k}.csv"
        if f.exists():
            data[k] = pd.read_csv(f)
    plt.rcParams.update(
        {
            "figure.facecolor": "#FAF8F2",
            "axes.facecolor": "#FCF8F1",
            "font.size": 13,
            "axes.edgecolor": "black",
            "text.color": "black",
            "pdf.fonttype": 42,
        }
    )
    charts = [
        ("maps", "method", "seconds"),
        ("maps", "method", "foreground"),
        ("summary", "method", "interval_iou"),
        ("summary", "method", "edge_mae_um"),
        ("summary", "method", "within5"),
        ("reference", "method", "mae"),
        ("simulation", "method", "iou"),
        ("simulation", "shape", "dice"),
        ("simulation", "width_px", "recall"),
        ("transfer", "scheme", "iou"),
        ("basis", "method", "nrmse"),
        ("ablation", "variant", "geometry"),
        ("basis", "k", "mae"),
        ("moo", "method", "hv_fraction"),
        ("uncertainty", "method", "joint_coverage"),
        ("propagation", "method", "mae"),
        ("stress", "stress", "iou"),
        ("perturb", "shift", "drift"),
        ("scaling", "n", "seconds"),
        ("neural", "method", "dice"),
    ]
    paths = []
    for i, (table, key, y) in enumerate(charts, 1):
        if table not in data:
            continue
        d = data[table]
        if table in ("simulation", "stress", "propagation"):
            d = d[d.domain == "synthetic"]
        if table == "simulation":
            if key == "method":
                ids = d.groupby("case").method.nunique()
                d = d[d.case.isin(ids[ids == ids.max()].index)]
            else:
                d = d[d.method == "full"]
        if table == "neural":
            d = d[d.task == "vision"]
        if table == "maps":
            d = d[d.file.str.endswith(".sur")]
        if table == "propagation":
            d = d[d.fit == "constrained"]
        if table == "moo":
            d = d[d.selection == "balanced"]
        if table == "basis" and key == "method":
            d = d.groupby(
                ["uid", "direction", "track", "row", "method"], as_index=False
            )[y].mean()
        if "group" in d and table not in ("sections", "summary"):
            d = d.groupby(["group", key], as_index=False)[y].mean()
        v = d.groupby(key)[y].agg(["mean", "median", "count"]).dropna()
        if v.empty:
            continue
        name = f"F{i:02}_{table}_{y}"
        v.to_csv(figs / (name + ".csv"))
        fig, ax = plt.subplots(
            figsize=(9, max(3.2, len(v) * 0.39 + 1.6)), layout="constrained"
        )
        ax.barh(
            v.index.astype(str),
            v["mean"],
            color=plt.cm.viridis(np.linspace(0.18, 0.83, len(v))),
            alpha=0.91,
        )
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.18)
        ax.set_xlabel("Mean " + y.replace("_", " "))
        ax.set_title(
            table.replace("_", " ").title() + "  /  " + key.replace("_", " "),
            loc="left",
        )
        for ext in ["png", "pdf"]:
            fig.savefig(figs / (name + "." + ext), dpi=185, bbox_inches="tight")
        plt.close(fig)
        paths.append(name)
    if "simulation" in data:
        d = data["simulation"]
        d[d.method == "full"].sort_values("iou").head(80).to_csv(
            stats / "failures.csv", index=False
        )
    if "maps" in data:
        d = data["maps"]
        d[d.method == "full"].groupby("sha").file.agg(list).to_csv(
            stats / "hash_groups.csv"
        )
    lines = []
    for k, v in sorted(data.items()):
        lines.append(f"{k:20} {len(v):8} rows")
    if "summary" in data:
        lines.append(data["summary"].round(4).to_string(index=False))
    if "paired" in data:
        lines.append(
            data["paired"]
            .query("control in ['mask','otsu','fallback','local_otsu']")
            .round(5)
            .to_string(index=False)
        )
    if "simulation" in data:
        d = data["simulation"]
        lines.append(
            d[d.method.isin(["full", "otsu", "strict"])]
            .groupby(["domain", "method", "negative"])[
                ["iou", "dice", "fpr", "detected"]
            ]
            .mean()
            .round(4)
            .to_string()
        )
    lines += [
        "No new human labels. Real masks are proposals. Injections evaluate added signal only.",
        "Raw and normalized units must not be pooled. See coverage.csv and issues.txt.",
    ]
    print("\n".join(lines))
    (out / "SUMMARY.txt").write_text("\n".join(lines))
    (out / "atlas.html").write_text(
        '<meta charset=utf-8><body style="background:#faf8f2;font:17px sans-serif"><h1>ReliefForge / exploratory results</h1><p>Real maps are unlabelled. Synthetic scores describe injected signal. See coverage.csv.</p>'
        + "".join(
            f'<h3>{n}</h3><img style="max-width:95%" src="FIGURES/{n}.png">'
            for n in paths
        )
    )
    keys = "maps maps sections reference simulation neural summary paired transfer transfer transfer transfer maps rgb pair_screen pair_screen simulation simulation simulation simulation basis ablation basis basis ablation moo moo moo perturb stress uncertainty calibration simulation ablation propagation sweep maps scaling failures scaling".split()
    notes = [
        "hashes and observed support",
        "orientation and scale",
        "existing A/B only",
        "synthetic reference recovery",
        "classical controls",
        "optional neural suite",
        "native 1D scores",
        "RF1 plus local Otsu",
        "Ti specimen injection",
        "material injection where identified",
        "process injection where identified",
        "held-domain injection",
        "height proposals",
        "RGB proposals",
        "heuristic alignment screen",
        "single channels vs fusion",
        "known support",
        "injected support",
        "ten shapes",
        "width and depth",
        "basis fits",
        "adaptive order",
        "depth and area",
        "parameter count",
        "objective removal",
        "optional pymoo",
        "geometry threshold",
        "balanced and constrained",
        "fixed shifts",
        "stress tests",
        "odd/even sensitivity",
        "group calibration",
        "detector variants",
        "fit variants",
        "known injected geometry",
        "two-factor sweep",
        "CPU timing",
        "scaling",
        "worst synthetic cases",
        "same-process repeat",
    ]
    lines = []
    for i, (k, n) in enumerate(zip(keys, notes), 1):
        d = data.get(k, pd.DataFrame())
        if i in (9, 10, 11, 12) and len(d):
            d = d[d.scheme == ["group", "material", "process", "domain"][i - 9]]
        if i in (17, 18) and len(d):
            d = d[d.domain == ("synthetic" if i == 17 else "injection")]
        if i in (15, 16) and len(d):
            d = d[d.screen == 1] if "screen" in d else d.iloc[:0]
        if i == 39:
            d = data.get("simulation", pd.DataFrame())
        lines.append([f"E{i:02}", k, len(d), "evidence" if len(d) else "missing", n])
    pd.DataFrame(lines, columns=["id", "table", "rows", "status", "scope"]).to_csv(
        out / "coverage.csv", index=False
    )
