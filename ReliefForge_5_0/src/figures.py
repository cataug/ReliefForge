from pathlib import Path
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path("/home/tahiti/ReliefForge/ReliefForge_5_0")
DATA = ROOT / "DATA"
STATS = ROOT / "STATS"
OUT = ROOT / "FIGURES"

OUT.mkdir(exist_ok=True)

BG = "#FAF8F2"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": "#FCFAF5",
    "savefig.facecolor": BG,
    "font.size": 15,
    "axes.labelsize": 17,
    "axes.titlesize": 19,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 12,
    "axes.edgecolor": "black",
    "axes.linewidth": 1.2,
    "pdf.fonttype": 42
})

df = pd.read_csv(STATS / "all_runs.csv")
df = df[df.status == "DONE"].copy()

manifest = pd.read_csv(DATA / "manifest.csv")


def save(fig, name):
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(
            OUT / f"{name}.{ext}",
            dpi=220,
            bbox_inches="tight"
        )
    plt.close(fig)
    print("[FIGURE]", name, flush=True)


def colors(n):
    return plt.cm.viridis(
        np.linspace(0.12, 0.9, n)
    )


def boxplot(stage, metric, name, ylabel):
    d = df[df.stage == stage]

    if d.empty or metric not in d:
        return

    d = d.groupby([
        "method", "specimen"
    ])[metric].median().reset_index()

    groups = [
        (m, g[metric].dropna().to_numpy())
        for m, g in d.groupby("method")
    ]

    groups = [(m, v) for m, v in groups if len(v)]

    if not groups:
        return

    groups.sort(key=lambda t: np.median(t[1]))

    fig, ax = plt.subplots(figsize=(13, 6))

    b = ax.boxplot(
        [v for m, v in groups],
        labels=[m for m, v in groups],
        patch_artist=True,
        showmeans=True
    )

    for patch, c in zip(
        b["boxes"], colors(len(groups))
    ):
        patch.set_facecolor(c)
        patch.set_alpha(0.65)

    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=40)
    ax.grid(axis="y", alpha=0.2)

    save(fig, name)


def tradeoff(stage, metric, name, ylabel):
    d = df[df.stage == stage]

    if d.empty:
        return

    fig, ax = plt.subplots(figsize=(11, 7))

    groups = list(d.groupby("method"))

    for (method, g), c in zip(
        groups, colors(len(groups))
    ):
        s = g.groupby([
            "complexity", "specimen"
        ])[metric].median().reset_index()

        s = s.groupby("complexity")[metric]

        x = np.array(list(s.groups))
        y = s.median().to_numpy()
        lo = s.quantile(0.25).to_numpy()
        hi = s.quantile(0.75).to_numpy()

        ax.plot(
            x, y, marker="o",
            label=method, color=c
        )
        ax.fill_between(x, lo, hi, color=c, alpha=0.09)

    ax.set_xlabel("Total representation parameters")
    ax.set_ylabel(ylabel)
    ax.legend(ncol=2)
    ax.grid(alpha=0.2)

    save(fig, name)


def perturbation(stage, xcol, metric, name):
    d = df[df.stage == stage]

    if d.empty or xcol not in d:
        return

    fig, ax = plt.subplots(figsize=(11, 7))

    groups = list(d.groupby("method"))

    for (method, g), c in zip(
        groups, colors(len(groups))
    ):
        s = g.groupby([
            xcol, "specimen"
        ])[metric].median().reset_index()

        s = s.groupby(xcol)[metric].median()

        ax.plot(
            s.index, s.values,
            marker="o", label=method, color=c
        )

    ax.set_xlabel(xcol.replace("_", " "))
    ax.set_ylabel(metric.replace("_", " "))
    ax.legend(ncol=2)
    ax.grid(alpha=0.2)

    save(fig, name)


fig, ax = plt.subplots(figsize=(9, 7))

sc = ax.scatter(
    manifest.W,
    manifest.H,
    c=manifest.A,
    cmap="viridis",
    s=95,
    edgecolor="black"
)

ax.set_xlabel("Groove width (µm)")
ax.set_ylabel("Groove depth (µm)")
fig.colorbar(sc, ax=ax, label="Area (µm²)")

save(fig, "F01_geometry_distribution")


fig, ax = plt.subplots(figsize=(10, 5))

ax.hist(
    manifest.n_points,
    bins=np.arange(5, 36, 3),
    color=plt.cm.viridis(0.55),
    edgecolor="black",
    alpha=0.8
)

ax.set_xlabel("Measured points per groove")
ax.set_ylabel("Count")

save(fig, "F02_spatial_resolution")


boxplot(
    "E50", "shape_error",
    "F03_shape_accuracy", "Normalized RMSE"
)

boxplot(
    "E50", "rmse_um",
    "F04_physical_accuracy", "RMSE (µm)"
)

tradeoff(
    "E50", "shape_error",
    "F05_complexity_accuracy", "Normalized RMSE"
)

tradeoff(
    "E51", "shape_error",
    "F06_adaptive_knots", "Normalized RMSE"
)

boxplot(
    "E52", "depth_error",
    "F07_depth_preservation", "Relative depth error"
)

boxplot(
    "E52", "area_error",
    "F08_area_preservation", "Relative area error"
)

tradeoff(
    "E52", "geometry_error",
    "F09_geometry_complexity", "Geometry error"
)

boxplot(
    "E53", "robustness_error",
    "F10_representation_stability", "Perturbation RMSE"
)

perturbation(
    "E55", "noise", "shape_error",
    "F11_noise_robustness"
)

perturbation(
    "E55", "noise", "geometry_error",
    "F12_noise_geometry"
)

if "left" in df and "right" in df:
    df["localization_shift"] = (
        df.left.abs() + df.right.abs()
    )

    perturbation(
        "E56", "localization_shift", "shape_error",
        "F13_localization_robustness"
    )

    perturbation(
        "E56", "localization_shift", "geometry_error",
        "F14_localization_geometry"
    )

tradeoff(
    "E57", "shape_error",
    "F15_matched_complexity", "Normalized RMSE"
)

boxplot(
    "E58", "heldout_rmse_um",
    "F16_heldout_accuracy", "Held-out RMSE (µm)"
)

boxplot(
    "E50", "elapsed_sec",
    "F17_runtime", "Runtime (s)"
)


p = STATS / "pareto_fronts.csv"

if p.exists():
    pf = pd.read_csv(p)

    fig, ax = plt.subplots(figsize=(10, 7))

    sc = ax.scatter(
        pf.shape_error,
        pf.geometry_error,
        c=pf.complexity,
        s=30 + 200 * pf.robustness_error.clip(0, 1),
        cmap="viridis",
        alpha=0.6,
        edgecolor="none"
    )

    ax.set_xlabel("Shape error")
    ax.set_ylabel("Geometry error")

    fig.colorbar(
        sc, ax=ax,
        label="Representation parameters"
    )

    save(fig, "F18_pareto_projection")


p = STATS / "minimal_representations.csv"

if p.exists():
    s = pd.read_csv(p)

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.bar(
        np.arange(len(s)),
        s.complexity,
        color=[
            plt.cm.viridis(0.7) if a
            else "#B8B8B8"
            for a in s.admissible
        ],
        edgecolor="black"
    )

    ax.set_xticks(np.arange(len(s)))
    ax.set_xticklabels(
        s.profile_id, rotation=70
    )

    ax.set_ylabel("Selected parameter count")
    ax.set_title(
        "Admissible (colored) and fallback (gray)"
    )

    save(fig, "F19_minimal_representation")

    fig, axes = plt.subplots(
        4, 5, figsize=(23, 15)
    )

    for ax, (_, row) in zip(
        axes.ravel(), s.iterrows()
    ):
        with np.load(
            DATA / f"{row.key}.npz"
        ) as z:
            u = z["u"]
            H = float(z["H"])
            W = float(z["W"])
            y = z["q"] * H

        pred = np.asarray(
            json.loads(row.prediction)
        ) * H

        ax.scatter(
            u*W, y, color="black",
            s=20, label="Measured", zorder=3
        )

        ax.plot(
            np.linspace(0, W, len(pred)),
            pred,
            color=plt.cm.viridis(0.65),
            linewidth=2.2
        )

        ax.fill_between(
            np.linspace(0, W, len(pred)),
            0, pred,
            color=plt.cm.viridis(0.65),
            alpha=0.13
        )

        ax.set_title(
            f"{row.profile_id}\n"
            f"{row.method}, p={row.complexity}",
            fontsize=12
        )

        ax.invert_yaxis()
        ax.set_xlabel("µm", fontsize=11)
        ax.set_ylabel("Depth (µm)", fontsize=11)

    for ax in axes.ravel()[len(s):]:
        ax.set_visible(False)

    save(fig, "F20_groove_reconstruction_atlas")

print("\nFigures saved to:", OUT)
