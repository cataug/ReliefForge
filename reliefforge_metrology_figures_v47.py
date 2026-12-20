#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BG = "#FAF8F2"
PANEL = "#FCF8F1"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "savefig.facecolor": BG,
    "font.size": 14,
    "axes.labelsize": 15,
    "axes.titlesize": 17,
    "axes.titleweight": "bold",
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "axes.edgecolor": "black",
    "axes.linewidth": 1.1,
    "grid.alpha": 0.22,
    "figure.dpi": 120,
    "savefig.dpi": 300,
})

METHODS = [
    "quartic",
    "stability_only",
    "unconstrained_moo",
    "metrology_moo",
    "metrology_compact",
    "metrology_robust",
]

LABELS = {
    "quartic": "Quartic",
    "stability_only": "Stability only",
    "unconstrained_moo": "Unconstrained MOO",
    "metrology_moo": "MC-MOO",
    "metrology_compact": "MC-Compact",
    "metrology_robust": "MC-Robust",
}

COLORS = dict(zip(
    METHODS,
    plt.cm.viridis(
        np.linspace(0.10, 0.90, len(METHODS))
    ),
))


def save(fig, folder, name):

    fig.savefig(
        folder / f"{name}.png",
        bbox_inches="tight",
        pad_inches=0.15,
    )

    fig.savefig(
        folder / f"{name}.pdf",
        bbox_inches="tight",
        pad_inches=0.15,
    )

    plt.close(fig)

    print(f"[FIGURE] {name}", flush=True)


def style(ax):

    ax.grid(
        True, axis="y",
        linestyle="--",
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def boxplot(ax, data, metric, ylabel, percent=False):

    groups = []
    methods = []

    for method in METHODS:

        v = data.loc[
            data["method"] == method,
            metric,
        ].dropna().to_numpy(float)

        if len(v):

            if percent:
                v *= 100

            groups.append(v)
            methods.append(method)

    if not groups:
        return

    bp = ax.boxplot(
        groups,
        patch_artist=True,
        showfliers=False,
        medianprops={
            "color": "black",
            "linewidth": 2,
        },
    )

    for patch, method in zip(
        bp["boxes"], methods
    ):

        patch.set_facecolor(
            COLORS[method]
        )

        patch.set_alpha(0.65)

    ax.set_xticks(
        range(1, len(methods)+1)
    )

    ax.set_xticklabels(
        [LABELS[m] for m in methods],
        rotation=25,
        ha="right",
    )

    ax.set_ylabel(ylabel)

    style(ax)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--experiment", required=True
    )

    args = parser.parse_args()

    root = Path(args.experiment)

    folder = root / "FIGURES"

    folder.mkdir(
        parents=True, exist_ok=True
    )

    protocol = json.loads(
        (root / "protocol.json").read_text()
    )

    candidates = pd.read_csv(
        root / "STATS/candidates.csv"
    )

    selected = pd.read_csv(
        root / "STATS/selected.csv"
    )

    sensitivity = pd.read_csv(
        root / "STATS/sensitivity.csv"
    )

    summary = pd.read_csv(
        root / "STATS/method_summary.csv"
    )

    valid = selected[
        selected["available"] == True
    ].copy()

    # --------------------------------------------------------
    # F01: metrological error distributions
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        1, 3, figsize=(18, 5.5)
    )

    for ax, metric, title, tol in zip(
        axes,
        ["delta_H", "delta_W", "delta_A"],
        ["Depth", "Width", "Removed area"],
        protocol["tolerances"],
    ):

        boxplot(
            ax, valid, metric,
            "Relative error (%)",
            percent=True,
        )

        ax.axhline(
            100 * tol,
            color="#B04A3A",
            linestyle="--",
            linewidth=1.8,
        )

        ax.set_title(title)

    fig.tight_layout()

    save(fig, folder, "F01_metrology_errors")

    # --------------------------------------------------------
    # F02: objective distributions
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        1, 3, figsize=(18, 5.5)
    )

    for ax, metric, title in zip(
        axes,
        [
            "shape_error",
            "geometry_error",
            "coefficient_uncertainty",
        ],
        [
            "Shape error",
            "Geometry error",
            "Propagated uncertainty",
        ],
    ):

        boxplot(
            ax, valid, metric,
            title,
        )

        ax.set_title(title)

    fig.tight_layout()

    save(fig, folder, "F02_objectives")

    # --------------------------------------------------------
    # F03: availability and feasibility
    # --------------------------------------------------------

    summary = (
        summary.set_index("method")
        .reindex(METHODS)
        .dropna(subset=["coverage"])
    )

    xx = np.arange(len(summary))

    fig, ax = plt.subplots(
        figsize=(11, 5.5)
    )

    ax.bar(
        xx - 0.18,
        100 * summary["coverage"],
        width=0.36,
        label="Available",
        color="#90C4B8",
    )

    ax.bar(
        xx + 0.18,
        100 * summary["feasible_rate_all"],
        width=0.36,
        label="Metrologically feasible",
        color="#31688E",
    )

    ax.set_xticks(xx)

    ax.set_xticklabels(
        [LABELS[m] for m in summary.index],
        rotation=20, ha="right",
    )

    ax.set_ylim(0, 105)
    ax.set_ylabel("Profiles (%)")
    ax.legend()

    style(ax)

    fig.tight_layout()

    save(fig, folder, "F03_feasibility")

    # --------------------------------------------------------
    # F04: tolerance sensitivity
    # --------------------------------------------------------

    agg = sensitivity.groupby(
        "epsilon"
    ).agg(
        coverage=("available", "mean"),
        feasible=("feasible_fraction", "median"),
    ).reset_index()

    fig, ax = plt.subplots(
        figsize=(8, 5.5)
    )

    ax.plot(
        100 * agg["epsilon"],
        100 * agg["coverage"],
        "o-",
        linewidth=2.5,
        label="Profile coverage",
        color="#21918C",
    )

    ax.plot(
        100 * agg["epsilon"],
        100 * agg["feasible"],
        "s--",
        linewidth=2,
        label="Median feasible candidate fraction",
        color="#440154",
    )

    ax.set_xlabel(
        "Metrological tolerance (%)"
    )

    ax.set_ylabel("Feasibility (%)")
    ax.set_ylim(0, 105)
    ax.legend()

    style(ax)

    save(fig, folder, "F04_sensitivity")

    # --------------------------------------------------------
    # F05: compactness
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        1, 2, figsize=(13, 5.5)
    )

    boxplot(
        axes[0], valid,
        "rank",
        "Number of coefficients",
    )

    boxplot(
        axes[1], valid,
        "compression_ratio",
        "Samples / coefficients",
    )

    fig.tight_layout()

    save(fig, folder, "F05_compactness")

    # --------------------------------------------------------
    # F06: selected basis frequency
    # --------------------------------------------------------

    subset = valid[
        valid["method"].isin([
            "metrology_moo",
            "metrology_compact",
            "metrology_robust",
        ])
    ]

    counts = pd.crosstab(
        subset["method"],
        subset["basis"],
        normalize="index",
    )

    if len(counts):

        fig, ax = plt.subplots(
            figsize=(9, 5.5)
        )

        counts.plot(
            kind="bar",
            stacked=True,
            ax=ax,
            color=plt.cm.viridis(
                np.linspace(
                    0.1, 0.9,
                    len(counts.columns),
                )
            ),
        )

        ax.set_xticklabels(
            [LABELS[m] for m in counts.index],
            rotation=0,
        )

        ax.set_ylabel("Basis selection fraction")
        ax.set_xlabel("")
        ax.legend(title="Basis")

        style(ax)

        save(fig, folder, "F06_basis_selection")

    # --------------------------------------------------------
    # F07: feasibility by basis and rank
    # --------------------------------------------------------

    pivot = candidates.pivot_table(
        index="basis",
        columns="rank",
        values="feasible",
        aggfunc="mean",
    )

    fig, ax = plt.subplots(
        figsize=(11, 5)
    )

    im = ax.imshow(
        pivot.to_numpy(),
        cmap="viridis",
        vmin=0,
        vmax=1,
        aspect="auto",
    )

    ax.set_xticks(
        range(len(pivot.columns))
    )

    ax.set_xticklabels(
        pivot.columns
    )

    ax.set_yticks(
        range(len(pivot.index))
    )

    ax.set_yticklabels(
        pivot.index
    )

    ax.set_xlabel("Number of coefficients")

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):

            v = pivot.iloc[i, j]

            if np.isfinite(v):

                ax.text(
                    j, i,
                    f"{100*v:.0f}%",
                    ha="center",
                    va="center",
                    color=(
                        "white" if v < 0.55
                        else "black"
                    ),
                )

    fig.colorbar(
        im, ax=ax,
        label="Feasible fraction",
    )

    save(fig, folder, "F07_basis_rank_feasibility")

    # --------------------------------------------------------
    # F08: regularization versus physical distortion
    # --------------------------------------------------------

    agg = candidates.groupby(
        ["basis", "lambda"]
    ).agg(
        geometry=("geometry_error", "median"),
        uncertainty=("coefficient_uncertainty", "median"),
        feasibility=("feasible", "mean"),
    ).reset_index()

    fig, axes = plt.subplots(
        1, 3, figsize=(17, 5)
    )

    bases = sorted(agg["basis"].unique())

    for i, basis in enumerate(bases):

        g = agg[
            agg["basis"] == basis
        ].sort_values("lambda")

        color = plt.cm.viridis(
            i / max(len(bases)-1, 1)
        )

        for ax, metric in zip(
            axes,
            [
                "geometry",
                "uncertainty",
                "feasibility",
            ],
        ):

            ax.plot(
                g["lambda"],
                g[metric],
                "o-",
                label=basis,
                color=color,
                linewidth=2,
            )

            ax.set_xscale(
                "symlog",
                linthresh=1e-10,
            )

            ax.set_xlabel("Regularization")
            style(ax)

    axes[0].set_ylabel("Geometry error")
    axes[1].set_ylabel("Uncertainty")
    axes[2].set_ylabel("Feasible fraction")
    axes[0].legend()

    fig.tight_layout()

    save(fig, folder, "F08_regularization")

    # --------------------------------------------------------
    # F09: Pareto fronts for individual profiles
    # Never construct a single pooled front across specimens.
    # --------------------------------------------------------

    ids = sorted(
        candidates["profile_id"].unique()
    )

    chosen = ids[:min(6, len(ids))]

    fig, axes = plt.subplots(
        2, 3, figsize=(17, 10)
    )

    for ax, pid in zip(
        axes.ravel(), chosen
    ):

        g = candidates[
            candidates["profile_id"] == pid
        ]

        bad = g[~g["feasible"]]
        good = g[g["feasible"]]
        front = g[g["pareto"]]

        ax.scatter(
            bad["shape_error"],
            bad["coefficient_uncertainty"],
            s=12,
            color="#B6B6B6",
            alpha=0.35,
        )

        ax.scatter(
            good["shape_error"],
            good["coefficient_uncertainty"],
            c=good["geometry_error"],
            cmap="viridis",
            s=18,
            alpha=0.7,
        )

        ax.scatter(
            front["shape_error"],
            front["coefficient_uncertainty"],
            facecolors="none",
            edgecolors="black",
            s=65,
            linewidths=1.3,
        )

        ax.set_title(pid[:8])
        ax.set_xlabel("Shape error")
        ax.set_ylabel("Uncertainty")

        style(ax)

    for ax in axes.ravel()[len(chosen):]:
        ax.set_visible(False)

    fig.tight_layout()

    save(fig, folder, "F09_pareto_profiles")

    # --------------------------------------------------------
    # F10: physical groove reconstruction atlas
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        2, 3, figsize=(18, 10)
    )

    for ax, pid in zip(
        axes.ravel(), chosen
    ):

        path = (
            root / "RUNS" / pid
            / "profiles.npz"
        )

        with np.load(path) as data:

            ax.plot(
                data["x"],
                -data["depth"],
                color="black",
                linewidth=2.2,
                label="Measured",
            )

            for method in [
                "quartic",
                "stability_only",
                "metrology_moo",
                "metrology_compact",
            ]:

                if method not in data:
                    continue

                ax.plot(
                    data["x_dense"],
                    -data[method],
                    color=COLORS[method],
                    linewidth=1.8,
                    linestyle="--",
                    label=LABELS[method],
                )

        ax.set_title(pid[:8])
        ax.set_xlabel("Transverse coordinate")
        ax.set_ylabel("Relative height")

        style(ax)

    for ax in axes.ravel()[len(chosen):]:
        ax.set_visible(False)

    handles, labels = axes.ravel()[0].get_legend_handles_labels()

    fig.legend(
        handles, labels,
        loc="lower center",
        ncol=5,
    )

    fig.tight_layout(
        rect=[0, 0.05, 1, 1]
    )

    save(fig, folder, "F10_groove_atlas")

    # --------------------------------------------------------
    # F11: paired comparison with quartic baseline
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        1, 3, figsize=(16, 5)
    )

    for ax, metric in zip(
        axes,
        ["delta_H", "delta_W", "delta_A"],
    ):

        p = valid.pivot_table(
            index="profile_id",
            columns="method",
            values=metric,
            aggfunc="first",
        )

        if not {
            "quartic", "metrology_moo"
        }.issubset(p.columns):
            continue

        p = p[
            ["quartic", "metrology_moo"]
        ].dropna()

        if not len(p):
            continue

        a = 100 * p["quartic"]
        b = 100 * p["metrology_moo"]

        upper = max(
            float(a.max()),
            float(b.max()),
            1.0,
        ) * 1.05

        ax.scatter(
            a, b,
            color="#21918C",
            alpha=0.65,
            edgecolor="black",
            linewidth=0.3,
        )

        ax.plot(
            [0, upper],
            [0, upper],
            "k--",
            linewidth=1,
        )

        ax.set_xlim(0, upper)
        ax.set_ylim(0, upper)

        ax.set_xlabel("Quartic error (%)")
        ax.set_ylabel("MC-MOO error (%)")
        ax.set_title(metric)

        style(ax)

    fig.tight_layout()

    save(fig, folder, "F11_paired_quartic")

    # --------------------------------------------------------
    # F12: nominal versus robust feasibility
    # --------------------------------------------------------

    agg = candidates.groupby(
        "profile_id"
    ).agg(
        nominal=("feasible", "mean"),
        robust=("robust_feasible", "mean"),
    )

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    ax.scatter(
        100 * agg["nominal"],
        100 * agg["robust"],
        color="#31688E",
        alpha=0.7,
        edgecolor="black",
        linewidth=0.4,
    )

    ax.plot(
        [0, 100],
        [0, 100],
        "k--",
        linewidth=1,
    )

    ax.set_xlabel(
        "Nominal feasible candidates (%)"
    )

    ax.set_ylabel(
        "Bootstrap-robust candidates (%)"
    )

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)

    style(ax)

    save(fig, folder, "F12_robust_feasibility")

    print(
        f"[FINISHED] {folder}",
        flush=True,
    )


if __name__ == "__main__":
    main()
