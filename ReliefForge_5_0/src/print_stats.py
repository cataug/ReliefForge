from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path("/home/tahiti/ReliefForge/ReliefForge_5_0")
STATS = ROOT / "STATS"

pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 150)
pd.set_option("display.width", 220)
pd.set_option("display.float_format", lambda x: f"{x:.5f}")

report = open(STATS / "MAIN_REPORT.txt", "w")


class Tee:
    def write(self, text):
        sys.__stdout__.write(text)
        report.write(text)

    def flush(self):
        sys.__stdout__.flush()
        report.flush()


sys.stdout = Tee()


def section(title):
    print("\n" + "=" * 110)
    print(title)
    print("=" * 110)


def show(df):
    if df.empty:
        print("[NO DATA]")
    else:
        print(df.to_string())


section("RELIEFFORGE V5 | MAIN EXPERIMENTAL REPORT")

raw = pd.read_csv(
    STATS / "all_runs.csv",
    low_memory=False
)

df = raw[raw.status == "DONE"].copy()

# Remove smoke runs when the full protocol is present.
if "budget" in df.columns:
    budget = df.budget.max()
    df = df[df.budget == budget].copy()
    print("Selected optimization budget:", budget)

print("All registered runs:", len(raw))
print("Selected successful runs:", len(df))
print("Profiles:", df.profile_id.nunique())
print("Specimens:", df.specimen.nunique())
print("Methods:", df.method.nunique())

if "elapsed_sec" in df:
    print(
        "Accumulated task runtime, hours:",
        round(df.elapsed_sec.sum() / 3600, 2)
    )

section("01 | EXECUTION STATUS")

show(pd.crosstab(raw.stage, raw.status))


def stage(name):
    return df[df.stage == name].copy()


def specimen_summary(d, metrics, groups=("method",)):
    metrics = [m for m in metrics if m in d.columns]

    if d.empty or not metrics:
        return pd.DataFrame()

    keys = list(groups) + ["specimen"]

    # Repeated runs are not independent observations.
    s = d.groupby(keys)[metrics].median().reset_index()

    return s.groupby(list(groups))[metrics].median()


def method_table(name, metrics, sort=None):
    s = specimen_summary(stage(name), metrics)

    if sort and sort in s.columns:
        s = s.sort_values(sort)

    show(s)


section("02 | E50: BASELINE APPROXIMATION ACCURACY")

method_table(
    "E50",
    [
        "shape_error",
        "mae_um",
        "rmse_um",
        "max_error_um",
        "depth_error",
        "area_error",
        "elapsed_sec"
    ],
    "shape_error"
)


section("03 | E50: ACCURACY AT MATCHED PARAMETER COUNTS")

d = stage("E50")

for c in sorted(d.complexity.dropna().unique()):

    s = specimen_summary(
        d[d.complexity == c],
        ["shape_error", "rmse_um", "geometry_error"]
    )

    if len(s) < 2:
        continue

    print(f"\n--- Total parameters = {int(c)} ---")
    show(s.sort_values("shape_error"))


section("04 | E51: FIXED VS ADAPTIVE KNOTS")

method_table(
    "E51",
    [
        "shape_error",
        "rmse_um",
        "geometry_error",
        "complexity",
        "elapsed_sec"
    ],
    "shape_error"
)


section("05 | E52: GEOMETRY PRESERVATION")

d = stage("E52")

s = specimen_summary(
    d,
    [
        "shape_error",
        "depth_error",
        "area_error",
        "geometry_error"
    ],
    groups=("method", "gw")
)

show(s)


section("06 | E52: EFFECT OF GEOMETRY REGULARIZATION")

rows = []

for method, g in d.groupby("method"):

    a = g[g.gw == 0]
    b = g[g.gw == g.gw.max()]

    keys = ["profile_id", "k", "seed"]

    p = a.merge(
        b,
        on=keys,
        suffixes=("_base", "_geo")
    )

    if p.empty:
        continue

    p["geometry_gain_pct"] = (
        100 *
        (
            p.geometry_error_base -
            p.geometry_error_geo
        ) /
        p.geometry_error_base.clip(lower=1e-10)
    )

    p["shape_change_pct"] = (
        100 *
        (
            p.shape_error_geo -
            p.shape_error_base
        ) /
        p.shape_error_base.clip(lower=1e-10)
    )

    s = p.groupby("specimen_base")[
        ["geometry_gain_pct", "shape_change_pct"]
    ].median()

    rows.append({
        "method": method,
        "geometry_gain_pct": s.geometry_gain_pct.median(),
        "shape_change_pct": s.shape_change_pct.median(),
        "specimens": len(s)
    })

if rows:
    show(
        pd.DataFrame(rows)
        .set_index("method")
        .sort_values("geometry_gain_pct", ascending=False)
    )


section("07 | E53: FOUR-OBJECTIVE RESULTS")

method_table(
    "E53",
    [
        "shape_error",
        "geometry_error",
        "robustness_error",
        "complexity",
        "elapsed_sec"
    ],
    "shape_error"
)


section("08 | E53: PARETO FRONT CONTRIBUTION")

p = STATS / "pareto_fronts.csv"

if p.exists():

    pf = pd.read_csv(p)

    if "budget" in pf:
        pf = pf[pf.budget == df.budget.max()]

    print("Stored nondominated solutions:", len(pf))

    if not pf.empty:

        s = pf.groupby("method").agg(
            pareto_solutions=("method", "size"),
            profiles=("profile_id", "nunique"),
            specimens=("specimen", "nunique"),
            median_shape=("shape_error", "median"),
            median_geometry=("geometry_error", "median"),
            median_robustness=("robustness_error", "median"),
            median_complexity=("complexity", "median")
        )

        s["front_share_pct"] = (
            100 * s.pareto_solutions / len(pf)
        )

        show(
            s.sort_values(
                "pareto_solutions", ascending=False
            )
        )
else:
    print("[MISSING] pareto_fronts.csv")


section("09 | E54: MINIMAL ADMISSIBLE REPRESENTATION")

d = stage("E54")

d["admissible"] = (
    (d.shape_error <= 0.05)
    & (d.depth_error <= 0.05)
    & (d.area_error <= 0.05)
    & (d.robustness_error <= 0.05)
)

rows = []

for (profile, method), g in d.groupby(
    ["profile_id", "method"]
):
    eligible = g[g.admissible]

    row = {
        "profile_id": profile,
        "method": method,
        "specimen": g.specimen.iloc[0],
        "admissible": len(eligible) > 0,
        "min_parameters": np.nan
    }

    if len(eligible):
        row["min_parameters"] = eligible.complexity.min()

    rows.append(row)

if rows:
    s = pd.DataFrame(rows)

    result = s.groupby("method").agg(
        eligible_profiles=("profile_id", "size"),
        admissible_profiles=("admissible", "sum"),
        success_rate=("admissible", "mean"),
        median_min_parameters=("min_parameters", "median"),
        min_parameters=("min_parameters", "min"),
        max_parameters=("min_parameters", "max")
    )

    result.success_rate *= 100

    show(
        result.sort_values(
            ["success_rate", "median_min_parameters"],
            ascending=[False, True]
        )
    )


section("10 | E54: BEST ADMISSIBLE MODEL PER GROOVE")

eligible = d[d.admissible].sort_values(
    ["complexity", "shape_error", "geometry_error"]
)

best = eligible.drop_duplicates("profile_id")

cols = [
    "profile_id",
    "method",
    "k",
    "complexity",
    "shape_error",
    "rmse_um",
    "depth_error",
    "area_error",
    "robustness_error"
]

show(best[cols].set_index("profile_id"))

print(
    "\nProfiles with admissible representation:",
    best.profile_id.nunique(),
    "/",
    d.profile_id.nunique()
)

print("\nSelected methods:")
print(best.method.value_counts().to_string())

missing = sorted(
    set(d.profile_id) - set(best.profile_id)
)

print("\nProfiles without admissible representation:")
print(missing)


section("11 | E55: NOISE ROBUSTNESS")

d = stage("E55")

for noise, g in d.groupby("noise"):

    print(f"\n--- Noise multiplier: {noise} ---")

    show(
        specimen_summary(
            g,
            [
                "shape_error",
                "rmse_um",
                "depth_error",
                "area_error",
                "geometry_error"
            ]
        ).sort_values("shape_error")
    )


section("12 | E56: LOCALIZATION ROBUSTNESS")

d = stage("E56")

d["shift"] = d.left.abs() + d.right.abs()

for shift, g in d.groupby("shift"):

    print(f"\n--- Total boundary shift: {shift} samples ---")

    show(
        specimen_summary(
            g,
            [
                "shape_error",
                "rmse_um",
                "depth_error",
                "area_error",
                "geometry_error"
            ]
        ).sort_values("shape_error")
    )


section("13 | E57: MATCHED COMPLEXITY")

d = stage("E57")

for c in sorted(d.complexity.unique()):

    g = d[d.complexity == c]

    if g.method.nunique() < 2:
        continue

    print(f"\n--- Total parameters = {int(c)} ---")

    show(
        specimen_summary(
            g,
            [
                "shape_error",
                "geometry_error",
                "robustness_error"
            ]
        ).sort_values("shape_error")
    )


section("14 | E58: HELD-OUT OBSERVATION ACCURACY")

method_table(
    "E58",
    [
        "heldout_rmse_um",
        "rmse_um",
        "shape_error",
        "geometry_error",
        "complexity"
    ],
    "heldout_rmse_um"
)


section("15 | E58: MATCHED COMPLEXITY HELD-OUT ACCURACY")

d = stage("E58")

for c in sorted(d.complexity.unique()):

    g = d[d.complexity == c]

    if g.method.nunique() < 2:
        continue

    print(f"\n--- Total parameters = {int(c)} ---")

    show(
        specimen_summary(
            g,
            ["heldout_rmse_um", "geometry_error"]
        ).sort_values("heldout_rmse_um")
    )


section("16 | COMPUTATIONAL EFFICIENCY")

d = stage("E50")

s = d.groupby("method").elapsed_sec.agg(
    ["median", "mean", "max", "sum", "count"]
)

show(s.sort_values("median"))


section("17 | FAILURE DIAGNOSTICS")

failed = raw[raw.status == "FAILED"]

if len(failed):
    print("Failed runs:", len(failed))

    if "error" in failed:
        print("\nError types:")
        print(failed.error.value_counts().to_string())

    print("\nFailures by method:")
    print(failed.method.value_counts().to_string())

    print("\nFailures by profile:")
    print(failed.profile_id.value_counts().to_string())
else:
    print("No failed runs")


section("18 | RF5 VS ADAPTIVE PCHIP: IMPLEMENTATION CHECK")

d = stage("E50")

a = d[d.method == "rf5"]
b = d[d.method == "adaptive_pchip"]

p = a.merge(
    b,
    on=["profile_id", "k", "seed", "budget"],
    suffixes=("_rf5", "_pchip")
)

if len(p):
    for metric in [
        "shape_error",
        "geometry_error",
        "rmse_um"
    ]:
        delta = np.abs(
            p[f"{metric}_rf5"] -
            p[f"{metric}_pchip"]
        )

        print(
            f"{metric:25s} "
            f"median difference={delta.median():.10f} "
            f"max difference={delta.max():.10f}"
        )

    print("Matched runs:", len(p))

    print(
        "Identical parametrizations must not be "
        "interpreted as independent algorithms."
    )


section("REPORT COMPLETE")

print("Output:", STATS / "MAIN_REPORT.txt")

sys.stdout.flush()
sys.stdout = sys.__stdout__
report.close()
