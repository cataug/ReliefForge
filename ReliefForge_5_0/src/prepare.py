from pathlib import Path
from collections import Counter
import argparse
import json
import hashlib

import numpy as np
import pandas as pd

from scipy.integrate import trapezoid

ROOT = Path("/home/tahiti/ReliefForge")
OLD = ROOT / "ReliefForge_4_5"
OUT = ROOT / "ReliefForge_5_0"


def array(value):
    if isinstance(value, str):
        return np.asarray(json.loads(value), dtype=float)
    return np.asarray(value, dtype=float)


def load_ratings():
    files = sorted((OLD / "annotations").glob("RF42*.json"))
    if len(files) != 2:
        raise RuntimeError("Expected exactly two annotation files")

    docs = [json.loads(p.read_text()) for p in files]

    if docs[0]["dataset"] != docs[1]["dataset"]:
        raise RuntimeError("Annotation dataset mismatch")

    return [d["ratings"] for d in docs]


def load_profiles():
    p = OLD / "work/run01/results/profiles.csv"
    df = pd.read_csv(p, index_col=False)

    required = {
        "id", "map_id", "specimen", "part",
        "blind_id", "x_um", "z_um", "support",
        "ref_intercept_um", "ref_slope",
        "noise_um"
    }

    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"Missing columns: {missing}")

    return df


def prepare():
    ratings_a, ratings_b = load_ratings()
    df = load_profiles()

    target = OUT / "DATA"
    target.mkdir(parents=True, exist_ok=True)

    audit = []
    accepted = []

    for _, row in df.iterrows():
        record = {
            "id": str(row["id"]),
            "part": str(row["part"]),
            "specimen": str(row["specimen"]),
            "map_id": str(row["map_id"]),
            "blind_id": str(row["blind_id"])
        }

        def reject(reason):
            audit.append(dict(
                record, status="excluded", reason=reason
            ))

        if not record["map_id"].startswith("LA-"):
            reject("not_laser")
            continue

        a = ratings_a.get(record["blind_id"])
        b = ratings_b.get(record["blind_id"])

        if a is None or b is None:
            reject("not_manually_annotated")
            continue

        if a["status"] != "groove" or b["status"] != "groove":
            reject("no_consensus_groove")
            continue

        try:
            x = array(row["x_um"])
            z = array(row["z_um"])
            support = array(row["support"])

            if not (x.ndim == z.ndim == support.ndim == 1):
                raise ValueError("Non-vector data")

            if not (len(x) == len(z) == len(support)):
                raise ValueError("Length mismatch")

            if not np.all(np.diff(x) > 0):
                raise ValueError("Non-monotone coordinates")

            marks_a = np.asarray(a["marks"], dtype=int)
            marks_b = np.asarray(b["marks"], dtype=int)

            if len(marks_a) != 4 or len(marks_b) != 4:
                raise ValueError("Invalid annotation marks")

            # Do not silently map annotation indices
            # to profiles with incompatible sampling.
            if record["part"] != "full":
                reject("reserved_for_independent_sections")
                continue

            if (
                min(marks_a.min(), marks_b.min()) < 0
                or max(marks_a.max(), marks_b.max()) >= len(x)
            ):
                reject("annotation_grid_mismatch")
                continue

            if (
                np.any(np.diff(marks_a) <= 0)
                or np.any(np.diff(marks_b) <= 0)
            ):
                reject("unordered_annotation_marks")
                continue

            # Consensus inner boundaries.
            # Outer marks retained for sensitivity analysis.
            left = int(round(
                (marks_a[1] + marks_b[1]) / 2
            ))
            right = int(round(
                (marks_a[2] + marks_b[2]) / 2
            ))

            if right - left < 5:
                reject("insufficient_spatial_resolution")
                continue

            ref = (
                float(row["ref_intercept_um"])
                + float(row["ref_slope"]) * x
            )

            signed = ref - z
            valid = (
                np.isfinite(x)
                & np.isfinite(z)
                & np.isfinite(ref)
                & np.isfinite(support)
                & (support >= 0.8)
            )

            inside = np.zeros(len(x), dtype=bool)
            inside[left:right + 1] = True

            mask = valid & inside
            coverage = mask.sum() / inside.sum()

            if coverage < 0.9:
                reject("insufficient_measurement_support")
                continue

            if not valid[left] or not valid[right]:
                reject("missing_boundary_measurement")
                continue

            xx = x[mask]
            dd = np.maximum(signed[mask], 0)

            width = float(xx[-1] - xx[0])
            depth = float(dd.max())
            noise = float(row["noise_um"])

            if not np.isfinite(noise) or noise < 0:
                reject("invalid_noise")
                continue

            if depth <= max(3 * noise, 1e-8):
                reject("low_depth_to_noise_ratio")
                continue

            area = float(trapezoid(dd, xx))

            if width <= 0 or area <= 0:
                reject("degenerate_geometry")
                continue

            key = hashlib.sha256(
                (
                    record["id"] + "|" + record["part"]
                ).encode()
            ).hexdigest()[:20]

            np.savez_compressed(
                target / f"{key}.npz",
                x_um=xx,
                depth_um=dd,
                u=(xx - xx[0]) / width,
                q=dd / depth,
                original_x_um=x,
                original_z_um=z,
                reference_um=ref,
                signed_depth_um=signed,
                valid=valid,
                marks_a=marks_a,
                marks_b=marks_b,
                left_index=left,
                right_index=right,
                H=depth,
                W=width,
                A=area,
                noise_um=noise
            )

            result = dict(
                record,
                key=key,
                H=depth,
                W=width,
                A=area,
                noise_um=noise,
                n_points=len(xx),
                coverage=coverage,
                area_fraction=area / (depth * width),
                status="accepted"
            )

            accepted.append(result)
            audit.append(result)

            print(
                f"[ACCEPT] {record['id']} "
                f"H={depth:.4f} "
                f"W={width:.4f} "
                f"A={area:.4f} "
                f"N={len(xx)}",
                flush=True
            )

        except Exception as exc:
            reject(f"error:{type(exc).__name__}:{exc}")

    pd.DataFrame(audit).to_csv(
        target / "audit.csv", index=False
    )
    pd.DataFrame(accepted).to_csv(
        target / "manifest.csv", index=False
    )

    print("\n" + "=" * 70)
    print("RELIEFFORGE V5 DATA PREPARATION")
    print("=" * 70)
    print("Input rows:", len(df))
    print("Accepted:", len(accepted))
    print("Specimens:", len({
        r["specimen"] for r in accepted
    }))
    print("Excluded:", len(audit) - len(accepted))

    for reason, n in Counter(
        r.get("reason", "accepted") for r in audit
    ).most_common():
        print(f"{reason:45s} {n:6d}")

    if not accepted:
        raise RuntimeError(
            "No eligible profiles. Inspect audit.csv."
        )


if __name__ == "__main__":
    prepare()
