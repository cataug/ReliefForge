#!/usr/bin/env python3
from __future__ import annotations

import os

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[key] = "1"

import argparse
import concurrent.futures as cf
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.ndimage import (
    gaussian_filter1d,
    grey_closing,
    median_filter,
    label,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

VERSION = "4.8.0"
EPS = 1e-12

BG = "#FAF8F2"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": "#FCF8F1",
    "savefig.facecolor": BG,
    "font.size": 14,
    "axes.labelsize": 15,
    "axes.titlesize": 16,
    "axes.titleweight": "bold",
    "axes.edgecolor": "black",
    "figure.dpi": 120,
    "savefig.dpi": 220,
})


def mad(y):
    y = np.asarray(y, float)
    return 1.4826 * np.median(
        np.abs(y - np.median(y))
    )


def integrate(y, x):
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def stable_id(value):
    return hashlib.sha256(
        str(value).encode()
    ).hexdigest()[:16]


def robust_line(x, z):

    center = np.mean(x)
    scale = max(np.ptp(x), EPS)

    X = np.column_stack([
        np.ones(len(x)),
        (x - center) / scale,
    ])

    w = np.ones(len(x))

    for _ in range(20):

        sw = np.sqrt(w)

        c = np.linalg.lstsq(
            X * sw[:, None],
            z * sw,
            rcond=None,
        )[0]

        r = z - X @ c

        sigma = max(mad(r), EPS)

        w = np.minimum(
            1.0,
            1.345 * sigma /
            np.maximum(np.abs(r), EPS),
        )

    def predict(xx):
        return (
            c[0] +
            c[1] * (xx - center) / scale
        )

    return predict


# ============================================================
# REAL TI6AL4V DATA
# ============================================================

def discover_ti(root, mode):

    folder = (
        root / "Ti6Al4V"
        / "Mean Profiles" / "csv"
    )

    files = sorted(
        folder.glob("*meanprofile.csv")
    )

    if mode == "smoke":
        files = files[:8]

    return files


def read_ti(path, dx_um=None):

    df = pd.read_csv(path)

    required = [
        "Position (m)",
        "Mean Height (m)",
    ]

    if not all(c in df for c in required):
        raise ValueError(
            f"Unsupported columns: {df.columns.tolist()}"
        )

    x = pd.to_numeric(
        df[required[0]],
        errors="coerce",
    ).to_numpy(float)

    z = pd.to_numeric(
        df[required[1]],
        errors="coerce",
    ).to_numpy(float)

    valid = np.isfinite(x) & np.isfinite(z)

    x, z = x[valid], z[valid]

    order = np.argsort(x)

    x, z = x[order], z[order]

    if len(x) < 40:
        raise ValueError("Profile too short")

    if np.any(np.diff(x) <= 0):
        raise ValueError("Duplicate coordinates")

    # Vertical coordinate explicitly reported in metres.
    z = z * 1e6

    # Horizontal calibration is NOT guessed.
    if dx_um is not None:

        x = (
            (x - x[0]) /
            np.median(np.diff(x))
        ) * dx_um

        unit = "um"

    else:

        x = (
            (x - x[0]) /
            np.median(np.diff(x))
        )

        unit = "sample"

    return x, z, unit


# ============================================================
# MULTISCALE GROOVE DISCOVERY
# ============================================================

def intervals(mask):

    labels, count = label(mask)

    result = []

    for k in range(1, count + 1):

        idx = np.flatnonzero(labels == k)

        if len(idx):
            result.append((
                int(idx[0]),
                int(idx[-1]),
            ))

    return result


def estimate_noise(z):

    dz = np.diff(z)

    sigma = mad(dz) / np.sqrt(2)

    return max(
        sigma,
        np.ptp(z) * 1e-5,
        EPS,
    )


def discover_candidates(z):

    n = len(z)

    noise = estimate_noise(z)

    scales = sorted(set(
        max(9, int(n * f) | 1)
        for f in (
            0.025,
            0.05,
            0.10,
            0.20,
            0.35,
            0.50,
        )
    ))

    # Smoothing is used only for detection.
    # Raw observations are preserved for fitting.
    smooth = gaussian_filter1d(
        z,
        sigma=1.0,
        mode="nearest",
    )

    candidates = []

    for scale in scales:

        ref = grey_closing(
            smooth,
            size=scale,
            mode="nearest",
        )

        depth = ref - smooth

        threshold = max(
            2.5 * noise,
            0.025 * np.ptp(smooth),
        )

        for a, b in intervals(
            depth > threshold
        ):

            width = b - a + 1

            if width < 12:
                continue

            if width > 0.65 * n:
                continue

            if a < 4 or b >= n - 4:
                continue

            h = float(
                np.max(depth[a:b+1])
            )

            if h < 4.0 * noise:
                continue

            candidates.append({
                "left": a,
                "right": b,
                "scale": scale,
                "height": h,
                "snr": h / noise,
            })

    return candidates, noise


def interval_iou(a, b):

    intersection = max(
        0,
        min(a["right"], b["right"])
        - max(a["left"], b["left"])
        + 1,
    )

    union = (
        max(a["right"], b["right"])
        - min(a["left"], b["left"])
        + 1
    )

    return intersection / max(union, 1)


def consensus_candidates(candidates):

    candidates = sorted(
        candidates,
        key=lambda c: c["snr"],
        reverse=True,
    )

    groups = []

    for candidate in candidates:

        assigned = False

        for group in groups:

            if interval_iou(
                candidate,
                group[0],
            ) >= 0.50:

                group.append(candidate)
                assigned = True
                break

        if not assigned:
            groups.append([candidate])

    output = []

    for group in groups:

        support = len(set(
            g["scale"] for g in group
        ))

        if support < 2:
            continue

        a = int(np.median([
            g["left"] for g in group
        ]))

        b = int(np.median([
            g["right"] for g in group
        ]))

        output.append({
            "left": a,
            "right": b,
            "support": support,
            "snr": float(np.median([
                g["snr"] for g in group
            ])),
            "boundary_std": float(
                np.std([
                    g["left"] for g in group
                ])
                + np.std([
                    g["right"] for g in group
                ])
            ) / max(b-a+1, 1),
        })

    output.sort(
        key=lambda g: (
            g["support"],
            g["snr"],
        ),
        reverse=True,
    )

    return output


# ============================================================
# LOCAL PHYSICAL REFERENCE AND BOUNDARIES
# ============================================================

def refine_groove(x, z, candidate, noise):

    n = len(z)

    a = candidate["left"]
    b = candidate["right"]

    width = b - a + 1

    shoulder = max(
        5, int(width * 0.25)
    )

    lo = max(
        0, a - 2 * shoulder
    )

    hi = min(
        n, b + 2 * shoulder + 1
    )

    if a-lo < 5 or hi-b-1 < 5:
        return None

    left = np.arange(
        lo, a
    )

    right = np.arange(
        b+1, hi
    )

    # Exclude lower shoulder observations
    # to reduce contamination by groove edges.
    left = left[
        z[left] >= np.quantile(
            z[left], 0.40
        )
    ]

    right = right[
        z[right] >= np.quantile(
            z[right], 0.40
        )
    ]

    if min(len(left), len(right)) < 3:
        return None

    idx = np.concatenate([
        left, right
    ])

    reference_fn = robust_line(
        x[idx], z[idx]
    )

    reference = reference_fn(x)

    depth = reference - z

    detection_depth = gaussian_filter1d(
        depth,
        sigma=1.0,
        mode="nearest",
    )

    center = (
        a + int(np.argmax(
            detection_depth[a:b+1]
        ))
    )

    H = float(
        detection_depth[center]
    )

    if H < 4 * noise:
        return None

    threshold = max(
        1.5 * noise,
        0.025 * H,
    )

    a = center
    b = center

    while (
        a > lo
        and detection_depth[a-1] > threshold
    ):
        a -= 1

    while (
        b < hi-1
        and detection_depth[b+1] > threshold
    ):
        b += 1

    if a <= lo or b >= hi-1:
        return None

    if b-a+1 < 12:
        return None

    # Refit reference using final shoulders.
    left = np.arange(lo, a)
    right = np.arange(b+1, hi)

    if min(len(left), len(right)) < 3:
        return None

    idx = np.concatenate([
        left, right
    ])

    reference = robust_line(
        x[idx], z[idx]
    )(x)

    depth = reference - z

    d = depth[a:b+1]

    H = float(np.max(d))

    W = float(x[b] - x[a])

    A = integrate(
        np.maximum(d, 0),
        x[a:b+1],
    )

    if min(H, W, A) <= EPS:
        return None

    if H / noise < 4:
        return None

    negative_fraction = float(
        np.mean(d < -2 * noise)
    )

    if negative_fraction > 0.15:
        return None

    mask = np.zeros(n, dtype=bool)

    mask[a:b+1] = True

    return {
        "left": a,
        "right": b,
        "lo": lo,
        "hi": hi,
        "reference": reference,
        "mask": mask,
        "H": H,
        "W": W,
        "A": A,
        "snr": H / noise,
        "support": candidate["support"],
        "boundary_std": candidate[
            "boundary_std"
        ],
        "negative_fraction": negative_fraction,
    }


# ============================================================
# EXPORT AND DIAGNOSTIC FIGURES
# ============================================================

def save_groove(
    folder, pid, x, z, groove,
    unit, source,
):

    lo = groove["lo"]
    hi = groove["hi"]

    xx = x[lo:hi]
    zz = z[lo:hi]

    ref = groove["reference"][lo:hi]

    mask = groove["mask"][lo:hi]

    target = (
        folder / "PROFILES"
        / f"{pid}.npz"
    )

    np.savez_compressed(
        target,
        x=xx,
        z=zz,
        reference_z=ref,
        groove_mask=mask,
    )

    fig, axes = plt.subplots(
        2, 1,
        figsize=(11, 8),
    )

    ax = axes[0]

    ax.plot(
        x, z,
        color="black",
        linewidth=1.0,
        label="Measured",
    )

    ax.axvspan(
        x[groove["left"]],
        x[groove["right"]],
        color="#21918C",
        alpha=0.25,
        label="Detected groove",
    )

    ax.set_title(source.stem)
    ax.set_ylabel("Height (µm)")
    ax.legend()

    ax = axes[1]

    ax.plot(
        xx, zz,
        color="black",
        linewidth=1.5,
        label="Measured",
    )

    ax.plot(
        xx, ref,
        color="#31688E",
        linestyle="--",
        linewidth=2,
        label="Local reference",
    )

    ax.fill_between(
        xx,
        zz,
        ref,
        where=mask & (ref >= zz),
        color="#21918C",
        alpha=0.35,
    )

    ax.set_xlabel(
        "Position (µm)"
        if unit == "um"
        else "Position (sample index)"
    )

    ax.set_ylabel("Height (µm)")

    ax.set_title(
        f"H={groove['H']:.3f} µm | "
        f"W={groove['W']:.2f} {unit} | "
        f"SNR={groove['snr']:.1f}"
    )

    ax.legend()

    for ax in axes:
        ax.grid(
            alpha=0.2,
            linestyle="--",
        )

    fig.tight_layout()

    fig.savefig(
        folder / "FIGURES" / f"{pid}.png",
        bbox_inches="tight",
    )

    plt.close(fig)

    return {
        "profile_id": pid,
        "source": str(source),
        "dataset": "Ti6Al4V",
        "H_um": groove["H"],
        "W": groove["W"],
        "A": groove["A"],
        "width_unit": unit,
        "area_unit": (
            "um2"
            if unit == "um"
            else "um*sample"
        ),
        "snr": groove["snr"],
        "scale_support": groove["support"],
        "boundary_std": groove["boundary_std"],
        "negative_fraction": groove[
            "negative_fraction"
        ],
        "left_index": groove["left"],
        "right_index": groove["right"],
        "output": str(target),
    }


# ============================================================
# PER-FILE PROCESSING
# ============================================================

def process_file(job):

    source = Path(job["source"])
    folder = Path(job["folder"])

    try:

        x, z, unit = read_ti(
            source,
            job["dx_um"],
        )

        candidates, noise = (
            discover_candidates(z)
        )

        consensus = consensus_candidates(
            candidates
        )

        records = []
        accepted = []

        for candidate in consensus:

            groove = refine_groove(
                x, z, candidate, noise
            )

            if groove is None:
                continue

            if any(
                interval_iou(groove, g) > 0.30
                for g in accepted
            ):
                continue

            pid = stable_id(
                str(source)
                + str(groove["left"])
                + str(groove["right"])
            )

            record = save_groove(
                folder,
                pid,
                x,
                z,
                groove,
                unit,
                source,
            )

            records.append(record)
            accepted.append(groove)

            if len(records) >= job["max_grooves"]:
                break

        return {
            "source": str(source),
            "status": (
                "DONE"
                if records
                else "NO_RELIABLE_GROOVE"
            ),
            "n_candidates": len(candidates),
            "n_consensus": len(consensus),
            "n_accepted": len(records),
            "noise_um": noise,
            "records": records,
        }

    except Exception as exc:

        return {
            "source": str(source),
            "status": "FAILED",
            "error": str(exc),
            "n_accepted": 0,
            "records": [],
        }


# ============================================================
# GLOBAL EXPERIMENT
# ============================================================

def run(args):

    root = Path(args.root)

    folder = (
        root / "AUTO_V48" / args.mode
    )

    if args.dx_um is not None:

        folder = folder / (
            f"dx_{args.dx_um:g}_um"
        )

    else:
        folder = folder / "sample_units"

    for name in (
        "PROFILES",
        "FIGURES",
        "STATS",
    ):

        (folder / name).mkdir(
            parents=True,
            exist_ok=True,
        )

    paths = discover_ti(
        root, args.mode
    )

    if not paths:
        raise RuntimeError(
            "No Ti6Al4V mean profiles found"
        )

    jobs = [
        {
            "source": str(p),
            "folder": str(folder),
            "dx_um": args.dx_um,
            "max_grooves": args.max_grooves,
        }
        for p in paths
    ]

    print("=" * 80)
    print(
        f"ReliefForge {VERSION} | "
        "Automatic Groove Discovery"
    )
    print("=" * 80)
    print("[SOURCE] Ti6Al4V")
    print("[FILES]", len(paths))
    print("[WORKERS]", args.workers)
    print("[OUTPUT]", folder)
    print("[DX UM]", args.dx_um)
    print("[GPU] Not required")
    print("=" * 80, flush=True)

    started = time.monotonic()

    reports = []
    records = []

    done = 0

    with cf.ProcessPoolExecutor(
        max_workers=args.workers
    ) as executor:

        futures = [
            executor.submit(
                process_file, job
            )
            for job in jobs
        ]

        for future in cf.as_completed(
            futures
        ):

            result = future.result()

            done += 1

            records.extend(
                result.pop("records")
            )

            reports.append(result)

            elapsed = (
                time.monotonic() - started
            )

            print(
                f"[{done}/{len(paths)}] "
                f"{result['status']} "
                f"{Path(result['source']).name} | "
                f"grooves={result['n_accepted']} | "
                f"global={len(records)} | "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )

            if result["status"] == "FAILED":

                print(
                    result.get("error"),
                    flush=True,
                )

            pd.DataFrame(reports).to_csv(
                folder / "STATS"
                / "file_status.csv",
                index=False,
            )

            pd.DataFrame(records).to_csv(
                folder / "STATS"
                / "groove_manifest.csv",
                index=False,
            )

    status = {
        "version": VERSION,
        "files": len(paths),
        "accepted_grooves": len(records),
        "files_with_grooves": sum(
            r["status"] == "DONE"
            for r in reports
        ),
        "failed": sum(
            r["status"] == "FAILED"
            for r in reports
        ),
        "elapsed_sec": (
            time.monotonic() - started
        ),
        "horizontal_calibration_um": (
            args.dx_um
        ),
        "output": str(folder),
    }

    (folder / "STATUS.json").write_text(
        json.dumps(
            status,
            indent=2,
        )
    )

    print(
        json.dumps(status, indent=2),
        flush=True,
    )

    if not records:
        print(
            "[WARNING] No reliable grooves. "
            "Do not run optimization.",
            flush=True,
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        default="/home/tahiti/ReliefForge",
    )

    parser.add_argument(
        "--mode",
        choices=["smoke", "full"],
        default="smoke",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--max-grooves",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--dx-um",
        type=float,
        default=None,
    )

    args = parser.parse_args()

    if args.workers < 1:
        parser.error("workers must be positive")

    if args.max_grooves < 1:
        parser.error("max-grooves must be positive")

    if args.dx_um is not None:
        if args.dx_um <= 0:
            parser.error("dx-um must be positive")

    run(args)


if __name__ == "__main__":
    main()
