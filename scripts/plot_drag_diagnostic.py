"""Rebuild figures for a completed original-mesh viscous-drag diagnostic."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from airfoil_surrogate.eval.drag_summary import read_drag_cases, verify_drag_summary

SPLITS = ("train", "validation")
LABELS = {"train": "Training", "validation": "Validation"}
COLOURS = {"train": "#26778d", "validation": "#a44728"}
STAGES = ("raw", "no_slip", "rings_0_to_1", "rings_0_to_2", "rings_0_to_5")


def write_force_table(partitions: dict, out: Path) -> None:
    with (out / "force-counterfactuals.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "split",
                "case",
                "condition",
                "reynolds",
                "aoa_deg",
                "first_ring_spacing",
                "cl",
                "cd",
                "cd_pressure",
                "cd_viscous",
                "wall_shear_rmse_x",
                "wall_shear_rmse_y",
            )
        )
        for split, rows in partitions.items():
            for row in rows:
                drag = row["cd_viscous"]
                scores = {
                    "reference": {
                        "coefficients": drag["reference_coefficients"],
                        "wall_shear_rmse": [0, 0],
                    },
                    **drag["counterfactuals"],
                }
                for condition, score in scores.items():
                    lift, drag_components = score["coefficients"]
                    writer.writerow(
                        (
                            split,
                            row["case"],
                            condition,
                            row["reynolds"],
                            row["aoa_deg"],
                            row["first_ring_spacing"],
                            lift[0],
                            *drag_components,
                            *score["wall_shear_rmse"],
                        )
                    )


def save(fig, out: Path, stem: str) -> None:
    fig.savefig(out / f"{stem}.png", dpi=220)
    fig.savefig(out / f"{stem}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def plot_attribution(partitions: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
    ticks = np.arange(len(STAGES))
    for i, split in enumerate(SPLITS):
        values = [
            [
                row["cd_viscous"]["counterfactuals"][stage]["coefficients"][1][2]
                - row["cd_viscous"]["reference"]
                for stage in STAGES
            ]
            for row in partitions[split]
        ]
        colour = COLOURS[split]
        offset = 0.08 * (2 * i - 1)
        cases = np.asarray(values)
        lo, hi = np.quantile(cases, (0.1, 0.9), axis=0)
        ax.vlines(ticks + offset, lo, hi, color=colour, linewidth=1.7, alpha=0.55)
        ax.plot(
            ticks + offset,
            cases.mean(axis=0),
            linestyle="none",
            marker=("o", "s")[i],
            color=colour,
            label=f"{LABELS[split]} (n={len(cases)})",
        )
    ax.axhline(0, color="0.35", linewidth=0.8, linestyle=":")
    ax.set_xticks(
        ticks, ("Raw", "No-slip clamp", "Restore 0–1", "Restore 0–2", "Restore 0–5")
    )
    ax.set_ylabel(r"$C_{D,\mathrm{viscous}}$ bias")
    ax.legend(frameon=False)
    save(fig, out, "drag-attribution")


def format_bins(edges: list) -> list[str]:
    return [
        f"{low:g}–{high:g}" if high is not None else f"≥{low:g}"
        for low, high in zip(edges[:-1], edges[1:], strict=True)
    ]


def plot_profiles(metadata: dict, summary: dict, out: Path) -> None:
    fig, (ax_error, ax_profile) = plt.subplots(
        1, 2, figsize=(8.2, 3.1), layout="constrained"
    )
    sdf_labels = format_bins(
        [
            round(edge * 1e6) if edge is not None else None
            for edge in metadata["sdf_edges"]
        ]
    )
    yp_labels = format_bins(metadata["y_plus_edges"])
    for i, split in enumerate(SPLITS):
        bins = summary[split]["sdf_profile"]
        ax_error.plot(
            [
                record["bias"][0] if record["bias"] is not None else np.nan
                for record in bins
            ],
            color=COLOURS[split],
            marker=("o", "s")[i],
            label=LABELS[split],
        )
        bins = summary[split]["y_plus_profile"]
        colour = COLOURS[split]
        for field, style, label in (
            ("reference_mean_u_plus", "--", "CFD"),
            ("predicted_mean_u_plus", "-", "Transolver"),
        ):
            ax_profile.plot(
                [
                    record[field] if record[field] is not None else np.nan
                    for record in bins
                ],
                color=colour,
                linestyle=style,
                label=f"{LABELS[split]} {label}",
            )
    ax_error.axhline(0, color="0.35", linewidth=0.8, linestyle=":")
    ax_error.set(
        xlabel=r"Wall-distance bin ($10^{-6}$ chord)",
        ylabel=r"$u_t$ signed error (m s$^{-1}$)",
    )
    ax_error.set_xticks(range(len(sdf_labels)), sdf_labels, rotation=42, ha="right")
    ax_profile.set(xlabel=r"Reference $y^+$ bin", ylabel=r"Mean signed $u^+$")
    ax_profile.set_xticks(range(len(yp_labels)), yp_labels, rotation=30, ha="right")
    for ax in (ax_error, ax_profile):
        ax.legend(frameon=False, fontsize=8)
    save(fig, out, "boundary-layer-profiles")


def plot_skin_friction(metadata: dict, summary: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7, 3), sharey=True, layout="constrained")
    edges = np.asarray(metadata["chord_edges"])
    x = (edges[1:] + edges[:-1]) / 2
    for ax, side, title in zip(
        axes,
        ("nominal_suction", "nominal_pressure"),
        ("Nominal suction side", "Nominal pressure side"),
        strict=True,
    ):
        for i, split in enumerate(SPLITS):
            bins = summary[split]["skin_friction"][side]["stations"]
            ax.plot(
                x,
                [row["bias"] if row["bias"] is not None else np.nan for row in bins],
                color=COLOURS[split],
                marker=("o", "s")[i],
                markersize=3,
                label=LABELS[split],
            )
        ax.axhline(0, color="0.35", linewidth=0.8, linestyle=":")
        ax.set(xlabel=r"$x/c$", title=title)
    axes[0].set_ylabel(r"$C_f$ prediction minus CFD")
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, out, "skin-friction")


def plot_slice_overlap(summary: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), layout="constrained")
    pairs = {
        "ring_1__ring_2": "Ring 1 / ring 2",
        "ring_1__outer_near_wall": "Ring 1 / outer near-wall",
        "ring_1__far_field": "Ring 1 / far field",
        "wall__ring_1": "Wall / ring 1",
    }
    layers = summary["validation_slice_layers"]
    ticks = np.arange(1, len(layers) + 1)
    for style, (key, label) in zip(
        ("o-", "s-", "^-", "d--"), pairs.items(), strict=True
    ):
        for ax, metric in zip(axes, ("cosine", "js_nats"), strict=True):
            ax.plot(
                ticks,
                [layer.get(key, {}).get(metric, np.nan) for layer in layers],
                style,
                label=label,
                markersize=3,
            )
            ax.set(xlabel="Transolver layer", xticks=ticks)
    axes[0].set_ylabel("Cosine similarity")
    axes[1].set_ylabel("JS divergence (nats)")
    axes[1].legend(frameon=False, fontsize=8)
    save(fig, out, "slice-overlap")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run", type=Path, help="directory containing diagnostic case records"
    )
    parser.add_argument("out", type=Path, help="new output directory for the figures")
    args = parser.parse_args()
    metadata, partitions = read_drag_cases(args.run)
    summary = verify_drag_summary(args.run, partitions)
    args.out.mkdir(parents=True, exist_ok=False)
    write_force_table(partitions, args.out)
    plot_attribution(partitions, args.out)
    plot_profiles(metadata, summary, args.out)
    plot_skin_friction(metadata, summary, args.out)
    plot_slice_overlap(summary, args.out)


if __name__ == "__main__":
    main()
