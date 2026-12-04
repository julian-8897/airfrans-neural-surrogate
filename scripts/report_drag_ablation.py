"""Build the Phase 2/3 tables and figures from verified experiment outputs."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from airfoil_surrogate.drag_ablation import file_sha
from airfoil_surrogate.eval.drag_ablation import METRICS, verified_decision

LABELS = {
    "cd_viscous_mae": "Viscous drag MAE",
    "wall_shear_rmse": "Wall-shear RMSE (m²/s²)",
    "cl_mae": "Lift MAE",
    "velocity_mse": "Off-wall velocity MSE (m²/s²)",
    "cd_mae": "Total drag MAE",
    "cd_pressure_mae": "Pressure drag MAE",
    "cd_spearman": "Drag Spearman ρ",
    "cl_spearman": "Lift Spearman ρ",
}
MODELS = ("baseline", "distance", "tangential")
NAMES = {
    "baseline": "Frozen baseline",
    "distance": "Distance encoding",
    "tangential": "Tangential loss",
    None: "No qualifying arm",
}


def save(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=220)
    fig.savefig(
        path.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close(fig)


def plot_validation(decision, path):
    fig, axes = plt.subplots(1, 4, figsize=(10, 3), layout="constrained")
    for ax, metric in zip(axes, METRICS, strict=True):
        values = [decision["means"][name][metric] for name in MODELS]
        ax.bar(range(3), values, color=("#727272", "#217886", "#a44628"))
        ax.axhline(decision["thresholds"][metric], color="0.2", linestyle="--", lw=0.8)
        ax.set_xticks(range(3), ("Base", "SDF", "Ring 1"))
        ax.set_title(LABELS[metric], fontsize=9)
        ax.set_ylim(bottom=0)
    save(fig, path)


def plot_heldout(summary, path):
    groups = ("official", "naca", "uiuc")
    fig, axes = plt.subplots(1, 3, figsize=(8, 3), layout="constrained")
    x = np.arange(len(groups))
    for ax, metric in zip(axes, ("cd_viscous_mae", "cd_mae", "cl_mae"), strict=True):
        for model, label, offset, colour in (
            ("baseline", "Frozen baseline", -0.19, "#727272"),
            ("candidate", "Ablation winner", 0.19, "#217886"),
        ):
            ax.bar(
                x + offset,
                [summary[group][model][metric] for group in groups],
                0.37,
                label=label,
                color=colour,
            )
        ax.set_xticks(x, ("Official", "NACA", "UIUC"))
        ax.set_title(LABELS[metric], fontsize=9)
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, path)


def table(names, rows):
    return [
        "| " + " | ".join(names) + " |",
        "| " + " | ".join("---" for _ in names) + " |",
        *("| " + " | ".join(str(v) for v in row) + " |" for row in rows),
    ]


def formatted(value):
    return f"{value:.6g}" if value is not None else "undefined"


def generate(validation, heldout, accounting, out):
    decision = verified_decision(validation)
    allocation = json.loads(accounting.read_text())
    if not allocation["within_budget"] or any(
        item["state"] in {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING"}
        for item in allocation["attempts"].values()
    ):
        raise ValueError("report requires terminal, in-budget accounting")
    winner = decision["winner"]
    if (heldout is None) == (winner is not None):
        raise ValueError("held-out outputs disagree with the validation gate")
    summary = None
    if heldout is not None:
        evidence = json.loads((heldout / "verification.json").read_text())
        frozen = json.loads((heldout / "freeze.json").read_text())
        if (
            evidence["verified_cases"] != 260
            or evidence["summary_sha256"] != file_sha(heldout / "summary.json")
            or frozen["validation_decision_sha256"]
            != file_sha(validation / "decision.json")
        ):
            raise ValueError("expected the independently verified held-out report")
        summary = json.loads((heldout / "summary.json").read_text())

    out.mkdir(parents=True, exist_ok=False)
    plot_validation(decision, out / "validation")
    lines = ["# Original-mesh viscous-drag ablations", "", "## Validation", ""]
    lines += table(
        ("Metric", *(NAMES[name] for name in MODELS), "Qualification threshold"),
        (
            (
                LABELS[key],
                *(formatted(decision["means"][name][key]) for name in MODELS),
                formatted(decision["thresholds"][key]),
            )
            for key in METRICS
        ),
    )
    lines += [
        "",
        f"Validation selection was **{NAMES[winner]}**.",
        "",
        "![Validation metrics and qualification thresholds](validation.png)",
        "",
    ]
    if summary is not None:
        plot_heldout(summary, out / "heldout")
        lines += ["## Gated held-out evaluation", ""]
        lines += table(
            ("Cases", "Metric", "Frozen baseline", "Ablation winner"),
            (
                (
                    f"{group} ({summary[group]['cases']})",
                    LABELS[key],
                    formatted(summary[group]["baseline"][key]),
                    formatted(summary[group]["candidate"][key]),
                )
                for group in ("official", "naca", "uiuc")
                for key in (
                    "cd_viscous_mae",
                    "cd_mae",
                    "cl_mae",
                    "cd_spearman",
                    "cl_spearman",
                )
            ),
        )
        lines += [
            "",
            "![Held-out force errors before and after the ablation](heldout.png)",
            "",
        ]
    lines += [
        "## Allocation",
        "",
        f"Phase 2 used {allocation['phase2_a100_seconds']} A100-seconds.",
        f"Phase 3 used {allocation['phase3_a100_seconds']} A100-seconds and "
        f"{allocation['phase3_cpu_core_seconds']} CPU-core-seconds.",
        "",
    ]
    (out / "report.md").write_text("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("validation", type=Path)
    p.add_argument("accounting", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--heldout", type=Path)
    args = p.parse_args()
    generate(args.validation, args.heldout, args.accounting, args.out)


if __name__ == "__main__":
    main()
