"""Generate the verified five-seed ensemble report and diagnostic figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from airfoil_surrogate.eval.ensemble import ALL_SIGNALS, SCALAR_TARGETS


def _save_figure(fig: plt.Figure, out: Path, stem: str) -> None:
    fig.savefig(out / f"{stem}.png", dpi=180, bbox_inches="tight")
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def _plot_calibration(val_summary: dict, held_summary: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    cohorts = [
        ("Val (80)", val_summary["calibration"]),
        ("Official (200)", held_summary["cohorts"]["official"]["calibration"]),
        ("NACA (30)", held_summary["cohorts"]["naca"]["calibration"]),
        ("UIUC (30)", held_summary["cohorts"]["uiuc"]["calibration"]),
    ]
    x = np.arange(len(cohorts))
    width = 0.35

    for ax, target, title in (
        (axes[0], "cl", "Lift (CL) 95% interval coverage"),
        (axes[1], "cd", "Total drag (CD) 95% interval coverage"),
    ):
        raw = [c[target]["coverage_95_raw"] for _, c in cohorts]
        cal = [c[target]["coverage_95_calibrated"] for _, c in cohorts]
        ax.bar(x - width / 2, raw, width, label="Raw 5-seed std")
        ax.bar(x + width / 2, cal, width, label="Val-calibrated std")
        ax.axhline(
            0.95, color="black", linestyle="--", linewidth=1.0, label="Nominal 95%"
        )
        ax.set_xticks(x, [label for label, _ in cohorts], rotation=15)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Empirical coverage")
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.tight_layout()
    _save_figure(fig, out, "uncertainty-calibration")


def _plot_risk_coverage(held_summary: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    fracs = [50, 80, 90, 100]
    keys = [f"{f}pct" for f in fracs]
    for ax, target, ylabel in (
        (axes[0], "cl", "CL MAE on retained subset"),
        (axes[1], "cd", "CD MAE on retained subset"),
    ):
        for group, label in (
            ("official", "Official (200)"),
            ("naca", "NACA (30)"),
            ("uiuc", "UIUC (30)"),
        ):
            rc = held_summary["cohorts"][group]["calibration"][target]["risk_coverage"]
            ax.plot(fracs, [rc[k] for k in keys], marker="o", label=label)
        ax.set_xlabel("Lowest-uncertainty cases retained (%)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{target.upper()} risk-coverage curve")
        ax.legend(fontsize=8)
    fig.tight_layout()
    _save_figure(fig, out, "risk-coverage")


def _plot_ood(held_summary: dict, out: Path) -> None:
    ood = held_summary["ood"]
    labels = list(ALL_SIGNALS)
    aurocs = [ood[k]["auroc"] for k in labels]
    low = [ood[k]["auroc"] - ood[k]["interval95"][0] for k in labels]
    high = [ood[k]["interval95"][1] - ood[k]["auroc"] for k in labels]
    y = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.barh(y, aurocs, xerr=[low, high], capsize=3)
    ax.axvline(0.5, color="black", linestyle="--", linewidth=1.0)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("AUROC (30 UIUC vs 30 unseen NACA)")
    ax.set_title("Out-of-family geometry detection from five-seed spread")
    fig.tight_layout()
    _save_figure(fig, out, "ood-separation")


def generate(
    val_dir: Path,
    held_dir: Path,
    accounting_path: Path,
    out: Path,
) -> None:
    out.mkdir(parents=True, exist_ok=False)
    val_summary = json.loads((val_dir / "summary.json").read_text())
    calibration = json.loads((val_dir / "calibration.json").read_text())
    held_summary = json.loads((held_dir / "summary.json").read_text())
    accounting = json.loads(accounting_path.read_text())

    _plot_calibration(val_summary, held_summary, out)
    _plot_risk_coverage(held_summary, out)
    _plot_ood(held_summary, out)

    lines = [
        "# Five-seed `asinh` Transolver ensemble and uncertainty calibration",
        "",
        "## Accuracy across held-out cohorts",
        "",
        (
            "| Cohort | Metric | Seed mean ± std (5 seeds) "
            "| Ensemble mean | Δ vs seed 0 [95% CI] |"
        ),
        "| --- | --- | ---: | ---: | --- |",
    ]
    for group, label in (
        ("official", "Official (200)"),
        ("naca", "NACA (30)"),
        ("uiuc", "UIUC (30)"),
    ):
        rec = held_summary["cohorts"][group]
        for key, title in (
            ("cl_mae", "Lift MAE"),
            ("cd_mae", "Total drag MAE"),
            ("cd_viscous_mae", "Viscous drag MAE"),
            ("wall_shear_rmse", "Wall-shear RMSE"),
            ("cl_spearman", "Lift Spearman ρ"),
            ("cd_spearman", "Drag Spearman ρ"),
        ):
            mean = rec["seed_mean"][key]
            std = rec["seed_std"][key]
            ens = rec["ensemble"][key]
            delta = rec["paired_ensemble_minus_seed0"].get(key)
            if delta is not None:
                lo, hi = delta["interval95"]
                delta_str = f"{delta['mean']:+.5g} [{lo:+.5g}, {hi:+.5g}]"
            else:
                delta_str = ""
            seed_str = (
                f"{mean:.5g} ± {std:.3g}"
                if mean is not None and std is not None
                else "n/a"
            )
            ens_str = f"{ens:.5g}" if ens is not None else "n/a"
            lines.append(
                f"| {label} | {title} | {seed_str} | {ens_str} | {delta_str} |"
            )

    lines += [
        "",
        "## Uncertainty calibration (validation-frozen scales)",
        "",
        (
            "| Cohort | Target | Val scale | Error-σ ρ "
            "| Cov68 (raw / cal) | Cov95 (raw / cal) | MAE (50% / 100% retained) |"
        ),
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group, label in (
        ("official", "Official (200)"),
        ("naca", "NACA (30)"),
        ("uiuc", "UIUC (30)"),
    ):
        for target, _, _ in SCALAR_TARGETS:
            cal = held_summary["cohorts"][group]["calibration"][target]
            scale = calibration["scalars"][target]["scale"]
            rho = cal["error_sigma_spearman"]
            rho_str = f"{rho:.4f}" if rho is not None else "n/a"
            rc = cal["risk_coverage"]
            lines.append(
                f"| {label} | {target} | {scale:.3f} | {rho_str} | "
                f"{cal['coverage_68_raw']:.2f} / {cal['coverage_68_calibrated']:.2f} | "
                f"{cal['coverage_95_raw']:.2f} / {cal['coverage_95_calibrated']:.2f} | "
                f"{rc['50pct']:.5g} / {rc['100pct']:.5g} |"
            )

    lines += [
        "",
        "![Uncertainty calibration](uncertainty-calibration.png)",
        "",
        "![Risk-coverage curves](risk-coverage.png)",
        "",
        "## Out-of-family geometry separation (30 UIUC vs 30 unseen NACA)",
        "",
        (
            "| Uncertainty signal | AUROC [95% CI] | UIUC / NACA mean ratio "
            "| P90 flagged (UIUC / NACA) | P95 flagged (UIUC / NACA) |"
        ),
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for signal in ALL_SIGNALS:
        entry = held_summary["ood"][signal]
        ratio = (
            f"{entry['mean_ratio']:.2f}x" if entry["mean_ratio"] is not None else "n/a"
        )
        lo, hi = entry["interval95"]
        p90 = f"{entry['p90_uiuc_flagged']:.2f} / {entry['p90_naca_flagged']:.2f}"
        p95 = f"{entry['p95_uiuc_flagged']:.2f} / {entry['p95_naca_flagged']:.2f}"
        lines.append(
            f"| `{signal}` | {entry['auroc']:.3f} [{lo:.3f}, {hi:.3f}] "
            f"| {ratio} | {p90} | {p95} |"
        )

    lines += [
        "",
        "![OOD separation AUROC](ood-separation.png)",
        "",
        "## Allocation",
        "",
        f"Total GPU spend: {accounting['total_a100_seconds']} A100-seconds "
        f"({accounting['total_a100_seconds'] / 3600:.2f} A100-hours).",
        (
            f"Eval and verification CPU spend: "
            f"{accounting['eval_cpu_core_seconds']} CPU-core-seconds "
            f"({accounting['eval_cpu_core_seconds'] / 3600:.2f} CPU-core-hours)."
        ),
        "",
    ]
    (out / "report.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation_dir", type=Path)
    parser.add_argument("heldout_dir", type=Path)
    parser.add_argument("accounting", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    generate(args.validation_dir, args.heldout_dir, args.accounting, args.out)


if __name__ == "__main__":
    main()
