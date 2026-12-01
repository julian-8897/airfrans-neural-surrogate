"""Verify diagnostic coverage and aggregate completed case records."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from airfoil_surrogate.eval.drag_profiles import RING_GROUPS


def read_drag_cases(root: Path) -> tuple[dict, dict[str, list[dict]]]:
    metadata = json.loads((root / "diagnostic.json").read_text())
    rows = [
        json.loads(line) for line in (root / "cases.jsonl").read_text().splitlines()
    ]
    expected = [
        (split, case_id)
        for split in ("train", "validation")
        for case_id in metadata["case_ids"][split]
    ]
    if len(expected) != 100 or len(set(case for _, case in expected)) != 100:
        raise ValueError("expected distinct 20 training and 80 validation cases")
    if len(metadata["case_ids"]["train"]) != 20:
        raise ValueError("expected 20 training cases")
    if [(row["split"], row["case"]) for row in rows] != expected:
        raise ValueError("incomplete or out-of-order diagnostic cases")
    attention_ids = set(metadata["attention_case_ids"])
    if len(attention_ids) != 10 or not attention_ids.issubset(
        metadata["case_ids"]["validation"]
    ):
        raise ValueError("expected ten validation meshes for slice analysis")
    if {row["case"] for row in rows if row["attention"]} != attention_ids:
        raise ValueError("incomplete or unexpected slice records")
    for row in rows:
        drag = row["cd_viscous"]
        if not np.isclose(
            sum(drag["signed_contribution"].values()),
            drag["no_slip_bias"],
            rtol=1e-9,
            atol=1e-10,
        ):
            raise ValueError(f"force contributions did not close on {row['case']}")
        for stage in ("rings_0_to_1", "rings_0_to_2", "rings_0_to_5"):
            repaired = drag["counterfactuals"][stage]
            if (
                not np.isclose(
                    repaired["coefficients"][1][2],
                    drag["reference"],
                    rtol=1e-9,
                    atol=1e-10,
                )
                or max(repaired["wall_shear_rmse"]) > 1e-9
            ):
                raise ValueError(
                    f"force repair did not close on {row['case']} at {stage}"
                )
    return metadata, {
        split: [row for row in rows if row["split"] == split]
        for split in ("train", "validation")
    }


def mean_or_none(values: list) -> float | None:
    return float(np.mean(values)) if values else None


def average_bins(series: list[list[dict]], fields: tuple[str, ...]) -> list[dict]:
    """Give each contributing case the same weight within a bin."""
    result = []
    for records in zip(*series, strict=True):
        present = [record for record in records if record["count"]]
        result.append(
            {"case_count": len(present)}
            | {
                key: np.mean([record[key] for record in present], axis=0).tolist()
                if present
                else None
                for key in fields
            }
        )
    return result


def _split_summary(rows: list[dict]) -> tuple[dict, np.ndarray]:
    drags = [row["cd_viscous"] for row in rows]
    bias = np.array([record["no_slip_bias"] for record in drags])
    group_contributions = {
        group: float(
            np.mean([record["signed_contribution"][group] for record in drags])
        )
        for group in RING_GROUPS
    }
    split = {
        "cases": len(rows),
        "mean_no_slip_cd_v_bias": float(bias.mean()),
        "mean_raw_cd_v_bias": float(
            np.mean([record["raw"] - record["reference"] for record in drags])
        ),
        "mean_wall_clamp_change": float(
            np.mean([record["no_slip_minus_raw"] for record in drags])
        ),
        "positive_bias_cases": int((bias > 0).sum()),
        "mean_signed_contribution": group_contributions,
        "fraction_of_mean_no_slip_bias": {
            group: value / float(bias.mean()) if abs(bias.mean()) > 1e-10 else None
            for group, value in group_contributions.items()
        },
        "largest_ring_1_recovery_residual": max(
            abs(
                record["counterfactuals"]["rings_0_to_1"]["coefficients"][1][2]
                - record["reference"]
            )
            for record in drags
        ),
        "largest_ring_1_recovery_wall_shear_rmse": max(
            max(record["counterfactuals"]["rings_0_to_1"]["wall_shear_rmse"])
            for record in drags
        ),
        "rings": {
            group: average_bins(
                [[row["rings"][group]] for row in rows],
                ("bias", "rmse", "sdf_quantiles"),
            )[0]
            for group in RING_GROUPS
        },
        "sdf_profile": average_bins(
            [row["sdf_profile"] for row in rows], ("bias", "rmse")
        ),
        "y_plus_profile": average_bins(
            [row["y_plus_profile"] for row in rows],
            ("bias", "rmse", "reference_mean_u_plus", "predicted_mean_u_plus"),
        ),
        "skin_friction": {
            side: {
                "stations": average_bins(
                    [row["skin_friction"][side]["stations"] for row in rows],
                    ("bias", "rmse", "reference", "prediction"),
                ),
                "leading_quarter": average_bins(
                    [[row["skin_friction"][side]["leading_quarter"]] for row in rows],
                    ("bias", "rmse"),
                )[0],
                "trailing_quarter": average_bins(
                    [[row["skin_friction"][side]["trailing_quarter"]] for row in rows],
                    ("bias", "rmse"),
                )[0],
            }
            for side in ("nominal_suction", "nominal_pressure")
        },
        "input_separation": {
            group: {
                key: np.median(values, axis=0).tolist() if values else None
                for key in (
                    "sdf_delta_quantiles",
                    "cdist_delta_rms_quantiles",
                    "normal_delta_l2_quantiles",
                )
                if (
                    values := [
                        row["input_separation"][group][key]
                        for row in rows
                        if row["input_separation"][group].get(key) is not None
                    ]
                )
            }
            for group in rows[0]["input_separation"]
        },
    }
    correlation = {}
    for key in ("reynolds", "aoa_deg", "first_ring_spacing"):
        values = np.asarray([row[key] for row in rows])
        correlation[key] = (
            float(spearmanr(values, bias).statistic)
            if np.ptp(values) and np.ptp(bias)
            else None
        )
    split["cd_v_bias_spearman"] = correlation
    return split, bias


def _attention_summary(rows: list[dict]) -> list[dict]:
    observed = [row["attention"] for row in rows if row["attention"]]
    layers = []
    for layer in zip(*observed, strict=True):
        pairs = sorted({pair for record in layer for pair in record["pairs"]})
        result = {}
        for pair in pairs:
            samples = [
                record["pairs"][pair] for record in layer if pair in record["pairs"]
            ]
            result[pair] = {"case_count": len(samples)}
            for metric in ("cosine", "js_nats"):
                values = np.asarray([sample[metric] for sample in samples])
                result[pair][metric] = float(values.mean())
                result[pair][f"{metric}_by_head"] = values.mean(axis=0).tolist()
        layers.append(result)
    return layers


def summarise_drag(partitions: dict[str, list[dict]]) -> dict:
    train, train_bias = _split_summary(partitions["train"])
    val, val_bias = _split_summary(partitions["validation"])
    rng = np.random.default_rng(0)
    differences = rng.choice(val_bias, (10_000, len(val_bias))).mean(
        axis=1
    ) - rng.choice(train_bias, (10_000, len(train_bias))).mean(axis=1)
    return {
        "train": train,
        "validation": val,
        "validation_minus_train_mean_cd_v_bias": float(
            val_bias.mean() - train_bias.mean()
        ),
        "descriptive_bootstrap_interval95": np.quantile(
            differences, [0.025, 0.975]
        ).tolist(),
        "validation_slice_layers": _attention_summary(partitions["validation"]),
    }


def write_drag_summary(root: Path) -> None:
    _, partitions = read_drag_cases(root)
    summary = summarise_drag(partitions)
    with (root / "summary.json").open("x") as stream:
        stream.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    metrics = {
        "validation_minus_train_mean_cd_v_bias": summary[
            "validation_minus_train_mean_cd_v_bias"
        ]
    }
    for split in ("train", "validation"):
        row = summary[split]
        for key in (
            "cases",
            "mean_no_slip_cd_v_bias",
            "mean_raw_cd_v_bias",
            "mean_wall_clamp_change",
            "positive_bias_cases",
            "largest_ring_1_recovery_residual",
        ):
            metrics[f"{split}_{key}"] = row[key]
        metrics[f"{split}_ring_1_fraction"] = row["fraction_of_mean_no_slip_bias"][
            "ring_1"
        ]
    with (root / "metrics.json").open("x") as stream:
        stream.write(json.dumps(metrics, indent=2, allow_nan=False) + "\n")


def verify_drag_summary(root: Path, partitions: dict[str, list[dict]]) -> dict:
    """Recompute all tables, allowing only floating-point platform round-off."""
    expected = json.loads((root / "summary.json").read_text())
    summary = summarise_drag(partitions)

    def compare(actual, saved):
        if (
            isinstance(actual, dict)
            and isinstance(saved, dict)
            and actual.keys() == saved.keys()
        ):
            for key in actual:
                compare(actual[key], saved[key])
        elif (
            isinstance(actual, list)
            and isinstance(saved, list)
            and len(actual) == len(saved)
        ):
            for value, reference in zip(actual, saved, strict=True):
                compare(value, reference)
        elif isinstance(actual, float) and isinstance(saved, float):
            np.testing.assert_allclose(actual, saved, rtol=1e-12, atol=1e-14)
        elif type(actual) is not type(saved) or actual != saved:
            raise ValueError("retained summary differs from the case records")

    compare(summary, expected)
    return expected
