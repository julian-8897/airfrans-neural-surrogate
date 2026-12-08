"""Five-seed ensemble validation calibration, held-out evaluation and verification."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from airfoil_surrogate.data.original import load_original_mesh
from airfoil_surrogate.data.stage_original import PIN
from airfoil_surrogate.data.staged_original import (
    read_complete_partition,
    verified_mesh_paths,
)
from airfoil_surrogate.drag_ablation import STAGE_DIGESTS, file_sha, sha, write_json
from airfoil_surrogate.ensemble_train import (
    DISTANCE_NORMALISER_SHA256,
    ENSEMBLE_SEEDS,
    SEED0_CHECKPOINT_SHA256,
    load_ensemble_member,
    verify_member_provenance,
)
from airfoil_surrogate.eval.drag_ablation import reference_fields
from airfoil_surrogate.eval.drag_diagnostic import FREEZE_SHA256
from airfoil_surrogate.eval.forces import (
    OriginalForceSimulation,
    coefficient_spearman,
    force_coefficients,
)
from airfoil_surrogate.eval.original import predict_native_fields
from airfoil_surrogate.eval.study_report import _summary_matches
from airfoil_surrogate.eval.transfer import _verified_mesh_paths, frozen_cases
from airfoil_surrogate.train_original import OriginalTrainConfig, full_a100

SCALAR_TARGETS = (
    ("cl", 0, 0),
    ("cd", 1, 0),
    ("cd_pressure", 1, 1),
    ("cd_viscous", 1, 2),
)
SPATIAL_SIGNALS = (
    "wall_pressure_sigma_rms",
    "wall_shear_sigma_rms",
    "velocity_sigma_rms",
)
ALL_SIGNALS = (*(name for name, _, _ in SCALAR_TARGETS), *SPATIAL_SIGNALS)
Z95 = 1.959963984540054
RISK_FRACTIONS = (0.5, 0.8, 0.9, 1.0)


def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) <= 1 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    value = float(spearmanr(x, y).statistic)
    return value if np.isfinite(value) else None


def exact_auroc(positives: np.ndarray, negatives: np.ndarray) -> float:
    """Exact Mann-Whitney AUROC handling ties as 0.5."""
    pos = np.asarray(positives, dtype=np.float64)
    neg = np.asarray(negatives, dtype=np.float64)
    if not len(pos) or not len(neg):
        raise ValueError("AUROC requires non-empty positive and negative groups")
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0)))


def auroc_with_ci(
    positives: np.ndarray,
    negatives: np.ndarray,
    *,
    seed: int = 0,
    draws: int = 10_000,
) -> dict:
    pos = np.asarray(positives, dtype=np.float64)
    neg = np.asarray(negatives, dtype=np.float64)
    point = exact_auroc(pos, neg)
    rng = np.random.default_rng(seed)
    pos_idx = rng.integers(0, len(pos), size=(draws, len(pos)))
    neg_idx = rng.integers(0, len(neg), size=(draws, len(neg)))
    boot = np.empty(draws, dtype=np.float64)
    for i in range(draws):
        boot[i] = exact_auroc(pos[pos_idx[i]], neg[neg_idx[i]])
    return {
        "auroc": point,
        "interval95": np.quantile(boot, [0.025, 0.975]).tolist(),
    }


def _score_single(
    sim: OriginalForceSimulation,
    fields: np.ndarray,
    reference: tuple[np.ndarray, np.ndarray],
) -> tuple[dict, np.ndarray]:
    reference_coeff, reference_shear = reference
    clamped = fields.copy()
    clamped[sim.surface, :2] = 0
    sim.set_fields(clamped)
    coefficients = force_coefficients(sim)
    shear = sim.wallshearstress()[sim.surface]
    velocity_mse = np.square(
        fields[~sim.surface, :2] - sim.features.y[~sim.surface, :2]
    ).mean()
    wall_shear = np.sqrt(np.square(shear - reference_shear).mean(axis=0))
    return (
        {
            "coefficients": coefficients.tolist(),
            "wall_shear_components": wall_shear.tolist(),
            "cd_viscous_mae": float(abs(coefficients[1, 2] - reference_coeff[1, 2])),
            "cl_mae": float(abs(coefficients[0, 0] - reference_coeff[0, 0])),
            "wall_shear_rmse": float(wall_shear.mean()),
            "velocity_mse": float(velocity_mse),
        },
        shear,
    )


def score_ensemble_case(
    sim: OriginalForceSimulation,
    member_fields: np.ndarray,
    reference: tuple[np.ndarray, np.ndarray],
) -> dict:
    """Score M member predictions and their ensemble mean/spread on one mesh."""
    fields = np.asarray(member_fields, dtype=np.float64)
    if (
        fields.ndim != 3
        or fields.shape[0] < 2
        or fields.shape[1:] != (len(sim.position), 4)
    ):
        raise ValueError("expected member predictions of shape (M >= 2, N, 4)")
    if not np.isfinite(fields).all():
        raise ValueError("non-finite member prediction")

    members = []
    member_shears = []
    for member in fields:
        scored, shear = _score_single(sim, member, reference)
        members.append(scored)
        member_shears.append(shear)

    mean_fields = fields.mean(axis=0)
    std_fields = fields.std(axis=0, ddof=1)
    ensemble, _ = _score_single(sim, mean_fields, reference)

    coeffs = np.asarray([m["coefficients"] for m in members], dtype=np.float64)
    mean_coeffs = coeffs.mean(axis=0)
    if not np.allclose(ensemble["coefficients"], mean_coeffs, atol=1e-9, rtol=1e-9):
        raise ValueError("linear force-mean invariant violated")
    std_coeffs = coeffs.std(axis=0, ddof=1)

    shears = np.asarray(member_shears, dtype=np.float64)
    shear_std = shears.std(axis=0, ddof=1)
    reference_coeff = np.asarray(reference[0], dtype=np.float64)
    ensemble_coeff = np.asarray(ensemble["coefficients"], dtype=np.float64)

    error = {
        name: float(ensemble_coeff[i, j] - reference_coeff[i, j])
        for name, i, j in SCALAR_TARGETS
    }
    uncertainty = {name: float(std_coeffs[i, j]) for name, i, j in SCALAR_TARGETS} | {
        "wall_pressure_sigma_rms": float(
            np.sqrt(np.mean(np.square(std_fields[sim.surface, 2])))
        ),
        "wall_shear_sigma_rms": float(np.sqrt(np.mean(np.square(shear_std)))),
        "velocity_sigma_rms": float(
            np.sqrt(np.mean(np.square(std_fields[~sim.surface, :2])))
        ),
    }
    return {
        "members": members,
        "ensemble": ensemble | {"error": error},
        "uncertainty": uncertainty,
    }


def fit_calibration(rows: list[dict]) -> dict:
    """Fit validation-only z-score calibration scales and P90/P95 thresholds."""
    if len(rows) < 2:
        raise ValueError("calibration requires at least two validation cases")
    scalars = {}
    for name, _, _ in SCALAR_TARGETS:
        err = np.asarray(
            [row["ensemble"]["error"][name] for row in rows], dtype=np.float64
        )
        sigma = np.asarray([row["uncertainty"][name] for row in rows], dtype=np.float64)
        if np.any(sigma <= 0):
            raise ValueError(f"non-positive ensemble std for {name} on validation")
        rms_z = float(np.sqrt(np.mean(np.square(err / sigma))))
        scalars[name] = {
            "scale": rms_z,
            "p90": float(np.quantile(sigma, 0.90)),
            "p95": float(np.quantile(sigma, 0.95)),
            "validation_mean_sigma": float(sigma.mean()),
        }
    spatial = {}
    for name in SPATIAL_SIGNALS:
        sigma = np.asarray([row["uncertainty"][name] for row in rows], dtype=np.float64)
        spatial[name] = {
            "p90": float(np.quantile(sigma, 0.90)),
            "p95": float(np.quantile(sigma, 0.95)),
            "validation_mean_sigma": float(sigma.mean()),
        }
    return {"validation_cases": len(rows), "scalars": scalars, "spatial": spatial}


def _score_member_list(rows: list[dict], extractor) -> dict:
    ref = np.asarray([row["reference_coefficients"] for row in rows], dtype=np.float64)
    entries = [extractor(row) for row in rows]
    pred = np.asarray([entry["coefficients"] for entry in entries], dtype=np.float64)
    err = pred - ref
    rank = coefficient_spearman(pred[:, :, 0], ref[:, :, 0])
    return {
        "cl_mae": float(np.abs(err[:, 0, 0]).mean()),
        "cd_mae": float(np.abs(err[:, 1, 0]).mean()),
        "cd_pressure_mae": float(np.abs(err[:, 1, 1]).mean()),
        "cd_viscous_mae": float(np.abs(err[:, 1, 2]).mean()),
        "mean_cd_viscous_bias": float(err[:, 1, 2].mean()),
        "wall_shear_rmse": float(
            np.mean([entry["wall_shear_rmse"] for entry in entries])
        ),
        "velocity_mse": float(np.mean([entry["velocity_mse"] for entry in entries])),
        "cl_spearman": rank[0],
        "cd_spearman": rank[1],
    }


def _calibration_summary(rows: list[dict], calibration: dict) -> dict:
    result = {}
    for name, _, _ in SCALAR_TARGETS:
        err = np.asarray(
            [row["ensemble"]["error"][name] for row in rows], dtype=np.float64
        )
        abs_err = np.abs(err)
        sigma = np.asarray([row["uncertainty"][name] for row in rows], dtype=np.float64)
        cal = calibration["scalars"][name]
        scale = cal["scale"]
        sigma_cal = sigma * scale

        order = sorted(
            range(len(rows)), key=lambda i: (float(sigma[i]), rows[i]["case"])
        )
        risk_coverage = {}
        for frac in RISK_FRACTIONS:
            keep = max(1, int(np.ceil(frac * len(rows))))
            risk_coverage[f"{int(round(frac * 100))}pct"] = float(
                abs_err[order[:keep]].mean()
            )

        thresholds = {}
        for label in ("p90", "p95"):
            flagged = sigma > cal[label]
            accepted = ~flagged
            thresholds[label] = {
                "threshold": cal[label],
                "flagged_fraction": float(flagged.mean()),
                "accepted_mae": float(abs_err[accepted].mean())
                if accepted.any()
                else None,
                "flagged_mae": float(abs_err[flagged].mean())
                if flagged.any()
                else None,
            }

        rms_raw = (
            float(np.sqrt(np.mean(np.square(err / sigma))))
            if np.all(sigma > 0)
            else None
        )
        rms_cal = (
            float(np.sqrt(np.mean(np.square(err / sigma_cal))))
            if np.all(sigma_cal > 0)
            else None
        )
        result[name] = {
            "mean_sigma": float(sigma.mean()),
            "error_sigma_spearman": _spearman(abs_err, sigma),
            "rms_z_raw": rms_raw,
            "rms_z_calibrated": rms_cal,
            "coverage_68_raw": float(np.mean(abs_err <= sigma)),
            "coverage_95_raw": float(np.mean(abs_err <= Z95 * sigma)),
            "coverage_68_calibrated": float(np.mean(abs_err <= sigma_cal)),
            "coverage_95_calibrated": float(np.mean(abs_err <= Z95 * sigma_cal)),
            "risk_coverage": risk_coverage,
            "thresholds": thresholds,
        }
    return result


def summarise_cohort(rows: list[dict], calibration: dict) -> dict:
    n_members = len(rows[0]["members"])
    per_seed = [
        _score_member_list(rows, lambda row, idx=idx: row["members"][idx])
        for idx in range(n_members)
    ]
    metric_keys = tuple(per_seed[0].keys())
    seed_mean = {}
    seed_std = {}
    for key in metric_keys:
        values = [entry[key] for entry in per_seed if entry[key] is not None]
        seed_mean[key] = float(np.mean(values)) if values else None
        seed_std[key] = float(np.std(values, ddof=1)) if len(values) > 1 else None

    ensemble_metrics = _score_member_list(rows, lambda row: row["ensemble"])
    ref = np.asarray([row["reference_coefficients"] for row in rows], dtype=np.float64)
    paired_vs_seed0 = {}
    rng = np.random.default_rng(0)
    n = len(rows)
    for key, i, j in (
        ("cl_mae", 0, 0),
        ("cd_mae", 1, 0),
        ("cd_viscous_mae", 1, 2),
    ):
        ens = np.abs(
            np.asarray([row["ensemble"]["coefficients"][i][j] for row in rows])
            - ref[:, i, j]
        )
        s0 = np.abs(
            np.asarray([row["members"][0]["coefficients"][i][j] for row in rows])
            - ref[:, i, j]
        )
        delta = ens - s0
        means = rng.choice(delta, (10_000, n)).mean(axis=1)
        paired_vs_seed0[key] = {
            "mean": float(delta.mean()),
            "interval95": np.quantile(means, [0.025, 0.975]).tolist(),
        }

    return {
        "cases": n,
        "per_seed": per_seed,
        "seed_mean": seed_mean,
        "seed_std": seed_std,
        "ensemble": ensemble_metrics,
        "paired_ensemble_minus_seed0": paired_vs_seed0,
        "calibration": _calibration_summary(rows, calibration),
    }


def summarise_ood(
    uiuc_rows: list[dict], naca_rows: list[dict], calibration: dict
) -> dict:
    """Measure UIUC-vs-NACA separation using ensemble uncertainty signals."""
    result = {}
    for name in ALL_SIGNALS:
        uiuc = np.asarray(
            [row["uncertainty"][name] for row in uiuc_rows], dtype=np.float64
        )
        naca = np.asarray(
            [row["uncertainty"][name] for row in naca_rows], dtype=np.float64
        )
        cal = (
            calibration["scalars"][name]
            if name in calibration["scalars"]
            else calibration["spatial"][name]
        )
        result[name] = auroc_with_ci(uiuc, naca) | {
            "uiuc_mean": float(uiuc.mean()),
            "naca_mean": float(naca.mean()),
            "mean_ratio": float(uiuc.mean() / naca.mean()) if naca.mean() > 0 else None,
            "p90_threshold": cal["p90"],
            "p90_uiuc_flagged": float(np.mean(uiuc > cal["p90"])),
            "p90_naca_flagged": float(np.mean(naca > cal["p90"])),
            "p95_threshold": cal["p95"],
            "p95_uiuc_flagged": float(np.mean(uiuc > cal["p95"])),
            "p95_naca_flagged": float(np.mean(naca > cal["p95"])),
        }
    return result


def summarise_heldout(rows: list[dict], calibration: dict) -> dict:
    groups = Counter(row["group"] for row in rows)
    if set(groups) != {"official", "uiuc", "naca"}:
        raise ValueError(f"unexpected held-out groups: {dict(groups)}")
    cohorts = {
        group: summarise_cohort(
            [row for row in rows if row["group"] == group], calibration
        )
        for group in ("official", "naca", "uiuc")
    }
    ood = summarise_ood(
        [row for row in rows if row["group"] == "uiuc"],
        [row for row in rows if row["group"] == "naca"],
        calibration,
    )
    return {"cohorts": cohorts, "ood": ood}


def flatten_validation_metrics(summary: dict, calibration: dict) -> dict:
    ens = summary["ensemble"]
    metrics = {
        "validation_cases": summary["cases"],
        **{f"val_ensemble_{k}": v for k, v in ens.items() if v is not None},
        **{
            f"val_seed_mean_{k}": v
            for k, v in summary["seed_mean"].items()
            if v is not None
        },
        **{
            f"val_seed_std_{k}": v
            for k, v in summary["seed_std"].items()
            if v is not None
        },
    }
    for name, _, _ in SCALAR_TARGETS:
        metrics[f"val_cal_scale_{name}"] = calibration["scalars"][name]["scale"]
        cal_stat = summary["calibration"][name]
        if cal_stat["error_sigma_spearman"] is not None:
            metrics[f"val_err_sigma_spearman_{name}"] = cal_stat["error_sigma_spearman"]
        metrics[f"val_cov95_raw_{name}"] = cal_stat["coverage_95_raw"]
        metrics[f"val_cov95_cal_{name}"] = cal_stat["coverage_95_calibrated"]
    return metrics


def flatten_heldout_metrics(summary: dict) -> dict:
    metrics = {}
    for group, record in summary["cohorts"].items():
        for k, v in record["ensemble"].items():
            if v is not None:
                metrics[f"{group}_ensemble_{k}"] = v
        for k, v in record["seed_mean"].items():
            if v is not None:
                metrics[f"{group}_seed_mean_{k}"] = v
        for k, v in record["seed_std"].items():
            if v is not None:
                metrics[f"{group}_seed_std_{k}"] = v
        for name, _, _ in SCALAR_TARGETS:
            cal = record["calibration"][name]
            if cal["error_sigma_spearman"] is not None:
                metrics[f"{group}_err_sigma_spearman_{name}"] = cal[
                    "error_sigma_spearman"
                ]
            metrics[f"{group}_cov95_raw_{name}"] = cal["coverage_95_raw"]
            metrics[f"{group}_cov95_cal_{name}"] = cal["coverage_95_calibrated"]
    for name, ood in summary["ood"].items():
        metrics[f"ood_auroc_{name}"] = ood["auroc"]
    return metrics


def _parse_members(items: list[str]) -> dict[int, Path]:
    members = {}
    for item in items:
        seed_raw, sep, path_raw = item.partition("=")
        if not sep or not seed_raw.isdecimal():
            raise ValueError(f"expected SEED=PATH, got {item!r}")
        seed = int(seed_raw)
        if seed in members:
            raise ValueError(f"duplicate seed {seed}")
        members[seed] = Path(path_raw)
    if tuple(sorted(members)) != ENSEMBLE_SEEDS:
        raise ValueError(f"expected seeds {ENSEMBLE_SEEDS}, got {sorted(members)}")
    return {seed: members[seed] for seed in ENSEMBLE_SEEDS}


def _predict_members(
    models: list, norm, sim: OriginalForceSimulation, device: torch.device
) -> np.ndarray:
    return np.stack(
        [predict_native_fields(model, sim.features, norm, device) for model in models],
        axis=0,
    )


def run_validation(
    member_dirs: dict[int, Path],
    validation_stage: Path,
    out: Path,
    *,
    device: torch.device | None = None,
    pin: dict | None = None,
    config_factory=None,
    expected_stage_digests: dict[str, str] | None = STAGE_DIGESTS,
    expected_normaliser_sha256: str | None = DISTANCE_NORMALISER_SHA256,
    expected_seed0_sha256: str | None = SEED0_CHECKPOINT_SHA256,
) -> dict:
    """Evaluate all 5 members on the 80 validation meshes and seal calibration."""
    if out.exists():
        raise FileExistsError(out)
    target_device = device if device is not None else full_a100()
    loaded_models = []
    identities = []
    shared_norm = None
    for seed in ENSEMBLE_SEEDS:
        cfg = config_factory(seed) if config_factory else OriginalTrainConfig(seed=seed)
        model, norm, identity = load_ensemble_member(
            member_dirs[seed],
            seed,
            target_device,
            config=cfg,
            expected_stage_digests=expected_stage_digests,
            expected_normaliser_sha256=expected_normaliser_sha256,
            expected_seed0_sha256=expected_seed0_sha256,
        )
        if shared_norm is None:
            shared_norm = norm
        elif identity["normaliser_sha256"] != identities[0]["normaliser_sha256"]:
            raise ValueError("ensemble members must share the exact same normaliser")
        loaded_models.append(model)
        identities.append(identity)

    pin_data = pin if pin is not None else json.loads(PIN.read_text())
    val_rows, val_stage_sha = read_complete_partition(
        validation_stage, "validation", pin_data
    )
    if expected_stage_digests is not None and (
        val_stage_sha != expected_stage_digests["validation_stage_sha256"]
    ):
        raise ValueError("unexpected validation stage digest")

    out.mkdir(parents=True, exist_ok=False)
    rows = []
    with (out / "cases.jsonl").open("x") as log:
        for case in val_rows:
            speed, angle = map(float, case["id"].split("_")[2:4])
            mesh = load_original_mesh(*verified_mesh_paths(validation_stage, case))
            sim = OriginalForceSimulation(mesh, speed, np.deg2rad(angle))
            ref = reference_fields(sim)
            member_fields = _predict_members(
                loaded_models, shared_norm, sim, target_device
            )
            scored = score_ensemble_case(sim, member_fields, ref)
            row = {
                "group": "validation",
                "case": case["id"],
                "reference_coefficients": ref[0].tolist(),
                **scored,
            }
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            rows.append(row)

    calibration = fit_calibration(rows)
    write_json(out / "calibration.json", calibration)
    summary = summarise_cohort(rows, calibration)
    write_json(out / "summary.json", summary)
    freeze = {
        "validation_stage_sha256": val_stage_sha,
        "normaliser_sha256": identities[0]["normaliser_sha256"],
        "members": identities,
        "cases_sha256": file_sha(out / "cases.jsonl"),
        "calibration_sha256": file_sha(out / "calibration.json"),
        "summary_sha256": file_sha(out / "summary.json"),
    }
    write_json(out / "freeze.json", freeze)
    write_json(out / "metrics.json", flatten_validation_metrics(summary, calibration))
    return freeze


def _verified_validation_freeze(
    validation_dir: Path,
    *,
    config_factory=None,
    expected_stage_digests: dict[str, str] | None = STAGE_DIGESTS,
    expected_normaliser_sha256: str | None = DISTANCE_NORMALISER_SHA256,
    expected_seed0_sha256: str | None = SEED0_CHECKPOINT_SHA256,
) -> tuple[dict, dict]:
    freeze = json.loads((validation_dir / "freeze.json").read_text())
    for key, filename in (
        ("cases_sha256", "cases.jsonl"),
        ("calibration_sha256", "calibration.json"),
        ("summary_sha256", "summary.json"),
    ):
        if file_sha(validation_dir / filename) != freeze[key]:
            raise ValueError(f"validation artefact modified after freeze: {filename}")
    if (
        expected_stage_digests is not None
        and freeze["validation_stage_sha256"]
        != expected_stage_digests["validation_stage_sha256"]
    ):
        raise ValueError("unexpected validation stage in freeze")
    if (
        expected_normaliser_sha256 is not None
        and freeze["normaliser_sha256"] != expected_normaliser_sha256
    ):
        raise ValueError("unexpected normaliser digest in freeze")
    if [m["seed"] for m in freeze["members"]] != list(ENSEMBLE_SEEDS):
        raise ValueError("freeze must contain all five ensemble seeds in order")

    for member in freeze["members"]:
        cfg = (
            config_factory(member["seed"])
            if config_factory
            else OriginalTrainConfig(seed=member["seed"])
        )
        verified = verify_member_provenance(
            Path(member["root"]),
            member["seed"],
            config=cfg,
            expected_stage_digests=expected_stage_digests,
            expected_normaliser_sha256=expected_normaliser_sha256,
            expected_seed0_sha256=expected_seed0_sha256,
        )
        if verified != member:
            raise ValueError(f"frozen member changed for seed {member['seed']}")

    val_rows = [
        json.loads(line)
        for line in (validation_dir / "cases.jsonl").read_text().splitlines()
    ]
    calibration = fit_calibration(val_rows)
    _summary_matches(validation_dir / "calibration.json", calibration)
    _summary_matches(
        validation_dir / "summary.json", summarise_cohort(val_rows, calibration)
    )
    return freeze, calibration


def _heldout_stream(
    test_stage: Path,
    cohort_path: Path,
    *,
    pin: dict | None = None,
    frozen_test_sha256: str | None = FREEZE_SHA256,
):
    pin_data = pin if pin is not None else json.loads(PIN.read_text())
    official, test_stage_sha = read_complete_partition(
        test_stage, "test", pin_data, frozen_sha256=frozen_test_sha256
    )
    cohort_bytes = cohort_path.read_bytes()
    matched = frozen_cases(json.loads(cohort_bytes), pin_data)

    def stream():
        for case in official:
            speed, angle = map(float, case["id"].split("_")[2:4])
            yield (
                "official",
                case["id"],
                case["files"],
                verified_mesh_paths(test_stage, case),
                speed,
                angle,
            )
        for case in matched:
            yield (
                case["group"],
                case["id"],
                case["native"],
                _verified_mesh_paths(case),
                case["inlet_velocity"],
                case["aoa_deg"],
            )

    return stream(), {
        "test_stage_sha256": test_stage_sha,
        "cohort_sha256": sha(cohort_bytes),
    }


def run_heldout(
    validation_dir: Path,
    test_stage: Path,
    cohort_path: Path,
    out: Path,
    *,
    device: torch.device | None = None,
    pin: dict | None = None,
    frozen_test_sha256: str | None = FREEZE_SHA256,
    config_factory=None,
    expected_stage_digests: dict[str, str] | None = STAGE_DIGESTS,
    expected_normaliser_sha256: str | None = DISTANCE_NORMALISER_SHA256,
    expected_seed0_sha256: str | None = SEED0_CHECKPOINT_SHA256,
) -> dict:
    """Run one frozen five-seed held-out evaluation across 200 official + 60 matched."""
    if out.exists():
        raise FileExistsError(out)
    val_freeze, calibration = _verified_validation_freeze(
        validation_dir,
        config_factory=config_factory,
        expected_stage_digests=expected_stage_digests,
        expected_normaliser_sha256=expected_normaliser_sha256,
        expected_seed0_sha256=expected_seed0_sha256,
    )
    target_device = device if device is not None else full_a100()
    models = []
    shared_norm = None
    for member in val_freeze["members"]:
        cfg = (
            config_factory(member["seed"])
            if config_factory
            else OriginalTrainConfig(seed=member["seed"])
        )
        model, norm, _ = load_ensemble_member(
            Path(member["root"]),
            member["seed"],
            target_device,
            config=cfg,
            expected_stage_digests=expected_stage_digests,
            expected_normaliser_sha256=expected_normaliser_sha256,
            expected_seed0_sha256=expected_seed0_sha256,
            expected_identity=member,
        )
        shared_norm = norm if shared_norm is None else shared_norm
        models.append(model)

    stream, digests = _heldout_stream(
        test_stage, cohort_path, pin=pin, frozen_test_sha256=frozen_test_sha256
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "predictions").mkdir()
    freeze = {
        "validation_freeze_sha256": file_sha(validation_dir / "freeze.json"),
        "calibration_sha256": val_freeze["calibration_sha256"],
        "members": val_freeze["members"],
        **digests,
    }
    write_json(out / "freeze.json", freeze)

    rows = []
    with (out / "cases.jsonl").open("x") as log:
        for group, case_id, mesh_files, paths, speed, angle in stream:
            mesh = load_original_mesh(*paths)
            sim = OriginalForceSimulation(mesh, speed, np.deg2rad(angle))
            ref = reference_fields(sim)
            member_fields = _predict_members(models, shared_norm, sim, target_device)
            prediction_path = out / "predictions" / f"{group}-{case_id}.npz"
            with prediction_path.open("xb") as stream_out:
                np.savez(stream_out, fields=member_fields)
            scored = score_ensemble_case(sim, member_fields, ref)
            row = {
                "group": group,
                "case": case_id,
                "mesh_files": mesh_files,
                "reference_coefficients": ref[0].tolist(),
                "prediction_sha256": file_sha(prediction_path),
                **scored,
            }
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            rows.append(row)

    summary = summarise_heldout(rows, calibration)
    write_json(out / "summary.json", summary)
    write_json(out / "metrics.json", flatten_heldout_metrics(summary))
    return summary


def run_verify(
    validation_dir: Path,
    test_stage: Path,
    cohort_path: Path,
    heldout_dir: Path,
    out: Path,
    *,
    pin: dict | None = None,
    frozen_test_sha256: str | None = FREEZE_SHA256,
    config_factory=None,
    expected_stage_digests: dict[str, str] | None = STAGE_DIGESTS,
    expected_normaliser_sha256: str | None = DISTANCE_NORMALISER_SHA256,
    expected_seed0_sha256: str | None = SEED0_CHECKPOINT_SHA256,
) -> dict:
    """CPU-only independent verification of all retained held-out predictions."""
    if out.exists():
        raise FileExistsError(out)
    val_freeze, calibration = _verified_validation_freeze(
        validation_dir,
        config_factory=config_factory,
        expected_stage_digests=expected_stage_digests,
        expected_normaliser_sha256=expected_normaliser_sha256,
        expected_seed0_sha256=expected_seed0_sha256,
    )
    stream, digests = _heldout_stream(
        test_stage, cohort_path, pin=pin, frozen_test_sha256=frozen_test_sha256
    )
    expected_freeze = {
        "validation_freeze_sha256": file_sha(validation_dir / "freeze.json"),
        "calibration_sha256": val_freeze["calibration_sha256"],
        "members": val_freeze["members"],
        **digests,
    }
    if json.loads((heldout_dir / "freeze.json").read_text()) != expected_freeze:
        raise ValueError("held-out freeze disagrees with validation freeze or cohorts")

    case_log = heldout_dir / "cases.jsonl"
    rows = [json.loads(line) for line in case_log.read_text().splitlines()]
    for row, (group, case_id, mesh_files, paths, speed, angle) in zip(
        rows, stream, strict=True
    ):
        if (row["group"], row["case"], row["mesh_files"]) != (
            group,
            case_id,
            mesh_files,
        ):
            raise ValueError(f"mesh identity mismatch for {case_id}")
        prediction_path = heldout_dir / "predictions" / f"{group}-{case_id}.npz"
        if file_sha(prediction_path) != row["prediction_sha256"]:
            raise ValueError(f"prediction digest mismatch for {case_id}")
        sim = OriginalForceSimulation(
            load_original_mesh(*paths), speed, np.deg2rad(angle)
        )
        ref = reference_fields(sim)
        np.testing.assert_array_equal(ref[0], row["reference_coefficients"])
        with np.load(prediction_path, allow_pickle=False) as data:
            recomputed = score_ensemble_case(sim, data["fields"], ref)
        for key in ("members", "ensemble", "uncertainty"):
            if recomputed[key] != row[key]:
                raise ValueError(f"recomputed {key} differs for {case_id}")

    summary = summarise_heldout(rows, calibration)
    _summary_matches(heldout_dir / "summary.json", summary)
    out.mkdir(parents=True, exist_ok=False)
    verification = {
        "validation_freeze_sha256": expected_freeze["validation_freeze_sha256"],
        "heldout_freeze_sha256": file_sha(heldout_dir / "freeze.json"),
        "cases_sha256": file_sha(case_log),
        "summary_sha256": file_sha(heldout_dir / "summary.json"),
        "verified_cases": len(rows),
        "verified_members": len(ENSEMBLE_SEEDS),
    }
    write_json(out / "verification.json", verification)
    write_json(out / "metrics.json", flatten_heldout_metrics(summary))
    return verification


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate")
    p_val.add_argument("validation_stage", type=Path)
    p_val.add_argument("--member", action="append", required=True, metavar="SEED=PATH")
    p_val.add_argument("--out", type=Path, required=True)

    p_held = sub.add_parser("heldout")
    p_held.add_argument("validation_dir", type=Path)
    p_held.add_argument("test_stage", type=Path)
    p_held.add_argument("cohort", type=Path)
    p_held.add_argument("--out", type=Path, required=True)

    p_ver = sub.add_parser("verify")
    p_ver.add_argument("validation_dir", type=Path)
    p_ver.add_argument("test_stage", type=Path)
    p_ver.add_argument("cohort", type=Path)
    p_ver.add_argument("heldout_dir", type=Path)
    p_ver.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    if args.command == "validate":
        run_validation(_parse_members(args.member), args.validation_stage, args.out)
    elif args.command == "heldout":
        run_heldout(args.validation_dir, args.test_stage, args.cohort, args.out)
    else:
        run_verify(
            args.validation_dir,
            args.test_stage,
            args.cohort,
            args.heldout_dir,
            args.out,
        )


if __name__ == "__main__":
    main()
