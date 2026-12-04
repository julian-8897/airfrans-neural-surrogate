"""Score fixed-epoch drag ablations and seal the validation decision."""

import argparse
import hashlib
import io
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from airfoil_surrogate.data.features import Normaliser
from airfoil_surrogate.data.stage_original import PIN
from airfoil_surrogate.data.staged_original import read_complete_partition
from airfoil_surrogate.drag_ablation import (
    ARMS,
    EXPORT_EPOCH,
    NORMALISER_SHA256,
    STAGE_DIGESTS,
    sha,
    staged_mesh,
    write_json,
)
from airfoil_surrogate.eval.drag_diagnostic import CHECKPOINT_SHA256, FREEZE_SHA256
from airfoil_surrogate.eval.drag_summary import read_drag_cases
from airfoil_surrogate.eval.forces import OriginalForceSimulation, force_coefficients
from airfoil_surrogate.eval.original import (
    frozen_inputs,
    load_frozen_model,
    predict_native_fields,
)
from airfoil_surrogate.models.transolver import Transolver, TransolverConfig
from airfoil_surrogate.train_original import OriginalTrainConfig, full_a100

DIAGNOSTIC_CASES_SHA256 = (
    "450891e83cfa82a6ae7c8b4969acf71dfc3fcdc787abea36c94b67196496f289"
)
METRICS = ("cd_viscous_mae", "wall_shear_rmse", "cl_mae", "velocity_mse")


def load_baseline(training, baselines, freeze_path, device):
    raw = freeze_path.read_bytes()
    if sha(raw) != FREEZE_SHA256:
        raise ValueError("expected the original benchmark freeze")
    freeze = json.loads(raw)
    if freeze["sha256"]["model.pt"] != CHECKPOINT_SHA256:
        raise ValueError("expected the original epoch-390 checkpoint")
    return load_frozen_model(frozen_inputs(training, baselines, freeze), device)


def load_arm(root, arm, device, identity=None):
    fixed = json.loads((root / "fixed-epoch.json").read_text())
    meta = json.loads((root / "run.json").read_text())
    weights = (root / "fixed-epoch.pt").read_bytes()
    norm_bytes = (root / "normaliser.json").read_bytes()
    metrics = (root / "metrics.jsonl").read_bytes()
    config = OriginalTrainConfig()
    if (
        fixed
        != {
            "arm": arm,
            "epoch": EXPORT_EPOCH,
            "checkpoint_sha256": sha(weights),
            "normaliser_sha256": sha(norm_bytes),
            "metrics_sha256": sha(metrics),
        }
        or meta["export_epoch"] != EXPORT_EPOCH
        or meta["normaliser_sha256"] != fixed["normaliser_sha256"]
        or meta["inputs"]["arm"] != arm
        or meta["config"] != json.loads(json.dumps(asdict(config)))
        or any(meta["inputs"][key] != digest for key, digest in STAGE_DIGESTS.items())
        or (identity is not None and identity != fixed)
    ):
        raise ValueError(f"unexpected training provenance for {arm}")
    rows = [json.loads(line) for line in metrics.splitlines()]
    if [row["epoch"] for row in rows] != list(range(1, config.epochs + 1)):
        raise ValueError(f"incomplete training metrics for {arm}")
    expected_validation_epochs = list(range(10, 391, 10)) + [398]
    if [
        row["epoch"] for row in rows if "validation_score" in row
    ] != expected_validation_epochs:
        raise ValueError(f"incomplete scheduled validation for {arm}")
    if arm == "tangential" and (
        sha(norm_bytes) != NORMALISER_SHA256
        or any(row.get("sampled_ring_1_nodes", 0) <= 0 for row in rows)
    ):
        raise ValueError("incomplete first-ring training evidence")
    norm = Normaliser.from_dict(json.loads(norm_bytes))
    if (norm.sdf_d0 is not None) != (arm == "distance"):
        raise ValueError("unexpected wall-distance transform for arm")
    checkpoint = torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True)
    if checkpoint["config"] != asdict(config.model):
        raise ValueError("unexpected fixed-epoch architecture")
    model = Transolver(TransolverConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model"])
    return (model.to(device).eval(), norm), fixed


def reference_fields(sim):
    return force_coefficients(sim, reference=True), sim.wallshearstress(reference=True)[
        sim.surface
    ]


def score_fields(sim, fields, reference):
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
    return {
        "coefficients": coefficients.tolist(),
        "wall_shear_components": wall_shear.tolist(),
        "cd_viscous_mae": float(abs(coefficients[1, 2] - reference_coeff[1, 2])),
        "cl_mae": float(abs(coefficients[0, 0] - reference_coeff[0, 0])),
        "wall_shear_rmse": float(wall_shear.mean()),
        "velocity_mse": float(velocity_mse),
    }


def diagnostic_score(row):
    drag = row["cd_viscous"]
    reference = np.asarray(drag["reference_coefficients"])
    fixed = drag["counterfactuals"]["no_slip"]
    coefficients = np.asarray(fixed["coefficients"])
    bands = [
        band for name, band in row["rings"].items() if name != "wall" and band["count"]
    ]
    counts = [band["count"] for band in bands]
    means = [np.square(band["rmse"][:2]).mean() for band in bands]
    return {
        "coefficients": fixed["coefficients"],
        "wall_shear_components": fixed["wall_shear_rmse"],
        "cd_viscous_mae": float(abs(coefficients[1, 2] - reference[1, 2])),
        "wall_shear_rmse": float(np.mean(fixed["wall_shear_rmse"])),
        "cl_mae": float(abs(coefficients[0, 0] - reference[0, 0])),
        "velocity_mse": float(np.average(means, weights=counts)),
    }


def selection(rows):
    totals = {
        name: {key: float(np.mean([row[name][key] for row in rows])) for key in METRICS}
        for name in ("baseline", *ARMS)
    }
    base = totals["baseline"]
    gates = {
        "cd_viscous_mae": base["cd_viscous_mae"] * 0.8,
        "wall_shear_rmse": base["wall_shear_rmse"],
        "cl_mae": base["cl_mae"] * 1.1,
        "velocity_mse": base["velocity_mse"] * 1.1,
    }
    checks = {
        name: {
            key: totals[name][key] < threshold
            if key == "wall_shear_rmse"
            else totals[name][key] <= threshold
            for key, threshold in gates.items()
        }
        for name in ARMS
    }
    qualified = [name for name in ARMS if all(checks[name].values())]
    winner = None
    if qualified:
        best = min(totals[name]["cd_viscous_mae"] for name in qualified)
        tied = [
            name for name in qualified if totals[name]["cd_viscous_mae"] - best <= 1e-6
        ]
        winner = min(tied, key=lambda name: (totals[name]["cl_mae"], ARMS.index(name)))
    paired = {}
    for field in ("reynolds", "aoa_deg", "first_ring_spacing"):
        ordered = sorted(rows, key=lambda row: (row[field], row["case"]))
        paired[field] = [
            {
                "cases": len(band),
                "range": [band[0][field], band[-1][field]],
                **{
                    name: {
                        key: float(
                            np.mean(
                                [row[name][key] - row["baseline"][key] for row in band]
                            )
                        )
                        for key in METRICS
                    }
                    for name in ARMS
                },
            }
            for band in np.array_split(ordered, min(3, len(rows)))
        ]
    return {
        "means": totals,
        "thresholds": gates,
        "checks": checks,
        "winner": winner,
        "paired_slices": paired,
    }


def validate(args, device):
    diagnostic = args.diagnostic
    if (
        hashlib.sha256((diagnostic / "cases.jsonl").read_bytes()).hexdigest()
        != DIAGNOSTIC_CASES_SHA256
    ):
        raise ValueError("expected the verified Phase 1 case records")
    _, records = read_drag_cases(diagnostic)
    stage = args.validation
    rows, digest = read_complete_partition(
        stage, "validation", json.loads(PIN.read_text())
    )
    if digest != STAGE_DIGESTS["validation_stage_sha256"]:
        raise ValueError("unexpected validation stage")
    references = records["validation"]
    if [row["id"] for row in rows] != [row["case"] for row in references]:
        raise ValueError("Phase 1 and Phase 2 validation IDs differ")
    models = {
        "baseline": load_baseline(args.baseline, args.baselines, args.freeze, device)
    }
    arms = {name: getattr(args, name).resolve() for name in ARMS}
    identities = {}
    for name in ARMS:
        models[name], identities[name] = load_arm(arms[name], name, device)
    args.out.mkdir(parents=True, exist_ok=False)
    findings = []
    with (args.out / "cases.jsonl").open("x") as log:
        for staged, prior in zip(rows, references, strict=True):
            mesh = staged_mesh(stage, staged)
            speed, angle = map(float, staged["id"].split("_")[2:4])
            sim = OriginalForceSimulation(mesh, speed, np.deg2rad(angle))
            ref = reference_fields(sim)
            baseline = diagnostic_score(prior)
            scores = {
                name: score_fields(
                    sim, predict_native_fields(model, sim.features, norm, device), ref
                )
                for name, (model, norm) in models.items()
            }
            # The accepted thresholds are tied to the earlier unrounded records.
            np.testing.assert_allclose(
                [scores["baseline"][key] for key in METRICS],
                [baseline[key] for key in METRICS],
                rtol=1e-5,
                atol=1e-7,
            )
            row = {
                key: prior[key]
                for key in ("case", "reynolds", "aoa_deg", "first_ring_spacing")
            } | {
                "mesh_files": staged["files"],
                "reference_coefficients": ref[0].tolist(),
                "baseline_rescored": scores["baseline"],
                "baseline": baseline,
                **{name: scores[name] for name in ARMS},
                "paired_error_differences": {
                    name: {key: scores[name][key] - baseline[key] for key in METRICS}
                    for name in ARMS
                },
            }
            findings.append(row)
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
    decision = selection(findings)
    seal = {
        "phase1_cases_sha256": DIAGNOSTIC_CASES_SHA256,
        "validation_stage_sha256": digest,
        "validation_cases_sha256": sha((args.out / "cases.jsonl").read_bytes()),
        "case_count": len(findings),
        "arms": {name: {"root": str(arms[name]), **identities[name]} for name in ARMS},
        **decision,
    }
    write_json(args.out / "decision.json", seal)
    write_json(
        args.out / "metrics.json",
        {"winner": decision["winner"], "validation_cases": len(findings)}
        | {
            f"{name}_{key}": value
            for name, values in decision["means"].items()
            for key, value in values.items()
        },
    )
    return seal


def verified_decision(root):
    seal = json.loads((root / "decision.json").read_text())
    raw = (root / "cases.jsonl").read_bytes()
    if (
        seal["validation_cases_sha256"] != sha(raw)
        or seal["validation_stage_sha256"] != STAGE_DIGESTS["validation_stage_sha256"]
        or seal["phase1_cases_sha256"] != DIAGNOSTIC_CASES_SHA256
    ):
        raise ValueError("validation decision is not bound to the approved artefacts")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != 80 or len(Counter(row["case"] for row in rows)) != 80:
        raise ValueError("incomplete validation record")
    if any(seal[key] != value for key, value in selection(rows).items()):
        raise ValueError("retained validation selection does not reproduce")
    return seal


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("validation", "diagnostic", "baseline", "baselines", "freeze", *ARMS):
        p.add_argument(name, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    torch.set_float32_matmul_precision("highest")
    result = validate(args, full_a100())
    verified_decision(args.out)
    print(result["winner"] or "No arm qualified.", flush=True)


if __name__ == "__main__":
    main()
