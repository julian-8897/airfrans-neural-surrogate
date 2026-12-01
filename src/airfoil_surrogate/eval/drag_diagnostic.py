"""Attribute viscous drag errors on the frozen model's development meshes."""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pyvista as pv
import torch
from scipy.spatial import cKDTree

from airfoil_surrogate.data.features import Normaliser
from airfoil_surrogate.data.original import load_original_mesh
from airfoil_surrogate.data.stage_original import PIN
from airfoil_surrogate.data.staged_original import (
    read_complete_partition,
    verified_mesh_paths,
)
from airfoil_surrogate.eval.forces import OriginalForceSimulation, force_coefficients
from airfoil_surrogate.eval.original import (
    frozen_inputs,
    load_frozen_model,
    predict_native_fields,
)
from airfoil_surrogate.train import git_state, pick_device

RING_GROUPS = ("wall", "ring_1", "ring_2", "rings_3_to_5", "outside_ring_5")
Y_PLUS_EDGES = (0, 1, 2, 5, 10, 30, 100, 300, np.inf)


def wall_rings(grid: pv.UnstructuredGrid, wall: np.ndarray) -> np.ndarray:
    """Count shared-cell hops from the wall, capped at six."""
    vertices = grid.cell_connectivity
    offsets = grid.cell_offsets
    sizes = np.diff(offsets)
    rings = np.full(grid.n_points, 6, dtype=np.uint8)
    rings[wall] = 0
    for ring in range(1, 6):
        touches_previous = np.minimum.reduceat(rings[vertices], offsets[:-1]) < ring
        reached = vertices[np.repeat(touches_previous, sizes)]
        rings[reached] = np.minimum(rings[reached], ring)
    return rings


def _viscous_drag(sim: OriginalForceSimulation, fields: np.ndarray) -> float:
    sim.set_fields(fields)
    return float(force_coefficients(sim)[1, 2])


def _force_attribution(
    sim: OriginalForceSimulation, prediction: np.ndarray, groups: np.ndarray
) -> dict:
    truth = sim.features.y
    reference = float(force_coefficients(sim, reference=True)[1, 2])
    raw = _viscous_drag(sim, prediction)
    clamped = prediction.copy()
    clamped[sim.surface, :2] = 0
    no_slip = _viscous_drag(sim, clamped)

    # The viscous coefficient is linear in velocity at fixed mesh and inlet.
    # Integrating each masked residual gives the change from restoring that group.
    residual = clamped[:, :2] - truth[:, :2]
    masked_fields = np.zeros_like(truth)
    contribution = {}
    for index, name in enumerate(RING_GROUPS):
        mask = groups == index
        masked_fields[mask, :2] = residual[mask]
        contribution[name] = _viscous_drag(sim, masked_fields) if mask.any() else 0.0
        masked_fields[mask, :2] = 0

    closure = no_slip - reference - sum(contribution.values())
    if not np.isclose(
        no_slip - reference, sum(contribution.values()), rtol=1e-9, atol=1e-10
    ):
        raise ValueError(f"viscous drag attribution did not close: {closure:.6g}")
    return {
        "reference": reference,
        "raw": raw,
        "no_slip": no_slip,
        "no_slip_minus_raw": no_slip - raw,
        "no_slip_bias": no_slip - reference,
        "signed_contribution": contribution,
        "closure_error": closure,
    }


def diagnose_fields(
    sim: OriginalForceSimulation, prediction: np.ndarray, norm: Normaliser
) -> dict:
    """Measure exact force attribution and descriptive near-wall errors."""
    features = sim.features
    wall = np.flatnonzero(features.surf)
    _, nearest = cKDTree(features.pos[wall]).query(features.pos)
    nearest_wall = wall[nearest]
    normal = features.x[nearest_wall, 5:7]
    normal = normal / np.linalg.norm(normal, axis=1, keepdims=True)
    tangent = np.column_stack((normal[:, 1], -normal[:, 0]))
    tangent[tangent[:, 0] < 0] *= -1

    rings = wall_rings(sim.internal, wall)
    groups = np.searchsorted([0, 1, 2, 5, 6], rings)
    delta = prediction[:, :2] - features.y[:, :2]
    tangent_error = np.einsum("ij,ij->i", delta, tangent)
    normal_error = np.einsum("ij,ij->i", delta, normal)
    error = np.column_stack((tangent_error, normal_error))
    sdf = features.x[:, 4]
    # Match the float32 rounding at the model's input boundary.
    model_sdf = norm.inputs(features.x)[:, 4].astype(np.float32)
    model_sdf_gap = np.abs(model_sdf - model_sdf[nearest_wall])
    ring_metrics = {}
    for index, name in enumerate(RING_GROUPS):
        mask = groups == index
        ring_metrics[name] = {"count": int(mask.sum())}
        if mask.any():
            ring_metrics[name].update(
                signed_velocity_error=error[mask].mean(axis=0).tolist(),
                velocity_rmse=np.sqrt((error[mask] ** 2).mean(axis=0)).tolist(),
                sdf_quantiles=np.quantile(sdf[mask], [0.1, 0.5, 0.9]).tolist(),
                model_sdf_gap_quantiles=np.quantile(
                    model_sdf_gap[mask], [0.1, 0.5, 0.9]
                ).tolist(),
                model_sdf_equal_to_wall=int((model_sdf_gap[mask] == 0).sum()),
            )

    shear = sim.wallshearstress(reference=True)[nearest_wall]
    u_tau = np.sqrt(np.abs(np.einsum("ij,ij->i", shear, tangent)))
    near = (rings > 0) & (rings <= 5)
    valid = near & (sdf > 0) & (u_tau > 0)
    y_plus = sdf[valid] * u_tau[valid] / sim.NU
    u_plus_ref = np.einsum("ij,ij->i", features.y[valid, :2], tangent[valid])
    u_plus_ref /= u_tau[valid]
    u_plus_pred = u_plus_ref + tangent_error[valid] / u_tau[valid]
    bins = np.searchsorted(Y_PLUS_EDGES, y_plus, side="right") - 1
    profile = []
    for index in range(len(Y_PLUS_EDGES) - 1):
        mask = bins == index
        profile.append(
            {
                "count": int(mask.sum()),
                "reference_mean_u_plus": float(u_plus_ref[mask].mean())
                if mask.any()
                else None,
                "predicted_mean_u_plus": float(u_plus_pred[mask].mean())
                if mask.any()
                else None,
            }
        )

    return {
        "nodes": len(prediction),
        "cd_viscous": _force_attribution(sim, prediction, groups),
        "rings": ring_metrics,
        "y_plus_profile": profile,
        "profile_excluded_near_wall_nodes": int(near.sum() - valid.sum()),
    }


def evaluate_development(
    run: Path,
    baselines: Path,
    freeze_path: Path,
    train_stage: Path,
    validation_stage: Path,
    pin: dict,
    out: Path,
    device: torch.device,
    train_count: int,
) -> None:
    """Run once per selected mesh, with membership bound to the frozen run."""
    frozen_bytes = freeze_path.read_bytes()
    frozen = json.loads(frozen_bytes)
    inputs = frozen_inputs(run, baselines, frozen)
    recorded = json.loads(inputs["run.json"])["inputs"]
    stages = {"train": train_stage, "validation": validation_stage}
    partitions, digests = {}, {}
    for split, stage in stages.items():
        partitions[split], digests[split] = read_complete_partition(stage, split, pin)
        if digests[split] != recorded[f"{split}_stage_sha256"]:
            raise ValueError(f"{split} stage differs from the frozen run")

    train = partitions["train"]
    if not 1 <= train_count <= len(train):
        raise ValueError("training probe count must be between one and the split size")
    # Midpoints of equal-width strata in the pinned training order.
    partitions["train"] = [
        train[(2 * i + 1) * len(train) // (2 * train_count)] for i in range(train_count)
    ]
    model, norm = load_frozen_model(inputs, device)
    out.mkdir(parents=True, exist_ok=False)
    metadata = {
        "frozen_sha256": hashlib.sha256(frozen_bytes).hexdigest(),
        "checkpoint_sha256": frozen["sha256"]["model.pt"],
        "normaliser_sha256": frozen["sha256"]["normaliser.json"],
        "selected_epoch": json.loads(inputs["selection.json"])["epoch"],
        "stage_sha256": digests,
        "case_ids": {
            split: [case["id"] for case in rows] for split, rows in partitions.items()
        },
        "velocity_components": ["tangential", "outward_normal"],
        "y_plus_edges": [*Y_PLUS_EDGES[:-1], None],
        "git": git_state(),
        "versions": {
            name: version(name) for name in ("torch", "airfrans", "vtk", "pyvista")
        },
        "device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else str(device),
    }
    (out / "diagnostic.json").write_text(json.dumps(metadata, indent=2) + "\n")
    summary = {}
    with (out / "cases.jsonl").open("x") as stream:
        for split, rows in partitions.items():
            drag = []
            for case in rows:
                speed, angle = map(float, case["id"].split("_")[2:4])
                mesh = load_original_mesh(*verified_mesh_paths(stages[split], case))
                sim = OriginalForceSimulation(mesh, speed, np.deg2rad(angle))
                fields = predict_native_fields(model, sim.features, norm, device)
                result = diagnose_fields(sim, fields, norm)
                drag.append(result["cd_viscous"])
                row = {
                    "split": split,
                    "case": case["id"],
                    "mesh_files": case["files"],
                    **result,
                }
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
            summary[f"{split}_case_count"] = len(drag)
            for name in ("no_slip_bias", "no_slip_minus_raw"):
                summary[f"{split}_mean_cd_viscous_{name}"] = float(
                    np.mean([row[name] for row in drag])
                )
            summary[f"{split}_overpredicted_cases"] = sum(
                row["no_slip_bias"] > 0 for row in drag
            )
            for group in RING_GROUPS:
                summary[f"{split}_mean_cd_viscous_contribution_{group}"] = float(
                    np.mean([row["signed_contribution"][group] for row in drag])
                )
    (out / "metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_run", type=Path)
    parser.add_argument("baselines", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("train_stage", type=Path)
    parser.add_argument("validation_stage", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--train-count", type=int, default=20)
    args = parser.parse_args()
    evaluate_development(
        args.training_run,
        args.baselines,
        args.frozen,
        args.train_stage,
        args.validation_stage,
        json.loads(PIN.read_text()),
        args.out,
        pick_device(args.device),
        args.train_count,
    )


if __name__ == "__main__":
    main()
