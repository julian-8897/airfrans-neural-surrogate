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

from airfoil_surrogate.data.original import load_original_mesh
from airfoil_surrogate.data.stage_original import PIN
from airfoil_surrogate.data.staged_original import (
    read_complete_partition,
    verified_mesh_paths,
)
from airfoil_surrogate.eval.drag_attention import predict_with_diagnostics
from airfoil_surrogate.eval.drag_profiles import (
    CHORD_EDGES,
    SDF_EDGES,
    Y_PLUS_EDGES,
    chordwise_cf,
    field_profiles,
)
from airfoil_surrogate.eval.drag_summary import write_drag_summary
from airfoil_surrogate.eval.forces import (
    AIRFRANS_VISCOSITY,
    OriginalForceSimulation,
    force_coefficients,
)
from airfoil_surrogate.eval.original import frozen_inputs, load_frozen_model
from airfoil_surrogate.train import git_state, pick_device

CHECKPOINT_SHA256 = "0753ab2aa7048c54f0fdee9a972f3729c4abc9540aca4e5eb4b6f1a3667dd543"
FREEZE_SHA256 = "fa69f019e9827302fed2e6d37998139973c36260c7965ff040d09d9a4acd6063"
CHECKPOINT_EPOCH = 390
FORCE_STAGES = ("raw", "no_slip", "rings_0_to_1", "rings_0_to_2", "rings_0_to_5")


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


def ring_geometry(sim: OriginalForceSimulation) -> tuple[np.ndarray, np.ndarray]:
    wall = np.flatnonzero(sim.surface)
    _, nearest = cKDTree(sim.position[wall]).query(sim.position)
    return wall_rings(sim.internal, wall), wall[nearest]


def _force_attribution(
    sim: OriginalForceSimulation, prediction: np.ndarray, rings: np.ndarray
) -> tuple[dict, np.ndarray, np.ndarray]:
    truth = sim.features.y
    wall = sim.surface
    reference = force_coefficients(sim, reference=True)
    reference_shear = sim.wallshearstress(reference=True)[wall]

    def score(fields):
        sim.set_fields(fields)
        coefficients = force_coefficients(sim)
        shear = sim.wallshearstress()[wall]
        return {
            "coefficients": coefficients.tolist(),
            "wall_shear_rmse": np.sqrt(
                ((shear - reference_shear) ** 2).mean(axis=0)
            ).tolist(),
        }, shear

    steps = {}
    steps["raw"], _ = score(prediction)
    corrected = prediction.copy()
    corrected[wall, :2] = 0
    steps["no_slip"], clamped_shear = score(corrected)
    # Keep the exact wall-reference contribution separate if that wall is nonzero.
    if np.any(truth[wall, :2] != 0):
        corrected[wall, :2] = truth[wall, :2]
        wall_truth, _ = score(corrected)
    else:
        wall_truth = steps["no_slip"]
    for lower, upper, name in zip((0, 1, 2), (1, 2, 5), FORCE_STAGES[2:], strict=True):
        mask = (rings > lower) & (rings <= upper)
        corrected[mask, :2] = truth[mask, :2]
        steps[name], _ = score(corrected)

    cdv = {name: step["coefficients"][1][2] for name, step in steps.items()}
    ref = float(reference[1, 2])
    clamp_bias = cdv["no_slip"] - ref
    wall_cdv = wall_truth["coefficients"][1][2]
    contribution = {
        "wall": cdv["no_slip"] - wall_cdv,
        "ring_1": wall_cdv - cdv["rings_0_to_1"],
        "ring_2": cdv["rings_0_to_1"] - cdv["rings_0_to_2"],
        "rings_3_to_5": cdv["rings_0_to_2"] - cdv["rings_0_to_5"],
        "outside_ring_5": cdv["rings_0_to_5"] - ref,
    }
    if not np.isclose(cdv["rings_0_to_1"], ref, atol=1e-10, rtol=1e-9):
        raise ValueError(
            "replacing all wall-adjacent velocities failed to recover CD_v"
        )
    if max(steps["rings_0_to_1"]["wall_shear_rmse"]) > 1e-9:
        raise ValueError(
            "replacing all wall-adjacent velocities failed to recover wall shear"
        )
    return (
        {
            "reference": ref,
            "reference_coefficients": reference.tolist(),
            "counterfactuals": steps,
            "raw": cdv["raw"],
            "no_slip": cdv["no_slip"],
            "no_slip_minus_raw": cdv["no_slip"] - cdv["raw"],
            "no_slip_bias": clamp_bias,
            "signed_contribution": contribution,
            "fraction_of_no_slip_bias": {
                name: value / clamp_bias if abs(clamp_bias) > 1e-10 else None
                for name, value in contribution.items()
            },
        },
        reference_shear,
        clamped_shear,
    )


def diagnose_fields(sim, prediction, rings, nearest) -> dict:
    drag, reference_shear, clamped_shear = _force_attribution(sim, prediction, rings)
    return {
        "nodes": len(prediction),
        "cd_viscous": drag,
        **field_profiles(sim, prediction, rings, nearest, reference_shear),
        "skin_friction": chordwise_cf(
            sim, reference_shear, clamped_shear, drag["reference_coefficients"][0][0]
        ),
    }


def conditions(case: str) -> tuple[float, float]:
    speed, angle = map(float, case.split("_")[2:4])
    return speed / AIRFRANS_VISCOSITY, angle


def stratified_cases(rows: list[dict], aoa_bands: int) -> list[dict]:
    """Five equal-count Re strata, then equal-count AoA strata within each."""
    if len(rows) < 5 * aoa_bands:
        raise ValueError("too few cases for complete Re/AoA strata")
    ordered = sorted(rows, key=lambda row: (conditions(row["id"]), row["id"]))
    selected = []
    for re_band in np.array_split(ordered, 5):
        by_angle = sorted(
            re_band,
            key=lambda row: (
                conditions(row["id"])[1],
                conditions(row["id"])[0],
                row["id"],
            ),
        )
        selected.extend(
            band[(len(band) - 1) // 2] for band in np.array_split(by_angle, aoa_bands)
        )
    return selected


def evaluate_development(
    run: Path,
    baselines: Path,
    freeze_path: Path,
    train_stage: Path,
    validation_stage: Path,
    pin: dict,
    out: Path,
    device: torch.device,
) -> None:
    """Run once per selected mesh, with membership bound to the frozen run."""
    if out.exists():
        raise FileExistsError(out)
    frozen_bytes = freeze_path.read_bytes()
    freeze_digest = hashlib.sha256(frozen_bytes).hexdigest()
    if freeze_digest != FREEZE_SHA256:
        raise ValueError("expected the approved original-model freeze")
    frozen = json.loads(frozen_bytes)
    if frozen["sha256"]["model.pt"] != CHECKPOINT_SHA256:
        raise ValueError("expected the approved seed-0 checkpoint")
    inputs = frozen_inputs(run, baselines, frozen)
    training = json.loads(inputs["run.json"])
    fit = json.loads(inputs["normaliser.json"])
    epoch = json.loads(inputs["selection.json"])["epoch"]
    if epoch != CHECKPOINT_EPOCH or training["config"]["seed"] != 0:
        raise ValueError("unexpected frozen model epoch or seed")
    stages = {"train": train_stage, "validation": validation_stage}
    partitions, digests = {}, {}
    for split, stage in stages.items():
        partitions[split], digests[split] = read_complete_partition(stage, split, pin)
        if digests[split] != training["inputs"][f"{split}_stage_sha256"]:
            raise ValueError(f"{split} stage differs from the frozen run")
    if (
        fit["fit_stage_sha256"] != digests["train"]
        or fit["fit_cases"] != [row["id"] for row in partitions["train"]]
        or training["normaliser_sha256"] != frozen["sha256"]["normaliser.json"]
    ):
        raise ValueError("expected the frozen training-only normaliser")

    partitions["train"] = stratified_cases(partitions["train"], 4)
    attention_ids = [row["id"] for row in stratified_cases(partitions["validation"], 2)]
    model, norm = load_frozen_model(inputs, device)
    if not (model.cfg.ref == 8 and model.cfg.slice_num == 32):
        raise ValueError("unexpected reference grid or slice count")
    out.mkdir(parents=True, exist_ok=False)
    metadata = {
        "frozen_sha256": freeze_digest,
        "checkpoint_sha256": frozen["sha256"]["model.pt"],
        "normaliser_sha256": frozen["sha256"]["normaliser.json"],
        "selected_epoch": epoch,
        "stage_sha256": digests,
        "case_ids": {
            split: [case["id"] for case in rows] for split, rows in partitions.items()
        },
        "attention_case_ids": attention_ids,
        "field_components": ["u_t", "u_n", "p", "nu_t"],
        "sdf_edges": [*SDF_EDGES[:-1], None],
        "y_plus_edges": [*Y_PLUS_EDGES[:-1], None],
        "chord_edges": CHORD_EDGES,
        "git": git_state(),
        "versions": {
            name: version(name) for name in ("torch", "airfrans", "vtk", "pyvista")
        },
        "device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else str(device),
    }
    (out / "diagnostic.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with (out / "cases.jsonl").open("x") as stream:
        for split, rows in partitions.items():
            for case in rows:
                case_id = case["id"]
                speed, angle = map(float, case_id.split("_")[2:4])
                mesh = load_original_mesh(*verified_mesh_paths(stages[split], case))
                if not np.all(mesh.internal.celltypes == pv.CellType.QUAD):
                    raise ValueError(f"{case_id}: expected the native quad mesh")
                sim = OriginalForceSimulation(mesh, speed, np.deg2rad(angle))
                rings, nearest = ring_geometry(sim)
                fields, separation, attention = predict_with_diagnostics(
                    model,
                    sim.features,
                    norm,
                    device,
                    rings,
                    nearest,
                    attention=case_id in attention_ids,
                )
                re, _ = conditions(case_id)
                row = {
                    "split": split,
                    "case": case_id,
                    "reynolds": re,
                    "aoa_deg": angle,
                    "mesh_files": case["files"],
                    **diagnose_fields(sim, fields, rings, nearest),
                    "input_separation": separation,
                    "attention": attention,
                }
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
    write_drag_summary(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_run", type=Path)
    parser.add_argument("baselines", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("train_stage", type=Path)
    parser.add_argument("validation_stage", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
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
    )


if __name__ == "__main__":
    main()
