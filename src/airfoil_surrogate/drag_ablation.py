"""Qualify or train the two approved original-mesh drag ablations."""

import argparse
import hashlib
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from airfoil_surrogate.data.features import Normaliser
from airfoil_surrogate.data.original import load_original_mesh
from airfoil_surrogate.data.staged_original import verified_mesh_paths
from airfoil_surrogate.data.wall_layers import (
    chordwise_tangent,
    nearest_wall_nodes,
    wall_rings,
)
from airfoil_surrogate.models.transolver import Transolver
from airfoil_surrogate.train_original import (
    OriginalTrainConfig,
    PackedCase,
    full_a100,
    original_step,
    pack_cases,
    train_original,
    training_inputs,
    velocity_scales,
)

ARMS = ("distance", "tangential")
EXPORT_EPOCH = 390
TRAINING_LIMIT = 16 * 3600
NORMALISER_SHA256 = "b74d76ea870d30a8c14f6a83204c2d6b7aab868e5f17d6c62be6407cd3b8226b"
STAGE_DIGESTS = {
    "train_stage_sha256": (
        "9e868b6acee5a4c9a59bcbacb1d7ed6e6ef321ba670097ee71c78ff5c3a7aa6d"
    ),
    "validation_stage_sha256": (
        "58ea034429cdd3eebf50e900fe1bbf1aebd0d9c99ba37604c511300d43308881"
    ),
}


def sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def file_sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, data: dict) -> None:
    with path.open("x") as stream:
        json.dump(data, stream, allow_nan=False, indent=2)
        stream.write("\n")


def fit_distance_encoding(normaliser: Normaliser, distances) -> Normaliser:
    """Fit the reference length and the transformed column from training only."""
    columns, medians = [], []
    for sdf, ring in distances:
        columns.append(sdf)
        medians.append(np.median(sdf[ring]))
    d0 = float(np.median(medians))
    if not np.isfinite(d0) or d0 <= 0:
        raise ValueError("expected positive finite training ring-1 distances")

    count = 0
    mean = squared = 0.0
    for distances in columns:
        values = np.arcsinh(distances / d0)
        n = len(values)
        case_mean = float(values.mean())
        delta = case_mean - mean
        squared += float(np.sum((values - case_mean) ** 2))
        squared += delta**2 * count * n / (count + n)
        mean += delta * n / (count + n)
        count += n
    means, std = normaliser.mean_in.copy(), normaliser.std_in.copy()
    means[4], std[4] = mean, np.sqrt(squared / count)
    return replace(normaliser, mean_in=means, std_in=std, sdf_d0=d0)


def staged_mesh(stage: Path, row: dict):
    return load_original_mesh(*verified_mesh_paths(stage, row))


def first_ring(mesh) -> np.ndarray:
    return wall_rings(mesh.internal, mesh.wall_nodes, limit=1) == 1


def training_distances(stage: Path, rows: list[dict]):
    for row in rows:
        mesh = staged_mesh(stage, row)
        sdf = -np.asarray(
            mesh.internal.point_data["implicit_distance"], dtype=np.float64
        )
        ring = first_ring(mesh)
        if sdf.shape != ring.shape or not np.isfinite(sdf).all() or not ring.any():
            raise ValueError(f"invalid distance or ring topology for {row['id']}")
        yield sdf, ring


def packed_ablation(stage, rows, normaliser, variant):
    if variant != "tangential":
        return pack_cases(stage, rows, normaliser)
    cases = []
    for row in rows:
        mesh = staged_mesh(stage, row)
        speed, angle = map(float, row["id"].split("_")[2:4])
        features = mesh.features(speed, np.deg2rad(angle))
        ring = np.flatnonzero(first_ring(mesh))
        nearest = nearest_wall_nodes(features.pos, mesh.wall_nodes, ring)
        tangents = np.zeros_like(features.pos, dtype=np.float32)
        tangents[ring] = chordwise_tangent(features.x[nearest, 5:7])
        if not len(ring) or not np.isfinite(tangents[ring]).all():
            raise ValueError(f"invalid ring-1 tangents for {row['id']}")
        cases.append(PackedCase.pack(features, normaliser, tangents))
    return cases


def step_time(stage, rows, normaliser, variant, config, device):
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    cases = packed_ablation(stage, rows, normaliser, variant)
    model = Transolver(config.model).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=config.lr)
    step_count, warm = 120, 20
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optim, max_lr=config.lr, total_steps=step_count
    )
    scales = velocity_scales(normaliser, device)
    for step in range(step_count):
        if step == warm:
            torch.cuda.synchronize()
            start = time.perf_counter()
        i = step % len(cases)
        sampled = cases[i].sample(i, config.sample_nodes, rng, device)
        vol, surf, aux = original_step(model, sampled, optim, scheduler, scales)
    torch.cuda.synchronize()
    seconds_per_step = (time.perf_counter() - start) / (step_count - warm)
    if not torch.isfinite(vol + surf).all() or (
        aux is not None and not torch.isfinite(aux)
    ):
        raise ValueError(f"non-finite training update in {variant}")
    if variant == "tangential" and not sampled.ring.indices.numel():
        raise ValueError("qualification did not sample any ring-1 nodes")
    return seconds_per_step


def runtime(device):
    return {
        "gpu": torch.cuda.get_device_name(device),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
    }


def pinned_inputs(args):
    train, val, original, digests = training_inputs(
        args.train_stage, args.validation_stage, args.normaliser
    )
    if sha(original) != NORMALISER_SHA256 or digests != STAGE_DIGESTS:
        raise ValueError("expected the approved original stages and normaliser")
    return train, val, original, digests


def qualify(args, training, original, device):
    args.out.mkdir(parents=True, exist_ok=False)
    base = Normaliser.from_dict(json.loads(original))
    encoded = fit_distance_encoding(
        base, training_distances(args.train_stage, training)
    )
    encoded_path = args.out / "distance-normaliser.json"
    write_json(encoded_path, json.loads(original) | encoded.to_dict())
    config = OriginalTrainConfig()
    probes = training[::120]
    timing = {
        arm: step_time(args.train_stage, probes, norm, arm, config, device)
        for arm, norm in (
            ("baseline", base),
            ("distance", encoded),
            ("tangential", base),
        )
    }
    # Scale the measured prior end-to-end allocation by update-time ratios.
    # Also cover all projected full-task steps plus the non-update allowance.
    projections = {
        arm: max(
            51_571 * timing[arm] / timing["baseline"],
            config.epochs * len(training) * timing[arm] + 600,
        )
        for arm in ARMS
    }
    write_json(
        args.out / "qualification.json",
        {
            "stages": STAGE_DIGESTS,
            "normalisers": {
                "distance": file_sha(encoded_path),
                "tangential": sha(original),
            },
            "runtime": runtime(device),
            "config": asdict(config),
            "probe_ids": [row["id"] for row in probes],
            "seconds_per_step": timing,
            "tangential_overhead_fraction": timing["tangential"] / timing["baseline"]
            - 1,
            "projected_seconds": projections,
            "fits_reservations": all(x <= TRAINING_LIMIT for x in projections.values()),
            "sdf_d0": encoded.sdf_d0,
        },
    )


def train_arm(args, training, validation, original, digests, device):
    root = args.qualification
    proof = (root / "qualification.json").read_bytes()
    qualified = json.loads(proof)
    raw_normaliser = (
        (root / "distance-normaliser.json").read_bytes()
        if args.arm == "distance"
        else original
    )
    config = OriginalTrainConfig()
    if (
        qualified["stages"] != digests
        or qualified["runtime"] != runtime(device)
        or qualified["config"] != json.loads(json.dumps(asdict(config)))
        or qualified["normalisers"][args.arm] != sha(raw_normaliser)
        or qualified["fits_reservations"] is not True
        or not 0 < qualified["projected_seconds"][args.arm] <= TRAINING_LIMIT
    ):
        raise ValueError("training requires the matching, in-budget qualification")
    norm = Normaliser.from_dict(json.loads(raw_normaliser))
    train_original(
        config,
        packed_ablation(args.train_stage, training, norm, args.arm),
        pack_cases(args.validation_stage, validation, norm),
        device=device,
        out=args.out,
        normaliser_bytes=raw_normaliser,
        inputs=digests | {"arm": args.arm, "qualification_sha256": sha(proof)},
        resume=args.resume,
        export_epoch=EXPORT_EPOCH,
    )
    write_json(
        args.out / "fixed-epoch.json",
        {
            "arm": args.arm,
            "epoch": EXPORT_EPOCH,
            "checkpoint_sha256": file_sha(args.out / "fixed-epoch.pt"),
            "normaliser_sha256": sha(raw_normaliser),
            "metrics_sha256": file_sha(args.out / "metrics.jsonl"),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_stage", type=Path)
    parser.add_argument("validation_stage", type=Path)
    parser.add_argument("normaliser", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--qualification", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.arm is not None and args.qualification is None:
        parser.error("arm training requires --qualification")
    if args.out.exists():
        raise FileExistsError(args.out)
    device = full_a100()
    torch.set_float32_matmul_precision("highest")
    training, validation, original, digests = pinned_inputs(args)
    if args.arm is None:
        qualify(args, training, original, device)
    else:
        train_arm(args, training, validation, original, digests, device)


if __name__ == "__main__":
    main()
