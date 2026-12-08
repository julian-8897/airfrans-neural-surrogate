"""Train and verify original-mesh distance-encoded ensemble members."""

from __future__ import annotations

import argparse
import io
import json
from dataclasses import asdict
from pathlib import Path

import torch

from airfoil_surrogate.data.features import Normaliser
from airfoil_surrogate.drag_ablation import (
    STAGE_DIGESTS,
    file_sha,
    sha,
    write_json,
)
from airfoil_surrogate.models.transolver import Transolver, TransolverConfig
from airfoil_surrogate.train_original import (
    OriginalTrainConfig,
    full_a100,
    pack_cases,
    train_original,
    training_inputs,
)

ENSEMBLE_SEEDS = (0, 1, 2, 3, 4)
NEW_SEEDS = (1, 2, 3, 4)
DISTANCE_NORMALISER_SHA256 = (
    "d6dd700eb239e4b50c63ac7823243c60fe079c6b4a0a09c3a072e2140b594168"
)
SEED0_CHECKPOINT_SHA256 = (
    "784e59d48a6e1e1241863b196c4495ab4bba93880047dc978cdc647ef64a75d7"
)


def expected_validation_epochs(cfg: OriginalTrainConfig) -> list[int]:
    return [
        epoch
        for epoch in range(1, cfg.epochs + 1)
        if epoch % cfg.val_every == 0 or epoch == cfg.epochs
    ]


def train_distance_seed(
    train_stage: Path,
    validation_stage: Path,
    normaliser_path: Path,
    seed: int,
    out: Path,
    *,
    resume: Path | None = None,
    device: torch.device | None = None,
    config: OriginalTrainConfig | None = None,
    expected_stage_digests: dict[str, str] | None = STAGE_DIGESTS,
    expected_normaliser_sha256: str | None = DISTANCE_NORMALISER_SHA256,
) -> Path:
    """Train one distance-encoded ensemble member on the pinned original stages."""
    if seed not in NEW_SEEDS and expected_normaliser_sha256 is not None:
        raise ValueError(f"new ensemble training expects seed in {NEW_SEEDS}")
    if out.exists():
        raise FileExistsError(out)
    training, validation, raw_normaliser, digests = training_inputs(
        train_stage, validation_stage, normaliser_path
    )
    if expected_stage_digests is not None and digests != expected_stage_digests:
        raise ValueError("expected the pinned original training and validation stages")
    if (
        expected_normaliser_sha256 is not None
        and sha(raw_normaliser) != expected_normaliser_sha256
    ):
        raise ValueError("expected the qualified distance-encoded normaliser")
    norm = Normaliser.from_dict(json.loads(raw_normaliser))
    if norm.sdf_d0 is None or norm.sdf_d0 <= 0:
        raise ValueError("distance ensemble training requires a positive sdf_d0")

    cfg = config or OriginalTrainConfig(seed=seed)
    if cfg.seed != seed:
        raise ValueError("config seed must match the requested seed")
    target_device = device if device is not None else full_a100()
    checkpoint = train_original(
        cfg,
        pack_cases(train_stage, training, norm),
        pack_cases(validation_stage, validation, norm),
        device=target_device,
        out=out,
        normaliser_bytes=raw_normaliser,
        inputs=digests | {"representation": "distance_asinh", "seed": seed},
        resume=resume,
    )
    selection = json.loads((out / "selection.json").read_text())
    write_json(
        out / "member.json",
        {
            "seed": seed,
            "epoch": selection["epoch"],
            "validation_score": selection["score"],
            "checkpoint_sha256": selection["checkpoint_sha256"],
            "normaliser_sha256": sha(raw_normaliser),
            "metrics_sha256": file_sha(out / "metrics.jsonl"),
        },
    )
    return checkpoint


def verify_member_provenance(
    root: Path,
    seed: int,
    *,
    config: OriginalTrainConfig | None = None,
    expected_stage_digests: dict[str, str] | None = STAGE_DIGESTS,
    expected_normaliser_sha256: str | None = DISTANCE_NORMALISER_SHA256,
    expected_seed0_sha256: str | None = SEED0_CHECKPOINT_SHA256,
) -> dict:
    """Verify a completed distance-encoded member directory and its selection."""
    cfg = config or OriginalTrainConfig(seed=seed)
    if cfg.seed != seed:
        raise ValueError("config seed must match the expected member seed")
    meta = json.loads((root / "run.json").read_text())
    selection = json.loads((root / "selection.json").read_text())
    weights = (root / "model.pt").read_bytes()
    norm_bytes = (root / "normaliser.json").read_bytes()
    metrics_bytes = (root / "metrics.jsonl").read_bytes()

    norm_digest = sha(norm_bytes)
    weights_digest = sha(weights)
    if (
        meta["config"] != json.loads(json.dumps(asdict(cfg)))
        or meta["normaliser_sha256"] != norm_digest
        or selection["checkpoint_sha256"] != weights_digest
    ):
        raise ValueError(f"unexpected training provenance for seed {seed}")
    if expected_normaliser_sha256 is not None and (
        norm_digest != expected_normaliser_sha256
    ):
        raise ValueError(f"unexpected normaliser digest for seed {seed}")
    if expected_stage_digests is not None and any(
        meta["inputs"].get(key) != digest
        for key, digest in expected_stage_digests.items()
    ):
        raise ValueError(f"unexpected stage digests for seed {seed}")
    if (
        seed == 0
        and expected_seed0_sha256 is not None
        and weights_digest != expected_seed0_sha256
    ):
        raise ValueError("seed 0 checkpoint does not match the pinned distance model")

    rows = [json.loads(line) for line in metrics_bytes.splitlines()]
    if [row["epoch"] for row in rows] != list(range(1, cfg.epochs + 1)):
        raise ValueError(f"incomplete training epochs for seed {seed}")
    val_rows = [row for row in rows if "validation_score" in row]
    if [row["epoch"] for row in val_rows] != expected_validation_epochs(cfg):
        raise ValueError(f"incomplete scheduled validation for seed {seed}")
    best_row = min(val_rows, key=lambda row: (row["validation_score"], row["epoch"]))
    if (
        selection["epoch"] != best_row["epoch"]
        or selection["score"] != best_row["validation_score"]
    ):
        raise ValueError(f"selection.json disagrees with metrics.jsonl for seed {seed}")

    norm = Normaliser.from_dict(json.loads(norm_bytes))
    if norm.sdf_d0 is None or norm.sdf_d0 <= 0:
        raise ValueError(f"seed {seed} normaliser is missing positive sdf_d0")

    return {
        "seed": seed,
        "root": str(root),
        "epoch": int(selection["epoch"]),
        "validation_score": float(selection["score"]),
        "checkpoint_sha256": weights_digest,
        "normaliser_sha256": norm_digest,
        "metrics_sha256": sha(metrics_bytes),
    }


def load_ensemble_member(
    root: Path,
    seed: int,
    device: torch.device,
    *,
    config: OriginalTrainConfig | None = None,
    expected_stage_digests: dict[str, str] | None = STAGE_DIGESTS,
    expected_normaliser_sha256: str | None = DISTANCE_NORMALISER_SHA256,
    expected_seed0_sha256: str | None = SEED0_CHECKPOINT_SHA256,
    expected_identity: dict | None = None,
) -> tuple[Transolver, Normaliser, dict]:
    """Verify and load one frozen ensemble member onto the target device."""
    cfg = config or OriginalTrainConfig(seed=seed)
    identity = verify_member_provenance(
        root,
        seed,
        config=cfg,
        expected_stage_digests=expected_stage_digests,
        expected_normaliser_sha256=expected_normaliser_sha256,
        expected_seed0_sha256=expected_seed0_sha256,
    )
    if expected_identity is not None and identity != expected_identity:
        raise ValueError(f"sealed member identity mismatch for seed {seed}")
    norm = Normaliser.from_dict(json.loads((root / "normaliser.json").read_text()))
    checkpoint = torch.load(
        io.BytesIO((root / "model.pt").read_bytes()),
        map_location="cpu",
        weights_only=True,
    )
    if checkpoint["config"] != asdict(cfg.model):
        raise ValueError(f"unexpected model architecture for seed {seed}")
    model = Transolver(TransolverConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), norm, identity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_stage", type=Path)
    parser.add_argument("validation_stage", type=Path)
    parser.add_argument("normaliser", type=Path)
    parser.add_argument("--seed", type=int, required=True, choices=NEW_SEEDS)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    train_distance_seed(
        args.train_stage,
        args.validation_stage,
        args.normaliser,
        args.seed,
        args.out,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
