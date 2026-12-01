"""Verify a completed drag diagnostic against pinned stages and Slurm accounting."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from airfoil_surrogate.cfd.accounting import TERMINAL
from airfoil_surrogate.data.stage_original import PIN
from airfoil_surrogate.data.staged_original import read_complete_partition
from airfoil_surrogate.eval.drag_attention import ATTENTION_GROUPS, slice_overlap
from airfoil_surrogate.eval.drag_diagnostic import (
    CHECKPOINT_EPOCH,
    CHECKPOINT_SHA256,
    FREEZE_SHA256,
    stratified_cases,
)
from airfoil_surrogate.eval.drag_summary import read_drag_cases, verify_drag_summary
from airfoil_surrogate.gpu_budget import read_gpu_allocations

NORMALISER_SHA256 = "b74d76ea870d30a8c14f6a83204c2d6b7aab868e5f17d6c62be6407cd3b8226b"


def verify_accounting(raw: str, successful_job: str) -> dict:
    allocations = read_gpu_allocations(raw)
    if {job for job, row in allocations.items() if row.succeeded} != {successful_job}:
        raise ValueError("expected exactly one successful diagnostic allocation")
    cpus = {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        job, allocated, requested, *_ = line.split("|")
        allocated_tres = dict(
            pair.split("=", 1) for pair in allocated.split(",") if pair
        )
        requested_tres = dict(
            pair.split("=", 1) for pair in requested.split(",") if pair
        )
        cpus[job] = int(allocated_tres.get("cpu", 0))
        if requested_tres.get("cpu") != "2" or (
            allocations[job].elapsed_seconds and cpus[job] != 2
        ):
            raise ValueError("unexpected diagnostic CPU allocation")
    if any(row.state not in TERMINAL for row in allocations.values()):
        raise ValueError("all diagnostic allocations must be terminal")
    a100_seconds = sum(row.charge for row in allocations.values())
    cpu_seconds = sum(
        row.elapsed_seconds * cpus[job] for job, row in allocations.items()
    )
    if a100_seconds > 1800 or cpu_seconds > 14_400:
        raise ValueError("diagnostic budget exceeded")
    return {
        "allocated_a100_seconds": a100_seconds,
        "allocated_cpu_core_seconds": cpu_seconds,
        "elapsed_seconds": allocations[successful_job].elapsed_seconds,
        "allocated_jobs": sorted(allocations),
    }


def verify(
    run: Path, train_stage: Path, val_stage: Path, accounting: Path, job: str
) -> dict:
    meta, rows = read_drag_cases(run)
    if (
        meta["checkpoint_sha256"] != CHECKPOINT_SHA256
        or meta["frozen_sha256"] != FREEZE_SHA256
        or meta["normaliser_sha256"] != NORMALISER_SHA256
        or meta["selected_epoch"] != CHECKPOINT_EPOCH
    ):
        raise ValueError("unexpected freeze, normaliser, checkpoint or selected epoch")
    if "A100" not in meta["device"] or "MIG" in meta["device"]:
        raise ValueError("expected a full A100 diagnostic run")
    pin = json.loads(PIN.read_text())
    train, train_digest = read_complete_partition(train_stage, "train", pin)
    validation, val_digest = read_complete_partition(val_stage, "validation", pin)
    if meta["stage_sha256"] != {"train": train_digest, "validation": val_digest}:
        raise ValueError("stage digests disagree with the diagnostic record")
    for split, expected in (
        ("train", stratified_cases(train, 4)),
        ("validation", validation),
    ):
        if [(row["case"], row["mesh_files"]) for row in rows[split]] != [
            (row["id"], row["files"]) for row in expected
        ]:
            raise ValueError(
                f"{split} cases or mesh digests differ from the pinned stages"
            )
    if meta["attention_case_ids"] != [
        row["id"] for row in stratified_cases(validation, 2)
    ]:
        raise ValueError("slice sample does not match the stratification rule")

    max_centroid_mass_drift = 0.0
    for partition in rows.values():
        for row in partition:
            found = row["cd_viscous"]["counterfactuals"]
            pressure = np.array(found["raw"]["coefficients"])[:, 1]
            for scores in found.values():
                np.testing.assert_array_equal(
                    np.array(scores["coefficients"])[:, 1], pressure
                )
            if row["attention"]:
                if len(row["attention"]) != 8:
                    raise ValueError("expected all eight Transolver layers")
                for layer in row["attention"]:
                    if not set(ATTENTION_GROUPS[:3]).issubset(layer["centroids"]):
                        raise ValueError(
                            "missing wall or first two rings in slice sample"
                        )
                    centroids = {
                        name: np.asarray(centroid)
                        for name, centroid in layer["centroids"].items()
                    }
                    for weights in centroids.values():
                        if (
                            weights.shape != (8, 32)
                            or not np.isfinite(weights).all()
                            or (weights < 0).any()
                            or (weights > 1).any()
                        ):
                            raise ValueError(
                                "expected eight heads with 32 non-negative weights"
                            )
                        mass = weights.sum(axis=1, keepdims=True)
                        if (mass <= 0).any():
                            raise ValueError("expected positive slice centroid mass")
                        max_centroid_mass_drift = max(
                            max_centroid_mass_drift, float(np.max(np.abs(mass - 1)))
                        )
                        np.testing.assert_allclose(
                            (weights / mass).sum(axis=1), 1, atol=1e-6, rtol=0
                        )
                    pairs = slice_overlap(centroids)["pairs"]
                    if pairs.keys() != layer["pairs"].keys():
                        raise ValueError("missing slice centroid comparison")
                    for pair, metrics in pairs.items():
                        for metric, values in metrics.items():
                            np.testing.assert_allclose(
                                values,
                                layer["pairs"][pair][metric],
                                rtol=1e-12,
                                atol=1e-14,
                            )
    verify_drag_summary(run, rows)
    sacct = accounting.read_text()
    return {
        **verify_accounting(sacct, job),
        "job": job,
        "cases": {split: len(cases) for split, cases in rows.items()},
        "attention_cases": len(meta["attention_case_ids"]),
        "max_raw_centroid_mass_drift": max_centroid_mass_drift,
        "checkpoint_sha256": meta["checkpoint_sha256"],
        "normaliser_sha256": meta["normaliser_sha256"],
        "freeze_sha256": meta["frozen_sha256"],
        "stage_sha256": meta["stage_sha256"],
        "evidence_sha256": {
            name: hashlib.sha256((run / name).read_bytes()).hexdigest()
            for name in (
                "diagnostic.json",
                "cases.jsonl",
                "summary.json",
                "metrics.json",
            )
        }
        | {"sacct": hashlib.sha256(sacct.encode()).hexdigest()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "train_stage", "validation_stage", "accounting"):
        parser.add_argument(name, type=Path)
    parser.add_argument("successful_job")
    args = parser.parse_args()
    print(
        json.dumps(
            verify(
                args.run,
                args.train_stage,
                args.validation_stage,
                args.accounting,
                args.successful_job,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
