"""Apply the sealed validation winner once, then verify saved held-out scores."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from airfoil_surrogate.data.original import load_original_mesh
from airfoil_surrogate.data.stage_original import PIN
from airfoil_surrogate.data.staged_original import (
    read_complete_partition,
    verified_mesh_paths,
)
from airfoil_surrogate.drag_ablation import file_sha, sha, write_json
from airfoil_surrogate.eval.drag_ablation import (
    load_arm,
    reference_fields,
    score_fields,
    verified_decision,
)
from airfoil_surrogate.eval.drag_diagnostic import CHECKPOINT_SHA256, FREEZE_SHA256
from airfoil_surrogate.eval.forces import OriginalForceSimulation, coefficient_spearman
from airfoil_surrogate.eval.original import predict_native_fields, summarise_official
from airfoil_surrogate.eval.study_report import _prediction_rows, _summary_matches
from airfoil_surrogate.eval.transfer import _verified_mesh_paths, frozen_cases
from airfoil_surrogate.eval.transfer_metrics import summarise_transfer
from airfoil_surrogate.train_original import full_a100


def checked_winner(validation):
    seal = verified_decision(validation)
    winner = seal["winner"]
    if winner is None:
        raise ValueError("no validation-qualified arm")
    identity = dict(seal["arms"][winner])
    training = Path(identity.pop("root"))
    for file, key in (
        ("fixed-epoch.pt", "checkpoint_sha256"),
        ("normaliser.json", "normaliser_sha256"),
        ("metrics.jsonl", "metrics_sha256"),
    ):
        if file_sha(training / file) != identity[key]:
            raise ValueError(f"sealed winning artefact changed: {file}")
    return winner, training, identity


def heldout_cases(args):
    pin = json.loads(PIN.read_text())
    official, stage_sha = read_complete_partition(
        args.test, "test", pin, frozen_sha256=FREEZE_SHA256
    )
    cohort = args.cohort.read_bytes()
    matched = frozen_cases(json.loads(cohort), pin)
    sources = {}
    for root, split, digest_name, digest, cases, transfer in (
        (args.official_before, "test", "test_stage_sha256", stage_sha, official, False),
        (
            args.matched_before,
            "matched_transfer",
            "cohort_sha256",
            sha(cohort),
            matched,
            True,
        ),
    ):
        meta = json.loads((root / "evaluation.json").read_text())
        if (
            meta["split"] != split
            or meta[digest_name] != digest
            or meta["frozen_sha256"] != FREEZE_SHA256
            or meta["selected_checkpoint"] != CHECKPOINT_SHA256
        ):
            raise ValueError(f"invalid frozen baseline for {split}")
        rows = _prediction_rows(root, cases, transfer=transfer)
        if transfer:
            summary, ranking = summarise_transfer(rows)
            _summary_matches(root / "report/summary.json", summary)
            _summary_matches(root / "report/rankings.json", ranking)
        else:
            _summary_matches(root / "summary.json", summarise_official(rows))
        sources[split] = rows

    def stream():
        for case, before in zip(official, sources["test"], strict=True):
            speed, angle = map(float, case["id"].split("_")[2:4])
            yield (
                "official",
                case,
                before,
                verified_mesh_paths(args.test, case),
                speed,
                angle,
            )
        for case, before in zip(matched, sources["matched_transfer"], strict=True):
            yield (
                case["group"],
                case,
                before,
                _verified_mesh_paths(case),
                case["inlet_velocity"],
                case["aoa_deg"],
            )

    return stream(), {"test_stage_sha256": stage_sha, "cohort_sha256": sha(cohort)}


def comparisons(rows):
    groups = Counter(row["group"] for row in rows)
    if groups != {"official": 200, "uiuc": 30, "naca": 30}:
        raise ValueError("incomplete gated held-out evaluation")
    result = {}
    for group, n in groups.items():
        selected = [row for row in rows if row["group"] == group]
        ref = np.asarray([row["reference_coefficients"] for row in selected])
        metrics = {"cases": n}
        for model in ("baseline", "candidate"):
            prediction = np.asarray([row[model]["coefficients"] for row in selected])
            error = prediction - ref
            rank = coefficient_spearman(prediction[:, :, 0], ref[:, :, 0])
            metrics[model] = {
                "cl_mae": float(np.abs(error[:, 0, 0]).mean()),
                "cd_mae": float(np.abs(error[:, 1, 0]).mean()),
                "cd_pressure_mae": float(np.abs(error[:, 1, 1]).mean()),
                "cd_viscous_mae": float(np.abs(error[:, 1, 2]).mean()),
                "mean_cd_viscous_bias": float(error[:, 1, 2].mean()),
                "wall_shear_rmse": float(
                    np.mean([row[model]["wall_shear_rmse"] for row in selected])
                ),
                "cl_spearman": rank[0],
                "cd_spearman": rank[1],
            }
        for key in ("cl_mae", "cd_mae", "cd_viscous_mae"):
            i, j = {"cl_mae": (0, 0), "cd_mae": (1, 0), "cd_viscous_mae": (1, 2)}[key]
            delta = np.abs(
                np.asarray([row["candidate"]["coefficients"][i][j] for row in selected])
                - ref[:, i, j]
            )
            delta -= np.abs(
                np.asarray([row["baseline"]["coefficients"][i][j] for row in selected])
                - ref[:, i, j]
            )
            rng = np.random.default_rng(0)
            means = rng.choice(delta, (10_000, n)).mean(axis=1)
            metrics.setdefault("paired_delta", {})[key] = {
                "mean": float(delta.mean()),
                "interval95": np.quantile(means, [0.025, 0.975]).tolist(),
            }
        result[group] = metrics
    return result


def evaluate(args):
    winner, training, identity = checked_winner(args.validation)
    (model, norm), _ = load_arm(training, winner, full_a100(), identity)
    stream, digests = heldout_cases(args)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "predictions").mkdir()
    write_json(
        args.out / "freeze.json",
        {
            "validation_decision_sha256": file_sha(args.validation / "decision.json"),
            "winner": identity,
            **digests,
        },
    )
    rows = []
    with (args.out / "cases.jsonl").open("x") as log:
        for group, case, before, paths, speed, angle in stream:
            mesh = load_original_mesh(*paths)
            sim = OriginalForceSimulation(mesh, speed, np.deg2rad(angle))
            fields = predict_native_fields(
                model, sim.features, norm, next(model.parameters()).device
            )
            ref = reference_fields(sim)
            np.testing.assert_array_equal(ref[0], before["reference_coefficients"])
            prediction = args.out / "predictions" / f"{group}-{case['id']}.npz"
            with prediction.open("xb") as file:
                np.savez(file, fields=fields)
            row = {
                "group": group,
                "case": case["id"],
                "mesh_files": before["mesh_files"],
                "reference_coefficients": ref[0].tolist(),
                "prediction_sha256": file_sha(prediction),
                "baseline": {
                    "coefficients": before["transolver"]["coefficients"],
                    "wall_shear_rmse": float(
                        np.mean(before["transolver"]["wall_shear_rmse"])
                    ),
                },
                "candidate": score_fields(sim, fields, ref),
            }
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            rows.append(row)
    write_json(args.out / "summary.json", comparisons(rows))


def verify(args):
    _, _, identity = checked_winner(args.validation)
    stream, digests = heldout_cases(args)
    meta = json.loads((args.out / "freeze.json").read_text())
    if meta != {
        "validation_decision_sha256": file_sha(args.validation / "decision.json"),
        "winner": identity,
        **digests,
    }:
        raise ValueError("unexpected Phase 3 freeze")
    case_log = args.out / "cases.jsonl"
    rows = [json.loads(line) for line in case_log.read_text().splitlines()]
    for row, (group, case, before, paths, speed, angle) in zip(
        rows, stream, strict=True
    ):
        if (row["group"], row["case"], row["mesh_files"]) != (
            group,
            case["id"],
            before["mesh_files"],
        ):
            raise ValueError("held-out mesh identity changed")
        file = args.out / "predictions" / f"{group}-{case['id']}.npz"
        if file_sha(file) != row["prediction_sha256"]:
            raise ValueError(f"prediction hash differs for {case['id']}")
        sim = OriginalForceSimulation(
            load_original_mesh(*paths), speed, np.deg2rad(angle)
        )
        ref = reference_fields(sim)
        np.testing.assert_array_equal(ref[0], row["reference_coefficients"])
        np.testing.assert_array_equal(
            before["reference_coefficients"], row["reference_coefficients"]
        )
        np.testing.assert_array_equal(
            before["transolver"]["coefficients"], row["baseline"]["coefficients"]
        )
        if row["baseline"]["wall_shear_rmse"] != float(
            np.mean(before["transolver"]["wall_shear_rmse"])
        ):
            raise ValueError("baseline wall shear differs from the retained score")
        with np.load(file, allow_pickle=False) as data:
            recomputed = score_fields(sim, data["fields"], ref)
        if recomputed != row["candidate"]:
            raise ValueError(f"recomputed scores differ for {case['id']}")
    summary = comparisons(rows)
    _summary_matches(args.out / "summary.json", summary)
    write_json(
        args.out / "verification.json",
        {
            "freeze_sha256": file_sha(args.out / "freeze.json"),
            "cases_sha256": file_sha(case_log),
            "summary_sha256": file_sha(args.out / "summary.json"),
            "verified_cases": len(rows),
        },
    )
    write_json(
        args.out / "metrics.json",
        {
            f"{group}_{model}_{key}": value
            for group, record in summary.items()
            for model in ("baseline", "candidate")
            for key, value in record[model].items()
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("evaluate", "verify"))
    for name in ("validation", "test", "cohort", "official_before", "matched_before"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    (evaluate if args.command == "evaluate" else verify)(args)


if __name__ == "__main__":
    main()
