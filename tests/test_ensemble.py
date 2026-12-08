"""Contract and invariant tests for the five-seed distance-encoded ensemble."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from meshes import grid_with_hole
from numpy.testing import assert_allclose

from airfoil_surrogate.data.features import Normaliser
from airfoil_surrogate.data.original import load_original_mesh
from airfoil_surrogate.data.staged_original import case_order_sha256
from airfoil_surrogate.ensemble_train import (
    ENSEMBLE_SEEDS,
    train_distance_seed,
    verify_member_provenance,
)
from airfoil_surrogate.eval.drag_ablation import reference_fields
from airfoil_surrogate.eval.ensemble import (
    exact_auroc,
    fit_calibration,
    run_heldout,
    run_validation,
    run_verify,
    score_ensemble_case,
    summarise_cohort,
    summarise_ood,
)
from airfoil_surrogate.eval.forces import OriginalForceSimulation
from airfoil_surrogate.models.transolver import TransolverConfig
from airfoil_surrogate.train_original import OriginalTrainConfig

pv = pytest.importorskip("pyvista")


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_synthetic_mesh(root: Path, case_id: str, scale: float = 1.0) -> dict:
    pos, triangles, node_id = grid_with_hole({(2, 2)})
    points = np.column_stack((pos, np.full(len(pos), 0.5)))
    cells = np.column_stack((np.full(len(triangles), 3), triangles)).ravel()
    internal = pv.UnstructuredGrid(
        cells, np.full(len(triangles), pv.CellType.TRIANGLE, dtype=np.uint8), points
    )
    wall = [node_id(3, 3), node_id(3, 2), node_id(2, 2), node_id(2, 3)]
    velocity = np.tile([2.0 * scale, 0.5 * scale, 0.0], (len(pos), 1))
    velocity[[0, *wall]] = 0.0
    internal.point_data["U"] = velocity
    internal.point_data["p"] = pos[:, 0] * scale
    internal.point_data["nut"] = np.full(len(pos), 1e-5)
    internal.point_data["implicit_distance"] = -np.ones(len(pos))
    internal.point_data["implicit_distance"][wall] = 0.0

    patch = pv.PolyData(points[wall], lines=[2, 0, 1, 2, 1, 2, 2, 2, 3, 2, 3, 0])
    outward = np.array([[1, 1, 0], [1, -1, 0], [-1, -1, 0], [-1, 1, 0]])
    patch.point_data["Normals"] = -outward / np.sqrt(2)
    patch.cell_data["Normals"] = np.array(
        [[-1.0, 0, 0], [0, 1.0, 0], [1.0, 0, 0], [0, -1.0, 0]]
    )
    case_dir = root / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    internal_path = case_dir / f"{case_id}_internal.vtu"
    patch_path = case_dir / f"{case_id}_aerofoil.vtp"
    internal.save(internal_path)
    patch.save(patch_path)
    return {
        "id": case_id,
        "files": {
            "internal.vtu": {
                "path": str(internal_path),
                "size": internal_path.stat().st_size,
                "sha256": _file_sha(internal_path),
            },
            "aerofoil.vtp": {
                "path": str(patch_path),
                "size": patch_path.stat().st_size,
                "sha256": _file_sha(patch_path),
            },
        },
    }


def _write_stage(
    stage_dir: Path, partition: str, cases: list[dict], *, frozen_sha256=None
) -> None:
    manifest = {
        "schema": 1,
        "partition": partition,
        "partition_size": len(cases),
        "source": {
            "zip_index_sha256": "synthetic-index",
            "split_sha256": "synthetic-split",
        },
        "cases": cases,
    }
    if frozen_sha256 is not None:
        manifest["frozen_sha256"] = frozen_sha256
    (stage_dir / "stage.json").write_text(json.dumps(manifest, indent=2))


def test_score_ensemble_case_linear_force_invariant_and_sample_std(tmp_path):
    case = _write_synthetic_mesh(tmp_path, "airFoil2D_SST_30.0_4.0_0.0_0.0_12.0")
    mesh = load_original_mesh(
        Path(case["files"]["internal.vtu"]["path"]),
        Path(case["files"]["aerofoil.vtp"]["path"]),
    )
    sim = OriginalForceSimulation(mesh, inlet_velocity=30.0, aoa=np.deg2rad(4.0))
    ref = reference_fields(sim)

    rng = np.random.default_rng(7)
    base = sim.features.y
    member_fields = np.stack(
        [base + rng.normal(0.0, 0.25, size=base.shape) for _ in range(5)], axis=0
    )
    scored = score_ensemble_case(sim, member_fields, ref)

    member_coeffs = np.asarray([m["coefficients"] for m in scored["members"]])
    assert_allclose(
        scored["ensemble"]["coefficients"], member_coeffs.mean(axis=0), atol=1e-12
    )
    expected_std = member_coeffs.std(axis=0, ddof=1)
    assert scored["uncertainty"]["cl"] == pytest.approx(expected_std[0, 0])
    assert scored["uncertainty"]["cd"] == pytest.approx(expected_std[1, 0])
    assert scored["uncertainty"]["cd_pressure"] == pytest.approx(expected_std[1, 1])
    assert scored["uncertainty"]["cd_viscous"] == pytest.approx(expected_std[1, 2])
    assert scored["uncertainty"]["wall_pressure_sigma_rms"] > 0
    assert scored["uncertainty"]["wall_shear_sigma_rms"] > 0
    assert scored["uncertainty"]["velocity_sigma_rms"] > 0


def test_exact_auroc_and_calibration_analytics():
    assert exact_auroc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert exact_auroc(np.array([1.0, 2.0]), np.array([3.0, 4.0])) == 0.0
    assert exact_auroc(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == 0.5
    assert exact_auroc(np.array([2.0, 3.0]), np.array([1.0, 2.0])) == 0.875

    # Construct 4 synthetic validation rows with known error/sigma ratio = 2.0.
    rows = []
    for i, sigma in enumerate((0.1, 0.2, 0.3, 0.4)):
        err = 2.0 * sigma
        rows.append(
            {
                "case": f"c{i}",
                "reference_coefficients": [[1.0, 1.0, 0.0], [0.02, 0.01, 0.01]],
                "members": [
                    {
                        "coefficients": [
                            [1.0 + err, 1.0 + err, 0.0],
                            [0.02 + err, 0.01 + err, 0.01 + err],
                        ],
                        "wall_shear_rmse": 1.0,
                        "velocity_mse": 1.0,
                    }
                    for _ in range(5)
                ],
                "ensemble": {
                    "coefficients": [
                        [1.0 + err, 1.0 + err, 0.0],
                        [0.02 + err, 0.01 + err, 0.01 + err],
                    ],
                    "wall_shear_rmse": 1.0,
                    "velocity_mse": 1.0,
                    "error": {
                        "cl": err,
                        "cd": err,
                        "cd_pressure": err,
                        "cd_viscous": err,
                    },
                },
                "uncertainty": {
                    "cl": sigma,
                    "cd": sigma,
                    "cd_pressure": sigma,
                    "cd_viscous": sigma,
                    "wall_pressure_sigma_rms": sigma,
                    "wall_shear_sigma_rms": sigma,
                    "velocity_sigma_rms": sigma,
                },
            }
        )
    cal = fit_calibration(rows)
    assert cal["scalars"]["cl"]["scale"] == pytest.approx(2.0)
    summary = summarise_cohort(rows, cal)
    cl_cal = summary["calibration"]["cl"]
    assert cl_cal["rms_z_raw"] == pytest.approx(2.0)
    assert cl_cal["rms_z_calibrated"] == pytest.approx(1.0)
    assert cl_cal["coverage_68_raw"] == 0.0
    assert cl_cal["coverage_68_calibrated"] == 1.0
    assert cl_cal["error_sigma_spearman"] == pytest.approx(1.0)
    assert cl_cal["risk_coverage"]["50pct"] < cl_cal["risk_coverage"]["100pct"]

    ood = summarise_ood(rows[2:], rows[:2], cal)
    assert ood["cd"]["auroc"] == 1.0
    assert ood["wall_shear_sigma_rms"]["auroc"] == 1.0


def test_end_to_end_five_seed_train_validate_heldout_verify_and_tamper_rejection(
    tmp_path, monkeypatch
):
    from airfoil_surrogate import train_original as train_original_mod
    from airfoil_surrogate.eval import ensemble as ensemble_mod

    train_dir = tmp_path / "train"
    val_dir = tmp_path / "validation"
    test_dir = tmp_path / "test"
    matched_dir = tmp_path / "matched"
    for d in (train_dir, val_dir, test_dir, matched_dir):
        d.mkdir()

    train_cases = [
        _write_synthetic_mesh(
            train_dir, f"airFoil2D_SST_30.0_{a}.0_0.0_0.0_12.0", 1.0 + 0.1 * i
        )
        for i, a in enumerate((1, 2))
    ]
    val_cases = [
        _write_synthetic_mesh(
            val_dir, f"airFoil2D_SST_35.0_{a}.0_0.0_0.0_12.0", 1.1 + 0.1 * i
        )
        for i, a in enumerate((3, 4))
    ]
    test_cases = [
        _write_synthetic_mesh(
            test_dir, f"airFoil2D_SST_40.0_{a}.0_0.0_0.0_12.0", 1.2 + 0.1 * i
        )
        for i, a in enumerate((5, 6))
    ]
    _write_stage(train_dir, "train", train_cases)
    _write_stage(val_dir, "validation", val_cases)
    _write_stage(test_dir, "test", test_cases, frozen_sha256="synthetic-freeze")

    naca_mesh = _write_synthetic_mesh(matched_dir, "naca-control-1", 1.0)
    uiuc_mesh = _write_synthetic_mesh(matched_dir, "uiuc-profile-1", 1.4)
    matched_entries = [
        {
            "id": naca_mesh["id"],
            "group": "naca",
            "inlet_velocity": 40.0,
            "aoa_deg": 4.0,
            "native": naca_mesh["files"],
        },
        {
            "id": uiuc_mesh["id"],
            "group": "uiuc",
            "inlet_velocity": 40.0,
            "aoa_deg": 4.0,
            "native": uiuc_mesh["files"],
        },
    ]
    cohort_path = tmp_path / "campaign.json"
    cohort_path.write_text(json.dumps({"schema": 1, "cases": matched_entries}))
    monkeypatch.setattr(
        ensemble_mod, "frozen_cases", lambda cohorts, _pin: cohorts["cases"]
    )

    pin = {
        "zip_index_sha256": "synthetic-index",
        "split_sha256": "synthetic-split",
        "partitions": {
            "train": {
                "size": len(train_cases),
                "order_sha256": case_order_sha256([c["id"] for c in train_cases]),
            },
            "validation": {
                "size": len(val_cases),
                "order_sha256": case_order_sha256([c["id"] for c in val_cases]),
            },
            "test": {
                "size": len(test_cases),
                "order_sha256": case_order_sha256([c["id"] for c in test_cases]),
            },
        },
    }
    pin_path = tmp_path / "pin.json"
    pin_path.write_text(json.dumps(pin))
    monkeypatch.setattr(train_original_mod, "PIN", pin_path)

    norm = Normaliser(np.zeros(7), np.ones(7), np.zeros(4), np.ones(4), sdf_d0=2.0e-6)
    norm_path = tmp_path / "normaliser.json"
    norm_path.write_text(
        json.dumps(
            norm.to_dict()
            | {
                "fit_stage_sha256": _file_sha(train_dir / "stage.json"),
                "fit_cases": [c["id"] for c in train_cases],
            }
        )
    )
    tiny_model = TransolverConfig(n_hidden=16, n_layers=1, n_head=2, slice_num=4, ref=2)

    def cfg_for(seed: int) -> OriginalTrainConfig:
        return OriginalTrainConfig(
            epochs=2,
            lr=1e-3,
            seed=seed,
            sample_nodes=12,
            val_every=1,
            model=tiny_model,
        )

    member_dirs = {}
    for seed in ENSEMBLE_SEEDS:
        out = tmp_path / f"seed_{seed}"
        train_distance_seed(
            train_dir,
            val_dir,
            norm_path,
            seed,
            out,
            device=torch.device("cpu"),
            config=cfg_for(seed),
            expected_stage_digests=None,
            expected_normaliser_sha256=None,
        )
        meta = verify_member_provenance(
            out,
            seed,
            config=cfg_for(seed),
            expected_stage_digests=None,
            expected_normaliser_sha256=None,
            expected_seed0_sha256=None,
        )
        assert meta["seed"] == seed
        member_dirs[seed] = out

    # Confirm different seeds produced distinct model checkpoints.
    digests = {
        json.loads((member_dirs[s] / "selection.json").read_text())["checkpoint_sha256"]
        for s in ENSEMBLE_SEEDS
    }
    assert len(digests) == 5

    # Patch PIN in staged_original / ensemble so synthetic pin is used for validation.
    val_out = tmp_path / "ens_val"
    freeze = run_validation(
        member_dirs,
        val_dir,
        val_out,
        device=torch.device("cpu"),
        pin=pin,
        config_factory=cfg_for,
        expected_stage_digests=None,
        expected_normaliser_sha256=None,
        expected_seed0_sha256=None,
    )
    assert len(freeze["members"]) == 5

    held_out = tmp_path / "ens_heldout"
    summary = run_heldout(
        val_out,
        test_dir,
        cohort_path,
        held_out,
        device=torch.device("cpu"),
        pin=pin,
        frozen_test_sha256="synthetic-freeze",
        config_factory=cfg_for,
        expected_stage_digests=None,
        expected_normaliser_sha256=None,
        expected_seed0_sha256=None,
    )
    assert summary["cohorts"]["official"]["cases"] == 2
    assert summary["cohorts"]["naca"]["cases"] == 1
    assert summary["cohorts"]["uiuc"]["cases"] == 1

    verify_out = tmp_path / "ens_verify"
    verified = run_verify(
        val_out,
        test_dir,
        cohort_path,
        held_out,
        verify_out,
        pin=pin,
        frozen_test_sha256="synthetic-freeze",
        config_factory=cfg_for,
        expected_stage_digests=None,
        expected_normaliser_sha256=None,
        expected_seed0_sha256=None,
    )
    assert verified["verified_cases"] == 4
    assert verified["verified_members"] == 5

    # Verify the report generator builds markdown and all three figures cleanly.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import report_ensemble as rep

    acct_path = tmp_path / "accounting.json"
    acct_path.write_text(
        json.dumps({"total_a100_seconds": 1000, "eval_cpu_core_seconds": 500})
    )
    rep_dir = tmp_path / "report"
    rep.generate(val_out, held_out, acct_path, rep_dir)
    assert (rep_dir / "report.md").exists()
    for stem in ("uncertainty-calibration", "risk-coverage", "ood-separation"):
        assert (rep_dir / f"{stem}.png").exists()
        assert (rep_dir / f"{stem}.pdf").exists()

    # Tampering with a saved held-out prediction must fail independent verification.
    pred_file = next((held_out / "predictions").glob("*.npz"))
    pred_file.write_bytes(pred_file.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="prediction digest mismatch"):
        run_verify(
            val_out,
            test_dir,
            cohort_path,
            held_out,
            tmp_path / "ens_verify_tampered",
            pin=pin,
            frozen_test_sha256="synthetic-freeze",
            config_factory=cfg_for,
            expected_stage_digests=None,
            expected_normaliser_sha256=None,
            expected_seed0_sha256=None,
        )


def test_ensemble_budget_enforces_gpu_and_cpu_caps():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import ensemble_budget as eb

    # Fresh campaign reserving all 7 roles fits within 66 A100-h and 8 CPU-core-h.
    fresh = eb.budget("", {}, list(eb.ROLE_SPECS))
    assert fresh["within_budget"] is True
    assert fresh["total_a100_seconds"] == 66 * 3600
    assert fresh["eval_cpu_core_seconds"] == 8 * 3600

    # Completed jobs + remaining reservations stay in budget.
    gpu_tres = "cpu=2,gres/gpu=1,gres/gpu:a100=1"
    cpu_tres = "cpu=4"
    sacct = "\n".join(
        [
            f"101|{gpu_tres}|{gpu_tres}|51470|960|COMPLETED|0:0",
            f"102|{gpu_tres}|{gpu_tres}|51500|960|COMPLETED|0:0",
            f"103|{gpu_tres}|{gpu_tres}|0|960|PENDING|0:0",
            f"104|{gpu_tres}|{gpu_tres}|0|960|PENDING|0:0",
            f"105|{gpu_tres}|{gpu_tres}|0|45|PENDING|0:0",
            f"106|{gpu_tres}|{gpu_tres}|0|75|PENDING|0:0",
            f"107|{cpu_tres}|{cpu_tres}|0|60|PENDING|0:0",
        ]
    )
    jobs = {
        "101": "seed_1",
        "102": "seed_2",
        "103": "seed_3",
        "104": "seed_4",
        "105": "validation",
        "106": "heldout",
        "107": "verify",
    }
    live = eb.budget(sacct, jobs, [])
    assert live["within_budget"] is True
    assert live["total_a100_seconds"] < 66 * 3600

    # GPU requested on CPU-only verify role is rejected.
    bad_verify = sacct.replace(
        f"107|{cpu_tres}|{cpu_tres}", f"107|{gpu_tres}|{gpu_tres}"
    )
    with pytest.raises(ValueError, match="CPU-only verify role"):
        eb.budget(bad_verify, jobs, [])

    # Duplicate reservation on a live role is rejected.
    with pytest.raises(ValueError, match="live or successful role"):
        eb.budget(sacct, jobs, ["seed_3"])
