import hashlib
import json

import numpy as np
import pytest
import torch

from airfoil_surrogate import train_original as runner
from airfoil_surrogate.data.features import NodeFeatures, Normaliser
from airfoil_surrogate.models.transolver import TransolverConfig


def test_sample_keeps_every_wall_node_and_draws_unique_off_wall_nodes():
    vertices = torch.arange(18, dtype=torch.float32)
    pos = torch.column_stack((vertices, vertices + 1))
    y = torch.column_stack([vertices + i for i in range(4)])
    case = runner.PackedCase(
        x=vertices[:, None].expand(-1, 7),
        pos=pos,
        y=y,
        wall=np.array([2, 6, 15]),
        off_wall=np.delete(np.arange(18), [2, 6, 15]),
    )
    sample = case.sample(0, 10, np.random.default_rng(0), torch.device("cpu"))
    seen = sample.pos[0, :, 0].tolist()
    assert len(set(seen)) == len(seen) == 10
    assert set(sample.pos[0, sample.surf, 0].tolist()) == {2, 6, 15}
    torch.testing.assert_close(sample.x[0, :, 0], sample.pos[0, :, 0], rtol=0, atol=0)
    torch.testing.assert_close(sample.y[0, :, 0], sample.pos[0, :, 0], rtol=0, atol=0)


def test_distance_encoding_refits_only_column_four_and_roundtrips():
    fit = pytest.importorskip("airfoil_surrogate.drag_ablation")
    base = Normaliser(np.arange(7.0), np.full(7, 2.0), np.zeros(4), np.ones(4))
    columns = [
        (np.array([0.0, 1.0, 2.0]), np.array([False, True, False])),
        (np.array([0.0, 3.0]), np.array([False, True])),
    ]
    encoded = fit.fit_distance_encoding(base, iter(columns))
    assert encoded.sdf_d0 == 2
    x = np.arange(35.0).reshape(-1, 7)
    x[:, 4] = np.concatenate([sdf for sdf, _ in columns])
    restored = Normaliser.from_dict(encoded.to_dict())
    actual = restored.inputs(x)
    other = [0, 1, 2, 3, 5, 6]
    np.testing.assert_array_equal(actual[:, other], base.inputs(x)[:, other])
    expected = np.arcsinh(x[:, 4] / 2)
    np.testing.assert_allclose(
        actual[:, 4], (expected - expected.mean()) / (expected.std() + base.eps)
    )
    assert "sdf_d0" not in base.to_dict()
    np.testing.assert_array_equal(
        restored.targets(np.ones(4)), base.targets(np.ones(4))
    )


def test_ring_loss_uses_the_same_native_sample_and_only_tangential_errors():
    vertices = torch.arange(6, dtype=torch.float32)
    tensors = (
        vertices[:, None].expand(-1, 7),
        vertices[:, None].expand(-1, 2),
        torch.zeros(6, 4),
        np.array([0]),
        np.arange(1, 6),
    )
    tangents = np.zeros((6, 2), dtype=np.float32)
    tangents[2] = [0.6, 0.8]
    args = (0, 6, np.random.default_rng(12), torch.device("cpu"))
    plain = runner.PackedCase(*tensors).sample(*args)
    args = (0, 6, np.random.default_rng(12), torch.device("cpu"))
    sampled = runner.PackedCase(*tensors, ring_tangents=tangents).sample(*args)
    torch.testing.assert_close(sampled.x, plain.x, rtol=0, atol=0)
    assert sampled.pos[0, sampled.ring.indices, 0].tolist() == [2.0]
    prediction = torch.tensor([[[2.0, 3.0, 9.0, 10.0]] * 6], requires_grad=True)
    loss = runner.tangential_loss(prediction, sampled, torch.tensor([4.0, 5.0, 4.0]))
    assert loss.item() == pytest.approx(((2 * 4 * 0.6 + 3 * 5 * 0.8) / 4) ** 2)
    loss.backward()
    assert torch.count_nonzero(prediction.grad) == 2
    empty = runner.PackedCase(*tensors, ring_tangents=np.zeros_like(tangents)).sample(
        0, 6, np.random.default_rng(12), torch.device("cpu")
    )
    assert runner.tangential_loss(prediction, empty, torch.ones(3)).item() == 0


def test_drag_gate_uses_strict_shear_and_the_registered_tie_break():
    evaluation = pytest.importorskip("airfoil_surrogate.eval.drag_ablation")
    base = dict(zip(evaluation.METRICS, (1.0, 2.0, 3.0, 4.0), strict=True))
    row = {
        "case": "fixture",
        "reynolds": 4e6,
        "aoa_deg": 4.0,
        "first_ring_spacing": 2e-6,
        "baseline": base,
        "distance": base | {"cd_viscous_mae": 0.8, "wall_shear_rmse": 1.99},
        "tangential": base | {"cd_viscous_mae": 0.7999999},
    }
    assert evaluation.selection([row])["winner"] == "distance"
    row["tangential"] |= {"wall_shear_rmse": 1.99, "cl_mae": 2.99}
    assert evaluation.selection([row])["winner"] == "tangential"
    row["tangential"]["cl_mae"] = 3.0
    assert evaluation.selection([row])["winner"] == "distance"
    row["distance"]["velocity_mse"] = 4.41
    row["tangential"]["wall_shear_rmse"] = 2.0
    assert evaluation.selection([row])["winner"] is None


def test_no_qualifier_stops_heldout_before_access(monkeypatch):
    from types import SimpleNamespace

    heldout = pytest.importorskip("airfoil_surrogate.eval.drag_heldout")
    monkeypatch.setattr(heldout, "verified_decision", lambda _: {"winner": None})
    with pytest.raises(ValueError, match="no validation-qualified arm"):
        heldout.evaluate(SimpleNamespace(validation=None))


@pytest.mark.parametrize("export_epoch", [None, 2])
def test_resume_matches_uninterrupted_training_and_preserves_prior_attempt(
    tmp_path, monkeypatch, export_epoch
):
    rng = np.random.default_rng(5)
    raw_cases = [
        NodeFeatures(
            pos=rng.normal(size=(16, 2)),
            x=rng.normal(size=(16, 7)),
            y=rng.normal(size=(16, 4)),
            surf=np.arange(16) < 3,
        )
        for _ in range(5)
    ]
    norm = Normaliser.fit(raw_cases[:3])
    cases = [runner.PackedCase.pack(features, norm) for features in raw_cases]
    cfg = runner.OriginalTrainConfig(
        epochs=4,
        val_every=2,
        sample_nodes=7,
        model=TransolverConfig(
            n_hidden=8, n_layers=1, n_head=2, slice_num=4, ref=2, dropout=0.15
        ),
    )
    kwargs = {
        "device": torch.device("cpu"),
        "normaliser_bytes": json.dumps(norm.to_dict()).encode(),
        "inputs": {
            "train_stage_sha256": "test-train",
            "validation_stage_sha256": "val",
        },
        "export_epoch": export_epoch,
    }
    uninterrupted = tmp_path / "full"
    runner.train_original(cfg, cases[:3], cases[3:], out=uninterrupted, **kwargs)

    save = runner._save_resume

    def interrupt_after_checkpoint(state, path):
        save(state, path)
        if state["next_epoch"] == 2:
            raise InterruptedError("interrupted after validation")

    interrupted = tmp_path / "interrupted"
    with monkeypatch.context() as patch:
        patch.setattr(runner, "_save_resume", interrupt_after_checkpoint)
        with pytest.raises(InterruptedError):
            runner.train_original(cfg, cases[:3], cases[3:], out=interrupted, **kwargs)

    checkpoint = interrupted / "resume.pt"
    prior_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert not (interrupted / "selection.json").exists()
    resumed = tmp_path / "resumed"
    runner.train_original(
        cfg, cases[:3], cases[3:], out=resumed, resume=checkpoint, **kwargs
    )
    assert json.loads((resumed / "run.json").read_text())["start_epoch"] == 2
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == prior_sha

    def load_weights(path):
        return torch.load(path / "model.pt", weights_only=True)["model"]

    torch.testing.assert_close(
        load_weights(uninterrupted), load_weights(resumed), rtol=0, atol=0
    )
    full_state = torch.load(uninterrupted / "resume.pt", weights_only=True)
    resumed_state = torch.load(resumed / "resume.pt", weights_only=True)
    torch.testing.assert_close(
        full_state["model"], resumed_state["model"], rtol=0, atol=0
    )
    if export_epoch is not None:
        fixed = torch.load(resumed / "fixed-epoch.pt", weights_only=True)["model"]
        expected = torch.load(checkpoint, weights_only=True)["model"]
        torch.testing.assert_close(fixed, expected, rtol=0, atol=0)
    else:
        assert not (resumed / "fixed-epoch.pt").exists()

    def metrics(path):
        rows = (path / "metrics.jsonl").read_text().splitlines()
        return [
            {k: v for k, v in json.loads(row).items() if k != "seconds"} for row in rows
        ]

    assert [row["epoch"] for row in metrics(resumed)] == [1, 2, 3, 4]
    assert metrics(resumed) == metrics(uninterrupted)
    selected = json.loads((resumed / "selection.json").read_text())
    assert [item["epoch"] for item in selected["validation_scores"]] == [2, 4]
    assert (
        selected["epoch"]
        == min(
            selected["validation_scores"],
            key=lambda item: (item["score"], item["epoch"]),
        )["epoch"]
    )
    assert (
        selected["checkpoint_sha256"]
        == hashlib.sha256((resumed / "model.pt").read_bytes()).hexdigest()
    )

    incompatible = kwargs | {"inputs": {"train_stage_sha256": "changed"}}
    rejected = tmp_path / "rejected"
    with pytest.raises(ValueError, match="different training inputs"):
        runner.train_original(
            cfg, cases[:3], cases[3:], out=rejected, resume=checkpoint, **incompatible
        )
    assert not rejected.exists()


def test_preflight_scales_training_but_not_full_validation_timings():
    from airfoil_surrogate.preflight_original import project_training

    rows = [
        {"seconds": 4.0},
        {"seconds": 2.0},
        {"seconds": 3.0},
        {"seconds": 8.0, "validation_score": 1.0},
    ]
    inputs = {
        "trial_cases": 12,
        "full_cases": 720,
        "training_load_seconds": 1.5,
        "validation_load_seconds": 2.0,
        "trial_seconds": 21.0,
        "config": runner.OriginalTrainConfig(),
    }
    projection = project_training(rows, **inputs)
    assert projection["components_seconds"] == {
        "training_updates": 71_640.0,
        "validation": 220.0,
        "loading": 92.0,
        "outside_epoch": 398.0,
    }
    assert projection["total_seconds"] == 72_350.0
    assert projection["within_training_reservation"]

    rows[2]["seconds"] = 4.0
    assert not project_training(rows, **inputs)["within_training_reservation"]


def test_training_binds_qualification_to_the_inputs_and_cuda_environment(tmp_path):
    import hashlib
    import json
    from dataclasses import asdict

    from airfoil_surrogate.models import transolver_parity

    cfg = runner.OriginalTrainConfig()
    inputs = {"train_stage_sha256": "training", "validation_stage_sha256": "validation"}
    normaliser = b"normaliser bytes"
    norm_sha = hashlib.sha256(normaliser).hexdigest()
    env = {"gpu": "NVIDIA A100 80GB PCIe", "torch": "2.0.0+cuda", "cuda": "12.0"}
    parity_path = tmp_path / "transolver-parity.json"
    parity = {
        "passed": True,
        "upstream_revision": transolver_parity.UPSTREAM_REVISION,
        "upstream_sha256": transolver_parity.UPSTREAM_SHA256,
        "seed": 0,
        "dtype": "float32",
        "float32_matmul_precision": "highest",
        "rtol": 1e-4,
        "atol": 1e-5,
        "train_stage_sha256": "training",
        "normaliser_sha256": norm_sha,
        "checks": {
            name: {"passed": True} for name in ("subset_1", "subset_2", "full_mesh")
        },
        "gpu": env["gpu"],
        "cuda": env["cuda"],
        "versions": {"torch": env["torch"]},
    }
    parity_path.write_text(json.dumps(parity))
    parity_sha = hashlib.sha256(parity_path.read_bytes()).hexdigest()
    preflight_dir = tmp_path / "training-preflight"
    preflight_dir.mkdir()
    preflight = preflight_dir / "preflight.json"
    preflight.write_text(
        json.dumps(
            {
                "schema": 1,
                "inputs": inputs,
                "normaliser_sha256": norm_sha,
                "parity_sha256": parity_sha,
                "force_audit_sha256": "force-audit",
                "production_config": asdict(cfg),
                "environment": env,
                "projection": {
                    "within_training_reservation": True,
                    "total_seconds": 65_000,
                },
            }
        )
    )
    verified = runner.check_training_qualification(
        tmp_path, inputs, normaliser, cfg, env
    )
    assert verified["parity_sha256"] == parity_sha
    assert (
        verified["preflight_sha256"]
        == hashlib.sha256(preflight.read_bytes()).hexdigest()
    )
    different = inputs | {"validation_stage_sha256": "modified"}
    with pytest.raises(ValueError, match="successful A100 preflight"):
        runner.check_training_qualification(tmp_path, different, normaliser, cfg, env)
    with pytest.raises(ValueError, match="successful A100 preflight"):
        runner.check_training_qualification(
            tmp_path, inputs, normaliser, cfg, env | {"cuda": "11.8"}
        )
    parity["checks"]["full_mesh"]["passed"] = False
    parity_path.write_text(json.dumps(parity))
    with pytest.raises(ValueError, match="passing pinned Transolver parity"):
        runner.check_training_qualification(tmp_path, inputs, normaliser, cfg, env)
