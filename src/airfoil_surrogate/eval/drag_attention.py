"""Reduce frozen Transolver inputs and slice assignments during inference."""

from itertools import combinations

import numpy as np
import torch
from scipy.special import rel_entr

from airfoil_surrogate.eval.original import predict_native_fields

ATTENTION_GROUPS = ("wall", "ring_1", "ring_2", "outer_near_wall", "far_field")


def attention_groups(rings: np.ndarray, sdf: np.ndarray) -> dict[str, np.ndarray]:
    return dict(
        zip(
            ATTENTION_GROUPS,
            (
                rings == 0,
                rings == 1,
                rings == 2,
                (rings > 2) & (sdf >= 0.001) & (sdf < 0.01),
                (rings > 2) & (sdf >= 0.1),
            ),
            strict=True,
        )
    )


def slice_centroids(
    logits: torch.Tensor, temperature: torch.Tensor, groups: dict[str, torch.Tensor]
) -> dict[str, np.ndarray]:
    """Mean soft assignments per head over nodes in each nonempty group."""
    return {
        name: torch.softmax(logits[0].index_select(1, ids) / temperature[0], dim=-1)
        .mean(dim=1)
        .cpu()
        .numpy()
        .astype(np.float64)
        for name, ids in groups.items()
        if ids.numel()
    }


def slice_overlap(centroids: dict[str, np.ndarray]) -> dict:
    pairs = {}
    for first, second in combinations(centroids, 2):
        a, b = centroids[first], centroids[second]
        a, b = a / a.sum(axis=-1, keepdims=True), b / b.sum(axis=-1, keepdims=True)
        midpoint = (a + b) / 2
        pairs[f"{first}__{second}"] = {
            "cosine": np.clip(
                (a * b).sum(-1)
                / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)),
                0,
                1,
            ).tolist(),
            "js_nats": (
                0.5 * (rel_entr(a, midpoint) + rel_entr(b, midpoint)).sum(-1)
            ).tolist(),
        }
    return {
        "centroids": {name: pool.tolist() for name, pool in centroids.items()},
        "pairs": pairs,
    }


def _separation(
    x: torch.Tensor, groups: dict, nearest: torch.Tensor, in_dim: int
) -> dict:
    def quantiles(value: torch.Tensor) -> list:
        return np.quantile(value.cpu().numpy(), (0.1, 0.5, 0.9)).tolist()

    result = {}
    for name, ids in groups.items():
        result[name] = {"count": ids.numel()}
        if ids.numel():
            delta = x[ids] - x[nearest[ids]]
            sdf = delta[:, 4].abs()
            result[name].update(
                sdf_delta_quantiles=quantiles(sdf),
                sdf_equal_to_wall=int((sdf == 0).sum()),
                normal_delta_l2_quantiles=quantiles(delta[:, 5:7].norm(dim=-1)),
                cdist_delta_rms_quantiles=quantiles(
                    delta[:, in_dim:].square().mean(-1).sqrt()
                )
                if x.shape[-1] > in_dim
                else None,
            )
    return result


def predict_with_diagnostics(
    model, features, norm, device, rings, nearest, *, attention
):
    """Observe production input tensors and logits without modifying the forward."""
    groups = {
        name: torch.as_tensor(np.flatnonzero(mask), device=device)
        for name, mask in attention_groups(rings, features.x[:, 4]).items()
    }
    nearest = torch.as_tensor(nearest, device=device)
    separation, layers = {}, []

    def capture_inputs(_module, args):
        separation.update(_separation(args[0][0], groups, nearest, model.cfg.in_dim))

    def capture_logits(attn):
        def capture(_module, _args, logits):
            layers.append(
                slice_overlap(slice_centroids(logits, attn.temperature, groups))
            )

        return capture

    hooks = [model.preprocess.register_forward_pre_hook(capture_inputs)]
    if attention:
        hooks.extend(
            block.attn.in_project_slice.register_forward_hook(
                capture_logits(block.attn)
            )
            for block in model.blocks
        )
    try:
        prediction = predict_native_fields(model, features, norm, device)
    finally:
        for hook in hooks:
            hook.remove()
    return prediction, separation, layers
