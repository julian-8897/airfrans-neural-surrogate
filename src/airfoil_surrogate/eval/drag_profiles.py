"""Summarise dimensional errors and reference-scaled boundary-layer profiles."""

import numpy as np

RING_GROUPS = ("wall", "ring_1", "ring_2", "rings_3_to_5", "outside_ring_5")
SDF_EDGES = (0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 1e-1, np.inf)
Y_PLUS_EDGES = (0, 1, 2, 5, 10, 30, 100, 300, np.inf)
CHORD_EDGES = tuple(np.linspace(0, 1, 21))


def _error_stats(errors: np.ndarray) -> dict:
    result = {"count": len(errors)}
    if len(errors):
        result.update(
            bias=errors.mean(axis=0).tolist(),
            rmse=np.sqrt((errors**2).mean(axis=0)).tolist(),
        )
    return result


def _bins(values: np.ndarray, edges: tuple) -> np.ndarray:
    return np.searchsorted(edges, values, side="right") - 1


def field_profiles(sim, prediction, rings, nearest, reference_shear) -> dict:
    features = sim.features
    normal = features.x[nearest, 5:7]
    normal = normal / np.linalg.norm(normal, axis=1, keepdims=True)
    tangent = np.column_stack((normal[:, 1], -normal[:, 0]))
    tangent[tangent[:, 0] < 0] *= -1
    delta = prediction - features.y
    tangent_error = np.einsum("ij,ij->i", delta[:, :2], tangent)
    normal_error = np.einsum("ij,ij->i", delta[:, :2], normal)
    error = np.column_stack((tangent_error, normal_error, delta[:, 2:]))
    sdf = features.x[:, 4]
    ring_bins = np.searchsorted([0, 1, 2, 5, 6], rings)
    ring_metrics = {}
    for index, name in enumerate(RING_GROUPS):
        mask = ring_bins == index
        ring_metrics[name] = _error_stats(error[mask])
        if mask.any():
            ring_metrics[name]["sdf_quantiles"] = np.quantile(
                sdf[mask], [0.1, 0.5, 0.9]
            ).tolist()

    distance_bins = _bins(sdf, SDF_EDGES)
    distance = [
        _error_stats(error[(rings > 0) & (distance_bins == i)])
        for i in range(len(SDF_EDGES) - 1)
    ]

    shear = reference_shear[np.searchsorted(np.flatnonzero(sim.surface), nearest)]
    u_tau = np.sqrt(np.abs(np.einsum("ij,ij->i", shear, tangent)))
    # Normal-coordinate profiles use a thin near-wall band to limit projection error.
    near = (sdf > 0) & (sdf < 0.01) & (rings > 0)
    valid = near & (u_tau > 0)
    y_plus = sdf[valid] * u_tau[valid] / sim.NU
    u_plus_ref = (
        np.einsum("ij,ij->i", features.y[valid, :2], tangent[valid]) / u_tau[valid]
    )
    u_plus_pred = u_plus_ref + tangent_error[valid] / u_tau[valid]
    bins = _bins(y_plus, Y_PLUS_EDGES)
    profile = []
    for index in range(len(Y_PLUS_EDGES) - 1):
        mask = bins == index
        stats = _error_stats(error[valid][mask])
        if mask.any():
            stats.update(
                reference_mean_u_plus=float(u_plus_ref[mask].mean()),
                predicted_mean_u_plus=float(u_plus_pred[mask].mean()),
            )
        profile.append(stats)

    return {
        "rings": ring_metrics,
        "sdf_profile": distance,
        "y_plus_profile": profile,
        "profile_excluded_near_wall_nodes": int(near.sum() - valid.sum()),
        "first_ring_spacing": float(np.median(sdf[rings == 1])),
    }


def chordwise_cf(sim, reference_shear, predicted_shear, reference_cl) -> dict:
    """Bin signed tangential traction on the two geometric surfaces."""
    wall = sim.surface
    pos = sim.position[wall, 0]
    x = (pos - pos.min()) / np.ptp(pos)
    bins = np.minimum(_bins(x, CHORD_EDGES), len(CHORD_EDGES) - 2)
    normal = sim.features.x[wall, 5:7]
    tangent = np.column_stack((normal[:, 1], -normal[:, 0]))
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    tangent[tangent[:, 0] < 0] *= -1
    scale = 0.5 * sim.inlet_velocity**2
    cf_ref = np.einsum("ij,ij->i", reference_shear, tangent) / scale
    cf_pred = np.einsum("ij,ij->i", predicted_shear, tangent) / scale
    upper = normal[:, 1] >= 0
    suction = upper if reference_cl >= 0 else ~upper
    result = {}
    for name, side in (("nominal_suction", suction), ("nominal_pressure", ~suction)):
        stations = []
        for index in range(len(CHORD_EDGES) - 1):
            selected = side & (bins == index)
            stats = _error_stats(cf_pred[selected] - cf_ref[selected])
            if selected.any():
                stats.update(
                    reference=float(cf_ref[selected].mean()),
                    prediction=float(cf_pred[selected].mean()),
                )
            stations.append(stats)
        result[name] = {
            "stations": stations,
            "leading_quarter": _error_stats((cf_pred - cf_ref)[side & (x < 0.25)]),
            "trailing_quarter": _error_stats((cf_pred - cf_ref)[side & (x >= 0.75)]),
        }
    return result
