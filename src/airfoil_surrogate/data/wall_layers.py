"""Topology and wall-relative directions on original meshes."""

import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree


def wall_rings(grid: pv.UnstructuredGrid, wall: np.ndarray, *, limit: int = 5):
    """Count shared-cell hops from the wall, returning limit + 1 beyond it."""
    vertices = grid.cell_connectivity
    offsets = grid.cell_offsets
    sizes = np.diff(offsets)
    rings = np.full(grid.n_points, limit + 1, dtype=np.uint8)
    rings[wall] = 0
    for ring in range(1, limit + 1):
        touches_previous = np.minimum.reduceat(rings[vertices], offsets[:-1]) < ring
        reached = vertices[np.repeat(touches_previous, sizes)]
        rings[reached] = np.minimum(rings[reached], ring)
    return rings


def nearest_wall_nodes(pos: np.ndarray, wall: np.ndarray, nodes: np.ndarray):
    _, nearest = cKDTree(pos[wall]).query(pos[nodes])
    return wall[nearest]


def chordwise_tangent(normals: np.ndarray) -> np.ndarray:
    tangent = np.column_stack((normals[:, 1], -normals[:, 0]))
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    tangent[tangent[:, 0] < 0] *= -1
    return tangent
