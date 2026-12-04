"""Plot saved official Transolver fields on their original NACA meshes.

Pass a local bundle with selection.json and the two run directories in the
archived layout. With no --out, write into the enclosing exp run's EXP_OUT.
"""

import argparse
import hashlib
import json
import os
from html import escape
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from matplotlib.lines import Line2D

from airfoil_surrogate.cfd.reproduction import (
    CP_STATIONS,
    _wall_paths,
    pressure_profiles,
)
from airfoil_surrogate.data.original import load_original_mesh
from airfoil_surrogate.data.staged_original import verified_mesh_paths
from airfoil_surrogate.data.wall_layers import chordwise_tangent, wall_rings
from airfoil_surrogate.eval.drag_diagnostic import _force_attribution
from airfoil_surrogate.eval.drag_profiles import CHORD_EDGES, chordwise_cf
from airfoil_surrogate.eval.forces import OriginalForceSimulation

CFD, MODEL, RING = "#183653", "#c34e23", "#7a42a3"
VIEWS = {
    "near-field": ("Near field and wake", (-0.23, 1.55, -0.43, 0.43)),
    "leading-edge": ("Leading edge", (-0.08, 0.21, -0.12, 0.12)),
    "trailing-edge": ("Trailing edge and wake", (0.78, 1.15, -0.12, 0.12)),
}
FIGURES = {
    **{key: label for key, (label, _) in VIEWS.items()},
    "surface-pressure": "Surface pressure and lift",
    "boundary-layer": "Boundary-layer velocity and ring 1",
    "skin-friction": "Skin friction and viscous drag",
}


def load_case(root, source, row):
    case = row["case"]
    mesh_root = root / source["mesh_run"] / "test"
    mesh = load_original_mesh(
        *verified_mesh_paths(mesh_root, {"id": case, "files": row["mesh_files"]})
    )
    path = root / source["evaluation_run"] / "test" / row["prediction_file"]
    with path.open("rb") as stream:
        if (
            hashlib.file_digest(stream, "sha256").hexdigest()
            != row["prediction_sha256"]
        ):
            raise ValueError(f"prediction checksum mismatch for {case}")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            prediction = np.asarray(data["fields"], dtype=np.float64)
    speed, angle = map(float, case.split("_")[2:4])
    sim = OriginalForceSimulation(mesh, speed, np.deg2rad(angle))
    sim.set_fields(prediction)
    if len(prediction) != row["nodes"]:
        raise ValueError(f"unexpected prediction node count for {case}")
    return mesh, sim, prediction


def save(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=170)
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def field_values(fields, q, pressure):
    return (
        fields[:, 2] / q if pressure == "cp" else fields[:, 2],
        np.linalg.norm(fields[:, :2], axis=1),
        fields[:, 0],
        fields[:, 1],
    )


def contour_figures(
    mesh, xy, wall_paths, reference, prediction, q, pressure, title, out
):
    native = mesh.internal.triangulate()
    if not np.array_equal(native.points, mesh.internal.points):
        raise ValueError("triangulation changed native node order")
    triangles = native.cell_connectivity.reshape(-1, 3)
    corners = xy[triangles]
    low, high = corners.min(axis=1), corners.max(axis=1)
    ref = field_values(reference, q, pressure)
    pred = field_values(prediction, q, pressure)
    pressure_label = r"$C_p$" if pressure == "cp" else r"$p$ (m²/s²)"
    labels = (pressure_label, r"$|u|$ (m/s)", r"$u_x$ (m/s)", r"$u_y$ (m/s)")
    for name, (view, bounds) in VIEWS.items():
        x0, x1, y0, y1 = bounds
        hits = (
            (high[:, 0] >= x0)
            & (low[:, 0] <= x1)
            & (high[:, 1] >= y0)
            & (low[:, 1] <= y1)
        )
        nodes, inverse = np.unique(triangles[hits], return_inverse=True)
        x, y = xy[nodes].T
        tri = mtri.Triangulation(x, y, inverse.reshape(-1, 3))
        inside = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        fig = plt.figure(figsize=(12.3, 9), layout="constrained")
        grid = fig.add_gridspec(4, 5, width_ratios=[1, 1, 0.045, 1, 0.045])
        fig.suptitle(f"{view}  |  {title}", fontweight="bold")
        for i, (truth, model, label) in enumerate(zip(ref, pred, labels, strict=True)):
            a, b = truth[nodes], model[nodes]
            err = b - a
            vmin = min(a[inside].min(), b[inside].min())
            vmax = max(a[inside].max(), b[inside].max())
            if vmin == vmax:
                vmin, vmax = vmin - 1, vmax + 1
            limit = np.quantile(np.abs(err[inside]), 0.98) or 1e-12
            levels = np.linspace(vmin, vmax, 41)
            error_levels = np.linspace(-limit, limit, 41)
            for j, (col, values, heading) in enumerate(
                zip(
                    (0, 1, 3),
                    (a, b, err),
                    ("CFD", "Transolver", "Transolver − CFD"),
                    strict=True,
                )
            ):
                ax = fig.add_subplot(grid[i, col])
                signed = j == 2
                plot = ax.tricontourf(
                    tri,
                    values,
                    levels=error_levels if signed else levels,
                    cmap="RdBu_r" if signed else "viridis",
                    extend="both",
                )
                plot.set_rasterized(True)
                for branch in wall_paths:
                    ax.plot(*xy[mesh.wall_nodes[branch]].T, color="#171c26", lw=0.85)
                ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal")
                if i == 0:
                    ax.set_title(heading, fontsize=11, fontweight="bold")
                if i == 3:
                    ax.set_xlabel(r"$x/c$")
                else:
                    ax.tick_params(labelbottom=False)
                if j == 0:
                    ax.set_ylabel(r"$y/c$")
                else:
                    ax.tick_params(labelleft=False)
                    bar = fig.colorbar(plot, cax=fig.add_subplot(grid[i, col + 1]))
                    bar.set_ticks(
                        [-limit, 0, limit] if signed else np.linspace(vmin, vmax, 4)
                    )
                    bar.set_label(r"$\Delta$" + label if signed else label)
        save(fig, out / name)


def pair(ax, x, truth, model):
    ax.plot(x, truth, color=CFD)
    ax.plot(x, model, "--", color=MODEL)


def legend(fig, *, ring=False):
    handles = [
        Line2D([], [], color=CFD, label="CFD"),
        Line2D([], [], ls="--", color=MODEL, label="Transolver"),
    ]
    if ring:
        handles.append(Line2D([], [], color=RING, ls="", marker="o", label="Ring 1"))
    fig.legend(
        handles=handles, loc="outside lower center", ncols=len(handles), frameon=False
    )


def pressure_figure(mesh, xy, branches, truth, prediction, inlet, forces, title, out):
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.3), layout="constrained")
    legend(fig)
    cfd = forces["reference_coefficients"]
    model = forces["counterfactuals"]["no_slip"]["coefficients"]
    q = 0.5 * inlet**2
    for ax, (side, branch) in zip(axes[:2], branches.items(), strict=True):
        nodes = mesh.wall_nodes[branch]
        x = xy[nodes, 0]
        pair(ax, x, truth[nodes] / q, prediction[nodes] / q)
        ax.set(xlim=(0, 1), title=side, xlabel=r"$x/c$")
        ax.invert_yaxis()
        ax.set_ylabel(r"$C_p$ (inverted)")
    limits = np.array([ax.get_ylim() for ax in axes[:2]])
    for ax in axes[:2]:
        ax.set_ylim(limits[:, 0].max(), limits[:, 1].min())
    gap = axes[2]
    ref_sides = pressure_profiles(mesh, truth[mesh.wall_nodes], inlet)
    pred_sides = pressure_profiles(mesh, prediction[mesh.wall_nodes], inlet)
    gap.axhline(0, color="#657383", lw=0.8)
    pair(gap, CP_STATIONS, ref_sides[1] - ref_sides[0], pred_sides[1] - pred_sides[0])
    gap.set(
        xlim=(0, 1),
        xlabel=r"$x/c$",
        ylabel=r"Lower $C_p$ − upper $C_p$",
        title="Pressure gap",
    )
    fig.suptitle(
        f"{title}\nTotal $C_L$  {cfd[0][0]:.3f} → {model[0][0]:.3f}"
        f"     Pressure $C_L$  {cfd[0][1]:.3f} → {model[0][1]:.3f}",
        fontweight="bold",
    )
    save(fig, out / "surface-pressure")


def normal_column(grid, wall, distance, start, cutoff):
    """Follow quad edges from a wall point across successive mesh layers."""
    quads = grid.cell_connectivity.reshape(-1, 4)
    column = [int(start)]
    previous_cells = set()
    while distance[column[-1]] < cutoff:
        current = column[-1]
        neighbours = {}
        for cell in grid.point_cell_ids(current):
            quad = quads[cell]
            i = np.flatnonzero(quad == current).item()
            for node in (quad[i - 1], quad[(i + 1) % 4]):
                neighbours.setdefault(int(node), set()).add(cell)
        next_nodes = [
            node
            for node, cells in neighbours.items()
            if not wall[node]
            and cells.isdisjoint(previous_cells)
            and distance[node] > distance[current]
        ]
        if len(next_nodes) != 1:
            raise ValueError(f"no unique outward continuation from mesh node {current}")
        (following,) = next_nodes
        column.append(following)
        previous_cells = neighbours[following]
    return np.asarray(column)


def boundary_figure(mesh, sim, xy, branches, prediction, shear, rings, title, out):
    truth = sim.features.y
    distance = sim.features.x[:, 4]
    wall = sim.surface
    if np.any(np.diff(mesh.internal.cell_offsets) != 4):
        raise ValueError("wall-normal profiles require native quadrilateral cells")
    shear_by_node = np.zeros_like(truth[:, :2])
    shear_by_node[wall] = shear
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.1), layout="constrained")
    legend(fig, ring=True)
    fig.suptitle(title, fontweight="bold")
    stations = {}
    chord = np.ptp(sim.position[wall, 0])
    for (outer, inner), (side, branch), target in zip(
        axes, branches.items(), (0.5, 0.85), strict=True
    ):
        nodes = mesh.wall_nodes[branch]
        start = nodes[np.argmin(np.abs(xy[nodes, 0] - target))]
        column = normal_column(mesh.internal, wall, distance, start, 0.01 * chord)
        if rings[column[1]] != 1:
            raise ValueError("first profile sample does not belong to ring 1")
        tangent = chordwise_tangent(sim.features.x[[start], 5:7])[0]
        u_tau = np.sqrt(abs(shear_by_node[start] @ tangent))
        if u_tau == 0:
            raise ValueError(f"reference wall shear vanishes at {side} profile station")
        s = distance[column].copy()
        s[0] = 0
        a = truth[column, :2] @ tangent
        b = prediction[column, :2] @ tangent
        b[0] = 0
        y_plus = s * u_tau / sim.NU
        station = xy[start, 0]
        outer.set(
            title=f"{side}  |  $x/c$ = {station:.3f}",
            xscale="log",
            xlabel=r"Wall distance $d/c$",
            ylabel=r"$u_t$ (m/s)",
        )
        pair(outer, s[1:] / chord, a[1:], b[1:])
        pair(inner, y_plus, a / u_tau, b / u_tau)
        outer.scatter([s[1] / chord] * 2, [a[1], b[1]], color=RING, s=26, zorder=5)
        inner.scatter(
            [y_plus[1]] * 2, np.array([a[1], b[1]]) / u_tau, color=RING, s=26, zorder=5
        )
        xmax = max(3.0, 2 * y_plus[1])
        near = min(np.searchsorted(y_plus, xmax) + 1, len(y_plus))
        inner.set(
            title="Inner layer  |  shared CFD wall units",
            xlim=(0, xmax),
            ylim=(
                min(0, a[:near].min(), b[:near].min()) / u_tau - 0.35,
                max(a[:near].max(), b[:near].max()) / u_tau + 0.35,
            ),
            xlabel=r"$y^+ = d\,u_{\tau,\mathrm{CFD}}/\nu$",
            ylabel=r"$u^+ = u_t/u_{\tau,\mathrm{CFD}}$",
        )
        stations[side] = {
            "x_over_c": float(station),
            "ring_1_distance_m": float(s[1]),
            "ring_1_y_plus": float(y_plus[1]),
            "ring_1_cfd_m_s": float(a[1]),
            "ring_1_transolver_m_s": float(b[1]),
        }
    save(fig, out / "boundary-layer")
    return stations


def skin_friction_figure(profile, drag, title, out):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.3), sharex=True, layout="constrained")
    for j, (side, values) in enumerate(profile.items()):
        top, bottom = axes[:, j]
        x = (np.asarray(CHORD_EDGES[1:]) + CHORD_EDGES[:-1]) / 2
        ref, pred = (
            np.array([row.get(key, np.nan) for row in values["stations"]])
            for key in ("reference", "prediction")
        )
        pair(top, x, ref, pred)
        bottom.axhline(0, color="#657383", lw=0.8)
        bottom.plot(x, pred - ref, color=RING, marker=".", lw=1.4)
        top.set(title=side.replace("_", " ").capitalize(), ylabel=r"Signed $C_f$")
        bottom.set(xlim=(0, 1), xlabel=r"$x/c$", ylabel=r"$\Delta C_f$")
    for row in axes:
        limits = np.array([ax.get_ylim() for ax in row])
        for ax in row:
            ax.set_ylim(limits[:, 0].min(), limits[:, 1].max())
    legend(fig)
    repaired = drag["counterfactuals"]["rings_0_to_1"]["coefficients"][1][2]
    fig.suptitle(
        f"{title}\nViscous $C_D$  {drag['reference']:.4f} (CFD)"
        f"  |  {drag['no_slip']:.4f} (Transolver)"
        f"  |  {repaired:.4f} (rings 0–1 repaired)",
        fontweight="bold",
    )
    save(fig, out / "skin-friction")


def plot_case(root, source, row, pressure, out):
    mesh, sim, prediction = load_case(root, source, row)
    truth = sim.features.y
    wall = sim.surface
    rings = wall_rings(sim.internal, np.flatnonzero(wall), limit=5)
    drag, ref_shear, clamped_shear = _force_attribution(sim, prediction, rings)
    cfd = np.asarray(drag["reference_coefficients"])
    forces = drag["counterfactuals"]
    np.testing.assert_allclose(cfd, row["reference_coefficients"], rtol=0, atol=1e-8)
    for step, key in (("no_slip", "coefficients"), ("raw", "raw_coefficients")):
        np.testing.assert_allclose(
            forces[step]["coefficients"], row["transolver"][key], rtol=0, atol=1e-8
        )
    np.testing.assert_allclose(
        np.asarray(forces["rings_0_to_1"]["coefficients"])[:, 1],
        np.asarray(forces["no_slip"]["coefficients"])[:, 1],
        rtol=0,
        atol=1e-10,
    )

    leading = sim.position[wall, 0].min()
    chord = np.ptp(sim.position[wall, 0])
    xy = (sim.position - [leading, 0]) / chord
    x, y = xy[mesh.wall_nodes].T
    paths = _wall_paths(x, mesh.aerofoil.lines)
    upper, lower = sorted(paths, key=lambda path: y[path].mean(), reverse=True)
    suction, high_pressure = (upper, lower) if cfd[0, 0] >= 0 else (lower, upper)
    branches = {
        f"Nominal {name} ({'upper' if path is upper else 'lower'})": path
        for name, path in (("suction", suction), ("pressure", high_pressure))
    }
    q = 0.5 * sim.inlet_velocity**2
    angle = np.rad2deg(sim.angle_of_attack)
    reynolds = sim.inlet_velocity * chord / sim.NU
    title = f"{angle:+.2f}° incidence  ·  Re = {reynolds / 1e6:.2f} million"
    target_out = out / row["case"]
    target_out.mkdir()
    contour_figures(mesh, xy, paths, truth, prediction, q, pressure, title, target_out)
    pressure_figure(
        mesh,
        xy,
        branches,
        truth[:, 2],
        prediction[:, 2],
        sim.inlet_velocity,
        drag,
        title,
        target_out,
    )
    stations = boundary_figure(
        mesh, sim, xy, branches, prediction, ref_shear, rings, title, target_out
    )
    skin = chordwise_cf(sim, ref_shear, clamped_shear, cfd[0, 0])
    skin_friction_figure(skin, drag, title, target_out)
    return {
        "case": row["case"],
        "title": title,
        "angle_deg": float(angle),
        "reynolds": float(reynolds),
        "forces": drag,
        "first_ring_median_distance_m": float(np.median(sim.features.x[rings == 1, 4])),
        "profiles": stations,
        "skin_friction": skin,
    }


def write_gallery(cases, source, pressure, out):
    nav = []
    sections = []
    for result in cases:
        case = escape(result["case"], quote=True)
        title = escape(result["title"])
        nav.append(f'<a href="#{case}">{result["angle_deg"]:+.2f}°</a>')
        figures = []
        for name, label in FIGURES.items():
            image = f"{case}/{name}.png"
            figures.append(
                f'<article><h3>{label}</h3><a href="{image}">'
                f'<img src="{image}" alt="{label}, {title}" loading="lazy"></a>'
                f'<p><a href="{image}">Full-size PNG</a> · '
                f'<a href="{case}/{name}.pdf">PDF</a></p></article>'
            )
        drag = result["forces"]
        ref = drag["reference_coefficients"]
        pred = drag["counterfactuals"]["no_slip"]["coefficients"]
        repair = drag["counterfactuals"]["rings_0_to_1"]["coefficients"]
        sections.append(
            f'<section id="{case}"><h2>{title}</h2><p class="case">{case}</p>'
            f"<p>CFD → Transolver &nbsp; "
            f"C<sub>L</sub> {ref[0][0]:.4f} → {pred[0][0]:.4f} &nbsp; · &nbsp; "
            f"C<sub>D</sub> {ref[1][0]:.4f} → {pred[1][0]:.4f} &nbsp; · &nbsp; "
            f"Viscous C<sub>D</sub> {ref[1][2]:.4f} → {pred[1][2]:.4f}"
            f" (ring repair {repair[1][2]:.4f})</p>"
            f'<div class="figures">{"".join(figures)}</div></section>'
        )
    evaluation = escape(source["evaluation_run"])
    field = "Cₚ" if pressure == "cp" else "kinematic pressure p"
    (out / "index.html").write_text(
        f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport"
content="width=device-width, initial-scale=1">
<title>Frozen Transolver · NACA flow fields</title>
<style>
body {{font: 16px/1.5 system-ui,sans-serif; color: #213348; background: #f3f6fa;
       max-width: 1240px; margin: auto; padding: 2rem 1.25rem}}
h1,h2,h3 {{line-height: 1.2; margin: .4rem 0}} h3 {{font-size: 1.05rem}}
a {{color: #164e85}} nav {{display: flex; gap: 1.25rem; margin: 1.1rem 0}}
section {{margin: 2rem 0}} .case {{font: .85rem monospace; overflow-wrap: anywhere}}
.figures {{display: grid; gap: 1rem;
            grid-template-columns: repeat(auto-fit,minmax(min(100%,300px),1fr))}}
article {{background: white; border: 1px solid #d5dfe9; border-radius: .4rem;
          padding: .75rem}}
article p {{margin: 0}} img {{width: 100%; display: block}}
</style>
<main>
<h1>Frozen Transolver on three official NACA cases</h1>
<p>AirfRANS evaluation {evaluation} · epoch 390 · <a href="cases.json">case data</a></p>
<nav aria-label="Incidence angle">{"".join(nav)}</nav>
<ol>
<li><b>Outer flow.</b> Compare {field}, speed and both velocity components on the
native cells. Each row shares a CFD and Transolver scale. Red error means the
network is high. Signed scales saturate above the 98th percentile of absolute
native-node error in each view.</li>
<li><b>Lift.</b> Negative Cₚ is drawn upwards on the surface panels. A positive
lower-minus-upper Cₚ produces an upward chord-normal pressure load. The titles
give the integrated lift in the inlet-flow frame. Cₚ uses
the stored OpenFOAM kinematic pressure divided by ½U∞².</li>
<li><b>Viscous drag.</b> Check the purple ring-1 markers just off the wall and
the signed skin-friction errors. Both inner profiles use CFD friction velocity
for wall units. The force, skin-friction and profile wall values use no-slip;
the contour maps use raw saved fields. The repair swaps only wall and first-ring
velocity to CFD and keeps predicted pressure. C<sub>f</sub> uses 20 chord bins
per side. Nominal side labels follow the sign of CFD lift.</li>
</ol>
{"".join(sections)}
</main></html>
""",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--pressure", choices=("cp", "p"), default="cp")
    args = parser.parse_args()
    if args.out is None and not os.environ.get("EXP_OUT"):
        parser.error("--out is required outside an exp run")
    out = args.out or Path(os.environ["EXP_OUT"])
    if args.out is not None:
        out.mkdir(parents=True, exist_ok=False)

    plt.switch_backend("Agg")
    plt.rcParams.update({"font.size": 10, "lines.linewidth": 1.55})
    selection = json.loads((args.bundle / "selection.json").read_text())
    source = selection["source"]
    cases = [
        plot_case(args.bundle, source, row, args.pressure, out)
        for row in selection["cases"]
    ]
    write_gallery(cases, source, args.pressure, out)
    (out / "cases.json").write_text(json.dumps(cases, indent=2, allow_nan=False) + "\n")
    metrics = {"source": source, "case_count": len(cases)}
    for case in cases:
        drag = case["forces"]
        force_steps = drag["counterfactuals"]
        metrics[case["case"]] = {
            "angle_deg": case["angle_deg"],
            "reynolds": case["reynolds"],
            "cfd_coefficients": drag["reference_coefficients"],
            "transolver_no_slip_coefficients": force_steps["no_slip"]["coefficients"],
            "rings_0_to_1_coefficients": force_steps["rings_0_to_1"]["coefficients"],
            "first_ring_median_distance_m": case["first_ring_median_distance_m"],
            "profile_stations": case["profiles"],
        }
    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )
    print(
        f"Generated {len(cases) * len(FIGURES)} figures in PNG and PDF"
        f" at {out / 'index.html'}"
    )


if __name__ == "__main__":
    main()
