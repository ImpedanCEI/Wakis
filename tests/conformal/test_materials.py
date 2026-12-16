# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Effective materials at cut edges and faces (``wakis.conformal.materials``).
"""

import numpy as np
import pytest
import pyvista as pv
from scipy.constants import c, epsilon_0

from wakis import GridFIT3D, SolverTD
from wakis.conformal.intersections import flat_field_index

from .helpers import (
    ENGINES,
    L,
    R,
    convex_grid,
    edges,
    exact_edge_shares,
    exact_face_share,
    faces,
)


def test_thin_layer_inside_edge(tmp_path, capsys):
    """A dielectric layer of 5% of a cell lies between two node planes, so
    every node is in vacuum. The x-edges through it keep the layer as a part
    of their own: with the interface normal along x, their permittivity is
    the series value 1 / ((1 - t) + t / eps_r). All other edges stay in
    vacuum, and the layer is reported as a thin feature."""
    eps_r, t = 4.0, 0.05
    x0 = 0.42  # inside the cell [0.4, 0.5]
    pv.Box(bounds=(x0, x0 + t * 0.1, -1, 2, -1, 2)).triangulate().save(
        tmp_path / "layer.stl"
    )
    grid = GridFIT3D(
        *(0, 1) * 3,
        11,
        11,
        11,
        stl_solids={"layer": str(tmp_path / "layer.stl")},
        stl_materials={"layer": [eps_r, 1, 0]},
        geometry_mode="conformal",
        stl_method="legacy",
        verbose=1,
    )
    assert "thinner than the mesh" in capsys.readouterr().out
    assert not grid.conformal.region_ids["primal"].any()
    solver = SolverTD(grid, use_stl=True, verbose=0)
    eps = 1.0 / (solver.ieps.to_matrix("x")[:-1, 1:-1, 1:-1] * epsilon_0)
    expected = np.ones_like(eps)
    # STL vertices are stored in single precision.
    expected[4] = 1.0 / ((1.0 - t) + t / eps_r)
    np.testing.assert_allclose(eps, expected, rtol=1e-5)
    for d in "yz":
        eps = 1.0 / (solver.ieps.to_matrix(d)[1:-1, 1:-1, 1:-1] * epsilon_0)
        np.testing.assert_allclose(eps, 1.0)


@pytest.mark.parametrize("material", ["pec", "copper"])
@pytest.mark.parametrize("angle", [0, 40])
def test_thin_sheet_fill(tmp_path, capsys, angle, material):
    """A conducting plate of 30% of a cell spans the cross-section of a PEC
    box, either between the node planes x = 0.4 and 0.5 (every node in
    vacuum) or tilted about z (nodes inside the plate). One E DOF per edge
    cannot resolve the plate, so it is closed on the nearest node planes
    with its material and closes the box: a field started on one side
    does not reach the other side (without the fill the plate is
    transparent). PEC blocks it exactly. The one plane of copper edges
    passes a fraction of about 2 eps / (sigma dt) ~ 1e-9 per step."""
    centre = np.array([0.435, 0.5, 0.5])  # inside the cell [0.4, 0.5]
    plate = pv.Box(bounds=(-0.015, 0.015, -2, 2, -2, 2)).rotate_z(angle)
    plate.translate(centre).triangulate().save(tmp_path / "plate.stl")
    grid = GridFIT3D(
        *(0, 1) * 3,
        11,
        11,
        11,
        stl_solids={"plate": str(tmp_path / "plate.stl")},
        stl_materials={"plate": material},
        geometry_mode="conformal",
        verbose=1,
    )
    assert "thinner than the mesh" in capsys.readouterr().out
    assert grid.conformal.region_ids["primal"].any() == bool(angle)
    solver = SolverTD(
        grid, bc_low=["pec"] * 3, bc_high=["pec"] * 3, use_stl=True, verbose=0
    )

    # Distance of the E DOFs (edge midpoints) from the plate mid-plane; the
    # fill moves the plate by up to half a cell (0.05) to a node plane.
    xyz = np.meshgrid(grid.x, grid.y, grid.z, indexing="ij")
    nodes = np.stack([c.ravel(order="F") for c in xyz], axis=1)
    dofs = np.concatenate([nodes + 0.05 * np.eye(3)[c] for c in range(3)])
    normal = [np.cos(np.radians(angle)), np.sin(np.radians(angle)), 0.0]
    distance = (dofs - centre) @ normal

    # Random E on the active edges left of the plate, then leapfrog.
    left = (distance < -0.15) & (solver.ieps.toarray() != 0)
    rng = np.random.default_rng(0)
    solver.E.fromarray(rng.standard_normal(3 * solver.N) * left)
    for _ in range(int(6.0 / (c * solver.dt))):  # light travels 6 box lengths
        solver.one_step()
    E = solver.E.toarray()
    assert np.abs(E[left]).max() > 0.1
    assert np.abs(E[distance > 0.15]).max() < (1e-10 if material == "pec" else 1e-8)


def test_thin_sheet_bend(tmp_path):
    """A PEC plate of 30% of a cell bends by 90 degrees inside a PEC box:
    the part along z is closed on the node plane x = 0.4, the part along x
    on z = 0.6. The two planes join at the bend, so a field started in the
    quarter x > 0.5, z < 0.5 stays there."""
    plates = {
        "vertical": (0.42, 0.45, -2, 2, -2, 0.58),
        "horizontal": (0.42, 2, -2, 2, 0.55, 0.58),
    }
    for name, bounds in plates.items():
        pv.Box(bounds=bounds).triangulate().save(tmp_path / f"{name}.stl")
    grid = GridFIT3D(
        *(0, 1) * 3,
        11,
        11,
        11,
        stl_solids={name: str(tmp_path / f"{name}.stl") for name in plates},
        stl_materials={name: "pec" for name in plates},
        geometry_mode="conformal",
        verbose=0,
    )
    solver = SolverTD(
        grid, bc_low=["pec"] * 3, bc_high=["pec"] * 3, use_stl=True, verbose=0
    )
    # E DOFs at the edge midpoints.
    xyz = np.meshgrid(grid.x, grid.y, grid.z, indexing="ij")
    nodes = np.stack([c.ravel(order="F") for c in xyz], axis=1)
    dofs = np.concatenate([nodes + 0.05 * np.eye(3)[c] for c in range(3)])
    inside = (dofs[:, 0] > 0.5) & (dofs[:, 2] < 0.5)
    outside = (dofs[:, 0] < 0.35) | (dofs[:, 2] > 0.65)

    rng = np.random.default_rng(0)
    active = solver.ieps.toarray() != 0
    solver.E.fromarray(rng.standard_normal(3 * solver.N) * (inside & active))
    for _ in range(int(6.0 / (c * solver.dt))):  # light travels 6 box lengths
        solver.one_step()
    E = solver.E.toarray()
    assert np.abs(E[inside]).max() > 0.1
    assert np.abs(E[outside]).max() < 1e-10


def test_lossy_interface_on_node_plane(tmp_path):
    """A lossy box ends on the node planes z = +-0.7; in single precision its
    faces lie 1.2e-7 of an edge inside them, so the edges from 0.6 to 0.7
    keep a vanishing vacuum part. That part must not zero their series
    conductivity: all edges inside the box have the conductivity of the box,
    the edges outside none."""
    sigma = 5.0
    pv.Box(bounds=(-0.73, 0.73, -0.73, 0.73, -0.7, 0.7)).triangulate().save(
        tmp_path / "box.stl"
    )
    grid = GridFIT3D(
        *(-1, 1) * 3,
        21,
        21,
        21,
        stl_solids={"box": str(tmp_path / "box.stl")},
        stl_materials={"box": [1.0, 1.0, sigma]},
        geometry_mode="conformal",
        verbose=0,
    )
    solver = SolverTD(grid, use_stl=True, verbose=0)
    sigma_z = solver.sigma.to_matrix("z")[10, 10, :-1]  # edges k = 0 ... 19
    expected = np.zeros(20)
    expected[3:17] = sigma  # z from -0.7 to 0.7
    np.testing.assert_allclose(sigma_z, expected, rtol=1e-6)


@pytest.mark.parametrize("rod_type", ["pec", "normal"])
def test_wall_conductivity(pillbox_stls, rod_type):
    """A rod in the pillbox. As a PEC wall, its DOFs are eliminated: the
    conductivity update stays off and the time step keeps its CFL value
    (with min(cfln, sqrt(a_min)) for the cut faces), not the relaxation time. As
    a normal lossy material (sigma > 0) it switches the update on."""
    rod = "pec" if rod_type == "pec" else [1.0, 1.0, 1e3]
    grid = GridFIT3D(
        -1.1 * R,
        1.1 * R,
        -1.1 * R,
        1.1 * R,
        -L / 2,
        L / 2,
        9,
        9,
        5,
        stl_solids=pillbox_stls,
        stl_materials={"cavity": [1.0, 1.0, 0.0], "rod": rod},
        background_material="pec",
        geometry_mode="conformal",
        stl_method="legacy",
        verbose=0,
    )
    solver = SolverTD(grid, bg="pec", use_stl=True, verbose=0)
    assert solver.use_conductivity == (rod_type == "normal")
    if rod_type == "pec":
        h = np.array([np.min(solver.dx), np.min(solver.dy), np.min(solver.dz)])
        cfl = min(solver.cfln, solver.dt_factor) / (c * np.sqrt(np.sum(1 / h**2)))
        assert solver.dt == pytest.approx(cfl, rel=1e-6)


@pytest.mark.parametrize("engine", ENGINES)
def test_tilted_interface_tensor(tmp_path, engine):
    """A dielectric half-space (eps_r = 4) bounded by a tilted plane in
    vacuum. Every electric DOF takes the diagonal of the smoothing tensor,
    eps_ii = n_i^2 eps_perp + (1 - n_i^2) eps_par, with eps_perp the
    harmonic mean over its edge, eps_par the arithmetic mean over its dual
    face (both from their exact shares in the solid) and n the plane
    normal. The z-edges are parallel to the plane: only eps_par."""
    grid, _, normals, offsets = convex_grid("tilted_plane", tmp_path, engine)
    solver = SolverTD(grid, use_stl=True, verbose=0)
    eps = 1.0 / (solver.ieps.toarray() * epsilon_0)
    eps_r, normal = 4.0, normals[0] / np.linalg.norm(normals[0])
    N = solver.N
    for axis, direction in enumerate("xyz"):
        index, start, end = edges(grid, "primal", direction)
        edge_share, _ = exact_edge_shares(start, end, normals, offsets)
        flat = flat_field_index(grid, "primal", "edge", direction, index) - axis * N
        f = np.full(N, np.nan)
        f[flat] = edge_share

        index, corners = faces(grid, "dual", direction)
        face_share = np.array(
            [exact_face_share(c, normals, offsets)[0] for c in corners]
        )
        flat = flat_field_index(grid, "dual", "face", direction, index)
        a = np.full(N, np.nan)
        a[flat[flat >= 0] - axis * N] = face_share[flat >= 0]

        dof = np.isfinite(f) & np.isfinite(a)
        perp = 1.0 / ((1 - f[dof]) + f[dof] / eps_r)
        par = (1 - a[dof]) + a[dof] * eps_r
        expected = normal[axis] ** 2 * perp + (1 - normal[axis] ** 2) * par
        np.testing.assert_allclose(
            eps[axis * N : (axis + 1) * N][dof], expected, rtol=1e-5
        )
        assert np.any((a[dof] > 0) & (a[dof] < 1))
