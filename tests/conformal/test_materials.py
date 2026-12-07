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

from wakis import GridFIT3D, SolverFIT3D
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


def test_thin_layer_inside_edge(tmp_path):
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
    with pytest.warns(UserWarning, match="thinner than the mesh"):
        grid = GridFIT3D(
            *(0, 1) * 3,
            11,
            11,
            11,
            stl_solids={"layer": str(tmp_path / "layer.stl")},
            stl_materials={"layer": [eps_r, 1, 0]},
            geometry_mode="conformal",
            stl_method="legacy",
            verbose=0,
        )
    assert not grid.region_ids["primal"].any()
    solver = SolverFIT3D(grid, use_stl=True, verbose=0)
    eps = 1.0 / (solver.ieps.to_matrix("x")[:-1, 1:-1, 1:-1] * epsilon_0)
    expected = np.ones_like(eps)
    # STL vertices are stored in single precision.
    expected[4] = 1.0 / ((1.0 - t) + t / eps_r)
    np.testing.assert_allclose(eps, expected, rtol=1e-5)
    for d in "yz":
        eps = 1.0 / (solver.ieps.to_matrix(d)[1:-1, 1:-1, 1:-1] * epsilon_0)
        np.testing.assert_allclose(eps, 1.0)


def test_thin_conductor_fill(tmp_path):
    """A PEC plate of 30% of a cell lies between the node planes x = 0.4 and
    0.5 and spans the whole cross-section, so every node is in vacuum. One E
    DOF per edge cannot resolve the plate, so the cells around it are filled
    with PEC: the tangential E on both node planes is eliminated and the
    plate closes the box. A field started left of the plate never reaches
    the right half (without the fill the plate is transparent)."""
    x0 = 0.42  # inside the cell [0.4, 0.5]
    pv.Box(bounds=(x0, x0 + 0.03, -1, 2, -1, 2)).triangulate().save(
        tmp_path / "plate.stl"
    )
    with pytest.warns(UserWarning, match="thinner than the mesh"):
        grid = GridFIT3D(
            *(0, 1) * 3,
            11,
            11,
            11,
            stl_solids={"plate": str(tmp_path / "plate.stl")},
            stl_materials={"plate": "pec"},
            geometry_mode="conformal",
            verbose=0,
        )
    assert not grid.region_ids["primal"].any()
    solver = SolverFIT3D(
        grid, bc_low=["pec"] * 3, bc_high=["pec"] * 3, use_stl=True, verbose=0
    )
    for d in "yz":
        assert not solver.ieps.to_matrix(d)[4:6, 1:-1, 1:-1].any()

    # Random E on the active edges left of the plate (i < 4), then leapfrog.
    i = np.arange(3 * solver.N) % solver.N % grid.Nx
    active = solver.ieps.toarray() != 0
    rng = np.random.default_rng(0)
    solver.E.fromarray(rng.standard_normal(3 * solver.N) * active * (i < 4))
    for _ in range(200):
        solver.one_step()
    E = solver.E.toarray()
    assert np.abs(E[i < 4]).max() > 0.1
    assert not E[i >= 5].any()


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
    solver = SolverFIT3D(grid, use_stl=True, verbose=0)
    sigma_z = solver.sigma.to_matrix("z")[10, 10, :-1]  # edges k = 0 ... 19
    expected = np.zeros(20)
    expected[3:17] = sigma  # z from -0.7 to 0.7
    np.testing.assert_allclose(sigma_z, expected, rtol=1e-6)


@pytest.mark.parametrize("rod_type", ["pec", "normal"])
def test_wall_conductivity(pillbox_stls, rod_type):
    """A rod with sigma > 0 in the pillbox. As a PEC wall, its DOFs are
    eliminated: the conductivity update stays off and the time step keeps
    its CFL value. As a normal (lossy) material it switches the update on."""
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
        stl_materials={"cavity": [1.0, 1.0, 0.0], "rod": [1.0, 1.0, 1e3]},
        stl_material_types={"cavity": "normal", "rod": rod_type},
        bg_material_type="pec",
        geometry_mode="conformal",
        stl_method="legacy",
        verbose=0,
    )
    solver = SolverFIT3D(grid, bg="pec", use_stl=True, verbose=0)
    assert solver.use_conductivity == (rod_type == "normal")
    if rod_type == "pec":
        h = np.array([np.min(solver.dx), np.min(solver.dy), np.min(solver.dz)])
        cfl = solver.cfln / (c * np.sqrt(np.sum(1 / h**2)))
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
    solver = SolverFIT3D(grid, use_stl=True, verbose=0)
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
