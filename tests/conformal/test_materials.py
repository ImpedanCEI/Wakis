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

from .helpers import (
    L,
    R,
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
