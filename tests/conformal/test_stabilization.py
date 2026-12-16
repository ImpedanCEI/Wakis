# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Small cut-cell treatment (``wakis.conformal.stabilization``) and the
stable time step of the explicit update with cut cells.
"""

import numpy as np
import pytest

from wakis import GridFIT3D, SolverTD
from wakis.conformal.stabilization import stable_timestep

from .helpers import (
    pec_solver,
    slanted_box_grid,
)


def _field_growth(solver, dt, n_steps=3000):
    """Growth of a random initial E field after n_steps leapfrog steps."""
    rng = np.random.default_rng(0)
    active = solver.ieps.toarray() != 0  # PEC edges are not updated
    solver.E.fromarray(rng.standard_normal(3 * solver.N) * active)
    solver.H.fromarray(np.zeros(3 * solver.N))
    solver.dt = dt
    norm0 = np.linalg.norm(solver.E.toarray())
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(n_steps):
            solver.one_step()
    return np.linalg.norm(solver.E.toarray()) / norm0


def test_stable_timestep(tmp_path):
    """stable_timestep() gives the exact leapfrog limit.

    On an uncut uniform grid it equals the analytic CFL limit. On a grid with
    conductor cut cells, time stepping stays bounded 2 % below dt_max and
    diverges 2 % above it. After time stepping, which releases the operators,
    it raises instead of failing on a missing attribute.
    """
    uncut = SolverTD(GridFIT3D(0, 1, 0, 2, 0, 3, 9, 11, 13, verbose=0), verbose=0)
    result = stable_timestep(uncut, verbose=False)
    assert result["dt_max"] == pytest.approx(result["dt_cfl"], rel=1e-6)

    solver = pec_solver(slanted_box_grid(tmp_path / "cav.stl"))
    dt_max = stable_timestep(solver, verbose=False)["dt_max"]
    assert _field_growth(solver, 0.98 * dt_max) < 10.0
    growth = _field_growth(solver, 1.02 * dt_max)
    assert not np.isfinite(growth) or growth > 1e3
    with pytest.raises(RuntimeError, match="before time stepping"):
        stable_timestep(solver, verbose=False)


def test_area_floor_stabilizes_cut_cells(tmp_path):
    """Tiny cut faces lower the exact stability limit below the default
    cfln = 0.5 of the uncut grid; raising them to the area floor lifts it
    above. The default time step, min(cfln, sqrt(a_min)) * dt_CFL with a_min
    the smallest cut face fraction (the floor), is stable in both cases. The
    edges eliminated with the floor are exactly the conductor-cut edges whose
    part in the cavity is shorter than the min_edge_fraction option (default:
    the floor, 0.1), and their electric DOFs are removed (ieps = 0)."""
    stl_file = tmp_path / "cav.stl"
    exact = pec_solver(
        slanted_box_grid(stl_file, conformal_options={"stabilization": None})
    )
    floored = pec_solver(slanted_box_grid(stl_file))  # area floor by default
    result_exact = stable_timestep(exact, verbose=False)
    result = stable_timestep(floored, verbose=False)
    assert result_exact["dt_max"] < 0.5 * result_exact["dt_cfl"] < result["dt_max"]
    assert result_exact["stable"] and result["stable"]
    assert len(floored.grid.conformal.area_floored_faces) > 0
    assert floored.dt == pytest.approx(np.sqrt(0.1) * result["dt_cfl"])

    # Open share of every primal edge: its cut length over its full length
    # (zero for the ghost edge after the last node of each axis).
    grid = floored.grid
    full = []
    for axis, nodes in enumerate((grid.x, grid.y, grid.z)):
        shape = [1, 1, 1]
        shape[axis] = -1
        step = np.append(np.diff(nodes), 0.0).reshape(shape)
        full.append(np.broadcast_to(step, (grid.Nx, grid.Ny, grid.Nz)).ravel("F"))
    full = np.concatenate(full)
    share = floored.L.toarray() / np.where(full > 0, full, np.inf)
    cut = (share > 0) & (share < 1)
    small = np.flatnonzero(cut & (share < grid.conformal.min_edge_fraction))
    assert len(small) > 0
    np.testing.assert_array_equal(np.sort(grid.conformal.eliminated_edges), small)
    assert np.all(floored.ieps.toarray()[small] == 0)


def test_stabilization_options():
    """Valid stabilization settings are stored; invalid ones are rejected."""

    def unit_grid(options=None, geometry_mode="conformal"):
        return GridFIT3D(
            0, 1, 0, 1, 0, 1, 3, 3, 3, verbose=0,
            geometry_mode=geometry_mode, conformal_options=options,
        )  # fmt: skip

    grid = unit_grid()  # area floor by default
    assert grid.conformal.options == {
        "method": "raytracing",
        "tol": pytest.approx(1e-3),
        "stabilization": "area_floor",
        "area_floor": pytest.approx(0.1),
        "min_edge_fraction": pytest.approx(0.1),
    }
    assert unit_grid({"stabilization": None}).conformal.stabilization == "none"

    # Conformal settings are logged for reproducibility, staircase logs unchanged.
    assert grid.logger.grid["geometry_mode"] == "conformal"
    assert grid.logger.grid["conformal_options"] == grid.conformal.options
    staircase = unit_grid(geometry_mode="staircase")
    assert staircase.conformal is None
    assert "geometry_mode" not in staircase.logger.grid

    for invalid in (
        {"stabilization": "snapping"},
        {"area_floor": 0},
        {"min_edge_fraction": 0.5},
        {"method": "unknown"},
        {"tol": 0.5},
        {"floor": 0.1},  # unknown key
    ):
        with pytest.raises(ValueError):
            unit_grid(invalid)
    with pytest.raises(ValueError, match="requires geometry_mode"):
        unit_grid({"area_floor": 0.2}, geometry_mode="staircase")
