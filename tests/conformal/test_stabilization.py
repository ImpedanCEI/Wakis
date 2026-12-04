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

from wakis import GridFIT3D, SolverFIT3D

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
    """compute_stable_timestep() gives the exact leapfrog limit.

    On an uncut uniform grid it equals the analytic CFL limit. On a grid with
    conductor cut cells, time stepping stays bounded 2 % below dt_max and
    diverges 2 % above it. After time stepping, which releases the operators,
    it raises instead of failing on a missing attribute.
    """
    uncut = SolverFIT3D(GridFIT3D(0, 1, 0, 2, 0, 3, 9, 11, 13, verbose=0), verbose=0)
    result = uncut.compute_stable_timestep(verbose=False)
    assert result["dt_max"] == pytest.approx(result["dt_cfl"], rel=1e-6)

    solver = pec_solver(slanted_box_grid(tmp_path / "cav.stl"))
    dt_max = solver.compute_stable_timestep(verbose=False)["dt_max"]
    assert _field_growth(solver, 0.98 * dt_max) < 10.0
    growth = _field_growth(solver, 1.02 * dt_max)
    assert not np.isfinite(growth) or growth > 1e3
    with pytest.raises(RuntimeError, match="before time stepping"):
        solver.compute_stable_timestep(verbose=False)


def test_area_floor_stabilizes_cut_cells(tmp_path):
    """Tiny cut faces make the exact cut-cell update unstable at the default
    cfln = 0.5; raising them to the area floor restores stability. The
    edges eliminated with it are exactly the conductor-cut edges whose part
    in the cavity is shorter than conformal_min_edge_fraction (default: the
    floor, 0.1), and their electric DOFs are removed (ieps = 0)."""
    stl_file = tmp_path / "cav.stl"
    exact = pec_solver(slanted_box_grid(stl_file))
    floored = pec_solver(
        slanted_box_grid(stl_file, conformal_stabilization="area_floor")
    )
    assert not exact.compute_stable_timestep(verbose=False)["stable"]
    assert floored.compute_stable_timestep(verbose=False)["stable"]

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
    small = np.flatnonzero(cut & (share < grid.conformal_min_edge_fraction))
    assert len(small) > 0
    np.testing.assert_array_equal(np.sort(floored.eliminated_edges), small)
    assert np.all(floored.ieps.toarray()[small] == 0)


def test_stabilization_options():
    """Valid stabilization settings are stored; invalid ones are rejected."""

    def unit_grid(**kwargs):
        return GridFIT3D(0, 1, 0, 1, 0, 1, 3, 3, 3, verbose=0, **kwargs)

    grid = unit_grid(conformal_stabilization="area_floor")
    assert grid.conformal_area_floor == pytest.approx(0.1)
    assert grid.conformal_min_edge_fraction == pytest.approx(0.1)
    assert unit_grid().conformal_stabilization == "none"

    # Conformal settings are logged for reproducibility, staircase logs unchanged.
    conformal = unit_grid(
        geometry_mode="conformal", conformal_stabilization="area_floor"
    )
    assert conformal.logger.grid["geometry_mode"] == "conformal"
    assert conformal.logger.grid["conformal_area_floor"] == pytest.approx(0.1)
    assert conformal.logger.grid["conformal_method"] == "raytracing"
    assert "geometry_mode" not in grid.logger.grid

    for invalid in (
        dict(conformal_stabilization="snapping"),
        dict(conformal_stabilization="area_floor", conformal_stabilization_fraction=0),
        dict(conformal_stabilization="area_floor", conformal_min_edge_fraction=0.5),
        dict(conformal_method="unknown"),
    ):
        with pytest.raises(ValueError):
            unit_grid(**invalid)
