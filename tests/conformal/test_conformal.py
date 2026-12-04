# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
The conformal geometry in GridFIT3D and SolverFIT3D (``wakis.conformal``):
background material check and HDF5 persistence.
"""

import h5py
import numpy as np
import pytest
from scipy.constants import epsilon_0

from wakis import GridFIT3D, SolverFIT3D

from .helpers import (
    pec_solver,
    pillbox_grid,
)


@pytest.mark.parametrize(
    "grid_background, solver_bg, expected",
    [
        # Background set on the grid only: the solver takes it, the type is
        # inferred (PEC for eps_r = inf).
        (dict(bg_material="pec"), None, ("pec", np.inf)),
        (dict(bg_material=[2.0, 1.0, 0.0]), None, ("normal", 2.0)),
        (dict(bg_material_type="pec"), None, ("pec", np.inf)),
        (dict(), None, ("normal", 1.0)),
        # Given twice: allowed only if it agrees.
        (dict(bg_material="pec"), "pec", ("pec", np.inf)),
        (dict(bg_material="pec"), "vacuum", None),
        # Solver only: must match the type the conformal cuts were traced with.
        (dict(), "vacuum", ("normal", 1.0)),
        (dict(), "pec", None),
        (dict(bg_material_type="normal"), "pec", None),
        # Type and material contradict each other.
        (dict(bg_material="vacuum", bg_material_type="pec"), None, None),
        (dict(bg_material="unknown_material"), None, None),
        # Surface impedance walls are not supported yet.
        (dict(bg_material_type="sibc"), None, None),
    ],
)
def test_background(grid_background, solver_bg, expected):
    """The background is set once, on the grid (bg_material, with its type
    inferred or given by bg_material_type), and the solver takes it from
    there. A background also given to the solver must agree with the grid;
    otherwise grid or solver raise."""

    def build():
        grid = GridFIT3D(
            0, 1, 0, 1, 0, 1, 3, 3, 3,
            geometry_mode="conformal",
            verbose=0,
            **grid_background,
        )  # fmt: skip
        return grid, SolverFIT3D(grid, bg=solver_bg, verbose=0)

    if expected is None:
        with pytest.raises(ValueError):
            build()
        return
    grid, solver = build()
    assert (grid.bg_material_type or "normal") == expected[0]
    assert solver.eps_bg / epsilon_0 == pytest.approx(expected[1])


def test_sibc_not_supported(pillbox_stls):
    """Surface impedance walls are not supported yet: an STL solid typed
    "sibc" is rejected instead of being treated as PEC."""
    with pytest.raises(ValueError, match="surface impedance"):
        GridFIT3D(
            0, 1, 0, 1, 0, 1, 3, 3, 3,
            stl_solids={"cavity": pillbox_stls["cavity"]},
            stl_materials={"cavity": [1.0, 1.0, 5.8e7]},
            stl_material_types={"cavity": "sibc"},
            geometry_mode="conformal",
            verbose=0,
        )  # fmt: skip


def test_grid_h5_without_stl_tol(tmp_path):
    """Grid files written before stl_tol was stored (and by upstream since
    it was removed there) load: stl_tol takes its default, and a staircase
    grid without STL solids does not rebuild conformal geometry."""
    path = str(tmp_path / "grid.h5")
    GridFIT3D(0, 1, 0, 1, 0, 1, 5, 5, 5, verbose=0).save_to_h5(path)
    with h5py.File(path, "a") as hf:
        del hf.attrs["stl_tol"]
    loaded = GridFIT3D(load_from_h5=path, verbose=0)
    assert loaded.geometry_mode == "staircase"
    assert loaded.stl_tol == 1e-3


def test_conformal_grid_h5_roundtrip(pillbox_stls, tmp_path):
    """A conformal grid saved to HDF5 and loaded again gives a solver with
    identical cut-cell metrics and materials."""
    grid = pillbox_grid(pillbox_stls, "conformal", rod=True, n_cells=10)
    grid.save_to_h5(str(tmp_path / "grid.h5"))
    loaded = GridFIT3D(load_from_h5=str(tmp_path / "grid.h5"), verbose=0)

    original, reloaded = pec_solver(grid), pec_solver(loaded)
    for name in ("L", "iA", "ieps", "imu"):
        np.testing.assert_array_equal(
            getattr(original, name).toarray(), getattr(reloaded, name).toarray()
        )
