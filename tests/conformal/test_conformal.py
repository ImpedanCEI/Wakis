# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
The conformal geometry in GridFIT3D and SolverTD (``wakis.conformal``):
background material check and HDF5 persistence.
"""

import numpy as np
import pytest
from scipy.constants import epsilon_0

from wakis import GridFIT3D, SolverTD

from .helpers import (
    pec_solver,
    pillbox_grid,
)


@pytest.mark.parametrize(
    "grid_background, solver_bg, expected",
    [
        # Background set on the grid only: the solver takes it, the type is
        # inferred (PEC for eps_r = inf).
        (dict(background_material="pec"), None, ("pec", np.inf)),
        (dict(background_material=[2.0, 1.0, 0.0]), None, ("normal", 2.0)),
        (dict(), None, ("normal", 1.0)),
        # Given twice: allowed only if it agrees.
        (dict(background_material="pec"), "pec", ("pec", np.inf)),
        (dict(background_material="pec"), "vacuum", None),
        # Solver only: a conformal grid defaults to vacuum, which bg must match.
        (dict(), "vacuum", ("normal", 1.0)),
        (dict(), "pec", None),
        (dict(), [2.0, 1.0, 0.0], None),
        (dict(background_material="unknown_material"), None, None),
    ],
)
def test_background(grid_background, solver_bg, expected):
    """The background is set once, on the grid (background_material, with its type
    inferred from the material; vacuum by default), and the solver takes it
    from there. A background also given to the solver must agree with the
    grid; otherwise grid or solver raise."""

    def build():
        grid = GridFIT3D(
            0, 1, 0, 1, 0, 1, 3, 3, 3,
            geometry_mode="conformal",
            verbose=0,
            **grid_background,
        )  # fmt: skip
        return grid, SolverTD(grid, bg=solver_bg, verbose=0)

    if expected is None:
        with pytest.raises(ValueError):
            build()
        return
    grid, solver = build()
    assert grid.conformal.region_material_types[0] == expected[0]
    assert solver.eps_bg / epsilon_0 == pytest.approx(expected[1])


def test_grid_h5_stl_order(pillbox_stls, tmp_path):
    """A staircase grid saved to HDF5 loads as staircase and keeps the order
    of its STL solids, which sets their precedence where they overlap, also
    when it is not alphabetical."""
    path = str(tmp_path / "grid.h5")
    keys = ["rod", "cavity"]
    GridFIT3D(
        -0.1, 0.1, -0.1, 0.1, -0.1, 0.1, 5, 5, 5,
        stl_solids={key: pillbox_stls[key] for key in keys},
        stl_materials={key: "vacuum" for key in keys},
        verbose=0,
    ).save_to_h5(path)  # fmt: skip
    loaded = GridFIT3D(load_from_h5=path, verbose=0)
    assert loaded.geometry_mode == "staircase" and loaded.conformal is None
    assert list(loaded.stl_solids) == keys


def test_conformal_grid_h5_roundtrip(pillbox_stls, tmp_path):
    """A conformal grid saved to HDF5 and loaded again keeps its conformal
    options and gives a solver with identical cut-cell metrics and
    materials."""
    grid = pillbox_grid(
        pillbox_stls, "conformal", rod=True, n_cells=10,
        conformal_options={"area_floor": 0.2},
    )  # fmt: skip
    grid.save_to_h5(str(tmp_path / "grid.h5"))
    loaded = GridFIT3D(load_from_h5=str(tmp_path / "grid.h5"), verbose=0)
    assert loaded.conformal.options == grid.conformal.options

    original, reloaded = pec_solver(grid), pec_solver(loaded)
    for name in ("L", "iA", "ieps", "imu"):
        np.testing.assert_array_equal(
            getattr(original, name).toarray(), getattr(reloaded, name).toarray()
        )
