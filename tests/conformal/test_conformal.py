# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
The conformal geometry in GridFIT3D and SolverFIT3D (``wakis.conformal``):
background material check and HDF5 persistence.
"""

import numpy as np
import pytest

from wakis import GridFIT3D, SolverFIT3D

from .helpers import (
    pec_solver,
    pillbox_grid,
)


@pytest.mark.parametrize(
    "declared, bg, valid",
    [
        ("pec", "pec", True),
        ("pec", [np.inf, 1.0, 0.0], True),
        ("normal", "vacuum", True),
        ("pec", "vacuum", False),
        ("normal", "pec", False),
        ("normal", "unknown_material", False),
        (None, "vacuum", True),
        (None, "pec", False),
    ],
)
def test_background_matches_grid(declared, bg, valid):
    """The solver background must match the background type the grid
    declared: a PEC type needs a PEC material (eps_r = inf) and vice
    versa. A conformal grid without bg_material_type traced its cuts with a
    normal background, so a PEC solver background is rejected."""
    grid = GridFIT3D(
        0, 1, 0, 1, 0, 1, 3, 3, 3,
        geometry_mode="conformal",
        bg_material_type=declared,
        verbose=0,
    )  # fmt: skip
    if valid:
        SolverFIT3D(grid, bg=bg, verbose=0)
    else:
        with pytest.raises(ValueError):
            SolverFIT3D(grid, bg=bg, verbose=0)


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
