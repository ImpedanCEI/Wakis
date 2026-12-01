# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Conformal geometry with MPI domain decomposition. Each rank builds the
conformal geometry for its own z slab; the result must equal the serial run.

Run with several ranks, e.g.
mpiexec -n 2 python -m pytest tests/conformal/test_mpi.py
"""

import numpy as np
import pytest
from scipy.constants import c

from wakis import SolverFIT3D
from wakis.sources import Beam

from .helpers import pillbox_grid


def _run(grid, use_mpi, n_steps):
    """Excite the pillbox with an on-axis beam and run n_steps steps."""
    solver = SolverFIT3D(
        grid,
        bc_low=["pec"] * 3,
        bc_high=["pec"] * 3,
        use_stl=True,
        use_mpi=use_mpi,
        dtype=np.float64,
        verbose=0,
    )
    sigmaz = 0.02
    beam = Beam(
        q=1e-9, sigmaz=sigmaz, beta=1.0, xsource=0.0, ysource=0.0, ti=3 * sigmaz / c
    )
    for n in range(n_steps):
        beam.update(solver, n * solver.dt)
        solver.one_step()
    return solver


def test_mpi_matches_serial(pillbox_stls):
    """The conformal pillbox with a dielectric rod (PEC cuts and dielectric
    interfaces), driven by an on-axis beam: after 300 steps, the E and H
    fields gathered from the MPI slabs equal those of the serial run, so the
    conformal geometry built per slab matches the global one, also at the
    slab boundaries."""
    MPI = pytest.importorskip("mpi4py.MPI")
    if MPI.COMM_WORLD.Get_size() < 2:
        pytest.skip("run with several MPI ranks (mpiexec -n 2)")

    n_steps = 300
    distributed = _run(
        pillbox_grid(pillbox_stls, "conformal", rod=True, n_cells=16, use_mpi=True),
        True,
        n_steps,
    )
    serial = _run(
        pillbox_grid(pillbox_stls, "conformal", rod=True, n_cells=16), False, n_steps
    )
    assert distributed.dt == serial.dt
    for name in ("E", "H"):
        gathered = distributed.mpi_gather_asField(name)
        if distributed.rank == 0:
            reference = getattr(serial, name).toarray()
            scale = np.max(np.abs(reference))
            assert scale > 0
            np.testing.assert_allclose(
                gathered.toarray(), reference, rtol=0, atol=1e-10 * scale, err_msg=name
            )
