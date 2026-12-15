"""Setup checks of the frequency-domain solver."""

import pytest

from wakis import GridFIT3D, SolverFrequencyDomain


def test_one_dimensional_setup_rejected():
    """With two single-cell periodic axes Ez has no curl coupling (1D)."""
    grid = GridFIT3D(0, 1, 0, 1, 0, 1, 2, 2, 5, verbose=0)
    with pytest.raises(NotImplementedError, match="two axes"):
        SolverFrequencyDomain(
            grid, bc_low=["periodic"] * 3, bc_high=["periodic"] * 3, verbose=0
        )


def test_memory_estimate():
    """
    The memory of one factorization is estimated as 1 kB * N^(4/3) for N
    unknowns, available before any solve.
    """
    grid = GridFIT3D(0, 1, 0, 1, 0, 1, 6, 6, 6, verbose=0)
    solver = SolverFrequencyDomain(
        grid, bc_low=["pec"] * 3, bc_high=["pec"] * 3, verbose=0
    )
    assert solver.memory_estimate == pytest.approx(
        1e3 * len(solver.free_E_idx) ** (4 / 3)
    )
