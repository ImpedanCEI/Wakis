"""Setup checks and linear solvers of the frequency-domain solver."""

import importlib.util

import numpy as np
import pytest

from wakis import GridFIT3D, SolverFrequencyDomain

needs_pydiso = pytest.mark.skipif(
    importlib.util.find_spec("pydiso") is None, reason="pydiso not installed"
)


def test_one_dimensional_setup_rejected():
    """With two single-cell periodic axes Ez has no curl coupling (1D)."""
    grid = GridFIT3D(0, 1, 0, 1, 0, 1, 2, 2, 5, verbose=0)
    with pytest.raises(NotImplementedError, match="two axes"):
        SolverFrequencyDomain(
            grid, bc_low=["periodic"] * 3, bc_high=["periodic"] * 3, verbose=0
        )


@pytest.mark.parametrize(
    "use_pardiso, alpha",
    [(False, 1e3), pytest.param(True, 0.2e3, marks=needs_pydiso)],
    ids=["scipy", "pardiso"],
)
def test_memory_estimate(use_pardiso, alpha):
    """
    The memory of one factorization is estimated as alpha * N^(4/3) for N
    unknowns (1 kB SuperLU, 0.2 kB PARDISO), available before any solve.
    """
    grid = GridFIT3D(0, 1, 0, 1, 0, 1, 6, 6, 6, verbose=0)
    solver = SolverFrequencyDomain(
        grid,
        bc_low=["pec"] * 3,
        bc_high=["pec"] * 3,
        use_pardiso=use_pardiso,
        verbose=0,
    )
    assert solver.memory_estimate == pytest.approx(
        alpha * len(solver.free_E_idx) ** (4 / 3)
    )


@needs_pydiso
def test_pardiso_lossy():
    """
    PARDISO factors A as complex symmetric. On a lossy, periodic-in-z box
    (sigma > 0, so A is not purely imaginary) with a random current, its
    solution must equal SciPy's SuperLU to rounding.
    """
    grid = GridFIT3D(0, 0.1, 0, 0.08, 0, 0.05, 7, 6, 5, verbose=0)
    kwargs = dict(
        bc_low=["pec", "pec", "periodic"],
        bc_high=["pec", "pec", "periodic"],
        bg=[2.0, 1.0, 0.5],
        verbose=0,
    )
    scipy_solver = SolverFrequencyDomain(grid, use_pardiso=False, **kwargs)
    n = 3 * scipy_solver.N
    rng = np.random.default_rng(0)
    source = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    omega = 2 * np.pi * 2e9
    e_scipy = scipy_solver.solve(omega, source)
    e_pardiso = SolverFrequencyDomain(grid, use_pardiso=True, **kwargs).solve(
        omega, source
    )
    assert np.abs(e_scipy).max() > 0
    np.testing.assert_allclose(
        e_pardiso, e_scipy, rtol=0, atol=1e-10 * np.abs(e_scipy).max()
    )
