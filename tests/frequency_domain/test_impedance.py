"""Longitudinal impedance sweep of the frequency-domain solver."""

import importlib.util

import numpy as np
import pytest
from scipy.constants import c

from wakis import GridFIT3D, SolverFrequencyDomain, WakeSolver
from wakis.field_monitors import FieldMonitor


def test_beam_position():
    """
    The beam lies on the Ez grid line at (xsource, ysource), as for the
    time-domain beam source, and drives every physical Ez edge but not the
    zero-length ghost edge at the high z boundary.
    """
    # Nx, Ny, Nz count primal nodes: 8 x 8 x 6 cells.
    grid = GridFIT3D(-1.0, 1.0, -1.0, 1.0, 0.0, 1.0, 9, 9, 7, verbose=0)
    solver = SolverFrequencyDomain(
        grid,
        bc_low=["pec"] * 3,
        bc_high=["pec"] * 3,
        use_stl=False,
        verbose=0,
    )

    sources = []

    def capture(omega, source):
        sources.append(np.asarray(source).copy())
        return np.zeros(3 * solver.N, dtype=np.complex128)

    solver.solve = capture

    for xs, ys in ((0.0, 0.0), (0.5, -0.25)):
        sources.clear()
        solver.impedance_sweep(
            np.array([1e8]),
            wake=WakeSolver(beta=1.0, xsource=xs, ysource=ys, xtest=xs, ytest=ys),
        )

        ez = sources[0][2 * solver.N :].reshape(
            (solver.Nx, solver.Ny, solver.Nz), order="F"
        )
        i, j = np.argwhere(np.abs(ez).sum(axis=2) > 0)[0]

        # Ez(i, j, :) lies on the primal grid line (grid.x[i], grid.y[j]).
        assert grid.x[i] == xs
        assert grid.y[j] == ys

        # The beam drives every physical Ez edge and not the zero-length
        # ghost edge at the high z boundary.
        assert np.all(np.abs(ez[i, j, :-1]) > 0)
        assert ez[i, j, -1] == 0


BACKENDS = [
    False,
    pytest.param(
        True,
        marks=pytest.mark.skipif(
            importlib.util.find_spec("pypardiso") is None,
            reason="pypardiso not installed",
        ),
    ),
]


@pytest.mark.parametrize("use_pardiso", BACKENDS, ids=["scipy", "pardiso"])
def test_impedance_near_resonance(use_pardiso):
    """
    Two independent paths to the impedance of a lossless 10 x 8 x 5 cm PEC
    box near its TM110 resonance: the direct solve (impedance_sweep) and the
    modal expansion with that single eigenmode
    (eigenmode_longitudinal_impedance). Close to the pole the single mode
    dominates, so both agree up to the relative detuning. The impedance is
    purely reactive, and the field stored by a FieldMonitor reproduces it:
    Z = -sum Ez dz exp(+j k z) / I on the beam line. Run with SciPy's
    SuperLU and with MKL PARDISO.
    """
    a, b, length = 0.1, 0.08, 0.05
    grid = GridFIT3D(0, a, 0, b, 0, length, 11, 9, 6, verbose=0)
    solver = SolverFrequencyDomain(
        grid,
        bc_low=["pec"] * 3,
        bc_high=["pec"] * 3,
        use_pardiso=use_pardiso,
        verbose=0,
    )
    wake = WakeSolver(beta=1.0, xsource=a / 2, ysource=b / 2, xtest=a / 2, ytest=b / 2)

    frequencies, modes, _ = solver.solve_eigenmodes(n_modes=4, target_frequency=2.4e9)
    tm110 = np.nanargmin(abs(frequencies - 2.4e9))
    f_r = frequencies[tm110]
    detuned = f_r * (1 + np.array([-1e-6, 1e-6]))

    monitor = FieldMonitor(frequencies=detuned[:1])
    _, Z = solver.impedance_sweep(detuned, wake=wake, field_monitor=monitor)
    Z_mode, _ = solver.eigenmode_longitudinal_impedance(
        detuned, frequencies[[tm110]], modes[:, [tm110]], wake=wake
    )

    np.testing.assert_allclose(Z, Z_mode, rtol=1e-4)
    assert np.all(abs(Z.real) < 1e-8 * abs(Z))

    ez = monitor.get_components()["Ez"][0, 5, 4, :-1]
    k = 2 * np.pi * detuned[0] / c
    z = solver.tz[1 : solver.Nz]  # Ez at the primal edge midpoints
    dz = length / 5
    np.testing.assert_allclose(-np.sum(ez * dz * np.exp(1j * k * z)), Z[0], rtol=1e-10)
