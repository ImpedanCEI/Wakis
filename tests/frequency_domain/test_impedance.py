"""Longitudinal and transverse impedance of the frequency-domain solver."""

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


def _box_tm110(use_pardiso=False):
    """Lossless 10 x 8 x 5 cm PEC box, its TM110 eigenpair and two
    frequencies detuned from it by 1e-6."""
    a, b, length = 0.1, 0.08, 0.05
    grid = GridFIT3D(0, a, 0, b, 0, length, 11, 9, 6, verbose=0)
    solver = SolverFrequencyDomain(
        grid,
        bc_low=["pec"] * 3,
        bc_high=["pec"] * 3,
        use_pardiso=use_pardiso,
        verbose=0,
    )
    frequencies, modes, _ = solver.solve_eigenmodes(n_modes=4, target_frequency=2.4e9)
    tm110 = np.nanargmin(abs(frequencies - 2.4e9))
    detuned = frequencies[tm110] * (1 + np.array([-1e-6, 1e-6]))
    return solver, frequencies[[tm110]], modes[:, [tm110]], detuned


@pytest.mark.parametrize("use_pardiso", BACKENDS, ids=["scipy", "pardiso"])
def test_impedance_near_resonance(use_pardiso):
    """
    Two independent paths to the impedance of a lossless 10 x 8 x 5 cm PEC
    box near its TM110 resonance: the direct solve (impedance_sweep) and the
    modal expansion with that single eigenmode
    (eigenmode_impedance). Close to the pole the single mode
    dominates, so both agree up to the relative detuning. The impedance is
    purely reactive, and the field stored by a FieldMonitor reproduces it:
    Z = -sum Ez dz exp(+j k z) / I on the beam line. Run with SciPy's
    SuperLU and with MKL PARDISO.
    """
    a, b, length = 0.1, 0.08, 0.05
    solver, f_mode, mode, detuned = _box_tm110(use_pardiso)
    wake = WakeSolver(beta=1.0, xsource=a / 2, ysource=b / 2, xtest=a / 2, ytest=b / 2)

    monitor = FieldMonitor(frequencies=detuned[:1])
    _, Z, _, _ = solver.impedance_sweep(detuned, wake=wake, field_monitor=monitor)
    Z_mode, _, _ = solver.eigenmode_impedance(detuned, f_mode, mode, wake=wake)

    np.testing.assert_allclose(Z, Z_mode, rtol=1e-4)
    assert np.all(abs(Z.real) < 1e-8 * abs(Z))

    ez = monitor.get_components()["Ez"][0, 5, 4, :-1]
    k = 2 * np.pi * detuned[0] / c
    z = solver.tz[1 : solver.Nz]  # Ez at the primal edge midpoints
    dz = length / 5
    np.testing.assert_allclose(-np.sum(ez * dz * np.exp(1j * k * z)), Z[0], rtol=1e-10)


def test_transverse_impedance():
    """
    Transverse impedance of the PEC box near TM110, from the Panofsky-Wenzel
    theorem Zx = (v / omega) dZ/dxtest. The single dominant mode has the
    discrete Ez = sin(pi x / a) sin(pi y / b) on the grid nodes, so the
    3-point derivative over the test lines at spacing h gives exactly
    Zx / Z = cot(pi xtest / a) sin(pi h / a) / (k h), and Zy = 0 at
    ytest = b / 2. The direct solve and the modal expansion agree, and a
    test position without neighbouring Ez lines is rejected.
    """
    a, b, h = 0.1, 0.08, 0.01
    solver, f_mode, mode, detuned = _box_tm110()
    xtest = 0.03
    wake = WakeSolver(beta=1.0, xsource=a / 2, ysource=b / 2, xtest=xtest, ytest=b / 2)

    _, Z, Zx, Zy = solver.impedance_sweep(detuned, wake=wake)
    _, Zx_mode, Zy_mode = solver.eigenmode_impedance(detuned, f_mode, mode, wake=wake)

    k = 2 * np.pi * detuned / c
    ratio = np.sin(np.pi * h / a) / (np.tan(np.pi * xtest / a) * k * h)
    np.testing.assert_allclose(Zx / Z, ratio, rtol=1e-4)
    np.testing.assert_allclose(Zx, Zx_mode, rtol=1e-4)
    assert np.all(abs(Zy) < 1e-4 * abs(Zx))
    assert np.all(abs(Zy_mode) < 1e-4 * abs(Zx))
    np.testing.assert_array_equal(wake.Zx, Zx)

    with pytest.raises(ValueError, match="each side"):
        solver.impedance_sweep(detuned, wake=WakeSolver(beta=1.0, xtest=0.0))


def test_skip_cells():
    """
    wake.skip_cells trims only the integration path of the test particle,
    as in time domain; the beam still drives the whole line. Near TM110 the
    single dominant mode has Ez constant along z, so trimming one cell at
    each end scales the impedance by sum_path exp(jkz) / sum_all exp(jkz),
    in the direct solve and in the modal expansion alike.
    """
    a, b = 0.1, 0.08
    solver, f_mode, mode, detuned = _box_tm110()
    full = WakeSolver(beta=1.0, xsource=a / 2, ysource=b / 2, xtest=a / 2, ytest=b / 2)
    trimmed = WakeSolver(
        beta=1.0, xsource=a / 2, ysource=b / 2, xtest=a / 2, ytest=b / 2, skip_cells=1
    )

    _, Z_full, _, _ = solver.impedance_sweep(detuned, wake=full)
    _, Z_trimmed, _, _ = solver.impedance_sweep(detuned, wake=trimmed)
    Z_mode, _, _ = solver.eigenmode_impedance(detuned, f_mode, mode, wake=trimmed)

    z = solver.tz[1 : solver.Nz]
    phase = np.exp(1j * np.outer(z, 2 * np.pi * detuned / c))
    np.testing.assert_allclose(
        Z_trimmed / Z_full, phase[1:-1].sum(axis=0) / phase.sum(axis=0), rtol=1e-4
    )
    np.testing.assert_allclose(Z_mode, Z_trimmed, rtol=1e-4)
