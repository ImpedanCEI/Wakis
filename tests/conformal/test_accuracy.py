# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Accuracy of the conformal scheme against analytic cavity modes: the
PEC pillbox, with a dielectric rod, against the staircase geometry, and
its convergence.
"""

import numpy as np
import pytest
from scipy.constants import c
from scipy.optimize import brentq
from scipy.special import j0, j1, jn_zeros, y0, y1

from wakis import SolverFIT3D, WakeSolver

from .helpers import (
    ROD_EPS,
    ROD_R,
    L,
    R,
    pillbox_grid,
)


def _f_tm01p(p, rod=False):
    """Exact frequency of the TM01p mode of the pillbox.

    Fields vary as cos(p pi z / L). Without the rod this is
    f = c / (2 pi) sqrt((j01 / R)^2 + (p pi / L)^2). With the full-length
    coaxial rod, azimuthally symmetric TM modes stay decoupled from TE modes:
    Ez = J0(q1 r) in the rod and J0(q2 r) Y0(q2 R) - Y0(q2 r) J0(q2 R) in
    vacuum, with q1^2 = eps_r k^2 - b^2, q2^2 = k^2 - b^2, b = p pi / L.
    Ez and H_phi = j omega eps / q^2 dEz/dr are continuous at r = ROD_R.
    """
    b = p * np.pi / L
    f_empty = np.hypot(jn_zeros(0, 1)[0] / R, b) * c / (2 * np.pi)
    if not rod:
        return f_empty

    def mismatch(f):
        k = 2 * np.pi * f / c
        q1, q2 = np.sqrt(ROD_EPS * k**2 - b**2), np.sqrt(k**2 - b**2)
        outer = j0(q2 * ROD_R) * y0(q2 * R) - y0(q2 * ROD_R) * j0(q2 * R)
        outer_slope = -q2 * (j1(q2 * ROD_R) * y0(q2 * R) - y1(q2 * ROD_R) * j0(q2 * R))
        return (ROD_EPS / q1) * j1(q1 * ROD_R) * outer + outer_slope * j0(
            q1 * ROD_R
        ) / q2**2

    # The rod lowers the frequency, at most to the fully filled value; q2
    # must stay real (above the vacuum cutoff of the z standing wave).
    f_low = max(f_empty / np.sqrt(ROD_EPS), 1.01 * b * c / (2 * np.pi))
    return brentq(mismatch, f_low, f_empty)


_mode_cache = {}


def _mode_errors(stls, tmp_dir, geometry_mode, rod=False, n_cells=20, use_gpu=False):
    """Relative errors of the simulated TM010 and TM011 frequencies against
    the analytic ones, and both frequency pairs (simulated, analytic).

    The frequencies are the peaks of the longitudinal impedance of an
    on-axis beam. PEC walls make the modes undamped, so the truncated wake
    gives symmetric peaks centred on the mode frequencies.
    """
    key = (geometry_mode, rod, n_cells, use_gpu)
    if key in _mode_cache:
        return _mode_cache[key]

    grid = pillbox_grid(stls, geometry_mode, rod, n_cells)
    wake = WakeSolver(
        q=1e-9,
        sigmaz=0.03,
        beta=1.0,
        save=False,
        results_folder=f"{tmp_dir}/",
        Ez_file=f"{tmp_dir}/Ez_{geometry_mode}_{rod}_{n_cells}.h5",
        verbose=0,
    )
    solver = SolverFIT3D(
        grid,
        wake,
        bc_low=["pec"] * 3,
        bc_high=["pec"] * 3,
        use_stl=True,
        bg="pec",
        dtype=np.float64,
        use_gpu=use_gpu,
        verbose=0,
    )
    solver.wakesolve(wakelength=10.0, plot=False)
    wake.calc_long_Z(samples=20001, fmax=2.5e9)

    f, Z = np.asarray(wake.f), np.abs(wake.Z)
    f_exact = np.array([_f_tm01p(p, rod) for p in (0, 1)])
    f_sim = np.empty(2)
    for p in (0, 1):
        window = np.abs(f - f_exact[p]) < 0.05 * f_exact[p]
        f_sim[p] = f[window][np.argmax(Z[window])]

    _mode_cache[key] = (f_sim / f_exact - 1, f_sim, f_exact)
    return _mode_cache[key]


def test_pillbox_frequency(pillbox_stls, tmp_path, use_gpu, plot_comparison):
    """TM010 of the empty PEC pillbox.

    With R spanning only about 9.5 cells, the conformal error is about
    0.25 %; the staircase error is about 3.9 %.
    """
    errors, f_sim, f_exact = _mode_errors(
        pillbox_stls, tmp_path, "conformal", use_gpu=use_gpu
    )
    plot_comparison(f_sim, f_exact, "TM010, TM011 frequency [Hz]")
    assert abs(errors[0]) < 5e-3


def test_dielectric_rod_frequency(pillbox_stls, tmp_path, use_gpu, plot_comparison):
    """TM010 and TM011 of the pillbox with a coaxial dielectric rod.

    Checks the conformal materials at a curved dielectric/vacuum interface.
    TM010 has only Ez, parallel to the rod surface (measured error 0.14 %).
    The radial E field of TM011 crosses the rod surface, so it also tests
    the edges cut by the interface whose dual face is not cut (measured
    0.71 %; 0.93 % when those edges kept staircase materials; 2.7 % with
    the staircase geometry).
    """
    errors, f_sim, f_exact = _mode_errors(
        pillbox_stls, tmp_path, "conformal", rod=True, use_gpu=use_gpu
    )
    plot_comparison(f_sim, f_exact, "TM010, TM011 frequency with rod [Hz]")
    assert abs(errors[0]) < 5e-3
    assert abs(errors[1]) < 8e-3


def test_conformal_beats_staircase(pillbox_stls, tmp_path, use_gpu, plot_comparison):
    """On the same coarse mesh, conformal cuts reduce the TM010 error at
    least threefold compared with the staircase geometry
    (measured: about sixteenfold)."""
    conformal, f_conformal, f_exact = _mode_errors(
        pillbox_stls, tmp_path, "conformal", use_gpu=use_gpu
    )
    staircase, f_staircase, _ = _mode_errors(
        pillbox_stls, tmp_path, "staircase", use_gpu=use_gpu
    )
    plot_comparison(f_staircase, f_exact, "staircase TM010, TM011 frequency [Hz]")
    assert abs(conformal[0]) < 0.3 * abs(staircase[0])


@pytest.mark.slow
def test_pillbox_convergence(pillbox_stls, tmp_path, use_gpu, plot_comparison):
    """Halving the cell size reduces the conformal TM010 error with an order
    above 1.5 (measured: about 2.2, second-order accurate boundary)."""
    coarse, _, _ = _mode_errors(pillbox_stls, tmp_path, "conformal", use_gpu=use_gpu)
    fine, f_fine, f_exact = _mode_errors(
        pillbox_stls, tmp_path, "conformal", n_cells=40, use_gpu=use_gpu
    )
    plot_comparison(f_fine, f_exact, "TM010, TM011 frequency, twice finer [Hz]")
    assert np.log2(abs(coarse[0]) / abs(fine[0])) > 1.5
