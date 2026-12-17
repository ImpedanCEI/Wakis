"""Eigenmodes of the frequency-domain solver."""

import itertools

import numpy as np
import pytest
from scipy.constants import c

from wakis import GridFIT3D, SolverFrequencyDomain

A, B, L = 0.1, 0.08, 0.05
N_CELLS = (10, 8, 5)


def _discrete_k(index, cells, length):
    """FIT wavenumber of the standing wave with `index` half periods."""
    h = length / cells
    return 2 / h * np.sin(index * np.pi * h / (2 * length))


def _box_frequencies(periodic_z):
    """
    Exact eigenfrequencies of the FIT box, with multiplicity. PEC (or, by
    duality, PMC) walls: TE and TM modes (m, n, p) with at most one index
    zero, two modes if none is zero. Periodic z: k_z = 2/dz sin(pi p dz / L)
    for p in Z, with TM_mn (m, n >= 1) and TE_mn ((m, n) != (0, 0)).
    """
    frequencies = []
    for m, n in itertools.product(range(N_CELLS[0]), range(N_CELLS[1])):
        kt2 = _discrete_k(m, N_CELLS[0], A) ** 2 + _discrete_k(n, N_CELLS[1], B) ** 2
        if periodic_z:
            count = int(m >= 1 and n >= 1) + int(m + n >= 1)
            p_range = range(-(N_CELLS[2] // 2), (N_CELLS[2] + 1) // 2)
            kz = [_discrete_k(2 * p, N_CELLS[2], L) for p in p_range]
        else:
            kz = [_discrete_k(p, N_CELLS[2], L) for p in range(N_CELLS[2])]
        for p, k in enumerate(kz):
            if not periodic_z:
                zeros = (m == 0) + (n == 0) + (p == 0)
                count = {0: 2, 1: 1}.get(zeros, 0)
            frequencies += [c / (2 * np.pi) * np.sqrt(kt2 + k**2)] * count
    return np.sort(frequencies)


@pytest.mark.parametrize(
    "bc_low, bc_high, periodic_z",
    [
        (["pec"] * 3, ["pec"] * 3, False),
        (["pmc"] * 3, ["pmc"] * 3, False),
        (["pec", "pec", "periodic"], ["pec", "pec", "periodic"], True),
    ],
    ids=["pec", "pmc", "periodic_z"],
)
def test_box_eigenmodes(bc_low, bc_high, periodic_z):
    """
    The eigenfrequencies of an empty 10 x 8 x 5 cm box equal the exact
    discrete FIT frequencies of the box to rounding, for PEC walls, PMC
    walls (same spectrum by duality) and PEC walls with periodic z. This
    checks the system matrices and the elimination of the boundary DOFs.
    Static gradient fields of the curl-curl nullspace (omega ~ 0) are not
    physical modes and are skipped.
    """
    grid = GridFIT3D(0, A, 0, B, 0, L, *(n + 1 for n in N_CELLS), verbose=0)
    solver = SolverFrequencyDomain(grid, bc_low=bc_low, bc_high=bc_high, verbose=0)
    frequencies, _, _ = solver.solve_eigenmodes(n_modes=12, target_frequency=3e9)
    physical = frequencies[np.isfinite(frequencies) & (frequencies > 1e6)]

    expected = _box_frequencies(periodic_z)
    nearest = expected[np.argmin(abs(expected[None, :] - physical[:, None]), axis=1)]
    assert len(physical) >= 8
    np.testing.assert_allclose(physical, nearest, rtol=1e-9)


def test_eigenmode_fields():
    """
    eigenmode_fields returns the modes like FieldMonitor.get_components():
    {'Ex', 'Ey', 'Ez'} of shape (n_modes, Nx, Ny, Nz) in V/m. The TM110 mode
    of a PEC box has Ez = sin(pi x / a) sin(pi y / b), exactly at the nodes
    of the FIT grid, and no transverse E.
    """
    grid = GridFIT3D(0, A, 0, B, 0, L, *(n + 1 for n in N_CELLS), verbose=0)
    solver = SolverFrequencyDomain(
        grid, bc_low=["pec"] * 3, bc_high=["pec"] * 3, verbose=0
    )
    frequencies, modes, _ = solver.solve_eigenmodes(n_modes=4, target_frequency=2.4e9)
    fields = solver.eigenmode_fields(modes)

    shape = (len(frequencies), *(n + 1 for n in N_CELLS))
    assert {name: field.shape for name, field in fields.items()} == dict.fromkeys(
        ("Ex", "Ey", "Ez"), shape
    )

    tm110 = _box_frequencies(False)[0]
    n = np.nanargmin(abs(frequencies - tm110))
    ez = fields["Ez"][n][:, :, 0]  # first physical Ez edge layer
    x, y = np.meshgrid(grid.x, grid.y, indexing="ij")
    expected = np.sin(np.pi * x / A) * np.sin(np.pi * y / B)
    np.testing.assert_allclose(
        ez / ez[N_CELLS[0] // 2, N_CELLS[1] // 2], expected, atol=1e-8
    )
    assert np.abs(fields["Ex"][n]).max() < 1e-8 * np.abs(ez).max()
