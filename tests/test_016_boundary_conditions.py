"""FIT boundary modes, periodic wave propagation, and longitudinal Mur ABC."""

import numpy as np
import pytest
from scipy.constants import c

from wakis import GridFIT3D, Solver, SolverFIT3D, SolverTD
from wakis.sources import Pulse


def make_solver(bcs=None, **kwargs):
    grid = GridFIT3D(0, 1, 0, 1, 0, 1, 4, 5, 6, verbose=0)
    bcs = ["periodic"] * 3 if bcs is None else bcs
    return SolverTD(grid, bc_low=bcs.copy(), bc_high=bcs.copy(), verbose=0, **kwargs)


@pytest.mark.parametrize("solver_class", [Solver, SolverTD])
@pytest.mark.parametrize("axis,name", enumerate("xyz"))
def test_nonperiodic_derivative_stops_at_boundary(axis, name, solver_class):
    """Forward differences reach the boundary node without crossing it."""
    grid = GridFIT3D(0, 1, 0, 1, 0, 1, 4, 5, 6, verbose=0)
    solver = solver_class(grid, bc_low=["pec"] * 3, bc_high=["pec"] * 3, verbose=0)
    shape = (solver.Nx, solver.Ny, solver.Nz)
    values = np.random.default_rng(1).normal(size=shape)
    expected = np.zeros(shape)
    interior = [slice(None)] * 3
    neighbor = [slice(None)] * 3
    interior[axis] = slice(None, -1)
    neighbor[axis] = slice(1, None)
    expected[tuple(interior)] = values[tuple(neighbor)] - values[tuple(interior)]

    derivative = getattr(solver, "P" + name)
    np.testing.assert_allclose(
        derivative @ values.ravel(order="F"), expected.ravel(order="F")
    )


def test_legacy_solver_constructor(capsys):
    """Only the old constructor prints a migration notice."""
    from wakis.solverTD import SolverFIT3D as LegacySolver
    from wakis.solverTD import SolverTD as ModuleSolverTD

    grid = GridFIT3D(0, 1, 0, 1, 0, 1, 4, 5, 6, verbose=0)
    assert SolverFIT3D is LegacySolver
    assert SolverTD is ModuleSolverTD
    solver = SolverFIT3D(grid, verbose=0)
    solver.one_step()
    assert isinstance(solver, SolverTD)
    notice = capsys.readouterr().out
    assert "[!]" in notice and "SolverTD" in notice

    SolverTD(grid, verbose=0).one_step()
    assert not capsys.readouterr().out


def test_solver_grid_coordinates():
    """Solver aliases coordinates and copies dual metrics for boundary setup."""
    grid = GridFIT3D(
        x=np.array([0.0, 0.2, 1.0]),
        y=np.array([0.0, 0.4, 1.0]),
        z=np.array([0.0, 0.3, 1.0]),
        verbose=0,
    )
    solver = SolverFIT3D(grid, bc_low=["pec"] * 3, bc_high=["pec"] * 3, verbose=0)
    for name in "xyz":
        assert getattr(solver, name) is getattr(grid, name)
        assert getattr(solver, "t" + name) is getattr(grid, "t" + name)
        assert getattr(solver, "d" + name) is getattr(grid, "d" + name)
        assert len(getattr(solver, name)) == getattr(solver, "N" + name)
        assert len(getattr(solver, "t" + name)) == getattr(solver, "N" + name) + 1
        np.testing.assert_allclose(
            getattr(solver, "td" + name), np.diff(getattr(solver, "t" + name))
        )
    for name in ("tL", "itA"):
        np.testing.assert_array_equal(
            getattr(solver, name).toarray(), getattr(grid, name).toarray()
        )


@pytest.mark.parametrize("boundaries", [("periodic", "pmc"), ("pmc", "periodic")])
def test_grid_reuse(boundaries):
    """Reusing a graded grid preserves metrics and independent field evolution."""
    coordinates = dict(
        x=np.array([0.0, 0.2, 1.0]),
        y=np.array([0.0, 0.4, 1.0]),
        z=np.array([0.0, 0.3, 1.0]),
        verbose=0,
    )
    grid = GridFIT3D(**coordinates)
    metrics = {name: getattr(grid, name).toarray().copy() for name in ("tL", "itA")}
    solvers = [
        SolverFIT3D(grid, bc_low=[bc] * 3, bc_high=[bc] * 3, verbose=0)
        for bc in boundaries
    ]
    for name, expected in metrics.items():
        np.testing.assert_array_equal(getattr(grid, name).toarray(), expected)

    initial = np.random.default_rng(1).normal(size=3 * grid.Nx * grid.Ny * grid.Nz)
    for bc, solver in zip(boundaries, solvers):
        reference = SolverFIT3D(
            GridFIT3D(**coordinates),
            bc_low=[bc] * 3,
            bc_high=[bc] * 3,
            verbose=0,
        )
        for axis in "xyz":
            np.testing.assert_allclose(
                getattr(solver, "td" + axis), getattr(reference, "td" + axis)
            )
        for simulation in (solver, reference):
            simulation.E.fromarray(initial.copy())
            for _ in range(3):
                simulation.one_step()
        for field in ("E", "H"):
            np.testing.assert_allclose(
                getattr(solver, field).toarray(), getattr(reference, field).toarray()
            )


def test_constant_fields_survive_periodic_first_step():
    """Constant physical fields stay constant after periodic seam syncing."""
    solver = make_solver()
    solver.E.array[:] = 2.0
    solver.H.array[:] = 3.0
    solver.one_step()
    for component in "xyz":
        np.testing.assert_allclose(
            solver.E.to_matrix(component)[:-1, :-1, :-1], 2.0, atol=1e-12
        )
        np.testing.assert_allclose(
            solver.H.to_matrix(component)[:-1, :-1, :-1], 3.0, atol=1e-12
        )


def _longitudinal_harris_probe(boundary):
    """Return a probe trace for a transverse pulse in a 1-D-like domain."""
    grid = GridFIT3D(0, 0.02, 0, 0.02, 0, 1, 2, 2, 80, verbose=0)
    solver = SolverFIT3D(
        grid,
        bc_low=["periodic", "periodic", boundary],
        bc_high=["periodic", "periodic", boundary],
        verbose=0,
    )
    source = Pulse(
        field="Ex",
        xs=slice(0, solver.Nx),
        ys=slice(0, solver.Ny),
        zs=30,
        shape="harris",
        L=0.12,
    )
    trace = np.empty(280)
    for step in range(len(trace)):
        source.update(solver, step * solver.dt)
        solver.one_step()
        trace[step] = solver.E[0, 0, 8, "x"]
    return trace


def test_longitudinal_harris_pulse_reflection():
    """PEC returns the wave energy while first-order Mur absorbs most of it."""
    traces = {
        boundary: _longitudinal_harris_probe(boundary)
        for boundary in ("pec", "pmc", "periodic", "abc")
    }

    # All boundaries see the same incident pulse before its return.
    for trace in traces.values():
        assert trace[65:85].max() > 0.8

    # A tangential electric field reflects with opposite sign at PEC and the
    # same sign at PMC.  A periodic face has no conductor-style return here.
    assert traces["pec"][105:125].min() < -0.7
    assert traces["pmc"][105:125].max() > 0.7
    assert np.abs(traces["periodic"][105:125]).max() < 0.1

    # The periodic wave subsequently reaches the probe after wrapping around.
    assert traces["periodic"][155:175].max() > 0.6

    # The incident and first returned pulses occupy separate time windows at
    # this probe. For the same plane wave, sum(E²) is proportional to energy.
    incident_pec = np.sum(traces["pec"][48:98] ** 2)
    reflected_pec = np.sum(traces["pec"][98:148] ** 2)
    np.testing.assert_allclose(reflected_pec / incident_pec, 1.0, rtol=0.03)

    incident_abc = np.sum(traces["abc"][48:98] ** 2)
    reflected_abc = np.sum(traces["abc"][98:148] ** 2)
    assert reflected_abc / incident_abc < 0.02


@pytest.mark.parametrize(
    "axis,components,low_coeff,high_coeff",
    [
        (0, "yz", "abc_x_low_coeff", "abc_x_high_coeff"),
        (1, "xz", "abc_y_low_coeff", "abc_y_high_coeff"),
        (2, "xy", "abc_z_low_coeff", "abc_z_high_coeff"),
    ],
)
def test_abc_applies_mur_to_tangential_electric_field(
    axis, components, low_coeff, high_coeff
):
    """Both faces of each axis use current interiors and prior E planes."""
    grid = GridFIT3D(0, 1, 0, 1, 0, 1, 4, 5, 6, verbose=0)
    bc = ["periodic", "periodic", "periodic"]
    bc[axis] = "abc"
    solver = SolverFIT3D(grid, bc_low=bc.copy(), bc_high=bc.copy(), verbose=0)

    rng = np.random.default_rng(42)
    solver.E.array[:] = rng.normal(size=solver.E.array.size)
    solver.H.array[:] = rng.normal(size=solver.H.array.size)
    old_E = {d: solver.E.to_matrix(d).copy() for d in "xyz"}
    solver.one_step()
    active = np.ones((solver.Nx, solver.Ny, solver.Nz), dtype=bool)
    for periodic_axis, boundary in enumerate(bc):
        if boundary == "periodic":
            high = [slice(None)] * 3
            high[periodic_axis] = -1
            active[tuple(high)] = False

    for d in components:
        values = solver.E.to_matrix(d)
        low_boundary = [slice(None)] * 3
        low_interior = [slice(None)] * 3
        high_boundary = [slice(None)] * 3
        high_interior = [slice(None)] * 3
        low_boundary[axis] = 0
        low_interior[axis] = 1
        high_boundary[axis] = -1
        high_interior[axis] = -2
        low_boundary = tuple(low_boundary)
        low_interior = tuple(low_interior)
        high_boundary = tuple(high_boundary)
        high_interior = tuple(high_interior)
        expected_low = old_E[d][low_interior] + getattr(solver, low_coeff) * (
            values[low_interior] - old_E[d][low_boundary]
        )
        expected_high = old_E[d][high_interior] + getattr(solver, high_coeff) * (
            values[high_interior] - old_E[d][high_boundary]
        )
        np.testing.assert_allclose(
            values[low_boundary][active[low_boundary]],
            expected_low[active[low_boundary]],
        )
        np.testing.assert_allclose(
            values[high_boundary][active[high_boundary]],
            expected_high[active[high_boundary]],
        )


def test_abc_does_not_modify_metric_operators():
    """Mur is a field update, so it leaves FIT metrics unchanged."""
    abc_grid = GridFIT3D(0, 1, 0, 1, 0, 1, 4, 4, 4, verbose=0)
    reference_grid = GridFIT3D(0, 1, 0, 1, 0, 1, 4, 4, 4, verbose=0)
    abc = SolverFIT3D(
        abc_grid,
        bc_low=["periodic", "periodic", "abc"],
        bc_high=["periodic", "periodic", "abc"],
        verbose=0,
    )
    reference = SolverFIT3D(
        reference_grid,
        bc_low=["periodic", "periodic", "pmc"],
        bc_high=["periodic", "periodic", "pmc"],
        verbose=0,
    )
    np.testing.assert_array_equal(abc.tDs.diagonal(), reference.tDs.diagonal())
    np.testing.assert_array_equal(abc.itDa.diagonal(), reference.itDa.diagonal())


def test_abc_shared_edges_notice(capsys):
    """Multi-axis Mur faces report that their shared edges are order dependent."""
    grid = GridFIT3D(0, 1, 0, 1, 0, 1, 4, 4, 4, verbose=0)
    SolverTD(
        grid,
        bc_low=["abc", "abc", "periodic"],
        bc_high=["abc", "abc", "periodic"],
        verbose=0,
    )
    notice = capsys.readouterr().out
    assert "[!]" in notice and "share edges" in notice


@pytest.mark.parametrize("axis,component", [(0, "z"), (1, "x"), (2, "y")])
def test_periodic_wave_mode(axis, component):
    """A periodic Fourier mode follows the discrete dispersion on every axis."""
    coordinates = [np.array([0.0, 0.01]) for _ in range(3)]
    coordinates[axis] = np.linspace(0.0, 0.05, 11)
    grid = GridFIT3D(x=coordinates[0], y=coordinates[1], z=coordinates[2], verbose=0)
    solver = SolverFIT3D(grid, verbose=0)
    profile = np.cos(2 * np.pi * coordinates[axis] / 0.05)
    shape = [1, 1, 1]
    shape[axis] = len(profile)
    solver.E[:, :, :, component] = profile.reshape(shape)

    dx = 0.05 / 10
    omega = 2 * c / dx * np.sin(np.pi / 10)
    previous, amplitude = 1.0, 1.0
    line = [0, 0, 0]
    line[axis] = slice(None)
    for step in range(4):
        solver.one_step()
        if step == 0:
            next_amplitude = 1 - (solver.dt * omega) ** 2
        else:
            next_amplitude = (2 - (solver.dt * omega) ** 2) * amplitude - previous
        expected = next_amplitude * profile
        np.testing.assert_allclose(solver.E[(*line, component)], expected, atol=1e-12)
        previous, amplitude = amplitude, next_amplitude


def test_periodic_graded_cavity():
    """The periodic mode converges quadratically on a graded physical mesh."""
    length = 0.05
    errors = []
    for cells in (12, 24, 48):
        widths = np.geomspace(1.0, 3.0, cells)
        coordinates = np.r_[0.0, np.cumsum(widths)] * length / widths.sum()
        grid = GridFIT3D(
            x=coordinates,
            y=np.array([0.0, 0.01]),
            z=np.array([0.0, 0.01]),
            verbose=0,
        )
        solver = SolverFIT3D(grid, verbose=0)
        np.testing.assert_allclose(solver.tdx.sum(), length)
        np.testing.assert_allclose(solver.tdx[0], (grid.dx[0] + grid.dx[-1]) / 2)
        np.testing.assert_array_equal(solver.tdx[-1], 0)
        np.testing.assert_allclose(grid.tL[:, 0, 0, "x"], np.diff(grid.tx))

        operator = (solver.itDaiDepsDstC @ solver.tDsiDmuiDaC).tocsr()
        ez_operator = operator[2 * solver.N :, 2 * solver.N :].toarray()
        eigenvalues = np.linalg.eigvals(ez_operator).real
        eigenvalues = eigenvalues[eigenvalues > eigenvalues.max() * 1e-8]
        measured = np.sqrt(eigenvalues.min())
        errors.append(abs(measured / (2 * np.pi * c / length) - 1))

    assert errors[0] > 3.5 * errors[1]
    assert errors[1] > 3.5 * errors[2]


def test_rebuilt_curl_preserves_pec_mask():
    solver = make_solver(["periodic", "periodic", "pec"])
    masked = np.flatnonzero(solver.BC.toarray() == 0)
    curl = solver.C.tocsr()
    selected = curl[:, masked]
    assert np.count_nonzero(selected.toarray()) == 0


@pytest.mark.parametrize("nx", [11, 21])
@pytest.mark.parametrize(
    "low,high,half_waves",
    [
        ("pec", "pec", 1.0),
        ("pmc", "pec", 0.5),
        ("pec", "pmc", 0.5),
        ("pmc", "pmc", 1.0),
    ],
)
def test_pec_pmc_cavity_modes(nx, low, high, half_waves):
    """The lowest Ez mode follows the discrete PEC/PMC cavity dispersion.

    One-cell periodic transverse axes isolate an x-directed mode. PEC/PMC
    walls use the requested 50 mm length, with no missing half-cell at PMC.
    A leapfrog step preserves the corresponding sampled mode profile.
    """
    length = 0.05
    grid = GridFIT3D(
        x=np.linspace(0.0, length, nx),
        y=np.array([0.0, 0.01]),
        z=np.array([0.0, 0.01]),
        verbose=0,
    )
    solver = SolverFIT3D(
        grid,
        bc_low=[low, "periodic", "periodic"],
        bc_high=[high, "periodic", "periodic"],
        verbose=0,
    )
    operator = (solver.itDaiDepsDstC @ solver.tDsiDmuiDaC).tocsr()
    ez_operator = operator[2 * solver.N :, 2 * solver.N :].toarray()
    eigenvalues = np.linalg.eigvals(ez_operator).real
    eigenvalues = eigenvalues[eigenvalues > eigenvalues.max() * 1e-8]
    measured = np.sqrt(eigenvalues.min())
    dx = length / (nx - 1)
    expected = 2 * c / dx * np.sin(np.pi * half_waves * dx / (2 * length))
    np.testing.assert_allclose(measured, expected, rtol=1e-10)

    phase = np.pi * half_waves * solver.x / length
    profile = np.sin(phase) if low == "pec" else np.cos(phase)
    solver.E[:, :, :, "z"] = profile[:, None, None]
    solver.one_step()
    np.testing.assert_allclose(
        solver.E[:, 0, 0, "z"],
        (1 - (solver.dt * expected) ** 2) * profile,
        atol=1e-12,
    )


@pytest.mark.parametrize("bc_y", ["periodic", "pmc"])
@pytest.mark.parametrize("bc_z", ["periodic", "pmc"])
def test_parallel_plate_tem_with_mixed_boundaries(bc_y, bc_z):
    """A TEM wave between PEC x-plates stays uniform in x with any y/z faces.

    Ex(z) with Hy(z) is an exact TEM solution of the discrete equations of a
    parallel-plate line: every x column evolves identically and the tangential
    E on the plates stays zero. A y or z face must therefore neither unmask
    the PEC edge lines it shares with the plates nor mask the interior H
    components next to the plates.
    """
    grid = GridFIT3D(0, 0.1, 0, 0.1, 0, 1, 4, 3, 40, verbose=0)
    solver = SolverFIT3D(
        grid,
        bc_low=["pec", bc_y, bc_z],
        bc_high=["pec", bc_y, bc_z],
        verbose=0,
    )
    Ex = np.zeros((solver.Nx, solver.Ny, solver.Nz))
    Ex[:-1] = np.cos(np.pi * grid.z)[None, None, :]
    solver.E.from_matrix(Ex, "x")
    for _ in range(300):
        solver.one_step()

    for field, component in (("E", "x"), ("H", "y")):
        values = getattr(solver, field).to_matrix(component)[:-1]
        spread = np.ptp(values, axis=0).max() / np.abs(values).max()
        assert spread < 1e-12, f"{field}{component} is not uniform between plates"
    for component in "yz":
        np.testing.assert_array_equal(solver.E.to_matrix(component)[[0, -1]], 0)


def test_unpaired_periodic_rejected():
    grid = GridFIT3D(0, 1, 0, 1, 0, 1, 4, 4, 4, verbose=0)
    with pytest.raises(ValueError, match="must be paired"):
        SolverFIT3D(
            grid, bc_low=["pec"] * 3, bc_high=["pec", "pec", "periodic"], verbose=0
        )
