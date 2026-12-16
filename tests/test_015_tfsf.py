"""Test beam-driven TF/SF boundary setup, field updates, and MPI propagation.

Serial tests cover boundary offsets, field physics, and precision. The MPI test
checks propagation through the lossy STL geometry used by test 007. Run with
``--debug-plots`` to display the gathered field and rank bounds.
"""

import h5py
import numpy as np
import pytest
import pyvista as pv
from scipy.constants import c, epsilon_0, mu_0
from scipy.special import gamma, ndtr

from wakis import GridFIT3D, SolverFIT3D, SolverTD, WakeSolver
from wakis.sources import Beam
from wakis.sources.beam import Z0


def _make_serial_solver(
    low_z="pec", high_z="pec", source_type="tfsf", dtype=np.float64
):
    """Create the small serial solver used by focused TF/SF tests."""
    grid = GridFIT3D(
        xmin=-0.3,
        xmax=0.3,
        ymin=-0.3,
        ymax=0.3,
        zmin=0,
        zmax=1,
        Nx=6,
        Ny=6,
        Nz=24,
        verbose=0,
    )
    return SolverFIT3D(
        grid=grid,
        bc_low=["pec", "pec", low_z],
        bc_high=["pec", "pec", high_z],
        source_type=source_type,
        n_pml=3,
        dtype=dtype,
        verbose=0,
    )


@pytest.mark.parametrize(
    "low_z, high_z, source_type, expected_start, expected_stop",
    [
        ("pec", "pec", "tfsf", 1, 22),
        ("pec", "pml", "direct", 1, 19),
        ("pml", "pec", "direct", 4, 22),
        ("cpml", "cpml", "direct", 4, 19),
    ],
)
def test_serial_tfsf_boundary_configuration(
    low_z, high_z, source_type, expected_start, expected_stop
):
    """Check TF/SF selection and injection-plane offsets at each boundary."""
    solver = _make_serial_solver(
        low_z=low_z,
        high_z=high_z,
        source_type=source_type,
    )

    # Solver setup selects TF/SF automatically when the boundary requires it.
    assert solver.source_type == "tfsf"

    # Updating the source locates its injection planes for this boundary setup.
    beam = Beam(sigmaz=0.04, ti=0.0)
    beam.update(solver, 0.0)
    assert (beam.j_start, beam.j_stop) == (expected_start, expected_stop)
    assert beam.high_plane == solver.z[expected_stop]

    # Confirm that injection produces a valid first solver update.
    solver.one_step()
    assert np.isfinite(solver.E.toarray()).all()
    assert np.any(solver.J.toarray())


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_serial_tfsf_field_update_preserves_precision(dtype):
    """Check TF/SF field physics in both supported solver precisions."""
    solver = _make_serial_solver(dtype=dtype)
    beam = Beam(sigmaz=0.04, ti=0.0)
    beam.update(solver, 0.0)

    # The injected fields and corrections must use the solver's selected precision.
    assert solver.E_trans.toarray().dtype == dtype
    assert solver.H_trans.toarray().dtype == dtype
    for operator_name in ("tf_dxz", "tf_dyz", "tf_dtxz", "tf_dtyz"):
        assert getattr(solver, operator_name).dtype == dtype

    # The public slice method returns E and H in the solver precision.
    injected_fields = beam.get_injected_2D_slice(
        solver, solver.z[beam.j_start], 0.0, side="low"
    )
    assert all(field.dtype == dtype for field in injected_fields)
    electric_x, electric_y, magnetic_x, magnetic_y = injected_fields
    # Templates divide by impedance before scaling by the beam current, while
    # these checks scale first; allow a few float32 rounding steps.
    field_tol = dict(rtol=5e-7) if dtype == np.float32 else {}
    np.testing.assert_allclose(magnetic_x, -electric_y / Z0, **field_tol)
    np.testing.assert_allclose(magnetic_y, electric_x / Z0, **field_tol)

    # With zero initial fields, the first H update isolates the TF/SF correction.
    expected_hx = (
        -solver.dt * solver.imu.field_x * (solver.tf_dxz * solver.E_trans.field_y)
    )
    expected_hy = (
        solver.dt * solver.imu.field_y * (solver.tf_dyz * solver.E_trans.field_x)
    )
    assert np.any(expected_hx) or np.any(expected_hy)
    solver.one_step()
    assert solver.E.toarray().dtype == dtype
    assert solver.H.toarray().dtype == dtype
    np.testing.assert_allclose(solver.H.field_x, expected_hx, **field_tol)
    np.testing.assert_allclose(solver.H.field_y, expected_hy, **field_tol)

    # The corresponding E update combines the regular curl/current terms and TF/SF.
    base_e = solver.dt * (
        solver.itDaiDepsDstC * solver.H.toarray()
        - solver.ieps.toarray() * solver.J.toarray()
    )
    expected_ex = base_e[: solver.N] - solver.dt * solver.ieps.field_x * (
        solver.tf_dtxz * solver.H_trans.field_y
    )
    expected_ey = base_e[solver.N : 2 * solver.N] + solver.dt * solver.ieps.field_y * (
        solver.tf_dtyz * solver.H_trans.field_x
    )
    np.testing.assert_allclose(solver.E.field_x, expected_ex, **field_tol)
    np.testing.assert_allclose(solver.E.field_y, expected_ey, **field_tol)


def test_serial_tfsf_injection_lifecycle():
    """Remove temporary TF/SF state after the beam crosses the domain."""
    solver = _make_serial_solver()
    beam = Beam(sigmaz=0.04, ti=0.0)
    beam.update(solver, 0.0)

    # Continue until the beam tail passes the high plane and injection completes.
    assert not solver.injection_done
    for n in range(1, 600):
        beam.update(solver, n * solver.dt)
        solver.one_step()
        if solver.injection_done:
            break
    assert solver.injection_done
    # The public solver fields remain finite during subsequent regular updates.
    for step in range(n + 1, n + 6):
        beam.update(solver, step * solver.dt)
        solver.one_step()
    assert np.isfinite(solver.E.toarray()).all()
    assert np.any(solver.E.toarray())


@pytest.fixture(params=["legacy", "voxelize_rectilinear"])
def straight_pipe_grid(tmp_path, request):
    """Circular vacuum pipe extending beyond both longitudinal boundaries."""
    path = tmp_path / "pipe.stl"
    pv.Cylinder(
        center=(0, 0, 0.4),
        direction=(0, 0, 1),
        radius=0.045,
        height=1.0,
        resolution=128,
    ).triangulate().save(path)
    return GridFIT3D(
        -0.06,
        0.06,
        -0.06,
        0.06,
        0,
        0.8,
        13,
        13,
        81,
        stl_solids={"pipe": str(path)},
        stl_materials={"pipe": "vacuum"},
        stl_method=request.param,
        verbose=0,
    )


@pytest.mark.parametrize(
    "source_type,boundary",
    [("direct", "pec"), ("tfsf", "pec"), ("direct", "cpml")],
)
def test_tfsf_material_scope(straight_pipe_grid, source_type, boundary):
    """Only TF/SF adds PEC constraints; CPML selects TF/SF automatically."""
    grid = straight_pipe_grid
    sampled_mask = grid.primal_masks["pipe"].array.copy()
    solver = SolverFIT3D(
        grid,
        use_stl=True,
        bg="pec",
        source_type=source_type,
        bc_low=["pec", "pec", boundary],
        bc_high=["pec", "pec", boundary],
        n_pml=6,
        verbose=0,
    )
    np.testing.assert_array_equal(grid.primal_masks["pipe"].array, sampled_mask)
    if solver.source_type == "direct":
        np.testing.assert_array_equal(solver.ieps.array, sampled_mask / epsilon_0)
    else:
        assert np.all(solver.ieps.array[~sampled_mask] == 0)
        assert np.count_nonzero(solver.ieps.array) < np.count_nonzero(sampled_mask)
        for component in "xy":
            np.testing.assert_array_equal(
                solver.ieps.to_matrix(component),
                grid.primal_masks["pipe"].to_matrix(component) / epsilon_0,
            )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_straight_pipe_wake(tmp_path, straight_pipe_grid, dtype):
    """A relativistic off-axis beam has no geometric wake in a straight PEC pipe.

    Curved STL walls exercise component-dependent PEC sampling. On this coarse
    mesh dispersion leaves an oscillatory transient, but the integrated wake
    must not acquire a wall-charge or injection-cutoff DC contribution.
    """
    grid = straight_pipe_grid
    wake = WakeSolver(
        q=1e-9,
        sigmaz=0.03,
        xsource=0.02,
        xtest=0.0,
        skip_cells=9,
        save=False,
        verbose=0,
        results_folder=str(tmp_path),
        Ez_file=str(tmp_path / "Ez.h5"),
    )
    solver = SolverFIT3D(
        grid,
        wake,
        use_stl=True,
        bg="pec",
        bc_low=["pec", "pec", "cpml"],
        bc_high=["pec", "pec", "cpml"],
        n_pml=6,
        cfln=0.5,
        dtype=dtype,
        verbose=0,
    )
    solver.wakesolve(wakelength=1.5)
    # The ideal value is zero. Float64 leaves about 1 mΩ from the finite wake
    # record/dispersion; float32 leaves about 50 mΩ after repeated field updates
    # and wake integration. Both must stay far below the spurious ~120 Ω
    # obtained with inconsistent PEC masks on this same pipe.
    dc_tolerance = 0.1 if dtype == np.float32 else 0.005
    assert abs(wake.Zx[0]) < dc_tolerance
    assert abs(wake.Zy[0]) < dc_tolerance


def test_dispersion_straight_pipe_wake(tmp_path, use_gpu):
    """An off-axis relativistic bunch should produce no geometric wake in a straight pipe.

    Use the 5 mm bunch and rectangular PEC pipe from issue #136. Check that
    the longitudinal wake stays near zero over the full record and the
    transverse wake stays near zero around the bunch, where dispersion
    previously produced a dip.
    """
    dz = 0.0005
    dz_cells = round(0.2 / dz)
    grid = GridFIT3D(
        x=np.linspace(-0.006, 0.006, 25),
        y=np.linspace(-0.0025, 0.0025, 11),
        z=np.linspace(0, 0.2, dz_cells + 1),
        verbose=0,
    )
    wake = WakeSolver(
        sigmaz=0.005,
        ysource=0.001,
        wakelength=0.08,
        skip_cells=round(0.009 / dz),
        save=False,
        verbose=0,
        results_folder=str(tmp_path),
        Ez_file=str(tmp_path / "wake.h5"),
    )
    corrected = SolverTD(
        grid,
        wake,
        bc_low=["pec", "pec", "cpml"],
        bc_high=["pec", "pec", "cpml"],
        n_pml=round(0.005 / dz),
        use_gpu=use_gpu,
        verbose=0,
    )
    corrected.wakesolve(compute_plane="both")

    s = corrected.wake.s
    prompt = np.abs(s) <= 0.02
    assert np.max(np.abs(corrected.wake.WP)) < 1e-6  # V/pC
    # Issue #136 measured a -0.0885 V/pC leading dip on this mesh.
    assert np.max(np.abs(corrected.wake.WPy[prompt])) < 1e-6  # V/pC


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_dispersion_preserves_pulse(dtype):
    """TF/SF injection should preserve an independently seeded longitudinal pulse.

    A relativistic bunch contributes no longitudinal electric field in a
    straight PEC pipe. By superposition, adding it should leave an existing
    Ez pulse unchanged. Start both solvers with the same pulse and inject
    the bunch into only one. Compare Ez during propagation and absorption
    by CPML, allowing for roundoff in each solver precision.
    """
    dz = 0.0005
    dz_cells = round(0.2 / dz)
    grid = GridFIT3D(
        x=np.linspace(-0.006, 0.006, 25),
        y=np.linspace(-0.0025, 0.0025, 11),
        z=np.linspace(0, 0.2, dz_cells + 1),
        verbose=0,
    )
    boundary = ["pec", "pec", "cpml"]
    corrected = SolverTD(
        grid, bc_low=boundary, bc_high=boundary, n_pml=10, dtype=dtype, verbose=0
    )
    reference = SolverTD(
        grid, bc_low=boundary, bc_high=boundary, n_pml=10, dtype=dtype, verbose=0
    )
    pulse = (
        1e5
        * np.cos(np.pi * reference.x[:, None, None] / 0.012)
        * np.cos(np.pi * reference.y[None, :, None] / 0.005)
        * np.exp(-0.5 * ((reference.tz[None, None, 1:] - 0.03) / 0.005) ** 2)
    )
    pulse[reference.ieps.to_matrix("z") == 0] = 0
    for solver in (corrected, reference):
        solver.E.to_matrix("z")[:, :, :-1] = pulse[:, :, :-1]

    initial_norm = np.linalg.norm(pulse)
    # Float32 rounds the curl of the much larger transverse beam field.
    tolerance = 2e-3 if dtype == np.float32 else 1e-8
    checkpoints = (100, 300, 600)

    def compare(solver, t):
        reference.one_step()
        if round(t / float(solver.dt)) + 1 in checkpoints:
            difference = np.linalg.norm(solver.E.field_z - reference.E.field_z)
            assert difference / initial_norm < tolerance

    beam = Beam(sigmaz=0.005, ysource=0.001)
    corrected.emsolve(Nt=checkpoints[-1], source=beam, callback=compare)


def test_dispersion_preserves_taper_wake(tmp_path):
    """TF/SF should suppress the numerical dip while retaining the taper's wake.

    Use an asymmetric PEC jaw to excite a transverse wake. Check that the
    leading dip is suppressed on the coarse mesh and that halving the axial
    cell size gives comparable peak position, peak amplitude, and downstream wake.
    """
    # The PEC jaw has two slopes and a flat throat.
    section = [
        (-0.007, 0.0030, 0.065),
        (-0.007, 0.00165, 0.090),
        (-0.007, 0.00165, 0.110),
        (-0.007, 0.0030, 0.135),
        (-0.007, 0.0040, 0.135),
        (-0.007, 0.0040, 0.065),
    ]
    surface = pv.PolyData(np.array(section), faces=[6, *range(6)])
    tapered_jaw = tmp_path / "jaw.stl"
    surface.extrude((0.014, 0, 0), capping=True).triangulate().save(tapered_jaw)

    wakes = []
    for name, dz in (("coarse", 0.0005), ("fine", 0.00025)):
        dz_cells = round(0.2 / dz)
        grid = GridFIT3D(
            x=np.linspace(-0.006, 0.006, 25),
            y=np.linspace(-0.0025, 0.0025, 11),
            z=np.linspace(0, 0.2, dz_cells + 1),
            stl_solids={"jaw": str(tapered_jaw)},
            stl_materials={"jaw": "pec"},
            verbose=0,
        )
        wake = WakeSolver(
            sigmaz=0.005,
            ysource=0.001,
            wakelength=0.08,
            skip_cells=round(0.009 / dz),
            save=False,
            verbose=0,
            results_folder=str(tmp_path),
            Ez_file=str(tmp_path / f"{name}.h5"),
        )
        solver = SolverTD(
            grid,
            wake,
            bc_low=["pec", "pec", "cpml"],
            bc_high=["pec", "pec", "cpml"],
            n_pml=round(0.005 / dz),
            verbose=0,
        )
        solver.wakesolve(compute_plane="transverse")
        wakes.append(solver.wake)

    coarse, fine = wakes
    leading = (coarse.s > -0.016) & (coarse.s < -0.005)
    assert np.min(coarse.WPy[leading]) > -1e-3  # V/pC

    coarse_peak, fine_peak = np.argmax(coarse.WPy), np.argmax(fine.WPy)
    assert fine.WPy[fine_peak] > 0.5  # The asymmetric PEC jaw drives a nonzero wake.
    assert abs(coarse.s[coarse_peak] - fine.s[fine_peak]) < 0.0005
    np.testing.assert_allclose(coarse.WPy[coarse_peak], fine.WPy[fine_peak], rtol=0.12)

    downstream = (fine.s >= 0.015) & (fine.s <= 0.070)
    coarse_tail = np.interp(fine.s[downstream], coarse.s, coarse.WPy)
    fine_tail = fine.WPy[downstream]
    # Refining dz also changes the axial staircase approximation to the taper.
    assert np.linalg.norm(coarse_tail - fine_tail) < 0.2 * np.linalg.norm(fine_tail)


def test_dispersion_unequal_templates_faraday(tmp_path, use_gpu):
    """Check the first magnetic update where two unequal TF/SF templates blend.

    An off-axis beam crosses a one-sided PEC step. At an interior plane, the
    signed Hx update from rest must agree with Faraday's law applied to the
    weighted incident electric fields.
    """
    step = tmp_path / "step.stl"
    pv.Box(bounds=(-0.005, 0.005, 0.00175, 0.005, 0.06, 0.14)).triangulate().save(step)
    grid = GridFIT3D(
        x=np.linspace(-0.004, 0.004, 9),
        y=np.linspace(-0.004, 0.004, 17),
        z=np.linspace(0, 0.12, 121),
        stl_solids={"step": str(step)},
        stl_materials={"step": "pec"},
        verbose=0,
    )
    boundary = ["pec", "pec", "cpml"]
    solver = SolverTD(
        grid, bc_low=boundary, bc_high=boundary, n_pml=5, use_gpu=use_gpu, verbose=0
    )
    beam = Beam(sigmaz=0.005, ysource=-0.001)
    k = 3 * solver.Nz // 4
    z_h = solver.tz[k + 1]
    dt = float(solver.dt)
    t = beam.ti + (z_h - solver.z[0] - beam.sigmaz) / c
    beam.update(solver, t)

    weight = (z_h - beam.low_plane) / (beam.high_plane - beam.low_plane)
    assert 0 < weight < 1
    entrance_ey = beam.get_injected_2D_slice(solver, solver.z[k], t, "low")[1]
    exit_ey = beam.get_injected_2D_slice(solver, solver.z[k], t, "high")[1]
    assert not np.allclose(entrance_ey, exit_ey)

    expected_hx = np.zeros((solver.Nx, solver.Ny))
    for side, fraction in (("low", 1.0 - weight), ("high", weight)):
        ey_left = beam.get_injected_2D_slice(solver, solver.z[k], t, side)[1]
        ey_right = beam.get_injected_2D_slice(solver, solver.z[k + 1], t, side)[1]
        ey_before = beam.get_injected_2D_slice(solver, z_h, t - dt / 2, side)[1]
        ey_after = beam.get_injected_2D_slice(solver, z_h, t + dt / 2, side)[1]
        # From rest, Faraday's update sees only the incident-field correction.
        expected_hx += (
            fraction
            * (dt * (ey_left - ey_right) / solver.dz[k] + (ey_before - ey_after) / c)
            / mu_0
        )

    solver.one_step()
    np.testing.assert_allclose(
        solver.H[:, :, k, "x"], expected_hx, rtol=1e-9, atol=1e-11
    )


def test_dispersion_step_transition(tmp_path):
    """Check that the TF/SF correction preserves physical wakes at an aperture step.

    Reverse the step between 4 mm and 8 mm square PEC pipes to exercise both
    directions with unequal entrance and exit templates. Offset the source by
    0.5 mm to excite a dipolar wake at the centred witness.

    Compare step-out minus step-in against the analytical longitudinal Gaussian
    and its DC impedance. Panofsky-Wenzel gives the transverse dipolar
    reference as an integrated Gaussian that rises to a plateau.

    Check the longitudinal field along the source trajectory upstream of
    each step, where a light-speed bunch should have zero longitudinal
    self-field. This catches the numerical self-wake that can cancel when the
    two wakes are subtracted, and fails without the in-out blend correction.
    """
    length = 0.12
    sigmaz = 0.005
    source_offset = 0.0005
    small_half_width, large_half_width = 0.002, 0.004
    boundary = ["pec", "pec", "cpml"]
    wakes = {}
    inlet_ez_peaks = []
    for direction, entrance_half_width, exit_half_width in (
        ("in", large_half_width, small_half_width),
        ("out", small_half_width, large_half_width),
    ):
        vacuum_pipes = {}
        for side, half_width, zmin, zmax in (
            ("entrance", entrance_half_width, -0.010, length / 2),
            ("exit", exit_half_width, length / 2, length + 0.010),
        ):
            path = tmp_path / f"{direction}_{side}.stl"
            pv.Box(
                bounds=(-half_width, half_width, -half_width, half_width, zmin, zmax)
            ).triangulate().save(path)
            vacuum_pipes[side] = str(path)

        grid = GridFIT3D(
            x=np.linspace(-0.0045, 0.0045, 19),
            y=np.linspace(-0.0045, 0.0045, 19),
            z=np.linspace(0, length, 121),
            stl_solids=vacuum_pipes,
            stl_materials={"entrance": "vacuum", "exit": "vacuum"},
            verbose=0,
        )
        wake = WakeSolver(
            sigmaz=sigmaz,
            ysource=source_offset,
            wakelength=0.035,
            skip_cells=9,
            save=False,
            verbose=0,
            results_folder=str(tmp_path),
            Ez_file=str(tmp_path / f"{direction}.h5"),
        )
        solver = SolverTD(
            grid, wake, bc_low=boundary, bc_high=boundary, n_pml=5, bg="pec", verbose=0
        )
        solver.wakesolve(compute_plane="both")
        wakes[direction] = wake

        # Sample the inlet while the bunch is still well upstream of the step.
        with h5py.File(wake.Ez_file) as fields:
            z = fields["z"][:]
            probe = np.abs(z - 0.020).argmin()
            ix = np.abs(fields["x"][:] - wake.xsource).argmin()
            iy = np.abs(fields["y"][:] - wake.ysource).argmin()
            bunch_z = wake.v * (fields["t"][:] - wake.ti)
            passage = np.flatnonzero(np.abs(bunch_z - z[probe]) <= 2 * sigmaz)
            inlet_ez_peaks.append(
                max(abs(fields[f"#{n:05d}"][ix, iy, probe]) for n in passage)
            )

    step_in, step_out = wakes["in"], wakes["out"]
    np.testing.assert_array_equal(step_out.s, step_in.s)

    # Wakis integrates Ez/q, so the additional step-out energy loss is negative.
    longitudinal_impedance = Z0 / np.pi * np.log(large_half_width / small_half_width)
    peak = c * longitudinal_impedance * 1e-12 / (np.sqrt(2 * np.pi) * sigmaz)
    reference = -peak * np.exp(-0.5 * (step_out.s / sigmaz) ** 2)
    difference = step_out.WP - step_in.WP
    relative_error = np.linalg.norm(difference - reference) / np.linalg.norm(reference)

    # Halving dz brings the error down to 2.3%, while halving only dx and dy gives 11.6%.
    assert relative_error < 0.12
    np.testing.assert_allclose(
        step_out.Z[0] - step_in.Z[0], longitudinal_impedance, rtol=0.02
    )

    # The dipole coefficient uses the inverse squared conformal radii of the squares.
    radius_factor = 8 * np.sqrt(np.pi) / gamma(0.25) ** 2
    dipole_coefficient = (Z0 / np.pi) * (
        (radius_factor * small_half_width) ** -2
        - (radius_factor * large_half_width) ** -2
    )
    # Panofsky-Wenzel integrates the Gaussian into a transverse wake plateau.
    transverse_reference = (
        c * dipole_coefficient * source_offset * 1e-12 * ndtr(step_out.s / sigmaz)
    )
    transverse_difference = step_out.WPy - step_in.WPy
    transverse_error = np.linalg.norm(
        transverse_difference - transverse_reference
    ) / np.linalg.norm(transverse_reference)
    # Halving the transverse spacing reduces the dipolar wake error from 3.9% to 2.2%.
    assert transverse_error < 0.06

    # Allow 1% of the reference peak voltage spread over the inlet length.
    reference_field = peak * (step_out.q * 1e12) / (length / 2)
    assert max(inlet_ez_peaks) < 0.01 * reference_field


def test_tfsf_matches_serial_across_mpi_boundary():
    MPI = pytest.importorskip("mpi4py.MPI")
    comm = MPI.COMM_WORLD
    if comm.Get_size() not in (2, 3):
        pytest.skip("run with two or three MPI ranks")

    # With three ranks the middle rank has no CPML face and steps with
    # `_mpi_one_step`; its ghost exchanges must match those of the CPML ranks.
    bounds = (-1.0, 1.0, -1.0, 1.0, 0.0, 1.0, 6, 6, 42)
    solver_kw = dict(
        bc_low=["pec", "pec", "cpml"],
        bc_high=["pec", "pec", "cpml"],
        n_pml=3,
        bg=[1.0, 1.0, 0.0],
        verbose=0,
    )
    grid = GridFIT3D(*bounds, use_mpi=True, verbose=0)
    solver = SolverFIT3D(grid, use_mpi=True, **solver_kw)
    beam = Beam(sigmaz=0.1, ti=1e-9)
    for n in range(180):
        beam.update(solver, n * solver.dt)
        if n == 0 and comm.Get_rank() == 0:
            # The final physical cell on a non-last rank must receive beam current.
            assert beam.j_stop == solver.Nz - 1
            assert solver.J[beam.ixs, beam.iys, solver.Nz - 2, "z"] != 0
        solver.one_step()

    mpi_ez = solver.mpi_gather("Ez", x=3, y=3)
    mpi_e = solver.mpi_gather_asField("E")
    if comm.Get_rank() == 0:
        serial_grid = GridFIT3D(*bounds, verbose=0)
        serial_solver = SolverFIT3D(serial_grid, **solver_kw)
        serial_beam = Beam(sigmaz=0.1, ti=1e-9)
        for n in range(180):
            serial_beam.update(serial_solver, n * serial_solver.dt)
            serial_solver.one_step()
        np.testing.assert_allclose(
            mpi_ez, serial_solver.E[3, 3, :, "z"], rtol=1e-8, atol=1e-9
        )
        np.testing.assert_allclose(
            mpi_e.toarray(), serial_solver.E.toarray(), rtol=1e-8, atol=1e-9
        )


@pytest.mark.parametrize("boundary_z", ["pec", "periodic"])
def test_tfsf_lossy_entrance(boundary_z, use_gpu):
    """Suppress the entrance spike at PEC and periodic ends of a lossy cavity."""
    solids = {
        "cavity": "tests/stl/007_vacuum_cavity.stl",
        "shell": "tests/stl/007_lossymetal_shell.stl",
    }
    bounds = (pv.read(solids["cavity"]) + pv.read(solids["shell"])).bounds
    grid = GridFIT3D(
        *bounds,
        32,
        32,
        84,
        stl_solids=solids,
        stl_materials={"cavity": "vacuum", "shell": [30, 1.0, 30]},
        stl_method="voxelize_rectilinear",
        verbose=0,
    )
    solver = SolverTD(
        grid,
        bc_low=["pec", "pec", boundary_z],
        bc_high=["pec", "pec", boundary_z],
        bg="pec",
        source_type="tfsf",
        use_gpu=use_gpu,
        verbose=0,
    )
    beam = Beam(sigmaz=0.1)
    # Follow the bunch from outside the pipe to 0.5 m into the chamber.
    steps = round((beam.ti + 0.5 / c) / float(solver.dt))
    entrance_peak = chamber_peak = 0.0
    for n in range(steps):
        beam.update(solver, n * float(solver.dt))
        solver.one_step()
        ez = solver.E.to_matrix("z")
        entrance_peak = max(entrance_peak, np.max(np.abs(ez[:, :, :6])))
        chamber_peak = max(chamber_peak, np.max(np.abs(ez[:, :, 12:-12])))

    # On this mesh the uncorrected entrance peak exceeded the chamber peak.
    assert entrance_peak < 0.2 * chamber_peak
    assert chamber_peak > 1000  # V/m, to ensure the cavity field survives.


def test_007_geometry_with_tfsf_across_mpi_boundaries(request):
    """Use test 007's lossy cavity and PEC boundaries with TF/SF on 2 or 3 ranks."""
    MPI = pytest.importorskip("mpi4py.MPI")
    comm = MPI.COMM_WORLD
    if comm.Get_size() not in (2, 3):
        pytest.skip("run with two or three MPI ranks")

    solids = {
        "cavity": "tests/stl/007_vacuum_cavity.stl",
        "shell": "tests/stl/007_lossymetal_shell.stl",
    }
    materials = {"cavity": "vacuum", "shell": [30, 1.0, 30]}
    bounds = (pv.read(solids["cavity"]) + pv.read(solids["shell"])).bounds
    # Keep test 007's geometry and materials, with fewer cells and steps for CI.
    grid_kw = dict(
        stl_solids=solids,
        stl_materials=materials,
        stl_method="voxelize_rectilinear",
        verbose=0,
    )
    solver_kw = dict(
        bc_low=["pec"] * 3,
        bc_high=["pec"] * 3,
        use_stl=True,
        bg="pec",
        source_type="tfsf",
        dtype=np.float32,
        verbose=0,
    )
    beam_kw = dict(q=1e-9, sigmaz=0.1, beta=1.0, ti=0.3 / c)
    nx, ny, nz = 60, 60, 180  # nz must divide evenly across two or three ranks.
    x_probe, y_probe = nx // 2, ny // 2
    mpi_grid = GridFIT3D(*bounds, nx, ny, nz, use_mpi=True, **grid_kw)
    mpi_solver = SolverFIT3D(mpi_grid, use_mpi=True, **solver_kw)
    mpi_beam = Beam(**beam_kw)

    # Propagate the beam and verify the source reaches each non-final rank boundary.
    for n in range(400):
        mpi_beam.update(mpi_solver, n * mpi_solver.dt)
        if n == 0 and comm.Get_rank() < comm.Get_size() - 1:
            assert mpi_beam.j_stop == mpi_solver.Nz - 1
            assert mpi_solver.J[mpi_beam.ixs, mpi_beam.iys, mpi_solver.Nz - 2, "z"] != 0
        mpi_solver.one_step()

    # Gather a probe line for comparison with a serial run on rank zero.
    mpi_ez = mpi_solver.mpi_gather("Ez", x=x_probe, y=y_probe)
    if request.config.getoption("--debug-plots"):
        # plot2D gathers on every rank; only rank 0 receives figure handles.
        local_bounds = comm.gather((mpi_grid.zmin, mpi_grid.zmax), root=0)
        handles = mpi_solver.plot2D(
            field="Ez",
            plane="ZY",
            pos=0.5,
            cmap="RdBu_r",
            interpolation="nearest",
            return_handles=True,
            figsize=(10, 6),
        )
        if comm.Get_rank() == 0:
            import matplotlib.pyplot as plt

            fig, ax = handles
            for rank, (z_start, z_end) in enumerate(local_bounds):
                color = f"C{rank}"
                ax.axvline(
                    z_start, color=color, linestyle="--", label=f"rank {rank} start"
                )
                ax.axvline(z_end, color=color, linestyle=":", label=f"rank {rank} end")
            ax.legend(loc="upper right")
            plt.show()
            plt.close(fig)

    if comm.Get_rank() == 0:
        serial_grid = GridFIT3D(*bounds, nx, ny, nz, **grid_kw)
        serial_solver = SolverFIT3D(serial_grid, **solver_kw)
        serial_beam = Beam(**beam_kw)
        for n in range(400):
            serial_beam.update(serial_solver, n * serial_solver.dt)
            serial_solver.one_step()
        # Check that decomposition leaves the sampled physical field unchanged.
        np.testing.assert_allclose(
            mpi_ez, serial_solver.E[x_probe, y_probe, :, "z"], rtol=5e-3, atol=1e-3
        )


def test_mpi_wake_output(tmp_path):
    """Gather physical Ez edges and reproduce serial wake integration."""
    from wakis import WakeSolver

    MPI = pytest.importorskip("mpi4py.MPI")
    comm = MPI.COMM_WORLD
    if comm.Get_size() not in (2, 3):
        pytest.skip("run with two or three MPI ranks")
    folder = comm.bcast(str(tmp_path) if comm.Get_rank() == 0 else None, root=0)
    bounds = (-0.04, 0.04, -0.04, 0.04, -0.04, 0.08, 6, 6, 24)
    options = dict(
        bc_low=["pec", "pec", "cpml"],
        bc_high=["pec", "pec", "cpml"],
        n_pml=2,
        verbose=0,
    )
    wake_options = dict(
        q=1e-12,
        sigmaz=0.01,
        ti=0.01 / c,
        skip_cells=2,
        results_folder=folder,
        save=False,
        verbose=0,
    )
    wake = WakeSolver(Ez_file=folder + "/mpi.h5", **wake_options)
    grid = GridFIT3D(*bounds, use_mpi=True, verbose=0)
    solver = SolverFIT3D(grid, wake, use_mpi=True, **options)
    solver.wakesolve(wakelength=0.03)

    if comm.Get_rank() == 0:
        serial_wake = WakeSolver(Ez_file=folder + "/serial.h5", **wake_options)
        serial_grid = GridFIT3D(*bounds, verbose=0)
        serial_solver = SolverFIT3D(serial_grid, serial_wake, **options)
        serial_solver.wakesolve(wakelength=0.03)
        with (
            h5py.File(wake.Ez_file) as mpi_hf,
            h5py.File(serial_wake.Ez_file) as serial_hf,
        ):
            for key in ("x", "y", "z", "dz", "t"):
                np.testing.assert_allclose(mpi_hf[key][()], serial_hf[key][()])
            for key in mpi_hf:
                if key.startswith("#"):
                    np.testing.assert_allclose(
                        mpi_hf[key][()], serial_hf[key][()], rtol=1e-8, atol=1e-9
                    )
        np.testing.assert_allclose(wake.s, serial_wake.s)
        np.testing.assert_allclose(wake.WP, serial_wake.WP, rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("method", ["legacy", "voxelize_rectilinear"])
@pytest.mark.parametrize(
    "geometry,gap_cells,gap_eps_r,source_type",
    [
        pytest.param("block", 1.5, 1.0, "direct", id="block-direct"),
        pytest.param("block", 1.5, 1.0, "tfsf", id="block-tfsf"),
        pytest.param("axial", 0.5, 1.0, "tfsf", id="axial-half-vacuum"),
        pytest.param("axial", 1.5, 1.0, "tfsf", id="axial-wide-vacuum"),
        pytest.param("axial", 0.5, 4.0, "tfsf", id="axial-half-dielectric"),
        pytest.param("axial", 1.5, 4.0, "tfsf", id="axial-wide-dielectric"),
    ],
)
def test_narrow_gap_keeps_conductors_separate(
    tmp_path, method, geometry, gap_cells, gap_eps_r, source_type
):
    """Preserve sampled insulation around a block or between axial PEC slabs.

    The block is enclosed by a vacuum shell inside a PEC background. The axial
    slabs have an independent PEC rod beside their vacuum/dielectric gap, so
    dilating only the longitudinal mask would incorrectly bridge them.
    """
    dx = 1e-3
    if geometry == "block":
        box_half = 4.25 * dx
        block_half = box_half - gap_cells * dx
        bounds = {
            "box": (-box_half, box_half) * 3,
            "block": (-block_half, block_half) * 3,
        }
        materials = {"box": "vacuum", "block": "pec"}
        background = "pec"
        axis = np.arange(-8, 9) * dx
        z = np.arange(-20, 21) * dx
        boundary_z = "cpml" if source_type == "tfsf" else "pec"
    else:
        centre = 0.5 * dx
        half_gap = 0.5 * gap_cells * dx
        bounds = {
            "upstream": (
                -0.25 * dx,
                0.25 * dx,
                -20 * dx,
                20 * dx,
                -20 * dx,
                centre - half_gap,
            ),
            "downstream": (
                -0.25 * dx,
                0.25 * dx,
                -20 * dx,
                20 * dx,
                centre + half_gap,
                20 * dx,
            ),
            "rod": (0.75 * dx, 1.25 * dx, -20 * dx, 20 * dx, -20 * dx, 20 * dx),
        }
        materials = {name: "pec" for name in bounds}
        background = [gap_eps_r, 1.0, 0.0]
        axis = np.arange(-4, 5) * dx
        z = np.arange(-8, 10) * dx
        boundary_z = "pec"
    solids = {}
    for name, solid_bounds in bounds.items():
        path = tmp_path / f"{name}.stl"
        pv.Box(bounds=solid_bounds).triangulate().save(path)
        solids[name] = str(path)
    grid = GridFIT3D(
        x=axis,
        y=axis,
        z=z,
        stl_method=method,
        verbose=0,
        stl_solids=solids,
        stl_materials=materials,
    )
    solver = SolverFIT3D(
        grid,
        use_stl=True,
        bg=background,
        source_type=source_type,
        n_pml=4,
        bc_low=["pec", "pec", boundary_z],
        bc_high=["pec", "pec", boundary_z],
        verbose=0,
    )
    if geometry == "block":
        # A closed shell of vacuum edges separates every sampled block node
        # from the PEC background, without needing a connectivity graph.
        axes = (axis, axis, z)
        shell_half = np.ceil(block_half / dx) * dx
        for direction, component in enumerate("xyz"):
            indices = [np.flatnonzero(np.abs(nodes) <= shell_half) for nodes in axes]
            midpoints = (axes[direction][:-1] + axes[direction][1:]) / 2
            for sign in (-1, 1):
                edge = np.argmin(np.abs(midpoints - sign * (shell_half + dx / 2)))
                indices[direction] = np.array([edge])
                gap = solver.ieps.to_matrix(component)[np.ix_(*indices)]
                np.testing.assert_allclose(gap, 1 / epsilon_0)
    else:
        sampled_pec = np.logical_or.reduce(
            [grid.primal_masks[name].array for name in solids]
        )
        # All sampled dielectric/vacuum edges, including the axial gap, remain.
        np.testing.assert_array_equal(
            solver.ieps.array, (~sampled_pec) / (gap_eps_r * epsilon_0)
        )
        assert solver.ieps[4, 4, 8, "z"] > 0
