# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""Particle-beam source."""

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from scipy.constants import c as c_light
from scipy.constants import epsilon_0, mu_0
from scipy.sparse.linalg import spsolve

Z0 = np.sqrt(mu_0 / epsilon_0)  # Wave impedance in free space [Ohms]


class Beam:
    def __init__(
        self, xsource=0.0, ysource=0.0, beta=1.0, q=1e-9, sigmaz=None, ti=None
    ):
        """
        Updates the current J every timestep to introduce a gaussian beam moving in +z
        direction. Jz is deposited at the nearest transverse primal nodes and
        the longitudinal primal-edge midpoints, at time t + dt/2. The deposited
        Gaussian center is zmin + v*(t + dt/2 - ti), where zmin is the global
        low boundary.

        Parameters
        ----------
        xsource, ysource : float, optional
            Transverse position of the source [m]. Default is 0.
        beta : float, optional
            Relativistic beta of the beam [0-1.0]. Default is 1.0.
        q : float, optional
            Beam charge [C]. Default is 1e-9.
        sigmaz : float, optional
            Beam longitudinal sigma [m]. Required.
        ti : float, optional
            Injection time [s]. Default is 8.548921333333334 * sigmaz / v.

        Attributes
        ----------
        xsource, ysource : float
            Transverse position of the source [m].
        sigmaz : float
            Beam longitudinal sigma [m].
        q : float
            Beam charge [C].
        beta : float
            Relativistic beta of the beam.
        v : float
            Beam velocity [m/s].
        ti : float
            Injection time [s].
        is_first_update : bool
            Flag for first update call.
        ixs, iys : int
            Indices of the source in x and y (set on first update).
        zmin : float
            Minimum z position (set on first update).

        Notes
        -----
        TF/SF injection assumes beta=1 and straight vacuum pipe cross-sections
        at the injection planes. Incident fields are evaluated at staggered
        positions and times. The incident beam's axial curl is automatically
        corrected for numerical dispersion. Injection ends eight rms bunch
        lengths after the bunch centre passes the exit plane.
        """

        self.xsource, self.ysource = xsource, ysource
        self.sigmaz = sigmaz
        self.q = q
        self.beta = beta
        self.v = c_light * beta
        if ti is not None:
            self.ti = ti
        else:
            self.ti = 8.548921333333334 * self.sigmaz / self.v
        self.is_first_update = True

    def update(self, solver, t):
        """
        Update the current density J in the solver to represent the beam at time t.

        Parameters
        ----------
        solver : object
            Solver object with attributes x, y, z, dx, dy, dz, and J.
        t : float
            Current simulation time [s].
        """
        t = float(t)
        t_half = t + 0.5 * float(solver.dt)
        if self.is_first_update:
            self._initialize(solver, t)
        profile = self._compute_longitudinal_profile(solver.tz[1:], t_half, self.zmin)
        # The terminal Jz edge has zero primal length at the physical high face.
        if not solver.use_mpi or solver.rank == solver.size - 1:
            profile[-1] = 0.0
        if solver.source_type == "tfsf":
            self._update_tfsf(solver, t, profile)
        else:
            self._update_direct(solver, profile)

    def _compute_longitudinal_profile(self, z_pos, t, zmin):
        """Return the normalized Gaussian bunch profile at ``z_pos`` and ``t``."""
        z_pos = np.asarray(z_pos, dtype=np.float64)
        t = np.asarray(t, dtype=np.float64)
        source_offset = float(zmin) - self.v * float(self.ti)
        s = (z_pos - self.v * t) - source_offset
        return (
            1
            / np.sqrt(2 * np.pi * self.sigmaz**2)
            * np.exp(-(s**2) / (2 * self.sigmaz**2))
        )

    def _set_tfsf_planes(self, solver):
        """Set local current limits and the physical injection planes."""
        self.at_low_boundary = not solver.use_mpi or solver.rank == 0
        self.at_high_boundary = not solver.use_mpi or solver.rank == solver.size - 1
        low_pml = solver.bc_low[2].lower() in ("cpml", "pml")
        high_pml = solver.bc_high[2].lower() in ("cpml", "pml")

        # Apply the PML offset only on the corresponding physical z face.
        self.j_start = solver.n_pml + 1 if self.at_low_boundary and low_pml else 1
        high_offset = solver.n_pml + 2 if high_pml else 2
        if self.at_high_boundary:
            self.j_stop = solver.Nz - high_offset
        else:
            # Current slices exclude the stop; Nz - 1 includes the last physical cell.
            self.j_stop = solver.Nz - 1

        # The end ranks share the physical plane locations with their templates.
        self.low_plane = solver.z[self.j_start] if self.at_low_boundary else None
        self.high_plane = solver.z[self.j_stop] if self.at_high_boundary else None

    def _initialize(self, solver, t):
        """Locate the beam and prepare the selected injection mode once."""
        self.is_first_update = False
        self.ixs, self.iys = (
            np.abs(solver.x - self.xsource).argmin(),
            np.abs(solver.y - self.ysource).argmin(),
        )
        if hasattr(solver, "ZMIN"):  # support for MPI
            self.zmin = solver.ZMIN
        else:
            self.zmin = solver.z.min()
        if solver.source_type == "tfsf":
            self._initialize_tfsf(solver, t)
        else:
            self._initialize_direct(solver)

    def _initialize_direct(self, solver):
        """Allocate the previous current profile for direct injection."""
        self.Jold = np.zeros_like(solver.J[self.ixs, self.iys, :, "z"])

    def _initialize_tfsf(self, solver, t):
        """Set TF/SF planes, current history, and incident field templates."""
        if self.beta != 1.0:
            raise NotImplementedError(
                "TF/SF injection requires a relativistic beam (beta=1)."
            )
        if solver.verbose and solver.activate_cpml:
            print("[!] Beam uses Total-Field/Scattered-Field injection with CPML")
        elif solver.verbose and solver.activate_pml:
            print("[!] Beam uses Total-Field/Scattered-Field injection with PML")
        solver.injection_done = False
        self._set_tfsf_planes(solver)
        self._tfsf_field_templates = {}
        self.Jold = np.zeros_like(
            solver.J[self.ixs, self.iys, self.j_start : self.j_stop, "z"]
        )
        solver.J_max = (
            self.q
            * self.v
            / solver.tdx[self.ixs]
            / solver.tdy[self.iys]
            / np.sqrt(2 * np.pi * self.sigmaz**2)
        )
        if solver.verbose > 1:
            print(
                f"[!] Total-Field/Scattered-Field injection started at t={t:.3e}s, "
                f"Jmax={solver.J_max:.3e} Cm/s"
            )
        if self.at_low_boundary:
            self._calculate_tfsf_injected_fields(
                solver, z_index=self.j_start, side="low"
            )
        if self.at_high_boundary:
            self._calculate_tfsf_injected_fields(
                solver, z_index=self.j_stop, side="high"
            )
        self._prepare_tfsf_dispersion_correction(solver)

    def _prepare_tfsf_dispersion_correction(self, solver):
        """Continue the entrance and exit TEM templates through the TF/SF region."""

        # Share the entrance and exit templates across MPI ranks.
        if solver.use_mpi:
            self._tfsf_field_templates["low"], self.low_plane = solver.comm.bcast(
                (self._tfsf_field_templates.get("low"), self.low_plane),
                root=0,
            )
            self._tfsf_field_templates["high"], self.high_plane = solver.comm.bcast(
                (self._tfsf_field_templates.get("high"), self.high_plane),
                root=solver.size - 1,
            )

        # Transfer the templates to the field backend in Fortran order.
        xp = solver.E_trans.xp
        low_ex, low_ey, low_hx, low_hy = self._tfsf_field_templates.get("low")
        high_ex, high_ey, high_hx, high_hy = self._tfsf_field_templates.get("high")
        self._dispersion_templates = {
            "low": (
                xp.asarray(low_ex, order="F"),
                xp.asarray(low_ey, order="F"),
                xp.asarray(low_hx, order="F"),
                xp.asarray(low_hy, order="F"),
            ),
            "delta": None,
        }
        # A blend is only needed when the entrance and exit templates differ.
        if not (
            np.array_equal(low_ex, high_ex)
            and np.array_equal(low_ey, high_ey)
            and np.array_equal(low_hx, high_hx)
            and np.array_equal(low_hy, high_hy)
        ):
            self._dispersion_templates["delta"] = (
                xp.asarray(high_ex - low_ex, order="F"),
                xp.asarray(high_ey - low_ey, order="F"),
                xp.asarray(high_hx - low_hx, order="F"),
                xp.asarray(high_hy - low_hy, order="F"),
            )

        # Set the correction bounds on the staggered grid.
        self.h_start = self.j_start
        self.h_stop = self.j_stop
        self.e_start = self.j_start + int(self.at_low_boundary)
        self.e_stop = self.j_stop + int(self.at_high_boundary)
        self.dt = float(solver.dt)

        # Normalize the corrections using the beam and grid parameters.
        # fmt: off
        self.e_norm = (
            self.q * self.v
            / (solver.tdx[self.ixs] * solver.tdy[self.iys])
        )
        self.h_norm = (
            self.e_norm * solver.tdz[self.e_start : self.e_stop]
            / (self.v * self.dt)
        )
        # fmt: on

        # Blend the entrance and exit templates along z.
        self._dispersion_h_weight = np.clip(
            (solver.tz[self.h_start + 1 : self.h_stop + 1] - self.low_plane)
            / (self.high_plane - self.low_plane),
            0,
            1,
        )
        self._dispersion_e_weight = np.clip(
            (solver.z[self.e_start : self.e_stop] - self.low_plane)
            / (self.high_plane - self.low_plane),
            0,
            1,
        )

    def _update_tfsf_dispersion_correction(self, solver, t, current_profile):
        """Replace the beam profile's axial difference with its time difference."""

        # Sample the bunch at the staggered electric and magnetic field times.
        profile_primal_t = self._compute_longitudinal_profile(
            solver.z,
            t,
            self.zmin,
        )
        profile_dual_t_minus_half = self._compute_longitudinal_profile(
            solver.tz[self.h_start + 1 : self.h_stop + 1],
            t - 0.5 * self.dt,
            self.zmin,
        )
        profile_primal_t_plus_dt = self._compute_longitudinal_profile(
            solver.z[self.e_start : self.e_stop],
            t + self.dt,
            self.zmin,
        )

        # fmt: off
        # Calculate the electric space-time correction.
        electric_space = (
            self.e_norm
            * np.diff(profile_primal_t)[self.h_start : self.h_stop]
        )
        electric_time = (
            self.e_norm * profile_dual_t_minus_half
            - current_profile[self.h_start : self.h_stop]
        ) * (
            solver.dz[self.h_start : self.h_stop]
            / (self.v * self.dt)
        )
        electric_correction = electric_space - electric_time

        # Calculate the magnetic space-time correction.
        magnetic_space = np.diff(current_profile[self.e_start - 1 : self.e_stop])
        magnetic_time = (
            profile_primal_t[self.e_start : self.e_stop]
            - profile_primal_t_plus_dt
        ) * self.h_norm
        magnetic_correction = magnetic_time - magnetic_space
        # fmt: on

        # Weight the electric profile before transferring it to the solver backend.
        xp = solver.E_trans.xp
        delta = self._dispersion_templates["delta"]
        if delta is not None:
            weighted_electric_correction = xp.asarray(
                electric_correction * self._dispersion_h_weight,
                dtype=solver.dtype,
            )
        electric_correction = xp.asarray(electric_correction, dtype=solver.dtype)
        entrance_x, entrance_y, _, _ = self._dispersion_templates["low"]
        electric_x = solver.E_trans.to_matrix("x")[:, :, self.h_start : self.h_stop]
        electric_y = solver.E_trans.to_matrix("y")[:, :, self.h_start : self.h_stop]

        # 1D z correction to 3D x,y,z correction
        xp.multiply(entrance_x[:, :, None], electric_correction, out=electric_x)
        xp.multiply(entrance_y[:, :, None], electric_correction, out=electric_y)
        if delta is not None:
            change_x, change_y, _, _ = delta
            electric_x += change_x[:, :, None] * weighted_electric_correction
            electric_y += change_y[:, :, None] * weighted_electric_correction

        # Weight the magnetic profile before transferring it to the solver backend.
        if delta is not None:
            weighted_magnetic_correction = xp.asarray(
                magnetic_correction * self._dispersion_e_weight,
                dtype=solver.dtype,
            )
        magnetic_correction = xp.asarray(magnetic_correction, dtype=solver.dtype)
        _, _, entrance_x, entrance_y = self._dispersion_templates["low"]
        magnetic_x = solver.H_trans.to_matrix("x")[:, :, self.e_start : self.e_stop]
        magnetic_y = solver.H_trans.to_matrix("y")[:, :, self.e_start : self.e_stop]

        # 1D z correction to 3D x,y,z correction
        xp.multiply(entrance_x[:, :, None], magnetic_correction, out=magnetic_x)
        xp.multiply(entrance_y[:, :, None], magnetic_correction, out=magnetic_y)
        if delta is not None:
            _, _, change_x, change_y = delta
            magnetic_x += change_x[:, :, None] * weighted_magnetic_correction
            magnetic_y += change_y[:, :, None] * weighted_magnetic_correction

    def _update_direct(self, solver, profile):
        """Update the longitudinal current over the complete local domain."""
        # Keep the profile and sequential divisions in their original precision;
        # only the accumulated solver field is rounded to its selected dtype.
        # [C] [m/s] [1/m] / [m] / [m] = [A/m²]
        Jprofile = (
            self.q * self.v * profile / solver.tdx[self.ixs] / solver.tdy[self.iys]
        )
        dJ = Jprofile - self.Jold
        solver.J[self.ixs, self.iys, :, "z"] += dJ
        self.Jold = Jprofile

    def _update_tfsf(self, solver, t, profile):
        """Update the current and transverse fields inside the TF/SF region."""
        t = float(t)
        t_half = t + 0.5 * float(solver.dt)
        # [C] [m/s] [1/m] / [m] / [m] = [A/m²]
        current_profile = (
            self.q * self.v * profile / solver.tdx[self.ixs] / solver.tdy[self.iys]
        )
        Jprofile = current_profile[self.j_start : self.j_stop]
        dJ = Jprofile - self.Jold
        solver.J[self.ixs, self.iys, self.j_start : self.j_stop, "z"] += dJ
        self.Jold = Jprofile

        if solver.injection_done:
            return

        self._update_tfsf_dispersion_correction(solver, t, current_profile)
        # Use xp to stay in GPU when use_GPU=True
        xp = solver.E_trans.xp

        if self.at_low_boundary:
            low = self.j_start
            electric_x, electric_y, _, _ = self.get_injected_2D_slice(
                solver, solver.z[low], t, side="low"
            )
            _, _, magnetic_x, magnetic_y = self.get_injected_2D_slice(
                solver, solver.tz[low + 1], t_half, side="low"
            )
            solver.E_trans.to_matrix("x")[:, :, low] += xp.asarray(electric_x)
            solver.E_trans.to_matrix("y")[:, :, low] += xp.asarray(electric_y)
            solver.H_trans.to_matrix("x")[:, :, low] = -xp.asarray(magnetic_x)
            solver.H_trans.to_matrix("y")[:, :, low] = -xp.asarray(magnetic_y)

        if self.at_high_boundary:
            high = self.j_stop
            electric_x, electric_y, _, _ = self.get_injected_2D_slice(
                solver, solver.z[high], t, side="high"
            )
            _, _, magnetic_x, magnetic_y = self.get_injected_2D_slice(
                solver, solver.tz[high + 1], t_half, side="high"
            )
            solver.E_trans.to_matrix("x")[:, :, high] = -xp.asarray(electric_x)
            solver.E_trans.to_matrix("y")[:, :, high] = -xp.asarray(electric_y)
            solver.H_trans.to_matrix("x")[:, :, high] += xp.asarray(magnetic_x)
            solver.H_trans.to_matrix("y")[:, :, high] += xp.asarray(magnetic_y)

        # At 8 sigma the omitted Gaussian charge is about 6e-16 of the bunch;
        # earlier truncation leaves an exit offset.
        z_source = self.zmin + self.v * (t_half - self.ti)
        if z_source - self.high_plane > 8 * self.sigmaz:
            solver.injection_done = True
            del solver.E_trans, solver.H_trans
            del self._tfsf_field_templates
            del self._dispersion_templates
            del solver.tf_dxz, solver.tf_dyz, solver.tf_dtxz, solver.tf_dtyz
            if solver.verbose > 1:
                print(
                    f"[!] Total-Field/Scattered-Field injection done at t={t:.3e}s, "
                    f"switching to regular field updates"
                )

    @staticmethod
    def _get_tfsf_pec_node_mask(solver, z_index, side):
        """Mark the zero-potential nodes for the TF/SF incident-field solve.

        Fix the outer transverse boundary and each interior node that touches
        a PEC electric edge. When conductivity is active and the selected
        longitudinal boundary is PEC or periodic, also fix nodes that touch
        an electric edge with positive conductivity. This confines the
        prescribed vacuum field to the aperture at the injection plane.
        The time-domain solver still uses the original material coefficients.
        """
        # The outer boundary is PEC, so only the interior nodes need inspection.
        pec_nodes = np.ones((solver.Nx, solver.Ny), dtype=bool)

        # A potential node is PEC when any incident electric edge is PEC.
        pec_nodes[1:-1, 1:-1] = (
            (solver.ieps[1:-1, 1:-1, z_index, "x"] == 0)
            | (solver.ieps[:-2, 1:-1, z_index, "x"] == 0)
            | (solver.ieps[1:-1, 1:-1, z_index, "y"] == 0)
            | (solver.ieps[1:-1, :-2, z_index, "y"] == 0)
            | (solver.ieps[1:-1, 1:-1, z_index, "z"] == 0)
            | (solver.ieps[1:-1, 1:-1, z_index - 1, "z"] == 0)
        )
        boundary = solver.bc_low if side == "low" else solver.bc_high
        if boundary[2].lower() in ("pec", "periodic") and solver.use_conductivity:
            # Keep the prescribed vacuum field out of the lossy shell.
            pec_nodes[1:-1, 1:-1] |= (
                (solver.sigma[1:-1, 1:-1, z_index, "x"] > 0)
                | (solver.sigma[:-2, 1:-1, z_index, "x"] > 0)
                | (solver.sigma[1:-1, 1:-1, z_index, "y"] > 0)
                | (solver.sigma[1:-1, :-2, z_index, "y"] > 0)
                | (solver.sigma[1:-1, 1:-1, z_index, "z"] > 0)
                | (solver.sigma[1:-1, 1:-1, z_index - 1, "z"] > 0)
            )
        return pec_nodes

    def _solve_tfsf_transverse_potential(self, solver, z_index, side):
        """Solve the normalized transverse Poisson problem for TF/SF injection.

        The relativistic beam is represented by a line charge at ``(ixs, iys)``.
        Its normalized scalar potential satisfies the two-dimensional Poisson
        equation on the selected z-plane. The outer boundary and nodes incident
        to any PEC electric edge use the Dirichlet condition ``potential = 0``.
        TF/SF initialization completes the PEC edge constraints between
        these nodes so the potential and time-domain walls agree.
        Primal and dual edge lengths come from ``solver.L`` and ``solver.tL``
        on this plane, matching the lengths used by the time-domain operators.

        Every remaining node contributes one row of a five-point finite-
        difference stencil, ordered as::

            [center, east, west, north, south]

        with the center coefficient equal to the negative sum of the four
        directional coefficients. Rather than visiting the grid with nested
        Python loops, the method finds all free nodes first and calculates these
        five entries for every row as NumPy arrays. The row indices, column
        indices, and coefficients are then flattened into a COO sparse matrix
        and converted to CSR for the linear solve.

        Returns
        -------
        numpy.ndarray
            Normalized scalar potential with shape ``(Nx, Ny)``.
        """
        nx, ny = solver.Nx, solver.Ny
        node_count = nx * ny

        # Map each (x, y) node to its row in the flattened Poisson system.
        # PEC nodes use a Dirichlet row; the five-point stencil applies elsewhere.
        node_indices = np.arange(node_count).reshape(nx, ny)
        pec_nodes = self._get_tfsf_pec_node_mask(solver, z_index, side)
        free_x, free_y = np.nonzero(~pec_nodes)
        free_rows = node_indices[free_x, free_y]

        # Compute the four directional coefficients for every free node at once.
        # Each free row contains [center, east, west, north, south].
        lx = solver.L[:, :, z_index, "x"]
        ly = solver.L[:, :, z_index, "y"]
        tlx = solver.tL[:, :, z_index, "x"]
        tly = solver.tL[:, :, z_index, "y"]
        east = 1.0 / (lx[free_x, free_y] * tlx[free_x, free_y])
        west = 1.0 / (lx[free_x - 1, free_y] * tlx[free_x, free_y])
        north = 1.0 / (ly[free_x, free_y] * tly[free_x, free_y])
        south = 1.0 / (ly[free_x, free_y - 1] * tly[free_x, free_y])

        stencil_columns = np.column_stack(
            (
                free_rows,
                node_indices[free_x + 1, free_y],
                node_indices[free_x - 1, free_y],
                node_indices[free_x, free_y + 1],
                node_indices[free_x, free_y - 1],
            )
        )
        stencil_coefficients = np.column_stack(
            (-(east + west + north + south), east, west, north, south)
        )

        # PEC rows contain only a unit diagonal; append all free-node stencils.
        pec_rows = node_indices[pec_nodes]
        pec_columns = pec_rows
        pec_coefficients = np.ones(pec_rows.size, dtype=solver.dtype)

        free_matrix_rows = np.repeat(free_rows, 5)
        free_matrix_columns = stencil_columns.ravel()
        free_matrix_coefficients = stencil_coefficients.ravel()

        rows = np.concatenate((pec_rows, free_matrix_rows))
        columns = np.concatenate((pec_columns, free_matrix_columns))
        coefficients = np.concatenate((pec_coefficients, free_matrix_coefficients))

        # Excite the beam node with a normalized line charge, unless it lies on PEC.
        source_term = np.zeros(node_count, dtype=solver.dtype)
        source_node = node_indices[self.ixs, self.iys]
        source_term[source_node] = -1.0 / (c_light * epsilon_0)
        source_term[pec_nodes.ravel()] = 0.0

        # Assemble once in COO format, then convert to CSR for the sparse solve.
        matrix = sp.coo_matrix(
            (coefficients, (rows, columns)),
            shape=(node_count, node_count),
            dtype=solver.dtype,
        ).tocsr()
        potential = np.asarray(spsolve(matrix, source_term), dtype=solver.dtype)
        return potential.reshape((nx, ny))

    def _calculate_tfsf_injected_fields(self, solver, z_index, side):
        """Compute transverse TEM templates using the plane's primal edge lengths."""
        if side not in ("low", "high"):
            raise ValueError("side must be either 'low' or 'high'")

        potential = self._solve_tfsf_transverse_potential(solver, z_index, side)
        electric_x = np.zeros((solver.Nx, solver.Ny), dtype=solver.dtype)
        electric_y = np.zeros_like(electric_x)
        lx = solver.L[:-1, :, z_index, "x"]
        ly = solver.L[:, :-1, z_index, "y"]
        # Zero-length constrained edges carry no electric line integral.
        np.divide(
            -np.diff(potential, axis=0), lx, out=electric_x[:-1, :], where=lx != 0
        )
        np.divide(
            -np.diff(potential, axis=1), ly, out=electric_y[:, :-1], where=ly != 0
        )

        wave_impedance = np.dtype(solver.dtype).type(Z0)
        magnetic_x = -electric_y / wave_impedance
        magnetic_y = electric_x / wave_impedance
        self._tfsf_field_templates[side] = (
            electric_x,
            electric_y,
            magnetic_x,
            magnetic_y,
        )

    def get_injected_2D_slice(self, solver, z_pos, t, side):
        """
        Evaluates the analytical 2D transverse E and H fields at a specific
        scalar z-coordinate and time t.

        Parameters
        ----------
        solver : object
            The solver instance containing the simulation grid and parameters.
        z_pos : float
            The exact staggered z-coordinate of the boundary plane [m].
        t : float
            The exact staggered simulation time [s].
        side : {'low', 'high'}
            Specifies which boundary plane to evaluate ('low' or 'high').

        Returns
        -------
        E_inj_x, E_inj_y, H_inj_x, H_inj_y : 2D numpy arrays of shape (Nx, Ny)
        """

        profile = self._compute_longitudinal_profile(z_pos, t, self.zmin)
        Jz_pos = self.q * self.v * profile  # [A]
        Jz_pos /= solver.tdx[self.ixs] * solver.tdy[self.iys]  # [A/m²]
        Jz_pos = np.asarray(Jz_pos, dtype=solver.dtype)

        electric_x, electric_y, magnetic_x, magnetic_y = self._tfsf_field_templates[
            side
        ]

        return (  # compatibility with np.float32
            np.multiply(electric_x, Jz_pos, dtype=solver.dtype),
            np.multiply(electric_y, Jz_pos, dtype=solver.dtype),
            np.multiply(magnetic_x, Jz_pos, dtype=solver.dtype),
            np.multiply(magnetic_y, Jz_pos, dtype=solver.dtype),
        )

    def plot(self, t):
        """
        Plot the time evolution of the beam current profile.

        Parameters
        ----------
        t : array_like
            Array of time values [s].
        """
        profile = self._compute_longitudinal_profile(0.0, t, 0.0)
        source = self.q * self.v * profile  # line current [A]

        fig, ax = plt.subplots()
        ax.plot(t, source, "darkorange")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Beam current [A]", color="darkorange")
        ax.set_ylim(0.0, +np.abs(source).max() * 1.3)

        fig.tight_layout()
        plt.show()
