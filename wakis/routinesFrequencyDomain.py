# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

import time

import numpy as np
from scipy.constants import c as c_light
from tqdm import tqdm

from .field import Field
from .wakeSolver import WakeSolver


class RoutinesFrequencyDomainMixin:
    def _beam_lines(self, wake):
        """
        Beam velocity, flat indices and z positions of the source and test
        Ez lines, and the transverse gradient weights.

        Ez(i, j, :) lies on the primal grid line (grid.x[i], grid.y[j]), as
        for the time-domain beam source. The physical Ez edges k = 0 ... Nz-2
        lie at the primal edge midpoints tz[1:Nz]; the last stored Ez is a
        zero-length ghost edge of the symmetric FIT stencil. The source line
        covers all physical edges; as in time domain, ``wake.skip_cells``
        trims only the integration path of the test lines, at both ends.

        ``tests`` has shape (2, 3, n_path): the test line (i, j) with its
        neighbours i-1, i+1 in x (``tests[0]``) and j-1, j+1 in y
        (``tests[1]``); ``tests[0, 1]`` is the test line itself. ``weights``
        (2, 3) are the 3-point first-derivative weights of
        ``WakeSolver.calc_trans_WP`` on these lines.
        """
        if wake is not None:
            self.wake = wake
        if self.wake is None:
            raise AttributeError(
                "No WakeSolver given to SolverFrequencyDomain (wake=...)."
            )
        if self.wake.beta <= 0.0:
            raise ValueError("wake.beta must be greater than zero.")

        x, y = self.grid.x, self.grid.y

        def line(i, j):
            k = np.arange(self.Nz - 1)
            return 2 * self.N + i + j * self.Nx + k * self.Nx * self.Ny

        source = line(
            np.abs(x - self.wake.xsource).argmin(),
            np.abs(y - self.wake.ysource).argmin(),
        )
        i = np.abs(x - self.wake.xtest).argmin()
        j = np.abs(y - self.wake.ytest).argmin()
        if not (0 < i < self.Nx - 1 and 0 < j < self.Ny - 1):
            raise ValueError(
                "The transverse impedance needs an Ez grid line on each side of "
                "the test position in x and y; move (xtest, ytest) inside."
            )
        tests = np.array(
            [
                [line(i + d, j) for d in (-1, 0, 1)],
                [line(i, j + d) for d in (-1, 0, 1)],
            ]
        )
        weights = np.array(
            [
                WakeSolver._central_diff_weights(x[i - 1 : i + 2]),
                WakeSolver._central_diff_weights(y[j - 1 : j + 2]),
            ]
        )
        n_edges = self.Nz - 1
        skip = self.wake.skip_cells
        if skip < 0 or 2 * skip >= n_edges:
            raise ValueError(
                "wake.skip_cells must be >= 0 and leave part of the z path."
            )
        path = slice(skip, n_edges - skip)
        z = self.tz[1 : self.Nz]
        velocity = self.wake.beta * c_light
        return velocity, source, z, tests[..., path], z[path], weights

    def impedance_sweep(self, frequencies, wake=None, field_monitor=None):
        """
        Longitudinal and transverse beam-coupling impedance from a direct
        solve per frequency.

        A beam-current harmonic of 1 A travels along +z on the Ez line
        nearest to (xsource, ysource), J_z = exp(-j k z) [A] with
        k = omega / (beta c) (convention exp(+j omega t)). The longitudinal
        impedance is the voltage seen by a test particle on the Ez line
        nearest to (xtest, ytest), Z = -sum e_z exp(+j k z) / (1 A), with
        e_z the Ez grid voltages of all physical edges. The transverse
        impedance follows from the Panofsky-Wenzel theorem,
        Zx = (v / omega) dZ/dxtest and Zy = (v / omega) dZ/dytest, with the
        3-point derivative over the neighbouring Ez lines of the same solve,
        as ``WakeSolver.calc_trans_WP`` does in time domain. Like the
        time-domain ``wake.Zx``, it is not divided by the source offset.

        Parameters
        ----------
        frequencies : array_like
            Frequencies [Hz], positive.
        wake : WakeSolver, optional
            Beam velocity (beta), source and test positions, and
            ``skip_cells``, which trims the integration path of the test
            lines at both ends as in time domain. Default: ``self.wake``.
        field_monitor : FieldMonitor, optional
            Receives the solved E field [V/m] at its frequencies, which are
            solved in addition to ``frequencies``. The field is that of the
            1 A beam-current harmonic; by linearity, it scales with the
            beam-current spectrum.

        Returns
        -------
        frequencies : ndarray
            The requested frequencies [Hz].
        Z_long : ndarray
            Longitudinal impedance [Ohm], also stored in ``self.Z_long``
            and ``wake.Z`` (with ``self.f`` and ``wake.f``).
        Zx, Zy : ndarray
            Transverse impedances [Ohm], also stored in ``self.Zx``,
            ``self.Zy`` and ``wake.Zx``, ``wake.Zy`` (with ``wake.fx``,
            ``wake.fy``).

        Raises
        ------
        ValueError
            If the test position has no Ez grid line on each side in x or y,
            or ``wake.skip_cells`` leaves no integration path.
        RuntimeError
            If the beam line crosses inactive DOFs, e.g. a PEC solid.
        """
        frequencies = np.asarray(frequencies, dtype=float)
        if frequencies.ndim != 1 or len(frequencies) == 0:
            raise ValueError("frequencies must be a non-empty 1D array.")
        if np.any(~np.isfinite(frequencies)) or np.any(frequencies <= 0.0):
            raise ValueError("frequencies must be finite and positive.")

        velocity, source_line, z, tests, z_test, weights = self._beam_lines(wake)
        inactive = np.count_nonzero(~self.active_E[source_line])
        if inactive:
            raise RuntimeError(
                f"{inactive} beam-source DOFs are inactive. Check the source "
                "position and the PEC geometry."
            )

        monitor_frequencies = (
            np.asarray(field_monitor.frequencies, dtype=float)
            if field_monitor is not None
            else np.array([])
        )
        solve_frequencies = np.unique(
            np.concatenate([frequencies, monitor_frequencies])
        )
        sweep_index = {float(f): i for i, f in enumerate(frequencies)}
        monitor_index = {float(f): i for i, f in enumerate(monitor_frequencies)}
        Z_long, Zx, Zy = np.zeros((3, len(frequencies)), dtype=np.complex128)

        t0 = time.time()
        if self.verbose:
            print("Running frequency-domain impedance sweep...")
        for f in tqdm(solve_frequencies, disable=not self.verbose):
            omega = 2.0 * np.pi * f
            k = omega / velocity
            source = np.zeros(3 * self.N, dtype=np.complex128)
            source[source_line] = np.exp(-1j * k * z)
            e = self.solve(omega, source)

            if float(f) in sweep_index:
                n = sweep_index[float(f)]
                # Longitudinal impedance on the test line and its neighbours
                Z_tests = -e[tests] @ np.exp(1j * k * z_test)
                Z_long[n] = Z_tests[0, 1]
                Zx[n], Zy[n] = np.sum(weights * Z_tests, axis=1) / k
            if float(f) in monitor_index:
                self._store_monitor_field(field_monitor, e, monitor_index[float(f)])

        self.f = frequencies.copy()
        self.Z_long = Z_long.copy()
        self.wake.f = frequencies.copy()
        self.wake.Z = Z_long.copy()
        self.Zx, self.Zy = Zx.copy(), Zy.copy()
        self.wake.fx, self.wake.fy = frequencies.copy(), frequencies.copy()
        self.wake.Zx, self.wake.Zy = Zx.copy(), Zy.copy()
        self.simulation_time = time.time() - t0
        return frequencies, Z_long, Zx, Zy

    def _store_monitor_field(self, field_monitor, e, index):
        """
        Store the E field [V/m] of grid voltages ``e`` in a FieldMonitor.

        The field goes into the monitor's accumulator arrays of shape
        (n_freq, Nx, Ny, Nz), at the frequency ``index``, where the
        time-domain DFT accumulates its spectra; ``get_components`` returns
        them as for a time-domain run.
        """
        components = self._field_components(e)
        if field_monitor.Ex_acc is None:
            field_monitor.shape = (self.Nx, self.Ny, self.Nz)
            field_monitor.xp = np
            shape = (len(field_monitor.frequencies), *field_monitor.shape)
            for name in ("Ex_acc", "Ey_acc", "Ez_acc"):
                setattr(field_monitor, name, np.zeros(shape, dtype=np.complex128))
        for name in ("Ex", "Ey", "Ez"):
            getattr(field_monitor, f"{name}_acc")[index] = components[name]

    def _field_components(self, e):
        """
        E field [V/m] of full grid voltages ``e`` (shape (3*N,)), as
        {'Ex', 'Ey', 'Ez'} with arrays of shape (Nx, Ny, Nz): the voltages are
        divided by the edge lengths, zero-length ghost edges give zero.
        """
        lengths = self.Ds.diagonal()
        E = Field(self.Nx, self.Ny, self.Nz, dtype=e.dtype)
        E.fromarray(np.divide(e, lengths, out=np.zeros_like(e), where=lengths != 0))
        return {f"E{d}": E.to_matrix(d) for d in "xyz"}

    def eigenmode_impedance(
        self, frequencies, eigenfrequencies, eigenvectors, wake=None
    ):
        """
        Longitudinal and transverse impedance from lossless eigenmodes
        (modal expansion).

        With the eigenpairs tCMnuC e_n = omega_n^2 Meps e_n of
        ``solve_eigenmodes``, the beam of ``impedance_sweep`` excites each
        mode with the overlap S_n = sum conj(e_n,z) exp(-j k z) on the source
        line and is seen with T_n = sum e_n,z exp(+j k z) on the test line:

            Z_n = j omega T_n S_n / (C_n (omega_n^2 - omega^2)),
            C_n = e_n^H Meps e_n,

        independent of the eigenvector normalization. Lossless: each term
        is purely reactive with a pole at omega_n. The transverse impedance
        follows from T_n on the neighbouring Ez lines as in
        ``impedance_sweep``: Zx = (v / omega) dZ/dxtest, likewise Zy.

        Parameters
        ----------
        frequencies : array_like
            Evaluation frequencies [Hz], positive.
        eigenfrequencies : array_like
            Eigenfrequencies [Hz], positive.
        eigenvectors : ndarray
            Reduced eigenvectors, shape (n_active_E_dofs, n_modes).
        wake : WakeSolver, optional
            Beam velocity, positions and ``skip_cells``. Default:
            ``self.wake``.

        Returns
        -------
        Z_long, Zx, Zy : ndarray
            Longitudinal and transverse impedances [Ohm], summed over the
            modes.
        """
        frequencies = np.asarray(frequencies, dtype=float)
        eigenfrequencies = np.asarray(eigenfrequencies, dtype=float)
        eigenvectors = np.asarray(eigenvectors)
        if frequencies.ndim != 1 or eigenfrequencies.ndim != 1:
            raise ValueError("frequencies and eigenfrequencies must be 1D.")
        if eigenvectors.shape != (len(self.free_E_idx), len(eigenfrequencies)):
            raise ValueError(
                "eigenvectors must have shape (n_active_E_dofs, n_modes) with one "
                "column per eigenfrequency."
            )
        if np.any(frequencies <= 0.0) or np.any(eigenfrequencies <= 0.0):
            raise ValueError("frequencies and eigenfrequencies must be positive.")
        velocity, source_line, z, tests, z_test, weights = self._beam_lines(wake)

        # Ez of each mode on the beam lines; inactive DOFs carry zero.
        reduced = np.full(3 * self.N, -1)
        reduced[self.free_E_idx] = np.arange(len(self.free_E_idx))

        def on_lines(lines):
            """Ez of each mode on the lines, shape (*lines.shape, n_modes)."""
            rows = reduced[lines]
            values = eigenvectors[np.maximum(rows, 0)]
            return np.where(rows[..., None] >= 0, values, 0.0)

        Cn = np.real(np.sum(np.conj(eigenvectors) * (self.Meps @ eigenvectors), axis=0))
        if np.any(Cn <= 0.0):
            raise RuntimeError("Non-positive modal electric coefficient found.")

        omega = 2.0 * np.pi * frequencies
        k = omega / velocity
        source_coupling = np.conj(on_lines(source_line)).T @ np.exp(
            -1j * np.outer(z, k)
        )
        test_coupling = np.einsum(
            "abzn,zf->abnf", on_lines(tests), np.exp(1j * np.outer(z_test, k))
        )
        omega_n = 2.0 * np.pi * eigenfrequencies
        with np.errstate(divide="ignore", invalid="ignore"):
            modal = (
                1j
                * omega[None, :]
                * source_coupling
                / (Cn[:, None] * (omega_n[:, None] ** 2 - omega[None, :] ** 2))
            )
        # Longitudinal impedance on the test line and its neighbours
        Z_tests = np.sum(test_coupling * modal, axis=2)
        Zx, Zy = np.einsum("ab,abf->af", weights, Z_tests) / k
        return Z_tests[0, 1], Zx, Zy
