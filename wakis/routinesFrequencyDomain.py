# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

import time

import numpy as np
from scipy.constants import c as c_light
from tqdm import tqdm

from .field import Field


class RoutinesFrequencyDomainMixin:
    def _beam_lines(self, wake):
        """
        Beam velocity and the flat indices of the source and test Ez lines.

        Ez(i, j, :) lies on the primal grid line (grid.x[i], grid.y[j]), as
        for the time-domain beam source. The physical Ez edges k = 0 ... Nz-2
        lie at the primal edge midpoints tz[1:Nz]; the last stored Ez is a
        zero-length ghost edge of the symmetric FIT stencil.
        """
        if wake is not None:
            self.wake = wake
        if self.wake is None:
            raise AttributeError(
                "No WakeSolver given to SolverFrequencyDomain (wake=...)."
            )
        if self.wake.beta <= 0.0:
            raise ValueError("wake.beta must be greater than zero.")

        def line(x, y):
            i = np.abs(self.grid.x - x).argmin()
            j = np.abs(self.grid.y - y).argmin()
            k = np.arange(self.Nz - 1)
            return 2 * self.N + i + j * self.Nx + k * self.Nx * self.Ny

        source = line(self.wake.xsource, self.wake.ysource)
        test = line(self.wake.xtest, self.wake.ytest)
        return self.wake.beta * c_light, source, test, self.tz[1 : self.Nz]

    def impedance_sweep(self, frequencies, wake=None, field_monitor=None, current=1.0):
        """
        Longitudinal beam-coupling impedance from a direct solve per frequency.

        A beam of current ``current`` travels along +z on the Ez line
        nearest to (xsource, ysource), J_z = current exp(-j k z) with
        k = omega / (beta c) (convention exp(+j omega t)). The impedance is
        the voltage seen by a test particle on the Ez line nearest to
        (xtest, ytest), Z = -sum e_z exp(+j k z) / current, with e_z the Ez
        grid voltages of all physical edges.

        Parameters
        ----------
        frequencies : array_like
            Frequencies [Hz], positive.
        wake : WakeSolver, optional
            Beam velocity (beta), source and test positions. Default:
            ``self.wake``.
        field_monitor : FieldMonitor, optional
            Receives the solved E field [V/m] at its frequencies, which are
            solved in addition to ``frequencies``.
        current : float, optional
            Beam current [A]. Default 1 A.

        Returns
        -------
        frequencies : ndarray
            The requested frequencies [Hz].
        Z_long : ndarray
            Longitudinal impedance [Ohm], also stored in ``self.Z_long``
            and ``wake.Z`` (with ``self.f`` and ``wake.f``).

        Raises
        ------
        RuntimeError
            If the beam line crosses inactive DOFs, e.g. a PEC solid.
        """
        frequencies = np.asarray(frequencies, dtype=float)
        if frequencies.ndim != 1 or len(frequencies) == 0:
            raise ValueError("frequencies must be a non-empty 1D array.")
        if np.any(~np.isfinite(frequencies)) or np.any(frequencies <= 0.0):
            raise ValueError("frequencies must be finite and positive.")
        if current == 0.0:
            raise ValueError("current must be non-zero.")

        velocity, source_line, test_line, z = self._beam_lines(wake)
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
        Z_long = np.zeros(len(frequencies), dtype=np.complex128)

        t0 = time.time()
        if self.verbose:
            print("Running frequency-domain impedance sweep...")
        for f in tqdm(solve_frequencies, disable=not self.verbose):
            omega = 2.0 * np.pi * f
            k = omega / velocity
            source = np.zeros(3 * self.N, dtype=np.complex128)
            source[source_line] = current * np.exp(-1j * k * z)
            e = self.solve(omega, source)

            if float(f) in sweep_index:
                Z_long[sweep_index[float(f)]] = (
                    -e[test_line] @ np.exp(1j * k * z) / current
                )
            if np.any(np.isclose(monitor_frequencies, f, rtol=1e-12, atol=0.0)):
                self._store_monitor_field(field_monitor, e, f)

        self.f = frequencies.copy()
        self.Z_long = Z_long.copy()
        self.wake.f = frequencies.copy()
        self.wake.Z = Z_long.copy()
        self.simulation_time = time.time() - t0
        return frequencies, Z_long

    def _store_monitor_field(self, field_monitor, e, frequency):
        """
        Store the E field [V/m] of grid voltages ``e`` in a FieldMonitor.

        The field goes into the monitor's accumulator arrays of shape
        (n_freq, Nx, Ny, Nz), at the index of ``frequency``, where the
        time-domain DFT accumulates its spectra; ``get_components`` returns
        them as for a time-domain run.
        """
        matches = np.flatnonzero(
            np.isclose(field_monitor.frequencies, frequency, rtol=1e-12, atol=0.0)
        )
        if len(matches) != 1:
            raise ValueError(
                f"Frequency {frequency} Hz must occur exactly once in the FieldMonitor."
            )
        components = self._field_components(e)
        if field_monitor.Ex_acc is None:
            field_monitor.shape = (self.Nx, self.Ny, self.Nz)
            field_monitor.xp = np
            shape = (len(field_monitor.frequencies), *field_monitor.shape)
            for name in ("Ex_acc", "Ey_acc", "Ez_acc"):
                setattr(field_monitor, name, np.zeros(shape, dtype=np.complex128))
        for name in ("Ex", "Ey", "Ez"):
            getattr(field_monitor, f"{name}_acc")[matches[0]] = components[name]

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

    def eigenmode_longitudinal_impedance(
        self, frequencies, eigenfrequencies, eigenvectors, wake=None, skip_cells=0
    ):
        """
        Longitudinal impedance from lossless eigenmodes (modal expansion).

        With the eigenpairs tCMnuC e_n = omega_n^2 Meps e_n of
        ``solve_eigenmodes``, the beam of ``impedance_sweep`` excites each
        mode with the overlap S_n = sum conj(e_n,z) exp(-j k z) on the source
        line and is seen with T_n = sum e_n,z exp(+j k z) on the test line:

            Z_n = j omega T_n S_n / (C_n (omega_n^2 - omega^2)),
            C_n = e_n^H Meps e_n,

        independent of the eigenvector normalization. Lossless: each term
        is purely reactive with a pole at omega_n.

        Parameters
        ----------
        frequencies : array_like
            Evaluation frequencies [Hz], positive.
        eigenfrequencies : array_like
            Eigenfrequencies [Hz], positive.
        eigenvectors : ndarray
            Reduced eigenvectors, shape (n_active_E_dofs, n_modes).
        wake : WakeSolver, optional
            Beam velocity and positions. Default: ``self.wake``.
        skip_cells : int, optional
            Cells excluded at each end of the z path. Default 0.

        Returns
        -------
        Z_long : ndarray
            Sum of the modal impedances [Ohm].
        Z_modes : ndarray
            Modal impedances, shape (n_modes, n_frequencies).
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
        n_edges = self.Nz - 1
        if skip_cells < 0 or 2 * skip_cells >= n_edges:
            raise ValueError("skip_cells must be >= 0 and leave part of the z path.")

        velocity, source_line, test_line, z = self._beam_lines(wake)
        path = slice(skip_cells, n_edges - skip_cells)
        source_line, test_line, z = source_line[path], test_line[path], z[path]

        # Ez of each mode on the beam lines; inactive DOFs carry zero.
        reduced = np.full(3 * self.N, -1)
        reduced[self.free_E_idx] = np.arange(len(self.free_E_idx))

        def on_line(line):
            rows = reduced[line]
            values = eigenvectors[np.maximum(rows, 0)]
            return np.where(rows[:, None] >= 0, values, 0.0).T

        mode_source, mode_test = on_line(source_line), on_line(test_line)
        Cn = np.real(np.sum(np.conj(eigenvectors) * (self.Meps @ eigenvectors), axis=0))
        if np.any(Cn <= 0.0):
            raise RuntimeError("Non-positive modal electric coefficient found.")

        omega = 2.0 * np.pi * frequencies
        k = omega / velocity
        test_coupling = mode_test @ np.exp(1j * np.outer(z, k))
        source_coupling = np.conj(mode_source) @ np.exp(-1j * np.outer(z, k))
        omega_n = 2.0 * np.pi * eigenfrequencies
        with np.errstate(divide="ignore", invalid="ignore"):
            Z_modes = (
                1j
                * omega[None, :]
                * test_coupling
                * source_coupling
                / (Cn[:, None] * (omega_n[:, None] ** 2 - omega[None, :] ** 2))
            )
        return np.sum(Z_modes, axis=0), Z_modes
