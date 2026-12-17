# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh, spsolve

from .routinesFrequencyDomain import RoutinesFrequencyDomainMixin
from .solver import Solver

try:
    # Optional: Intel MKL PARDISO, a multithreaded sparse direct solver with
    # nested-dissection ordering, much faster than SciPy's SuperLU for 3D FIT.
    from pydiso.mkl_solver import MKLPardisoSolver
except ImportError:
    MKLPardisoSolver = None

# PARDISO matrix type 6: complex symmetric (A = A^T, not Hermitian).
PARDISO_COMPLEX_SYMMETRIC = 6

# Peak memory of one factorization of a 3D FIT system with N unknowns,
# alpha * N^(4/3) bytes (nested-dissection scaling). Calibrated on the
# notebook-005 cavity from 3.3e4 to 5.5e5 unknowns: complex-symmetric PARDISO
# 0.18-0.19 kB. SciPy's SuperLU stores 0.5-1.1 kB of factors (growing with N,
# no nested-dissection ordering) and peaks at about twice that.
MEMORY_PER_UNKNOWN_4_3 = {"pardiso": 0.2e3, "scipy": 1e3}


class SolverFrequencyDomain(RoutinesFrequencyDomainMixin, Solver):
    def __init__(
        self,
        grid,
        bc_low=("periodic", "periodic", "periodic"),
        bc_high=("periodic", "periodic", "periodic"),
        use_pardiso=None,
        **kwargs,
    ):
        """
        Frequency-domain FIT solver on the system matrices of ``Solver``.

        Solves A(omega) e = -j for the electric grid voltages e, with the
        curl, material and metric matrices shared with ``SolverTD``, so it
        works for any geometry mode.

        Parameters
        ----------
        grid : GridFIT3D
            Mesh and geometry.
        bc_low, bc_high : sequence of str, optional
            Boundary conditions on the low and high faces in x, y, z order:
            periodic (default), PEC/electric or PMC/magnetic.
        use_pardiso : bool or None, optional
            Linear solver for ``solve``: True uses Intel MKL PARDISO
            (package ``pydiso``), False SciPy's SuperLU. None (default)
            uses PARDISO if ``pydiso`` is installed.
        **kwargs
            Passed to ``Solver``: ``use_stl``, ``dtype``, ``bg``, ``verbose``.
        """
        if use_pardiso and MKLPardisoSolver is None:
            raise ImportError("use_pardiso=True needs the package 'pydiso'.")
        self.use_pardiso = (
            MKLPardisoSolver is not None if use_pardiso is None else use_pardiso
        )

        bcs = {bc.lower() for bc in (*bc_low, *bc_high)}
        unsupported = bcs - {"periodic", "pec", "electric", "pmc", "magnetic"}
        if unsupported:
            raise NotImplementedError(
                "SolverFrequencyDomain supports periodic, PEC/electric and "
                f"PMC/magnetic boundaries; unsupported: {sorted(unsupported)}"
            )

        super().__init__(grid, bc_low=list(bc_low), bc_high=list(bc_high), **kwargs)
        self._assemble_material_matrices()
        self._build_active_e_dofs()
        self._assemble_operators()
        self._estimate_memory()

    def _estimate_memory(self):
        """
        Estimate the memory of one factorization of the system matrix.

        Unlike time stepping, whose memory grows linearly with the number of
        cells, a direct solve needs about alpha * N^(4/3) for N unknowns
        (``memory_estimate`` [bytes]): alpha = 0.2 kB with PARDISO, e.g.
        0.9 GB for 1e5 and 20 GB for 1e6 unknowns, and 1 kB with SciPy's
        SuperLU, whose peak can be twice that. Accurate to about a factor of
        two. Comparing it with the available memory is left to the user, who
        can check it before any solve.
        """
        n_unknowns = len(self.free_E_idx)
        alpha = MEMORY_PER_UNKNOWN_4_3["pardiso" if self.use_pardiso else "scipy"]
        self.memory_estimate = alpha * n_unknowns ** (4 / 3)
        if self.verbose:
            print(
                f"Frequency-domain system: {n_unknowns} unknowns, about "
                f"{self.memory_estimate / 1e9:.2g} GB per factorization."
            )

    def _build_active_e_dofs(self):
        """
        Electric DOFs of the reduced system (``active_E``, ``free_E_idx``).

        Inactive are DOFs in PEC material (ieps = 0), on PEC walls and
        periodic high-side copies, and on the zero-length ghost edges of the
        symmetric FIT stencil (L = 0).
        """
        # PEC walls and periodic high-side copies are imposed on the curl:
        # _apply_bc_to_C multiplies C by the electric boundary mask, which
        # zeros their columns. A zero column therefore marks a boundary DOF,
        # except in 1D setups, where Ez has no curl coupling at all.
        if sum(P.nnz == 0 for P in (self.Px, self.Py, self.Pz)) >= 2:
            raise NotImplementedError(
                "SolverFrequencyDomain needs at least two axes with more than one cell."
            )
        active_boundary = np.asarray(abs(self.C).sum(axis=0)).ravel() != 0
        self.active_E = (
            (self.iDeps.diagonal() != 0.0)
            & active_boundary
            & (self.Ds.diagonal() != 0.0)
        )
        self.free_E_idx = np.flatnonzero(self.active_E)

    def _assemble_operators(self):
        """
        Frequency-independent operators of the reduced system.

        Electric DOFs are reduced to ``free_E_idx``; magnetic DOFs stay in
        the full space (PMC walls are zero rows of C). With the diagonal
        matrices of Solver:

            C_red  = C[:, free_E_idx]
            Mnu    = tDs iDmu iDa          (reluctance, magnetic DOFs)
            Meps   = (Ds iDeps itDa)^-1    (permittivity, reduced)
            Msigma = Dsigma (Ds itDa)^-1   (conductivity, reduced)
            tCMnuC = C_red^T Mnu C_red     (curl-curl matrix)
        """
        free = self.free_E_idx
        self.C_red = self.C.tocsr()[:, free].tocsr()
        self.Mnu = diags(
            self.tDs.diagonal() * self.iDmu.diagonal() * self.iDa.diagonal()
        ).tocsr()
        edge_over_face = (self.Ds.diagonal() * self.itDa.diagonal())[free]
        self.Meps = diags(1.0 / (edge_over_face * self.iDeps.diagonal()[free])).tocsr()
        self.Msigma = diags(self.Dsigma.diagonal()[free] / edge_over_face).tocsr()
        self.tCMnuC = (self.C_red.T @ self.Mnu @ self.C_red).tocsr()

    def build_system_matrix(self, omega):
        """
        Reduced system matrix for exp(+j omega t), omega [rad/s] > 0:

            A(omega) = Msigma + j omega Meps + tCMnuC / (j omega)
        """
        omega = float(omega)
        if not np.isfinite(omega) or omega <= 0.0:
            raise ValueError("omega must be finite and positive.")
        return (
            self.Msigma + 1j * omega * self.Meps + self.tCMnuC / (1j * omega)
        ).tocsr()

    def solve(self, omega, source):
        """
        Solve A(omega) e = -j for the electric grid voltages e [V].

        Parameters
        ----------
        omega : float
            Angular frequency [rad/s].
        source : array_like
            Full electric current vector j [A] (currents through the dual
            faces), shape (3*N,).

        Returns
        -------
        e : ndarray
            Full electric grid-voltage vector, shape (3*N,); zero on inactive
            DOFs.
        """
        source = np.asarray(source)
        if source.shape != (3 * self.N,):
            raise ValueError(
                f"source must have shape {(3 * self.N,)}, got {source.shape}."
            )
        e = np.zeros(3 * self.N, dtype=np.complex128)
        e[self.free_E_idx] = self._solve_reduced(
            self.build_system_matrix(omega), -source[self.free_E_idx]
        )
        return e

    def _solve_reduced(self, A, b):
        """
        Solve A x = b on the active electric DOFs (``free_E_idx``).

        A is complex symmetric (diagonal material matrices plus
        C^T Mnu C), so PARDISO factors only its upper triangle with
        symmetric pivoting: about 4x less memory and time than the
        equivalent real nonsymmetric system of twice the size. MKL's memory
        is released with the solver object after the solve.
        """
        if not self.use_pardiso:
            return spsolve(A, b)
        pardiso = MKLPardisoSolver(A.tocsr(), matrix_type=PARDISO_COMPLEX_SYMMETRIC)
        return pardiso.solve(np.asarray(b, dtype=np.complex128))

    def solve_eigenmodes(self, n_modes=6, target_frequency=None):
        """
        Lossless eigenmodes tCMnuC e = omega^2 Meps e of the reduced system.

        Parameters
        ----------
        n_modes : int, optional
            Number of eigenmodes. Default 6.
        target_frequency : float, optional
            Target [Hz]: shift-invert returns the modes nearest to it.
            Without it, the smallest-magnitude eigenvalues are requested.
            Either way, static gradient fields of the curl-curl nullspace
            (omega ~ 0, frequency 0 or NaN) can be among the results.

        Returns
        -------
        frequencies : ndarray
            Eigenfrequencies [Hz], ascending; NaN for negative eigenvalues.
        modes : ndarray
            Reduced eigenvectors, shape (n_active_E_dofs, n_modes).
        eigenvalues : ndarray
            Eigenvalues omega^2 [rad^2/s^2].

        Raises
        ------
        NotImplementedError
            For lossy systems (Msigma != 0).
        """
        if np.any(self.Msigma.diagonal() != 0.0):
            raise NotImplementedError(
                "The eigenmode solver supports lossless systems only."
            )
        if target_frequency is None:
            eigenvalues, modes = eigsh(self.tCMnuC, k=n_modes, M=self.Meps, which="SM")
        else:
            target_frequency = float(target_frequency)
            if not np.isfinite(target_frequency) or target_frequency <= 0.0:
                raise ValueError("target_frequency must be finite and positive.")
            eigenvalues, modes = eigsh(
                self.tCMnuC,
                k=n_modes,
                M=self.Meps,
                sigma=(2.0 * np.pi * target_frequency) ** 2,
                which="LM",
            )
        order = np.argsort(eigenvalues)
        eigenvalues, modes = eigenvalues[order], modes[:, order]
        frequencies = np.full(eigenvalues.shape, np.nan)
        positive = eigenvalues > 0.0
        frequencies[positive] = np.sqrt(eigenvalues[positive]) / (2.0 * np.pi)
        return frequencies, modes, eigenvalues

    def eigenmode_fields(self, modes):
        """
        E fields [V/m] of eigenmodes, in the form of ``FieldMonitor``.

        Parameters
        ----------
        modes : ndarray
            Reduced eigenvectors from ``solve_eigenmodes``, shape
            (n_active_E_dofs, n_modes), or one mode of shape
            (n_active_E_dofs,).

        Returns
        -------
        dict
            {'Ex', 'Ey', 'Ez'}, each of shape (n_modes, Nx, Ny, Nz), like
            ``FieldMonitor.get_components()`` with modes instead of
            frequencies. The normalization is that of the eigenvectors.
        """
        modes = np.asarray(modes).reshape(len(self.free_E_idx), -1)
        fields = {name: [] for name in ("Ex", "Ey", "Ez")}
        for mode in modes.T:
            e = np.zeros(3 * self.N, dtype=mode.dtype)
            e[self.free_E_idx] = mode
            for name, component in self._field_components(e).items():
                fields[name].append(component)
        return {name: np.array(components) for name, components in fields.items()}
