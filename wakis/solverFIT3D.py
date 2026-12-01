# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

import time

import h5py
import numpy as np
from scipy.constants import c as c_light
from scipy.constants import epsilon_0 as eps_0
from scipy.constants import mu_0 as mu_0
from scipy.sparse import csc_matrix as sparse_mat
from scipy.sparse import diags, hstack, vstack

from .boundaries import BCsMixin
from .conformal.materials import conformal_materials, region_material_table
from .conformal.metrics import conductor_cuts, cut_metrics
from .conformal.stabilization import (
    area_floor,
    eliminate_small_edges,
    select_small_edges,
)
from .field import Field
from .logger import Logger
from .materials import VALID_MATERIAL_TYPES, material_lib
from .plotting import PlotMixinSolver as PlotMixin
from .routines import RoutinesMixin

try:
    import cupy as cp
    from cupyx.scipy.sparse import csc_matrix as gpu_sparse_mat

    imported_cupyx = True
except ImportError:
    imported_cupyx = False

try:
    from sparse_dot_mkl import csr_matrix as mkl_sparse_mat
    from sparse_dot_mkl import dot_product_mkl

    imported_mkl = True
except ImportError:
    imported_mkl = False


class SolverFIT3D(PlotMixin, RoutinesMixin, BCsMixin):
    def __init__(
        self,
        grid,
        wake=None,
        cfln=0.5,
        dt=None,
        bc_low=["Periodic", "Periodic", "Periodic"],
        bc_high=["Periodic", "Periodic", "Periodic"],
        use_stl=False,
        use_conductors=False,
        use_gpu=False,
        use_mpi=False,
        use_sibc=False,
        fmax=1e9,
        dtype=np.float64,
        n_pml=10,
        kappa_max=5,
        alpha_max=0.05,
        sigma_factor=1,
        pml_exp=4,
        source_type="direct",
        bg=[1.0, 1.0, 0.0],
        verbose=2,
    ):
        """
        3D time-domain electromagnetic solver based on the Finite Integration
        Technique (FIT).

        Using GridFIT3D's mesh and geometry, it handles the material assignment,
        boundary conditions and time-stepping.
        Supports CPU, optional GPU acceleration (cupyx) and MPI
        domain decomposition. Provides utilities for importing conductors and
        STL solids, applying PML/ABC boundaries, and saving/restoring solver
        state.

        Parameters
        ----------
        grid : GridFIT3D
            Instance providing mesh, coordinate arrays and geometry flags.
        wake : WakeSolver, optional
            Wakefield object with beam parameters used for wake computations.
        cfln : float, optional
            CFL number used to compute a stable timestep when ``dt`` is None.
        dt : float, optional
            Explicit timestep. If provided, it overrides the CFL-based value.
        bc_low, bc_high : list of str, optional
            Boundary conditions for low/high faces in (x, y, z) order.
        use_stl : bool, optional
            If True, assign permittivity/conductivity from grid.primal_masks
            and permeability from grid.dual_masks. Later solids take precedence
            in overlaps. TF/SF initialization additionally completes PEC edges
            between conductor nodes.
        use_conductors : bool, optional
            [LEGACY] will be removed in future releases.
            If True, import conductor geometry from ``conductors.py`` masks.
        use_sibc : bool, optional
            [LEGACY] will be removed in future releases.
            True raises NotImplementedError; default False.
        fmax : float, optional
            [LEGACY] will be removed in future releases.
            Nominal frequency of interest [Hz], stored as metadata; it does not
            restrict the simulated spectrum. Defaults to 1 GHz, or wake.fmax
            when a wake is supplied and the default value is retained.
        use_gpu : bool, optional
            Enable GPU acceleration via ``cupyx`` (if available).
        use_mpi : bool, optional
            Enable MPI execution for a subdivided grid.
        dtype : numpy dtype, optional
            Numeric dtype for solver arrays (default ``np.float64``).
        n_pml : int, optional
            Number of physical cells in each PML or CPML boundary layer.
            CPML magnetic corrections exclude the terminal storage plane.
        kappa_max : float, optional
            Maximum kappa value for CPML boundaries.
        alpha_max : float, optional
            Maximum alpha value for CPML boundaries.
        sigma_factor : float, optional
            Scaling factor for CPML conductivity profile.
        pml_exp : float, optional
            Exponent for CPML conductivity profile.
        source_type : str, optional
            Type of source injection: 'direct', or 'tfsf' for 'Total-Field/Scattered-Field'.
        bg : sequence or str, optional
            Background material [eps_r, mu_r, sigma] or a material key from
            the library. If a sigma value is provided conductivity handling is
            enabled.
        verbose : int or bool, optional
            Verbosity flag for initialization messages.

        Attributes
        ----------
        E, H, J : wakis.Field
            Electric field, magnetic field and current density containers.
            E/J carry grid.primal_coords; H carries grid.dual_coords.
            Access components via labels 'x','y','z'. Example:
            ``solver.E[:, :, n, 'z']`` gives Ez at z-index n.
        ieps, imu, sigma : wakis.Field
            Material tensors (inverse permittivity, inverse permeability and
            conductivity) stored per field component. ieps/sigma carry primal
            coordinates and imu carries dual coordinates.
        grid : GridFIT3D
            Reference to the input grid object, which owns the primal and dual
            metric fields (L, iA, tL, itA). Boundary corrections use
            solver-owned copies of the dual metrics, leaving this grid unchanged.
        L, iA : wakis.Field
            Aliases of the grid's primal edge lengths and inverse face areas.
        tL, itA : wakis.Field
            Solver-owned dual edge lengths and inverse dual face areas,
            including periodic boundary corrections.
        x, y, z : ndarray
            Aliases of the grid's primal node coordinates.
        tx, ty, tz : ndarray
            Aliases of the grid's dual node coordinates.
        dx, dy, dz : ndarray
            Aliases of the grid's primal cell widths.
        tdx, tdy, tdz : ndarray
            Dual cell widths along each axis, including boundary half-cells.
        dt : float
            Time-step used for time integration.
        cfln : float
            CFL number used when computing dt from grid spacing.
        """

        if use_sibc:
            raise NotImplementedError(
                "Surface impedance boundary conditions are not implemented."
            )

        print("Initializing Electromagnetic solver...")
        self.verbose = verbose
        t0 = time.time()
        self.logger = Logger()

        # Flags
        self.step_0 = True
        self.nstep = int(0)
        self.plotter_active = False
        self.use_conductors = use_conductors
        self.use_stl = use_stl
        self.use_gpu = use_gpu
        self.use_mpi = use_mpi
        self.use_sibc = use_sibc
        self.fmax = fmax  # nominal frequency of interest [Hz]
        self.activate_abc = False  # Will turn true if abc BCs are chosen
        self.activate_pml = False  # Will turn true if pml BCs are chosen
        self.activate_cpml = False  # Will turn true if cpml BCs are chosen
        self.source_type = str(source_type).lower()  # 'direct' or 'tfsf'
        if self.source_type not in ("direct", "tfsf"):
            raise ValueError(
                f"Invalid source_type={source_type!r}; expected 'direct' or 'tfsf'."
            )
        self.use_conductivity = False  # Will turn true with conductive material or pml
        self.imported_mkl = imported_mkl  # Use MKL backend when available
        self.one_step = self._one_step

        if use_stl:
            self.use_conductors = False
        self.update_logger(["use_gpu", "use_mpi", "source_type"])

        # Grid
        self.grid = grid
        self.L = grid.L
        self.iA = grid.iA
        self.tL = grid.tL.copy()  # will change with periodic BCs
        self.itA = grid.itA.copy()  # will change with periodic BCs
        self.background = bg

        # Small-cut-cell treatment chosen in GridFIT3D (area floor case).
        self.conformal_area_floor = grid.conformal_area_floor
        self.conformal_min_edge_fraction = grid.conformal_min_edge_fraction

        self.bg_material_type = getattr(
            self.grid,
            "bg_material_type",
            None,
        )

        if self.bg_material_type is None:
            # Backward compatibility for grids created before
            # bg_material_type was introduced.
            self.bg_material_type = self._infer_background_material_type(bg)

            # The conformal grid traced its cuts treating the background as
            # a normal material; a conductor background would contradict it.
            if grid.geometry_mode == "conformal" and self.bg_material_type != "normal":
                raise ValueError(
                    f"The background {bg!r} is a conductor, but the conformal "
                    "grid has no bg_material_type. Pass "
                    f"bg_material_type={self.bg_material_type!r} to GridFIT3D."
                )

        self._validate_background_material(bg)

        self.region_material_types = self.grid.region_material_types

        self.Nx = self.grid.Nx
        self.Ny = self.grid.Ny
        self.Nz = self.grid.Nz
        self.N = self.Nx * self.Ny * self.Nz

        self.dx, self.dy, self.dz = self.grid.dx, self.grid.dy, self.grid.dz
        self.x, self.y, self.z = self.grid.x, self.grid.y, self.grid.z
        self.tx, self.ty, self.tz = self.grid.tx, self.grid.ty, self.grid.tz

        # Conformal PEC/SIBC cuts modify only the primal metrics (edge
        # lengths L and face areas A), as in Dey-Mittra-type schemes. The
        # dual metrics tL and itA keep their full grid values: cutting them
        # as well removes the conductor volume twice, which lowers the
        # stable time step and the accuracy.
        self.area_floored_faces = None

        # The cut-cell data exists once the grid has traced its STL solids.
        conformal = (
            self.grid.geometry_mode == "conformal"
            and "primal" in self.grid.edge_fractions
        )
        if use_stl and conformal:
            # From here on, self.L and self.iA are the cut primal metrics.
            edge, edge_fraction, face, face_fraction, _ = conductor_cuts(self.grid)
            face_fraction, floored = area_floor(
                face_fraction, self.conformal_area_floor
            )
            self.L, self.iA = cut_metrics(
                self.grid, self.L, self.iA, edge, edge_fraction, face, face_fraction
            )
            self.area_floored_faces = face[floored]
            self._small_cut_edges = select_small_edges(
                edge, edge_fraction, self.conformal_min_edge_fraction
            )
            self.n_area_floored = len(self.area_floored_faces)

        self.update_logger(["grid", "background"])

        # Wake computation
        self.wake = wake
        if self.wake is not None:
            self.logger.wakeSolver = self.wake.logger.wakeSolver
        if wake is not None and fmax == 1e9:
            self.fmax = self.wake.fmax
        if verbose > 1:
            print(f"    * Maximum frequency set to fmax={self.fmax / 1e9} GHz")

        # Fields
        self.dtype = dtype
        self.E = Field(
            self.Nx,
            self.Ny,
            self.Nz,
            use_gpu=self.use_gpu,
            dtype=self.dtype,
            coordinates=self.grid.primal_coords,
        )
        self.H = Field(
            self.Nx,
            self.Ny,
            self.Nz,
            use_gpu=self.use_gpu,
            dtype=self.dtype,
            coordinates=self.grid.dual_coords,
        )
        self.J = Field(
            self.Nx,
            self.Ny,
            self.Nz,
            use_gpu=self.use_gpu,
            dtype=self.dtype,
            coordinates=self.grid.primal_coords,
        )

        # MPI init
        if self.use_mpi:
            if self.grid.use_mpi:
                self._mpi_initialize()
                self.one_step = self._mpi_one_step
            else:
                print(
                    "[!] Grid not subdivided for MPI, set `use_mpi`=True also in \
                    `GridFIT3D` to enable MPI"
                )

        # Curl operator
        if verbose:
            print("Assembling operator matrices...")

        # Incidence matrices Px Py Pz
        # Terminal nodes have no forward primal edge on their respective axis.
        # Keep DIA storage for the precomputed CPML derivatives used each step.
        rows = np.arange(self.N)
        active_x = (rows % self.Nx != self.Nx - 1).astype(np.int8)
        self.Px = diags(
            [-active_x, active_x[:-1]],
            [0, 1],
            shape=(self.N, self.N),
            dtype=np.int8,
            format="dia",
        )

        active_y = ((rows // self.Nx) % self.Ny != self.Ny - 1).astype(np.int8)
        self.Py = diags(
            [-active_y, active_y[: -self.Nx]],
            [0, self.Nx],
            shape=(self.N, self.N),
            dtype=np.int8,
            format="dia",
        )

        active_z = ((rows // (self.Nx * self.Ny)) % self.Nz != self.Nz - 1).astype(
            np.int8
        )
        self.Pz = diags(
            [-active_z, active_z[: (-self.Nx * self.Ny)]],
            [0, (self.Nx * self.Ny)],
            shape=(self.N, self.N),
            dtype=np.int8,
            format="dia",
        )

        # Curl matrix
        self.C = vstack(
            [
                hstack([sparse_mat((self.N, self.N)), -self.Pz, self.Py]),
                hstack([self.Pz, sparse_mat((self.N, self.N)), -self.Px]),
                hstack([-self.Py, self.Px, sparse_mat((self.N, self.N))]),
            ],
            format="csr",
            dtype=np.int8,
        )

        # Boundaries to C
        if verbose:
            print("Applying boundary conditions...")
        self.bc_low = bc_low
        self.bc_high = bc_high
        self.update_logger(["bc_low", "bc_high"])
        self._apply_bc_to_C()

        # Diagonal matrices for grid metrics
        self.Ds = diags(
            self.L.toarray(), shape=(3 * self.N, 3 * self.N), dtype=self.dtype
        )
        self.iDa = diags(
            self.iA.toarray(), shape=(3 * self.N, 3 * self.N), dtype=self.dtype
        )

        self.tDs = diags(
            self.tL.toarray(), shape=(3 * self.N, 3 * self.N), dtype=self.dtype
        )
        self.itDa = diags(
            self.itA.toarray(), shape=(3 * self.N, 3 * self.N), dtype=self.dtype
        )

        # Materials
        if verbose:
            print("Adding material tensors...")
        if type(bg) is str:
            bg = material_lib[bg.lower()]

        if len(bg) == 3 and bg[2] > 0.0:
            self.eps_bg, self.mu_bg, self.sigma_bg = (
                bg[0] * eps_0,
                bg[1] * mu_0,
                bg[2],
            )
            if not bg == [1.0, 1.0, 0.0]:
                self.use_conductivity = True
        else:
            self.eps_bg, self.mu_bg, self.sigma_bg = (
                bg[0] * eps_0,
                bg[1] * mu_0,
                0.0,
            )

        self.ieps = Field(
            self.Nx,
            self.Ny,
            self.Nz,
            dtype=self.dtype,
            coordinates=self.grid.primal_coords,
        )
        self.ieps.array.fill(1.0 / self.eps_bg)
        self.imu = Field(
            self.Nx,
            self.Ny,
            self.Nz,
            dtype=self.dtype,
            coordinates=self.grid.dual_coords,
        )
        self.imu.array.fill(1.0 / self.mu_bg)
        self.sigma = Field(
            self.Nx,
            self.Ny,
            self.Nz,
            dtype=self.dtype,
            coordinates=self.grid.primal_coords,
        )
        self.sigma.array.fill(self.sigma_bg)

        if self.use_stl:
            self._apply_stl_materials()

        # Fill PML BCs
        if self.activate_pml:
            if verbose:
                print("Filling PML sigmas...")
            if self.source_type != "tfsf":
                self.source_type = (
                    "tfsf"  # Force Total-Field/Scattered-Field injection for PML
                )
                self.update_logger(["source_type"])
            self.n_pml = n_pml
            self._initialize_PML()
            self.update_logger(["n_pml"])
            if verbose > 1:
                print(f"    * PML thickness: {self.n_pml} cells")

        # Fill PML BCs
        if self.activate_cpml:
            if verbose:
                print("Filling CPML parameters...")
            self.one_step = self._one_step_cpml
            if self.source_type != "tfsf":
                self.source_type = "tfsf"  # Forced for CPML
                self.update_logger(["source_type"])
            self.n_pml = n_pml
            self.kappa_max = kappa_max
            self.alpha_max = alpha_max
            self.sigma_factor = sigma_factor
            self.pml_exp = pml_exp
            self._initialize_CPML()
            self.update_logger(
                ["n_pml", "kappa_max", "alpha_max", "sigma_factor", "pml_exp"]
            )
            if verbose > 1:
                print(f"    * CPML thickness: {self.n_pml} cells")

        # TF/SF PEC constraints must precede material-dependent precomputation.
        if self.source_type == "tfsf":
            self._initialize_tfsf()

        # Timestep calculation
        if verbose:
            print("Calculating maximal stable timestep...")
        self.cfln = cfln
        if dt is None:
            self.dt = cfln / (
                c_light
                * np.sqrt(
                    1 / np.min(self.dx) ** 2
                    + 1 / np.min(self.dy) ** 2
                    + 1 / np.min(self.dz) ** 2
                )
            )
        else:
            self.dt = dt
        self.dt = self.dtype(self.dt)
        self.update_logger(["dt"])

        if self.use_conductivity:  # relaxation time criterion tau
            mask = np.logical_and(
                self.sigma.toarray() != 0,  # for non-conductive
                self.ieps.toarray() != 0,
            )  # for PEC eps=inf

            self.tau = (1 / self.ieps.toarray()[mask]) / self.sigma.toarray()[mask]

            # No active DOF may carry sigma, e.g. when a lossy solid is
            # smaller than the mesh resolution.
            if self.tau.size and self.dt > self.tau.min():
                self.dt = self.tau.min()

        if self.verbose > 1:
            print(f"    * Simulation timestep: dt={self.dt:.3e} s")
        if self.verbose > 1 and wake is not None:
            wakelength = 1.0 if self.wake.wakelength is None else self.wake.wakelength
            tmax = (
                wakelength + self.wake.ti * self.wake.v + (self.z.max() - self.z.min())
            ) / self.wake.v  # [s]
            print(
                f"    * Total simulation time for wakelength={wakelength} m: tmax={tmax:.3e} s"
            )
            print(
                f"    * Total number of timesteps for wakelength={wakelength} m: Nt={int(tmax / self.dt)}"
            )

        # Pre-computing
        if verbose:
            print("Pre-computing...")
        self.iDeps = diags(
            self.ieps.toarray(), shape=(3 * self.N, 3 * self.N), dtype=self.dtype
        )
        self.iDmu = diags(
            self.imu.toarray(), shape=(3 * self.N, 3 * self.N), dtype=self.dtype
        )
        self.Dsigma = diags(
            self.sigma.toarray(), shape=(3 * self.N, 3 * self.N), dtype=self.dtype
        )

        if self.activate_cpml:
            self._initialize_CPML_matrices()  # Calculate diagonal matrices for CPML update equations
        else:
            self.tDsiDmuiDaC = self.iDa * self.iDmu * self.C * self.Ds
            self.itDaiDepsDstC = self.iDeps * self.itDa * self.C.transpose() * self.tDs

        if self.source_type.lower() == "tfsf":
            self.E_trans = Field(
                self.Nx,
                self.Ny,
                self.Nz,
                dtype=self.dtype,
                use_gpu=self.use_gpu,
                coordinates=self.grid.primal_coords,
            )
            self.H_trans = Field(
                self.Nx,
                self.Ny,
                self.Nz,
                dtype=self.dtype,
                use_gpu=self.use_gpu,
                coordinates=self.grid.dual_coords,
            )
            self.injection_done = True
        self.tdx = self.tL[:, 0, 0, "x"]
        self.tdy = self.tL[0, :, 0, "y"]
        self.tdz = self.tL[0, 0, :, "z"]

        if imported_mkl and not self.use_gpu:  # MKL backend for CPU
            if verbose:
                print("Using MKL backend for time-stepping...")
            if self.activate_cpml:
                self._move_CPML_to_mkl()
                self.one_step = self._one_step_cpml_mkl
            else:
                self.tDsiDmuiDaC = mkl_sparse_mat(self.tDsiDmuiDaC)
                self.itDaiDepsDstC = mkl_sparse_mat(self.itDaiDepsDstC)
                self.one_step = (
                    self._mpi_one_step_mkl if self.use_mpi else self._one_step_mkl
                )
            if self.source_type == "tfsf":
                self._move_tfsf_to_mkl()

        # Move to GPU
        if use_gpu:
            if verbose:
                print("Moving to GPU...")
            if imported_cupyx:
                self.ieps.to_gpu()
                self.sigma.to_gpu()
                if self.activate_cpml:
                    self._move_CPML_to_gpu()
                else:
                    self.tDsiDmuiDaC = gpu_sparse_mat(self.tDsiDmuiDaC)
                    self.itDaiDepsDstC = gpu_sparse_mat(self.itDaiDepsDstC)
                if self.source_type == "tfsf":
                    self._move_tfsf_to_gpu()
            else:
                raise ImportError(
                    "[!] cupyx could not be imported, please check CUDA installation"
                )

        if self.activate_abc:
            self._initialize_abc()
            self._one_step_backend = self.one_step
            self.one_step = self._one_step_with_abc

        if any(bc.lower() == "periodic" for bc in self.bc_low):
            self._one_step_periodic = self.one_step
            self.one_step = self._one_step_with_periodic

        if verbose:
            print(f"Total solver initialization time: {time.time() - t0} s")

        self.solverInitializationTime = time.time() - t0
        self.update_logger(["solverInitializationTime"])

    def _infer_background_material_type(
        self,
        bg,
    ):
        """
        Infer the material treatment that is unambiguously implied by
        the supplied background material.

        This is primarily retained for backward compatibility. New grids
        should define ``grid.bg_material_type`` explicitly.
        """
        if isinstance(bg, str):
            material_key = bg.lower()

            if material_key == "pec":
                return "pec"

            if material_key not in material_lib:
                raise ValueError(f"Unknown background material {bg!r}.")

            material = material_lib[material_key]

            if np.isinf(material[0]):
                return "pec"

            return "normal"

        if np.isinf(bg[0]):
            return "pec"

        return "normal"

    def _validate_background_material(
        self,
        bg,
    ):
        """
        Check that the solver background material is compatible with
        the material treatment declared by the grid.
        """
        declared_type = self.bg_material_type

        if declared_type not in (VALID_MATERIAL_TYPES):
            raise ValueError(
                "Invalid grid background material "
                f"type {declared_type!r}. "
                f"Expected one of "
                f"{VALID_MATERIAL_TYPES}."
            )

        inferred_type = self._infer_background_material_type(bg)

        # PEC is unambiguous from the constitutive material:
        # eps_r = infinity / material key "pec".
        if declared_type == "pec" and inferred_type != "pec":
            raise ValueError(
                "The grid declares the background "
                "as PEC, but the material passed "
                f"to SolverFIT3D is {bg!r} and "
                "does not represent a PEC."
            )

        if declared_type != "pec" and inferred_type == "pec":
            raise ValueError(
                "The material passed to "
                "SolverFIT3D represents a PEC, "
                "but the grid declares the "
                "background material type as "
                f"{declared_type!r}."
            )

    def _move_CPML_to_mkl(self):
        self.dxy = mkl_sparse_mat(self.dxy)
        self.dxz = mkl_sparse_mat(self.dxz)
        self.dyz = mkl_sparse_mat(self.dyz)
        self.dyx = mkl_sparse_mat(self.dyx)
        self.dzx = mkl_sparse_mat(self.dzx)
        self.dzy = mkl_sparse_mat(self.dzy)
        self.dtxy = mkl_sparse_mat(self.dtxy)
        self.dtxz = mkl_sparse_mat(self.dtxz)
        self.dtyz = mkl_sparse_mat(self.dtyz)
        self.dtyx = mkl_sparse_mat(self.dtyx)
        self.dtzx = mkl_sparse_mat(self.dtzx)
        self.dtzy = mkl_sparse_mat(self.dtzy)

    def _move_CPML_to_gpu(self):
        self.imu.to_gpu()
        self.dxy = gpu_sparse_mat(self.dxy)
        self.dxz = gpu_sparse_mat(self.dxz)
        self.dyz = gpu_sparse_mat(self.dyz)
        self.dyx = gpu_sparse_mat(self.dyx)
        self.dzx = gpu_sparse_mat(self.dzx)
        self.dzy = gpu_sparse_mat(self.dzy)
        self.dtxy = gpu_sparse_mat(self.dtxy)
        self.dtxz = gpu_sparse_mat(self.dtxz)
        self.dtyz = gpu_sparse_mat(self.dtyz)
        self.dtyx = gpu_sparse_mat(self.dtyx)
        self.dtzx = gpu_sparse_mat(self.dtzx)
        self.dtzy = gpu_sparse_mat(self.dtzy)

        # Move only the CPML convolutional terms to GPU that are used
        if self.bc_low[0].lower() == "cpml":
            self.psiHa_z_low = cp.asarray(self.psiHa_z_low)
            self.psiHb_y_low = cp.asarray(self.psiHb_y_low)
            self.psiEa_z_low = cp.asarray(self.psiEa_z_low)
            self.psiEb_y_low = cp.asarray(self.psiEb_y_low)
            self.pml_b_E_x_low = cp.asarray(self.pml_b_E_x_low)
            self.pml_b_H_x_low = cp.asarray(self.pml_b_H_x_low)
            self.pml_c_E_x_low = cp.asarray(self.pml_c_E_x_low)
            self.pml_c_H_x_low = cp.asarray(self.pml_c_H_x_low)
            self.idx_x_low = cp.asarray(self.idx_x_low)
        if self.bc_low[1].lower() == "cpml":
            self.psiHa_x_low = cp.asarray(self.psiHa_x_low)
            self.psiHb_z_low = cp.asarray(self.psiHb_z_low)
            self.psiEa_x_low = cp.asarray(self.psiEa_x_low)
            self.psiEb_z_low = cp.asarray(self.psiEb_z_low)
            self.pml_b_E_y_low = cp.asarray(self.pml_b_E_y_low)
            self.pml_b_H_y_low = cp.asarray(self.pml_b_H_y_low)
            self.pml_c_E_y_low = cp.asarray(self.pml_c_E_y_low)
            self.pml_c_H_y_low = cp.asarray(self.pml_c_H_y_low)
            self.idx_y_low = cp.asarray(self.idx_y_low)
        if self.bc_low[2].lower() == "cpml":
            self.psiHa_y_low = cp.asarray(self.psiHa_y_low)
            self.psiHb_x_low = cp.asarray(self.psiHb_x_low)
            self.psiEa_y_low = cp.asarray(self.psiEa_y_low)
            self.psiEb_x_low = cp.asarray(self.psiEb_x_low)
            self.pml_b_E_z_low = cp.asarray(self.pml_b_E_z_low)
            self.pml_b_H_z_low = cp.asarray(self.pml_b_H_z_low)
            self.pml_c_E_z_low = cp.asarray(self.pml_c_E_z_low)
            self.pml_c_H_z_low = cp.asarray(self.pml_c_H_z_low)
            self.idx_z_low = cp.asarray(self.idx_z_low)
        if self.bc_high[0].lower() == "cpml":
            self.psiHa_z_high = cp.asarray(self.psiHa_z_high)
            self.psiHb_y_high = cp.asarray(self.psiHb_y_high)
            self.psiEa_z_high = cp.asarray(self.psiEa_z_high)
            self.psiEb_y_high = cp.asarray(self.psiEb_y_high)
            self.pml_b_E_x_high = cp.asarray(self.pml_b_E_x_high)
            self.pml_b_H_x_high = cp.asarray(self.pml_b_H_x_high)
            self.pml_c_E_x_high = cp.asarray(self.pml_c_E_x_high)
            self.pml_c_H_x_high = cp.asarray(self.pml_c_H_x_high)
            self.idx_x_high = cp.asarray(self.idx_x_high)
            self.idx_H_x_high = cp.asarray(self.idx_H_x_high)
        if self.bc_high[1].lower() == "cpml":
            self.psiHa_x_high = cp.asarray(self.psiHa_x_high)
            self.psiHb_z_high = cp.asarray(self.psiHb_z_high)
            self.psiEa_x_high = cp.asarray(self.psiEa_x_high)
            self.psiEb_z_high = cp.asarray(self.psiEb_z_high)
            self.pml_b_E_y_high = cp.asarray(self.pml_b_E_y_high)
            self.pml_b_H_y_high = cp.asarray(self.pml_b_H_y_high)
            self.pml_c_E_y_high = cp.asarray(self.pml_c_E_y_high)
            self.pml_c_H_y_high = cp.asarray(self.pml_c_H_y_high)
            self.idx_y_high = cp.asarray(self.idx_y_high)
            self.idx_H_y_high = cp.asarray(self.idx_H_y_high)
        if self.bc_high[2].lower() == "cpml":
            self.psiHa_y_high = cp.asarray(self.psiHa_y_high)
            self.psiHb_x_high = cp.asarray(self.psiHb_x_high)
            self.psiEa_y_high = cp.asarray(self.psiEa_y_high)
            self.psiEb_x_high = cp.asarray(self.psiEb_x_high)
            self.pml_b_E_z_high = cp.asarray(self.pml_b_E_z_high)
            self.pml_b_H_z_high = cp.asarray(self.pml_b_H_z_high)
            self.pml_c_E_z_high = cp.asarray(self.pml_c_E_z_high)
            self.pml_c_H_z_high = cp.asarray(self.pml_c_H_z_high)
            self.idx_z_high = cp.asarray(self.idx_z_high)
            self.idx_H_z_high = cp.asarray(self.idx_H_z_high)

    def _move_tfsf_to_mkl(self):
        self.tf_dxz = mkl_sparse_mat(self.tf_dxz)
        self.tf_dyz = mkl_sparse_mat(self.tf_dyz)
        self.tf_dtxz = mkl_sparse_mat(self.tf_dtxz)
        self.tf_dtyz = mkl_sparse_mat(self.tf_dtyz)

    def _move_tfsf_to_gpu(self):
        if not self.activate_cpml:
            self.imu.to_gpu()
        self.tf_dxz = gpu_sparse_mat(self.tf_dxz)
        self.tf_dyz = gpu_sparse_mat(self.tf_dyz)
        self.tf_dtxz = gpu_sparse_mat(self.tf_dtxz)
        self.tf_dtyz = gpu_sparse_mat(self.tf_dtyz)

    def update_tensors(self, tensor="all"):
        """
        Update tensor matrices after material Field changes and precompute
        combined operators used for time-stepping.

        When ``ieps``, ``imu`` or ``sigma`` are modified this routine
        reconstructs the corresponding sparse diagonal matrices and the
        composite operator products used in the update equations. Use the
        ``tensor`` argument to restrict work to a single tensor for efficiency.

        Parameters
        ----------
        tensor : {'ieps','imu','sigma','all'}, optional
            Which tensor to update. Default is 'all' which recomputes every
            tensor and refreshes the precomputed time-stepping matrices.
        """
        if self.verbose:
            print(f'Re-computing tensor "{tensor}"...')

        if tensor == "ieps":
            self.iDeps = diags(
                self.ieps.toarray(),
                shape=(3 * self.N, 3 * self.N),
                dtype=self.dtype,
            )
        elif tensor == "imu":
            self.iDmu = diags(
                self.imu.toarray(),
                shape=(3 * self.N, 3 * self.N),
                dtype=self.dtype,
            )
        elif tensor == "sigma":
            self.Dsigma = diags(
                self.sigma.toarray(),
                shape=(3 * self.N, 3 * self.N),
                dtype=self.dtype,
            )
        elif tensor == "all":
            self.iDeps = diags(
                self.ieps.toarray(),
                shape=(3 * self.N, 3 * self.N),
                dtype=self.dtype,
            )
            self.iDmu = diags(
                self.imu.toarray(),
                shape=(3 * self.N, 3 * self.N),
                dtype=self.dtype,
            )
            self.Dsigma = diags(
                self.sigma.toarray(),
                shape=(3 * self.N, 3 * self.N),
                dtype=self.dtype,
            )

        if self.verbose:
            print("Re-Pre-computing ...")
        self.tDsiDmuiDaC = self.iDa * self.iDmu * self.C * self.Ds
        self.itDaiDepsDstC = self.iDeps * self.itDa * self.C.transpose() * self.tDs
        self.step_0 = False

    def compute_stable_timestep(self, n_report=10, tol=1e-6, verbose=True):
        """
        Compute the exact maximal stable time step of the leapfrog update.

        The explicit FIT update

            H^{n+1/2} = H^{n-1/2} - dt * iDa iDmu C Ds e^n
            e^{n+1}   = e^n + dt * iDeps itDa C^T tDs H^{n+1/2}

        is stable if dt < 2 / omega_max, where omega_max^2 is the largest
        eigenvalue of Meps^-1 C^T Mnu C with the diagonal matrices

            Meps^-1 = Ds iDeps itDa,     Mnu = tDs iDmu iDa.

        The eigenvalue is computed from the symmetric form
        S = Meps^-1/2 C^T Mnu C Meps^-1/2, using the operators of the
        current solver (including boundary conditions, conformal metrics
        and materials). Losses (sigma) and CPML terms are not included.

        Parameters
        ----------
        n_report : int, optional
            Number of electric and magnetic DOFs reported in which the
            limiting (fastest) mode is concentrated.
        tol : float, optional
            Relative tolerance of the eigenvalue solver.
        verbose : bool, optional
            Print a short summary.

        Returns
        -------
        dict
            ``dt_max``, ``omega_max``, ``dt`` (current solver time step),
            ``dt_ratio`` (dt / dt_max, must be < 1), ``dt_cfl`` (standard
            CFL limit of the uncut grid), ``stable`` and the lists
            ``top_E`` / ``top_H`` with (component, (i, j, k), energy share).
        """
        from scipy.sparse.linalg import eigsh

        def _diag(matrix):
            values = matrix.diagonal()
            if hasattr(values, "get"):  # cupy array
                values = values.get()
            return np.asarray(values, dtype=float)

        inv_meps = _diag(self.Ds) * _diag(self.iDeps) * _diag(self.itDa)
        m_nu = _diag(self.tDs) * _diag(self.iDmu) * _diag(self.iDa)

        if np.any(~np.isfinite(inv_meps)) or np.any(~np.isfinite(m_nu)):
            raise RuntimeError("Non-finite metric/material entries.")

        C = self.C.tocsr().astype(float)
        sqrt_inv_meps = np.sqrt(np.clip(inv_meps, 0.0, None))

        D = diags(sqrt_inv_meps)
        S = (D @ C.transpose() @ diags(m_nu) @ C @ D).tocsr()

        eigenvalues, vectors = eigsh(S, k=1, which="LA", tol=tol)
        lambda_max = float(eigenvalues[0])
        u = vectors[:, 0]

        omega_max = np.sqrt(lambda_max)
        dt_max = 2.0 / omega_max

        dt_cfl = 1.0 / (
            c_light
            * np.sqrt(
                1 / np.min(self.grid.dx) ** 2
                + 1 / np.min(self.grid.dy) ** 2
                + 1 / np.min(self.grid.dz) ** 2
            )
        )

        # Energy shares of the limiting mode on electric and magnetic DOFs.
        share_E = u**2
        h = np.sqrt(m_nu) * (C @ (sqrt_inv_meps * u))
        share_H = h**2 / max(lambda_max, np.finfo(float).tiny)

        def _locate(flat):
            component, rest = divmod(int(flat), self.N)
            i = rest % self.Nx
            j = (rest // self.Nx) % self.Ny
            k = rest // (self.Nx * self.Ny)
            return "xyz"[component], (i, j, k)

        def _top(shares):
            order = np.argsort(shares)[::-1][:n_report]
            return [(*_locate(r), float(shares[r])) for r in order]

        dt = float(self.dt)

        result = {
            "dt_max": dt_max,
            "omega_max": omega_max,
            "dt": dt,
            "dt_ratio": dt / dt_max,
            "dt_cfl": dt_cfl,
            "stable": dt < dt_max,
            "top_E": _top(share_E),
            "top_H": _top(share_H),
        }

        if verbose:
            print(
                f"Stable time step: dt_max = {dt_max:.4e} s "
                f"({dt_max / dt_cfl:.3f} x uncut CFL limit), "
                f"solver dt = {dt:.4e} s, dt/dt_max = {dt / dt_max:.3f} "
                f"-> {'stable' if dt < dt_max else 'UNSTABLE'}"
            )

        return result

    def _apply_stl_materials(self):
        """Assign STL materials using the selected geometry representation."""

        if self.grid.geometry_mode == "staircase":
            self._apply_stl_materials_staircase()

        elif self.grid.geometry_mode == "conformal":
            self._apply_stl_materials_conformal()

    def _apply_stl_materials_conformal(self):
        """
        Assign STL materials from the conformal geometry
        (``conformal.materials.conformal_materials``), then remove nearly covered
        conductor-cut edges of the area floor.
        """
        self.stl_solids = self.grid.stl_solids
        self.stl_materials = self.grid.stl_materials
        self.stl_colors = self.grid.stl_colors

        for key in self.stl_solids.keys():
            eps = self.stl_materials[key][0] * eps_0
            sigma = self.stl_materials[key][2]

            # PEC and SIBC walls are conductors in the volumetric assignment:
            # their DOFs are eliminated, so their conductivity never enters
            # the field update.
            if self.region_material_types[self.grid.region_key_to_id[key]] != "normal":
                continue

            if sigma > 0.0:
                self.use_conductivity = True

                if sigma > 10 * eps / eps_0:
                    print(
                        f"[!] Warning: High conductivity sigma={sigma} S/m "
                        f"for solid '{key}' with low permittivity "
                        f"epsilon_r={eps / eps_0} will considerably reduce "
                        f"the maximal stable timestep."
                    )

        self.region_material_properties = region_material_table(
            self.grid, self.eps_bg / eps_0, self.mu_bg / mu_0, self.sigma_bg
        )
        materials = conformal_materials(self.grid, self.region_material_properties)
        for direction in ("x", "y", "z"):
            setattr(
                self.ieps,
                f"field_{direction}",
                1.0 / (materials["eps_r"][direction] * eps_0),
            )
            setattr(
                self.imu,
                f"field_{direction}",
                1.0 / (materials["mu_r"][direction] * mu_0),
            )
            setattr(self.sigma, f"field_{direction}", materials["sigma"][direction])

        self.eliminated_edges = eliminate_small_edges(self.ieps, self._small_cut_edges)
        self.n_edges_eliminated = len(self.eliminated_edges)

    def _apply_stl_materials_staircase(self):
        """Assign material coefficients from primal and dual staggered masks.

        Solid order determines overlap precedence: later solids overwrite
        earlier ones. Unoccupied and inactive terminal entries retain the
        background coefficients. Primal masks locate ieps/sigma; dual masks
        locate imu. TF/SF-specific PEC constraints are applied separately during
        boundary initialization.

        Raises
        ------
        ValueError
            If a solid lacks a packed primal or dual mask (for example, an old grid
            restored from a scalar-mask HDF5 file).
        """
        self.stl_solids = self.grid.stl_solids
        self.stl_materials = self.grid.stl_materials
        self.stl_colors = self.grid.stl_colors

        for key in self.stl_solids:
            if key not in self.grid.primal_masks or key not in self.grid.dual_masks:
                raise ValueError(
                    f"Solid '{key}' has no material mask. "
                    "Recreate the grid using legacy or voxelize_rectilinear."
                )
            mask = self.grid.primal_masks[key].array
            eps = self.stl_materials[key][0] * eps_0
            mu = self.stl_materials[key][1] * mu_0
            sigma = self.stl_materials[key][2]
            if sigma > 0.0:
                if self.verbose and sigma > 10 * eps / eps_0:
                    print(
                        f"[!] High conductivity in solid '{key}' may reduce the "
                        "simulation timestep."
                    )
                self.use_conductivity = True

            # Direct assignment avoids inf*0 for PEC and preserves background values
            self.imu.array[self.grid.dual_masks[key].array] = 1.0 / mu
            self.ieps.array[mask] = 1.0 / eps
            self.sigma.array[mask] = sigma

    def _one_step_with_abc(self):
        """Wrap the selected backend timestep with the longitudinal Mur ABC."""
        self._capture_abc()
        self._one_step_backend()
        self._apply_abc()

    def _one_step_with_periodic(self):
        """Advance independent periodic samples, then fill boundary copies."""
        self._one_step_periodic()
        ex = self.E.to_matrix("x")
        ey = self.E.to_matrix("y")
        ez = self.E.to_matrix("z")
        hx = self.H.to_matrix("x")
        hy = self.H.to_matrix("y")
        hz = self.H.to_matrix("z")

        if self.bc_low[0].lower() == "periodic":
            ex[-1, :, :] = 0
            ey[-1, :, :] = ey[0, :, :]
            ez[-1, :, :] = ez[0, :, :]
            hx[-1, :, :] = hx[0, :, :]
            hy[-1, :, :] = 0
            hz[-1, :, :] = 0

        if self.bc_low[1].lower() == "periodic":
            ex[:, -1, :] = ex[:, 0, :]
            ey[:, -1, :] = 0
            ez[:, -1, :] = ez[:, 0, :]
            hx[:, -1, :] = 0
            hy[:, -1, :] = hy[:, 0, :]
            hz[:, -1, :] = 0

        if self.bc_low[2].lower() == "periodic":
            ex[:, :, -1] = ex[:, :, 0]
            ey[:, :, -1] = ey[:, :, 0]
            ez[:, :, -1] = 0
            hx[:, :, -1] = 0
            hy[:, :, -1] = 0
            hz[:, :, -1] = hz[:, :, 0]

    def _one_step(self):
        if self.step_0:
            self._set_ghosts_to_0()
            self.step_0 = False
            self._attrcleanup()
            if self.source_type == "direct" or self.use_conductivity:
                self.J_old = np.zeros_like(self.J.toarray())

        self.H.fromarray(
            self.H.toarray() - self.dt * self.tDsiDmuiDaC * self.E.toarray()
        )

        if self.source_type == "tfsf":
            if not self.injection_done:
                self.H.field_x -= (
                    self.dt * self.imu.field_x * self.tf_dxz * self.E_trans.field_y
                )
                self.H.field_y -= (
                    self.dt * self.imu.field_y * -self.tf_dyz * self.E_trans.field_x
                )

        # include current computation
        if self.use_conductivity:
            Jtemp = self.sigma.toarray() * self.E.toarray()
            dJ = Jtemp - self.J_old
            self.J.fromarray(self.J.toarray() + dJ)
            self.J_old = Jtemp

        self.E.fromarray(
            self.E.toarray()
            + self.dt
            * (
                self.itDaiDepsDstC * self.H.toarray()
                - self.ieps.toarray() * self.J.toarray()
            )
        )

        if self.source_type == "tfsf":
            if not self.injection_done:
                self.E.field_x += (
                    self.dt * self.ieps.field_x * -self.tf_dtxz * self.H_trans.field_y
                )
                self.E.field_y += (
                    self.dt * self.ieps.field_y * self.tf_dtyz * self.H_trans.field_x
                )

    def _one_step_cpml(self):
        # Including the convolutional terms for the CPML update equations
        if self.step_0:
            self._set_ghosts_to_0()
            self.step_0 = False
            self._attrcleanup()
            if self.source_type == "direct" or self.use_conductivity:
                self.J_old = np.zeros_like(self.J.toarray())
            if self.verbose > 1:
                print("Starting time-stepping with CPML...")

        # Compute the curl of E fields
        dxyEz = self.dxy * self.E.field_z
        dxzEy = self.dxz * self.E.field_y
        dyxEz = self.dyx * self.E.field_z
        dyzEx = self.dyz * self.E.field_x
        dzxEy = self.dzx * self.E.field_y
        dzyEx = self.dzy * self.E.field_x

        # Manipulate the curl of E for Total-Field/Scattered-Field injection if applicable
        if self.source_type == "tfsf":
            if not self.injection_done:
                dxzEy -= self.tf_dxz * self.E_trans.field_y
                dyzEx -= self.tf_dyz * self.E_trans.field_x

        # Update the CPML convolutional terms for the magnetic field components
        if self.bc_low[0].lower() == "cpml":
            self.psiHa_z_low = (
                self.pml_b_H_x_low * self.psiHa_z_low
                + self.pml_c_H_x_low * dzxEy[self.idx_x_low]
            )
            self.psiHb_y_low = (
                self.pml_b_H_x_low * self.psiHb_y_low
                + self.pml_c_H_x_low * dyxEz[self.idx_x_low]
            )
        if self.bc_low[1].lower() == "cpml":
            self.psiHa_x_low = (
                self.pml_b_H_y_low * self.psiHa_x_low
                + self.pml_c_H_y_low * dxyEz[self.idx_y_low]
            )
            self.psiHb_z_low = (
                self.pml_b_H_y_low * self.psiHb_z_low
                + self.pml_c_H_y_low * dzyEx[self.idx_y_low]
            )
        if self.bc_low[2].lower() == "cpml":
            self.psiHa_y_low = (
                self.pml_b_H_z_low * self.psiHa_y_low
                + self.pml_c_H_z_low * dyzEx[self.idx_z_low]
            )
            self.psiHb_x_low = (
                self.pml_b_H_z_low * self.psiHb_x_low
                + self.pml_c_H_z_low * dxzEy[self.idx_z_low]
            )
        if self.bc_high[0].lower() == "cpml":
            self.psiHa_z_high = (
                self.pml_b_H_x_high * self.psiHa_z_high
                + self.pml_c_H_x_high * dzxEy[self.idx_H_x_high]
            )
            self.psiHb_y_high = (
                self.pml_b_H_x_high * self.psiHb_y_high
                + self.pml_c_H_x_high * dyxEz[self.idx_H_x_high]
            )
        if self.bc_high[1].lower() == "cpml":
            self.psiHa_x_high = (
                self.pml_b_H_y_high * self.psiHa_x_high
                + self.pml_c_H_y_high * dxyEz[self.idx_H_y_high]
            )
            self.psiHb_z_high = (
                self.pml_b_H_y_high * self.psiHb_z_high
                + self.pml_c_H_y_high * dzyEx[self.idx_H_y_high]
            )
        if self.bc_high[2].lower() == "cpml":
            self.psiHa_y_high = (
                self.pml_b_H_z_high * self.psiHa_y_high
                + self.pml_c_H_z_high * dyzEx[self.idx_H_z_high]
            )
            self.psiHb_x_high = (
                self.pml_b_H_z_high * self.psiHb_x_high
                + self.pml_c_H_z_high * dxzEy[self.idx_H_z_high]
            )

        # Update the magnetic field components using the curl of E
        self.H.field_x -= self.dt * self.imu.field_x * (dxyEz - dxzEy)
        self.H.field_y -= self.dt * self.imu.field_y * (dyzEx - dyxEz)
        self.H.field_z -= self.dt * self.imu.field_z * (dzxEy - dzyEx)

        # Add the CPML convolutional terms to the magnetic field components at the boundaries
        if self.bc_low[0].lower() == "cpml":
            self.H.field_y[self.idx_x_low] -= (
                self.dt * self.imu.field_y[self.idx_x_low] * -self.psiHb_y_low
            )
            self.H.field_z[self.idx_x_low] -= (
                self.dt * self.imu.field_z[self.idx_x_low] * self.psiHa_z_low
            )
        if self.bc_low[1].lower() == "cpml":
            self.H.field_x[self.idx_y_low] -= (
                self.dt * self.imu.field_x[self.idx_y_low] * self.psiHa_x_low
            )
            self.H.field_z[self.idx_y_low] -= (
                self.dt * self.imu.field_z[self.idx_y_low] * -self.psiHb_z_low
            )
        if self.bc_low[2].lower() == "cpml":
            self.H.field_x[self.idx_z_low] -= (
                self.dt * self.imu.field_x[self.idx_z_low] * -self.psiHb_x_low
            )
            self.H.field_y[self.idx_z_low] -= (
                self.dt * self.imu.field_y[self.idx_z_low] * self.psiHa_y_low
            )
        if self.bc_high[0].lower() == "cpml":
            self.H.field_y[self.idx_H_x_high] -= (
                self.dt * self.imu.field_y[self.idx_H_x_high] * -self.psiHb_y_high
            )
            self.H.field_z[self.idx_H_x_high] -= (
                self.dt * self.imu.field_z[self.idx_H_x_high] * self.psiHa_z_high
            )
        if self.bc_high[1].lower() == "cpml":
            self.H.field_x[self.idx_H_y_high] -= (
                self.dt * self.imu.field_x[self.idx_H_y_high] * self.psiHa_x_high
            )
            self.H.field_z[self.idx_H_y_high] -= (
                self.dt * self.imu.field_z[self.idx_H_y_high] * -self.psiHb_z_high
            )
        if self.bc_high[2].lower() == "cpml":
            self.H.field_x[self.idx_H_z_high] -= (
                self.dt * self.imu.field_x[self.idx_H_z_high] * -self.psiHb_x_high
            )
            self.H.field_y[self.idx_H_z_high] -= (
                self.dt * self.imu.field_y[self.idx_H_z_high] * self.psiHa_y_high
            )

        if self.use_mpi:
            self._mpi_communicate(self.H)

        # Include current computation
        if self.use_conductivity:
            Jtemp = self.sigma.toarray() * self.E.toarray()
            dJ = Jtemp - self.J_old
            self.J.fromarray(self.J.toarray() + dJ)
            self.J_old = Jtemp

        # Exchange J on every rank, as `_mpi_one_step` does: interior ranks
        # without CPML faces step with it, and the exchanges must match.
        if self.use_mpi:
            self._mpi_communicate(self.J)

        # Compute the curl of H fields
        dtxyHz = self.dtxy * self.H.field_z
        dtxzHy = self.dtxz * self.H.field_y
        dtyxHz = self.dtyx * self.H.field_z
        dtyzHx = self.dtyz * self.H.field_x
        dtzxHy = self.dtzx * self.H.field_y
        dtzyHx = self.dtzy * self.H.field_x

        # Manipulate the curl of H for Total-Field/Scattered-Field injection if applicable
        if self.source_type == "tfsf":
            if not self.injection_done:
                dtxzHy += self.tf_dtxz * self.H_trans.field_y
                dtyzHx += self.tf_dtyz * self.H_trans.field_x

        # Update the CPML convolutional terms for the electric field components
        if self.bc_low[0].lower() == "cpml":
            self.psiEa_z_low = (
                self.pml_b_E_x_low * self.psiEa_z_low
                + self.pml_c_E_x_low * dtzxHy[self.idx_x_low]
            )
            self.psiEb_y_low = (
                self.pml_b_E_x_low * self.psiEb_y_low
                + self.pml_c_E_x_low * dtyxHz[self.idx_x_low]
            )
        if self.bc_low[1].lower() == "cpml":
            self.psiEa_x_low = (
                self.pml_b_E_y_low * self.psiEa_x_low
                + self.pml_c_E_y_low * dtxyHz[self.idx_y_low]
            )
            self.psiEb_z_low = (
                self.pml_b_E_y_low * self.psiEb_z_low
                + self.pml_c_E_y_low * dtzyHx[self.idx_y_low]
            )
        if self.bc_low[2].lower() == "cpml":
            self.psiEa_y_low = (
                self.pml_b_E_z_low * self.psiEa_y_low
                + self.pml_c_E_z_low * dtyzHx[self.idx_z_low]
            )
            self.psiEb_x_low = (
                self.pml_b_E_z_low * self.psiEb_x_low
                + self.pml_c_E_z_low * dtxzHy[self.idx_z_low]
            )
        if self.bc_high[0].lower() == "cpml":
            self.psiEa_z_high = (
                self.pml_b_E_x_high * self.psiEa_z_high
                + self.pml_c_E_x_high * dtzxHy[self.idx_x_high]
            )
            self.psiEb_y_high = (
                self.pml_b_E_x_high * self.psiEb_y_high
                + self.pml_c_E_x_high * dtyxHz[self.idx_x_high]
            )
        if self.bc_high[1].lower() == "cpml":
            self.psiEa_x_high = (
                self.pml_b_E_y_high * self.psiEa_x_high
                + self.pml_c_E_y_high * dtxyHz[self.idx_y_high]
            )
            self.psiEb_z_high = (
                self.pml_b_E_y_high * self.psiEb_z_high
                + self.pml_c_E_y_high * dtzyHx[self.idx_y_high]
            )
        if self.bc_high[2].lower() == "cpml":
            self.psiEa_y_high = (
                self.pml_b_E_z_high * self.psiEa_y_high
                + self.pml_c_E_z_high * dtyzHx[self.idx_z_high]
            )
            self.psiEb_x_high = (
                self.pml_b_E_z_high * self.psiEb_x_high
                + self.pml_c_E_z_high * dtxzHy[self.idx_z_high]
            )

        # Update the electric field components using the curl of H and the current density
        self.E.field_x += (
            self.dt * self.ieps.field_x * (dtxyHz - dtxzHy)
            - self.dt * self.ieps.field_x * self.J.field_x
        )
        self.E.field_y += (
            self.dt * self.ieps.field_y * (dtyzHx - dtyxHz)
            - self.dt * self.ieps.field_y * self.J.field_y
        )
        self.E.field_z += (
            self.dt * self.ieps.field_z * (dtzxHy - dtzyHx)
            - self.dt * self.ieps.field_z * self.J.field_z
        )

        # Add the CPML convolutional terms to the electric field components at the boundaries
        if self.bc_low[0].lower() == "cpml":
            self.E.field_y[self.idx_x_low] += (
                self.dt * self.ieps.field_y[self.idx_x_low] * -self.psiEb_y_low
            )
            self.E.field_z[self.idx_x_low] += (
                self.dt * self.ieps.field_z[self.idx_x_low] * self.psiEa_z_low
            )
        if self.bc_low[1].lower() == "cpml":
            self.E.field_x[self.idx_y_low] += (
                self.dt * self.ieps.field_x[self.idx_y_low] * self.psiEa_x_low
            )
            self.E.field_z[self.idx_y_low] += (
                self.dt * self.ieps.field_z[self.idx_y_low] * -self.psiEb_z_low
            )
        if self.bc_low[2].lower() == "cpml":
            self.E.field_x[self.idx_z_low] += (
                self.dt * self.ieps.field_x[self.idx_z_low] * -self.psiEb_x_low
            )
            self.E.field_y[self.idx_z_low] += (
                self.dt * self.ieps.field_y[self.idx_z_low] * self.psiEa_y_low
            )
        if self.bc_high[0].lower() == "cpml":
            self.E.field_y[self.idx_x_high] += (
                self.dt * self.ieps.field_y[self.idx_x_high] * -self.psiEb_y_high
            )
            self.E.field_z[self.idx_x_high] += (
                self.dt * self.ieps.field_z[self.idx_x_high] * self.psiEa_z_high
            )
        if self.bc_high[1].lower() == "cpml":
            self.E.field_x[self.idx_y_high] += (
                self.dt * self.ieps.field_x[self.idx_y_high] * self.psiEa_x_high
            )
            self.E.field_z[self.idx_y_high] += (
                self.dt * self.ieps.field_z[self.idx_y_high] * -self.psiEb_z_high
            )
        if self.bc_high[2].lower() == "cpml":
            self.E.field_x[self.idx_z_high] += (
                self.dt * self.ieps.field_x[self.idx_z_high] * -self.psiEb_x_high
            )
            self.E.field_y[self.idx_z_high] += (
                self.dt * self.ieps.field_y[self.idx_z_high] * self.psiEa_y_high
            )

        if self.use_mpi:
            self._mpi_communicate(self.E)

    def _one_step_mkl(self):
        if self.step_0:
            self._set_ghosts_to_0()
            self.step_0 = False
            self._attrcleanup()
            if self.source_type == "direct" or self.use_conductivity:
                self.J_old = np.zeros_like(self.J.toarray())

        self.H.fromarray(
            self.H.toarray()
            - self.dt * dot_product_mkl(self.tDsiDmuiDaC, self.E.toarray())
        )

        if self.source_type == "tfsf":
            if not self.injection_done:
                self.H.field_x -= (
                    self.dt
                    * self.imu.field_x
                    * dot_product_mkl(self.tf_dxz, self.E_trans.field_y)
                )
                self.H.field_y -= (
                    self.dt
                    * self.imu.field_y
                    * -dot_product_mkl(self.tf_dyz, self.E_trans.field_x)
                )

        # include current computation
        if self.use_conductivity:
            Jtemp = self.sigma.toarray() * self.E.toarray()
            dJ = Jtemp - self.J_old
            self.J.fromarray(self.J.toarray() + dJ)
            self.J_old = Jtemp

        self.E.fromarray(
            self.E.toarray()
            + self.dt
            * (
                dot_product_mkl(self.itDaiDepsDstC, self.H.toarray())
                - self.ieps.toarray() * self.J.toarray()
            )
        )

        if self.source_type == "tfsf":
            if not self.injection_done:
                self.E.field_x += (
                    self.dt
                    * self.ieps.field_x
                    * -dot_product_mkl(self.tf_dtxz, self.H_trans.field_y)
                )
                self.E.field_y += (
                    self.dt
                    * self.ieps.field_y
                    * dot_product_mkl(self.tf_dtyz, self.H_trans.field_x)
                )

    def _one_step_cpml_mkl(self):
        if self.step_0:
            self._set_ghosts_to_0()
            self.step_0 = False
            self._attrcleanup()
            if self.source_type == "direct" or self.use_conductivity:
                self.J_old = np.zeros_like(self.J.toarray())

        # Compute the curl of E fields using MKL dot products
        dxyEz = dot_product_mkl(self.dxy, self.E.field_z)
        dxzEy = dot_product_mkl(self.dxz, self.E.field_y)
        dyxEz = dot_product_mkl(self.dyx, self.E.field_z)
        dyzEx = dot_product_mkl(self.dyz, self.E.field_x)
        dzxEy = dot_product_mkl(self.dzx, self.E.field_y)
        dzyEx = dot_product_mkl(self.dzy, self.E.field_x)

        # Manipulate the curl of E for Total-Field/Scattered-Field injection if applicable
        if self.source_type == "tfsf":
            if not self.injection_done:
                dxzEy -= dot_product_mkl(self.tf_dxz, self.E_trans.field_y)
                dyzEx -= dot_product_mkl(self.tf_dyz, self.E_trans.field_x)

        # Update the CPML convolutional terms for the magnetic field components
        if self.bc_low[0].lower() == "cpml":
            self.psiHa_z_low = (
                self.pml_b_H_x_low * self.psiHa_z_low
                + self.pml_c_H_x_low * dzxEy[self.idx_x_low]
            )
            self.psiHb_y_low = (
                self.pml_b_H_x_low * self.psiHb_y_low
                + self.pml_c_H_x_low * dyxEz[self.idx_x_low]
            )
        if self.bc_low[1].lower() == "cpml":
            self.psiHa_x_low = (
                self.pml_b_H_y_low * self.psiHa_x_low
                + self.pml_c_H_y_low * dxyEz[self.idx_y_low]
            )
            self.psiHb_z_low = (
                self.pml_b_H_y_low * self.psiHb_z_low
                + self.pml_c_H_y_low * dzyEx[self.idx_y_low]
            )
        if self.bc_low[2].lower() == "cpml":
            self.psiHa_y_low = (
                self.pml_b_H_z_low * self.psiHa_y_low
                + self.pml_c_H_z_low * dyzEx[self.idx_z_low]
            )
            self.psiHb_x_low = (
                self.pml_b_H_z_low * self.psiHb_x_low
                + self.pml_c_H_z_low * dxzEy[self.idx_z_low]
            )
        if self.bc_high[0].lower() == "cpml":
            self.psiHa_z_high = (
                self.pml_b_H_x_high * self.psiHa_z_high
                + self.pml_c_H_x_high * dzxEy[self.idx_H_x_high]
            )
            self.psiHb_y_high = (
                self.pml_b_H_x_high * self.psiHb_y_high
                + self.pml_c_H_x_high * dyxEz[self.idx_H_x_high]
            )
        if self.bc_high[1].lower() == "cpml":
            self.psiHa_x_high = (
                self.pml_b_H_y_high * self.psiHa_x_high
                + self.pml_c_H_y_high * dxyEz[self.idx_H_y_high]
            )
            self.psiHb_z_high = (
                self.pml_b_H_y_high * self.psiHb_z_high
                + self.pml_c_H_y_high * dzyEx[self.idx_H_y_high]
            )
        if self.bc_high[2].lower() == "cpml":
            self.psiHa_y_high = (
                self.pml_b_H_z_high * self.psiHa_y_high
                + self.pml_c_H_z_high * dyzEx[self.idx_H_z_high]
            )
            self.psiHb_x_high = (
                self.pml_b_H_z_high * self.psiHb_x_high
                + self.pml_c_H_z_high * dxzEy[self.idx_H_z_high]
            )

        # Update the magnetic field components using the curl of E
        self.H.field_x -= self.dt * self.imu.field_x * (dxyEz - dxzEy)
        self.H.field_y -= self.dt * self.imu.field_y * (dyzEx - dyxEz)
        self.H.field_z -= self.dt * self.imu.field_z * (dzxEy - dzyEx)

        # Add the CPML convolutional terms to the magnetic field components at the boundaries
        if self.bc_low[0].lower() == "cpml":
            self.H.field_y[self.idx_x_low] -= (
                self.dt * self.imu.field_y[self.idx_x_low] * -self.psiHb_y_low
            )
            self.H.field_z[self.idx_x_low] -= (
                self.dt * self.imu.field_z[self.idx_x_low] * self.psiHa_z_low
            )
        if self.bc_low[1].lower() == "cpml":
            self.H.field_x[self.idx_y_low] -= (
                self.dt * self.imu.field_x[self.idx_y_low] * self.psiHa_x_low
            )
            self.H.field_z[self.idx_y_low] -= (
                self.dt * self.imu.field_z[self.idx_y_low] * -self.psiHb_z_low
            )
        if self.bc_low[2].lower() == "cpml":
            self.H.field_x[self.idx_z_low] -= (
                self.dt * self.imu.field_x[self.idx_z_low] * -self.psiHb_x_low
            )
            self.H.field_y[self.idx_z_low] -= (
                self.dt * self.imu.field_y[self.idx_z_low] * self.psiHa_y_low
            )
        if self.bc_high[0].lower() == "cpml":
            self.H.field_y[self.idx_H_x_high] -= (
                self.dt * self.imu.field_y[self.idx_H_x_high] * -self.psiHb_y_high
            )
            self.H.field_z[self.idx_H_x_high] -= (
                self.dt * self.imu.field_z[self.idx_H_x_high] * self.psiHa_z_high
            )
        if self.bc_high[1].lower() == "cpml":
            self.H.field_x[self.idx_H_y_high] -= (
                self.dt * self.imu.field_x[self.idx_H_y_high] * self.psiHa_x_high
            )
            self.H.field_z[self.idx_H_y_high] -= (
                self.dt * self.imu.field_z[self.idx_H_y_high] * -self.psiHb_z_high
            )
        if self.bc_high[2].lower() == "cpml":
            self.H.field_x[self.idx_H_z_high] -= (
                self.dt * self.imu.field_x[self.idx_H_z_high] * -self.psiHb_x_high
            )
            self.H.field_y[self.idx_H_z_high] -= (
                self.dt * self.imu.field_y[self.idx_H_z_high] * self.psiHa_y_high
            )

        if self.use_mpi:
            self._mpi_communicate(self.H)

        # Include current computation
        if self.use_conductivity:
            Jtemp = self.sigma.toarray() * self.E.toarray()
            self.dJ = Jtemp - self.J_old
            self.J.fromarray(self.J.toarray() + self.dJ)
            self.J_old = Jtemp

        # Exchange J on every rank, as `_mpi_one_step` does: interior ranks
        # without CPML faces step with it, and the exchanges must match.
        if self.use_mpi:
            self._mpi_communicate(self.J)

        # Compute the curl of H fields using MKL dot products
        dtxyHz = dot_product_mkl(self.dtxy, self.H.field_z)
        dtxzHy = dot_product_mkl(self.dtxz, self.H.field_y)
        dtyxHz = dot_product_mkl(self.dtyx, self.H.field_z)
        dtyzHx = dot_product_mkl(self.dtyz, self.H.field_x)
        dtzxHy = dot_product_mkl(self.dtzx, self.H.field_y)
        dtzyHx = dot_product_mkl(self.dtzy, self.H.field_x)

        # Manipulate the curl of H for Total-Field/Scattered-Field injection if applicable
        if self.source_type == "tfsf":
            if not self.injection_done:
                dtxzHy += dot_product_mkl(self.tf_dtxz, self.H_trans.field_y)
                dtyzHx += dot_product_mkl(self.tf_dtyz, self.H_trans.field_x)

        # Update the CPML convolutional terms for the electric field components
        if self.bc_low[0].lower() == "cpml":
            self.psiEa_z_low = (
                self.pml_b_E_x_low * self.psiEa_z_low
                + self.pml_c_E_x_low * dtzxHy[self.idx_x_low]
            )
            self.psiEb_y_low = (
                self.pml_b_E_x_low * self.psiEb_y_low
                + self.pml_c_E_x_low * dtyxHz[self.idx_x_low]
            )
        if self.bc_low[1].lower() == "cpml":
            self.psiEa_x_low = (
                self.pml_b_E_y_low * self.psiEa_x_low
                + self.pml_c_E_y_low * dtxyHz[self.idx_y_low]
            )
            self.psiEb_z_low = (
                self.pml_b_E_y_low * self.psiEb_z_low
                + self.pml_c_E_y_low * dtzyHx[self.idx_y_low]
            )
        if self.bc_low[2].lower() == "cpml":
            self.psiEa_y_low = (
                self.pml_b_E_z_low * self.psiEa_y_low
                + self.pml_c_E_z_low * dtyzHx[self.idx_z_low]
            )
            self.psiEb_x_low = (
                self.pml_b_E_z_low * self.psiEb_x_low
                + self.pml_c_E_z_low * dtxzHy[self.idx_z_low]
            )
        if self.bc_high[0].lower() == "cpml":
            self.psiEa_z_high = (
                self.pml_b_E_x_high * self.psiEa_z_high
                + self.pml_c_E_x_high * dtzxHy[self.idx_x_high]
            )
            self.psiEb_y_high = (
                self.pml_b_E_x_high * self.psiEb_y_high
                + self.pml_c_E_x_high * dtyxHz[self.idx_x_high]
            )
        if self.bc_high[1].lower() == "cpml":
            self.psiEa_x_high = (
                self.pml_b_E_y_high * self.psiEa_x_high
                + self.pml_c_E_y_high * dtxyHz[self.idx_y_high]
            )
            self.psiEb_z_high = (
                self.pml_b_E_y_high * self.psiEb_z_high
                + self.pml_c_E_y_high * dtzyHx[self.idx_y_high]
            )
        if self.bc_high[2].lower() == "cpml":
            self.psiEa_y_high = (
                self.pml_b_E_z_high * self.psiEa_y_high
                + self.pml_c_E_z_high * dtyzHx[self.idx_z_high]
            )
            self.psiEb_x_high = (
                self.pml_b_E_z_high * self.psiEb_x_high
                + self.pml_c_E_z_high * dtxzHy[self.idx_z_high]
            )

        # Update the electric field components using the curl of H and the current density
        self.E.field_x += (
            self.dt * self.ieps.field_x * (dtxyHz - dtxzHy)
            - self.dt * self.ieps.field_x * self.J.field_x
        )
        self.E.field_y += (
            self.dt * self.ieps.field_y * (dtyzHx - dtyxHz)
            - self.dt * self.ieps.field_y * self.J.field_y
        )
        self.E.field_z += (
            self.dt * self.ieps.field_z * (dtzxHy - dtzyHx)
            - self.dt * self.ieps.field_z * self.J.field_z
        )

        # Add the CPML convolutional terms to the electric field components at the boundaries
        if self.bc_low[0].lower() == "cpml":
            self.E.field_y[self.idx_x_low] += (
                self.dt * self.ieps.field_y[self.idx_x_low] * -self.psiEb_y_low
            )
            self.E.field_z[self.idx_x_low] += (
                self.dt * self.ieps.field_z[self.idx_x_low] * self.psiEa_z_low
            )
        if self.bc_low[1].lower() == "cpml":
            self.E.field_x[self.idx_y_low] += (
                self.dt * self.ieps.field_x[self.idx_y_low] * self.psiEa_x_low
            )
            self.E.field_z[self.idx_y_low] += (
                self.dt * self.ieps.field_z[self.idx_y_low] * -self.psiEb_z_low
            )
        if self.bc_low[2].lower() == "cpml":
            self.E.field_x[self.idx_z_low] += (
                self.dt * self.ieps.field_x[self.idx_z_low] * -self.psiEb_x_low
            )
            self.E.field_y[self.idx_z_low] += (
                self.dt * self.ieps.field_y[self.idx_z_low] * self.psiEa_y_low
            )
        if self.bc_high[0].lower() == "cpml":
            self.E.field_y[self.idx_x_high] += (
                self.dt * self.ieps.field_y[self.idx_x_high] * -self.psiEb_y_high
            )
            self.E.field_z[self.idx_x_high] += (
                self.dt * self.ieps.field_z[self.idx_x_high] * self.psiEa_z_high
            )
        if self.bc_high[1].lower() == "cpml":
            self.E.field_x[self.idx_y_high] += (
                self.dt * self.ieps.field_x[self.idx_y_high] * self.psiEa_x_high
            )
            self.E.field_z[self.idx_y_high] += (
                self.dt * self.ieps.field_z[self.idx_y_high] * -self.psiEb_z_high
            )
        if self.bc_high[2].lower() == "cpml":
            self.E.field_x[self.idx_z_high] += (
                self.dt * self.ieps.field_x[self.idx_z_high] * -self.psiEb_x_high
            )
            self.E.field_y[self.idx_z_high] += (
                self.dt * self.ieps.field_y[self.idx_z_high] * self.psiEa_y_high
            )

        if self.use_mpi:
            self._mpi_communicate(self.E)

    def _mpi_initialize(self):
        self.comm = self.grid.comm
        self.rank = self.grid.rank
        self.size = self.grid.size

        self.NZ = self.grid.NZ
        self.ZMIN = self.grid.ZMIN
        self.ZMAX = self.grid.ZMAX
        self.Z = self.grid.Z

    def _mpi_one_step(self):
        if self.step_0:
            self._set_ghosts_to_0()
            self.step_0 = False
            self._attrcleanup()
            if self.source_type == "direct" or self.use_conductivity:
                self.J_old = np.zeros_like(self.J.toarray())

        self.H.fromarray(
            self.H.toarray() - self.dt * self.tDsiDmuiDaC * self.E.toarray()
        )

        if self.source_type == "tfsf":
            if not self.injection_done:
                self.H.field_x -= (
                    self.dt * self.imu.field_x * self.tf_dxz * self.E_trans.field_y
                )
                self.H.field_y -= (
                    self.dt * self.imu.field_y * -self.tf_dyz * self.E_trans.field_x
                )

        self._mpi_communicate(self.H)
        # include current computation
        if self.use_conductivity:
            Jtemp = self.sigma.toarray() * self.E.toarray()
            dJ = Jtemp - self.J_old
            self.J.fromarray(self.J.toarray() + dJ)
            self.J_old = Jtemp
        self._mpi_communicate(self.J)
        self.E.fromarray(
            self.E.toarray()
            + self.dt
            * (
                self.itDaiDepsDstC * self.H.toarray()
                - self.ieps.toarray() * self.J.toarray()
            )
        )

        if self.source_type == "tfsf":
            if not self.injection_done:
                self.E.field_x += (
                    self.dt * self.ieps.field_x * -self.tf_dtxz * self.H_trans.field_y
                )
                self.E.field_y += (
                    self.dt * self.ieps.field_y * self.tf_dtyz * self.H_trans.field_x
                )

        self._mpi_communicate(self.E)

    def _mpi_one_step_mkl(self):
        if self.step_0:
            self._set_ghosts_to_0()
            self.step_0 = False
            self._attrcleanup()
            if self.source_type == "direct" or self.use_conductivity:
                self.J_old = np.zeros_like(self.J.toarray())

        self.H.fromarray(
            self.H.toarray()
            - self.dt * dot_product_mkl(self.tDsiDmuiDaC, self.E.toarray())
        )

        if self.source_type == "tfsf":
            if not self.injection_done:
                self.H.field_x -= (
                    self.dt
                    * self.imu.field_x
                    * dot_product_mkl(self.tf_dxz, self.E_trans.field_y)
                )
                self.H.field_y -= (
                    self.dt
                    * self.imu.field_y
                    * -dot_product_mkl(self.tf_dyz, self.E_trans.field_x)
                )

        self._mpi_communicate(self.H)
        # include current computation
        if self.use_conductivity:
            Jtemp = self.sigma.toarray() * self.E.toarray()
            dJ = Jtemp - self.J_old
            self.J.fromarray(self.J.toarray() + dJ)
            self.J_old = Jtemp
        self._mpi_communicate(self.J)

        self.E.fromarray(
            self.E.toarray()
            + self.dt
            * (
                dot_product_mkl(self.itDaiDepsDstC, self.H.toarray())
                - self.ieps.toarray() * self.J.toarray()
            )
        )

        if self.source_type == "tfsf":
            if not self.injection_done:
                self.E.field_x += (
                    self.dt
                    * self.ieps.field_x
                    * -dot_product_mkl(self.tf_dtxz, self.H_trans.field_y)
                )
                self.E.field_y += (
                    self.dt
                    * self.ieps.field_y
                    * dot_product_mkl(self.tf_dtyz, self.H_trans.field_x)
                )

        self._mpi_communicate(self.E)

    def _mpi_communicate(self, field):
        if self.use_gpu:
            field.from_gpu()

        # ghosts lo
        if self.rank > 0:
            for d in ["x", "y", "z"]:
                self.comm.Sendrecv(
                    field[:, :, 1, d],
                    recvbuf=field[:, :, 0, d],
                    dest=self.rank - 1,
                    sendtag=0,
                    source=self.rank - 1,
                    recvtag=1,
                )
        # ghosts hi
        if self.rank < self.size - 1:
            for d in ["x", "y", "z"]:
                self.comm.Sendrecv(
                    field[:, :, -2, d],
                    recvbuf=field[:, :, -1, d],
                    dest=self.rank + 1,
                    sendtag=1,
                    source=self.rank + 1,
                    recvtag=0,
                )

        if self.use_gpu:
            field.to_gpu()

    def mpi_gather(self, field, x=None, y=None, z=None, component=None):
        """
        Gather a component or slice of a distributed Field from all MPI ranks.

        Assumes the field is split along the z-axis among ranks. The function
        collects local buffers, removes ghost cells and concatenates rank
        contributions to build a global NumPy array on the root rank (rank 0).

        Parameters
        ----------
        field : str or wakis.Field
            Field identifier ('E','H','J') optionally with a component suffix
            (e.g. 'Ex'), or a ``wakis.Field`` object. If no component is given
            the 'z' component is used by default.
        x, y, z : int or slice, optional
            Index or slice for each axis to gather. Defaults to the full range.
        component : {'x','y','z'} or slice, optional
            Component to gather when ``field`` is a Field object.

        Returns
        -------
        numpy.ndarray or None
            Assembled global array on rank 0; returns ``None`` on non-root ranks.
        """

        if x is None:
            x = slice(0, self.Nx)
        if y is None:
            y = slice(0, self.Ny)
        if z is None:
            z = slice(0, self.NZ)

        if type(field) is str:
            if len(field) == 2:  # support for e.g. field='Ex'
                component = field[1]
                field = field[0]
            elif len(field) == 4:  # support for Abs
                component = field[1:]
                field = field[0]
            elif component is None:
                component = "z"
                print("[!] `component` not specified, using default component='z'")

            if field == "E":
                local = self.E[x, y, :, component].ravel()
            elif field == "H":
                local = self.H[x, y, :, component].ravel()
            elif field == "J":
                local = self.J[x, y, :, component].ravel()
        else:
            if component is None:
                component = "z"
                print("[!] `component` not specified, using default component='z'")
            local = field[x, y, :, component].ravel()

        buffer = self.comm.gather(local, root=0)
        _field = None

        if self.rank == 0:
            if type(x) is int and type(y) is int:  # 1d array at x=a, y=b
                nz = self.NZ // self.size
                _field = np.zeros((self.NZ))
                for r in range(self.size):
                    zz = np.s_[r * nz : (r + 1) * nz]
                    if r == 0:
                        _field[zz] = np.reshape(buffer[r], (nz + self.grid.n_ghosts))[
                            :-1
                        ]
                    elif r == (self.size - 1):
                        _field[zz] = np.reshape(buffer[r], (nz + self.grid.n_ghosts))[
                            1:
                        ]
                    else:
                        _field[zz] = np.reshape(
                            buffer[r], (nz + 2 * self.grid.n_ghosts)
                        )[1:-1]
                _field = _field[z]

            elif type(x) is int:  # 2d slice at x=a
                ny = y.stop - y.start
                nz = self.NZ // self.size
                _field = np.zeros((ny, self.NZ))
                for r in range(self.size):
                    zz = np.s_[r * nz : (r + 1) * nz]
                    if r == 0:
                        _field[:, zz] = np.reshape(
                            buffer[r], (ny, nz + self.grid.n_ghosts)
                        )[:, :-1]
                    elif r == (self.size - 1):
                        _field[:, zz] = np.reshape(
                            buffer[r], (ny, nz + self.grid.n_ghosts)
                        )[:, 1:]
                    else:
                        _field[:, zz] = np.reshape(
                            buffer[r], (ny, nz + 2 * self.grid.n_ghosts)
                        )[:, 1:-1]
                _field = _field[:, z]

            elif type(y) is int:  # 2d slice at y=a
                nx = x.stop - x.start
                nz = self.NZ // self.size
                _field = np.zeros((nx, self.NZ))
                for r in range(self.size):
                    zz = np.s_[r * nz : (r + 1) * nz]
                    if r == 0:
                        _field[:, zz] = np.reshape(
                            buffer[r], (nx, nz + self.grid.n_ghosts)
                        )[:, :-1]
                    elif r == (self.size - 1):
                        _field[:, zz] = np.reshape(
                            buffer[r], (nx, nz + self.grid.n_ghosts)
                        )[:, 1:]
                    else:
                        _field[:, zz] = np.reshape(
                            buffer[r], (nx, nz + 2 * self.grid.n_ghosts)
                        )[:, 1:-1]
                _field = _field[:, z]

            else:  # both type slice -> 3d array
                nx = x.stop - x.start
                ny = y.stop - y.start
                nz = self.NZ // self.size
                _field = np.zeros((nx, ny, self.NZ))
                for r in range(self.size):
                    zz = np.s_[r * nz : (r + 1) * nz]
                    if r == 0:
                        _field[:, :, zz] = np.reshape(
                            buffer[r], (nx, ny, nz + self.grid.n_ghosts)
                        )[:, :, :-1]
                    elif r == (self.size - 1):
                        _field[:, :, zz] = np.reshape(
                            buffer[r], (nx, ny, nz + self.grid.n_ghosts)
                        )[:, :, 1:]
                    else:
                        _field[:, :, zz] = np.reshape(
                            buffer[r], (nx, ny, nz + 2 * self.grid.n_ghosts)
                        )[:, :, 1:-1]
                _field = _field[:, :, z]

        return _field

    def mpi_gather_asField(self, field):
        """
        Gather distributed field data from MPI ranks and return a global Field.

        Collects the full 3-component field (E, H or J) from each rank and
        reconstructs a single ``wakis.Field`` on the root rank. Ghost cells are
        removed when reassembling the per-rank buffers.

        Parameters
        ----------
        field : str or wakis.Field
            Identifier ('E','H','J') or a Field-like object to gather.

        Returns
        -------
        wakis.Field or None
            Global Field object assembled on rank 0. Returns ``None`` on other
            ranks.
        """

        source = getattr(self, field) if isinstance(field, str) else field
        coordinates = None
        if source.coordinates is not None:
            coordinates = {}
            global_midpoints = (self.Z[:-1] + self.Z[1:]) / 2
            for component, axes in source.coordinates.items():
                z_axis = self.Z if len(axes[2]) == self.Nz else global_midpoints
                coordinates[component] = (axes[0], axes[1], z_axis)
        _field = Field(self.Nx, self.Ny, self.NZ, coordinates=coordinates)

        for d in ["x", "y", "z"]:
            if type(field) is str:
                if field == "E":
                    local = self.E[:, :, :, d].ravel()
                elif field == "H":
                    local = self.H[:, :, :, d].ravel()
                elif field == "J":
                    local = self.J[:, :, :, d].ravel()
            else:
                local = field[:, :, :, d].ravel()

            buffer = self.comm.gather(local, root=0)
            if self.rank == 0:
                nz = self.NZ // self.size
                for r in range(self.size):
                    zz = np.s_[r * nz : (r + 1) * nz]
                    if r == 0:
                        _field[:, :, zz, d] = np.reshape(
                            buffer[r],
                            (self.Nx, self.Ny, nz + self.grid.n_ghosts),
                        )[:, :, :-1]
                    elif r == (self.size - 1):
                        _field[:, :, zz, d] = np.reshape(
                            buffer[r],
                            (self.Nx, self.Ny, nz + self.grid.n_ghosts),
                        )[:, :, 1:]
                    else:
                        _field[:, :, zz, d] = np.reshape(
                            buffer[r],
                            (self.Nx, self.Ny, nz + 2 * self.grid.n_ghosts),
                        )[:, :, 1:-1]

        return _field

    def _set_ghosts_to_0(self):
        """
        Zero-out ghost-cell field values used for MPI and boundary exchange.

        Clears any initial condition values that were accidentally placed in
        ghost cells so that subsequent MPI sends/receives and boundary updates
        behave correctly.
        """
        # Set H ghost quantities to 0
        for d in ["x", "y", "z"]:  # tangential to zero
            if d != "x" and self.bc_high[0].lower() != "periodic":
                self.H[-1, :, :, d] = 0.0
            if d != "y" and self.bc_high[1].lower() != "periodic":
                self.H[:, -1, :, d] = 0.0
            if d != "z" and self.bc_high[2].lower() != "periodic":
                self.H[:, :, -1, d] = 0.0

        # Set E ghost quantities to 0
        if self.bc_high[0].lower() != "periodic":
            self.E[-1, :, :, "x"] = 0.0
        if self.bc_high[1].lower() != "periodic":
            self.E[:, -1, :, "y"] = 0.0
        if self.bc_high[2].lower() != "periodic":
            self.E[:, :, -1, "z"] = 0.0

    def _apply_conductors(self):
        """
        Apply PEC conductor masking by zeroing inverse-permittivity inside
        conductor volumes.

        This enforces tangential electric field cancellation inside conductor
        regions by setting the local 1/epsilon to zero.
        """
        self.flag_in_conductors = (
            self.grid.flag_int_cell_yz[:-1, :, :]
            + self.grid.flag_int_cell_zx[:, :-1, :]
            + self.grid.flag_int_cell_xy[:, :, :-1]
        )

        self.ieps *= self.flag_in_conductors

    def _set_field_in_conductors_to_0(self):
        """
        Zero dynamic fields inside conductor masks.

        Ensures that any initial E/H fields mapped into conductor regions are
        removed before time-stepping, avoiding non-physical behaviour.
        """
        self.flag_cleanup = (
            self.grid.flag_int_cell_yz[:-1, :, :]
            + self.grid.flag_int_cell_zx[:, :-1, :]
            + self.grid.flag_int_cell_xy[:, :, :-1]
        )

        self.H *= self.flag_cleanup
        self.E *= self.flag_cleanup

    def _attrcleanup(self):
        # Fields
        if hasattr(self, "BC"):
            del self.BC
            del self.Dbc
            del self.Dbc_x, self.Dbc_y, self.Dbc_z

        # Matrices
        del self.Px, self.Py, self.Pz
        del self.Ds, self.iDa, self.tDs, self.itDa
        del self.C

    def save_state(self, filename="solver_state.h5", close=True):
        """
        Save dynamic solver state (H, E, J) to an HDF5 file.

        Writes the core dynamic fields to ``filename``. When running under MPI
        the distributed fields are gathered to the root rank before saving.

        Parameters
        ----------
        filename : str, optional
            Output HDF5 filename. Default is "solver_state.h5".
        close : bool, optional
            If True (default) the file is closed before returning. If False an
            open ``h5py.File`` is returned for caller-managed operations.

        Returns
        -------
        h5py.File or None
            Open file object when ``close`` is False, otherwise None.
        """

        if self.use_mpi:  # MPI savestate
            H = self.mpi_gather_asField("H")
            E = self.mpi_gather_asField("E")
            J = self.mpi_gather_asField("J")
            state = None

            if self.rank == 0:
                state = h5py.File(filename, "w")
                state.create_dataset("H", data=H.toarray())
                state.create_dataset("E", data=E.toarray())
                state.create_dataset("J", data=J.toarray())
            # TODO: check for MPI-GPU

        elif self.use_gpu:  # GPU savestate
            state = h5py.File(filename, "w")
            state.create_dataset("H", data=self.H.toarray().get())
            state.create_dataset("E", data=self.E.toarray().get())
            state.create_dataset("J", data=self.J.toarray().get())

        else:  # CPU savestate
            state = h5py.File(filename, "w")
            state.create_dataset("H", data=self.H.toarray())
            state.create_dataset("E", data=self.E.toarray())
            state.create_dataset("J", data=self.J.toarray())

        if close and state is not None:
            state.close()
        else:
            return state  # Caller must close this manually

    def load_state(self, filename="solver_state.h5"):
        """
        Load dynamic solver state (H, E, J) from an HDF5 file and restore them.

        Parameters
        ----------
        filename : str, optional
            Input HDF5 filename. Default is "solver_state.h5".

        Notes
        -----
        Currently performs a simple load from a single-file state. MPI-aware
        redistribution of loaded arrays to worker ranks is TODO.
        """

        if self.use_mpi:  # TODO: test
            if self.rank == 0:
                with h5py.File(filename, "r") as f:
                    state = {"E": f["E"][:], "H": f["H"][:], "J": f["J"][:]}
                zz = np.s_[: self.Nz]
            elif self.rank == self.size - 1:
                state = None
                zz = np.s_[(self.NZ - self.Nz) :]
            else:
                state = None
                zlo = self.rank * self.Nz
                zz = np.s_[zlo : zlo + self.Nz]

            state = self.comm.bcast(state, root=0)
            for d in [0, 1, 2]:  # x,y,z
                self.E[:, :, :, d] = state["E"].reshape(
                    (self.Nx, self.Ny, self.NZ, 3), order="F"
                )[:, :, zz, d]
                self.H[:, :, :, d] = state["H"].reshape(
                    (self.Nx, self.Ny, self.NZ, 3), order="F"
                )[:, :, zz, d]
                self.J[:, :, :, d] = state["J"].reshape(
                    (self.Nx, self.Ny, self.NZ, 3), order="F"
                )[:, :, zz, d]

        else:  # CPU/GPU loadstate
            with h5py.File(filename, "r") as state:
                self.E.fromarray(state["E"][:])
                self.H.fromarray(state["H"][:])
                self.J.fromarray(state["J"][:])

    def read_state(self, filename="solver_state.h5"):
        """
        Open an HDF5 file for read-only access without loading its contents.

        Returns an open ``h5py.File`` object that the caller must close when
        finished. This is useful for inspecting saved state without restoring
        it into the solver.

        Parameters
        ----------
        filename : str, optional
            Input HDF5 filename. Default is "solver_state.h5".

        Returns
        -------
        h5py.File
            Open HDF5 file object in read mode.
        """
        return h5py.File(filename, "r")

    def reset_fields(self):
        """
        Reset dynamic field arrays (E, H, J) to zero across the simulation.

        Useful when reusing a ``SolverFIT3D`` instance for a new run without
        reconstructing the entire object.
        """
        for d in ["x", "y", "z"]:
            self.E[:, :, :, d] = 0.0
            self.H[:, :, :, d] = 0.0
            self.J[:, :, :, d] = 0.0

    def update_logger(self, attrs):
        """
        Copy selected solver attributes into the internal ``Logger`` object.

        Parameters
        ----------
        attrs : iterable of str
            Names of attributes to copy to ``self.logger.solver``. Special case
            'grid' copies the grid logger reference instead of a value.
        """
        for atr in attrs:
            if atr == "grid":
                self.logger.grid = self.grid.logger.grid
            else:
                self.logger.solver[atr] = getattr(self, atr)
