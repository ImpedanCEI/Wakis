# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

import numpy as np
from scipy.constants import epsilon_0 as eps_0
from scipy.constants import mu_0 as mu_0
from scipy.sparse import diags

from .boundaries import BCsMixin
from .field import Field
from .logger import Logger
from .materials import material_values


class Solver(BCsMixin):
    """Shared FIT discretization for electromagnetic solvers.

    Initializes the staggered grid metrics, incidence matrices, boundary-adjusted
    curl, and background and STL material fields on the CPU. Subclasses can
    call ``_assemble_material_matrices`` after applying any solver-specific
    material corrections.

    Parameters
    ----------
    grid : GridFIT3D
        Mesh and geometry used to assemble the FIT operators.
    bc_low, bc_high : sequence of str
        Boundary conditions on the low and high faces in x, y, z order.
    use_stl : bool, optional
        Assign the materials of STL solids stored on the grid.
    use_mpi : bool, optional
        Use the grid's MPI decomposition when configuring internal faces.
    dtype : numpy dtype, optional
        Numeric type of the metric and material coefficients.
    bg : sequence or str or None, optional
        Background material as [relative permittivity, relative permeability,
        conductivity in S/m] or a material library key. None (default) takes
        the background of the grid (``GridFIT3D(background_material=...)``), vacuum if
        the grid has none. If both are given they must agree (conformal grids
        always have one).
    verbose : int or bool, optional
        Verbosity level for terminal output.
    """

    def __init__(
        self,
        grid,
        *,
        bc_low,
        bc_high,
        use_stl=True,
        use_mpi=False,
        dtype=np.float64,
        bg=None,
        verbose=1,
    ):
        self.verbose = verbose
        self.logger = Logger()
        self.use_stl = use_stl and bool(grid.stl_solids)
        self.use_mpi = use_mpi
        self.dtype = dtype
        self.activate_abc = False
        self.activate_pml = False
        self.activate_cpml = False
        self.use_conductivity = False

        # Grid
        self.grid = grid
        self.L = grid.L
        self.iA = grid.iA
        self.tL = grid.tL.copy()  # will change with periodic BCs
        self.itA = grid.itA.copy()  # will change with periodic BCs
        # Background material, normally from the grid; ``background`` keeps
        # the form it was given in (as logged), the values follow from it.
        if bg is None:
            self.background = grid.background_material or [1.0, 1.0, 0.0]
        else:
            self.background = bg
            if (
                grid.background_material is not None
                and material_values(bg) != grid.background_material
            ):
                raise ValueError(
                    f"The background is given to GridFIT3D (background_material="
                    f"{grid.background_material!r}) and to the solver (bg={bg!r}) with "
                    "different values; set it on the grid only."
                )
        self.Nx = self.grid.Nx
        self.Ny = self.grid.Ny
        self.Nz = self.grid.Nz
        self.N = self.Nx * self.Ny * self.Nz

        self.dx, self.dy, self.dz = self.grid.dx, self.grid.dy, self.grid.dz
        self.x, self.y, self.z = self.grid.x, self.grid.y, self.grid.z
        self.tx, self.ty, self.tz = self.grid.tx, self.grid.ty, self.grid.tz

        self.dt_factor = 1.0  # sqrt(a_min) of the PEC cut faces
        if self.use_stl and self.grid.conformal is not None:
            self.L, self.iA, self.dt_factor = self.grid.conformal.cut_primal_metrics(
                self.grid, self.L, self.iA
            )
        self.update_logger(["grid", "background"])

        if self.use_mpi:
            if self.grid.use_mpi:
                self._mpi_initialize()
            else:
                print(
                    "[!] Grid not subdivided for MPI, set `use_mpi`=True also in "
                    "`GridFIT3D` to enable MPI"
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

        # Boundaries to C
        if verbose:
            print("Applying boundary conditions...")
        self.bc_low = bc_low
        self.bc_high = bc_high
        self.update_logger(["bc_low", "bc_high"])
        self._apply_bc_to_C()

        # Periodic boundaries modify tL
        self.tdx = self.tL[:, 0, 0, "x"]
        self.tdy = self.tL[0, :, 0, "y"]
        self.tdz = self.tL[0, 0, :, "z"]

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
        eps_r, mu_r, sigma = material_values(self.background)
        self.eps_bg, self.mu_bg, self.sigma_bg = eps_r * eps_0, mu_r * mu_0, sigma
        if sigma > 0.0:
            self.use_conductivity = True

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

    def _mpi_initialize(self):
        self.comm = self.grid.comm
        self.rank = self.grid.rank
        self.size = self.grid.size

        self.NZ = self.grid.NZ
        self.ZMIN = self.grid.ZMIN
        self.ZMAX = self.grid.ZMAX
        self.Z = self.grid.Z

    def _assemble_material_matrices(self):
        """Build sparse diagonals from the current material fields."""
        self.iDeps = diags(
            self.ieps.toarray(), shape=(3 * self.N, 3 * self.N), dtype=self.dtype
        )
        self.iDmu = diags(
            self.imu.toarray(), shape=(3 * self.N, 3 * self.N), dtype=self.dtype
        )
        self.Dsigma = diags(
            self.sigma.toarray(), shape=(3 * self.N, 3 * self.N), dtype=self.dtype
        )

    def _apply_stl_materials(self):
        """Assign STL materials using the selected geometry representation."""
        if self.grid.geometry_mode == "staircase":
            self._apply_stl_materials_staircase()
        elif self.grid.geometry_mode == "conformal":
            self._apply_stl_materials_conformal()

    def _apply_stl_materials_conformal(self):
        """
        Assign STL materials from the conformal geometry
        (``Conformal.assign_materials``).
        """
        self.stl_solids = self.grid.stl_solids
        self.stl_materials = self.grid.stl_materials
        self.stl_colors = self.grid.stl_colors

        conformal = self.grid.conformal
        for key in self.stl_solids.keys():
            # PEC walls are conductors in the volumetric assignment: their
            # DOFs are eliminated, so their conductivity never enters the
            # field update.
            region_id = conformal.region_key_to_id[key]
            if conformal.region_material_types[region_id] != "normal":
                continue

            if self.stl_materials[key][2] > 0.0:
                self.use_conductivity = True

        conformal.assign_materials(
            self.grid,
            self.ieps,
            self.imu,
            self.sigma,
            (self.eps_bg / eps_0, self.mu_bg / mu_0, self.sigma_bg),
        )
        if self.verbose and len(conformal.filled_edges):
            print(
                f"    * {len(conformal.filled_edges)} edges closed at conducting "
                "sheets thinner than a cell."
            )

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
                self.use_conductivity = True

            # Direct assignment avoids inf*0 for PEC and preserves background values
            self.imu.array[self.grid.dual_masks[key].array] = 1.0 / mu
            self.ieps.array[mask] = 1.0 / eps
            self.sigma.array[mask] = sigma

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
