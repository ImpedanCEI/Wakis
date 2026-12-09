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
from .materials import material_lib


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
    bg : sequence or str, optional
        Background material as [relative permittivity, relative permeability,
        conductivity in S/m] or a material library key.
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
        bg=(1.0, 1.0, 0.0),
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
        self.background = bg
        self.Nx = self.grid.Nx
        self.Ny = self.grid.Ny
        self.Nz = self.grid.Nz
        self.N = self.Nx * self.Ny * self.Nz

        self.dx, self.dy, self.dz = self.grid.dx, self.grid.dy, self.grid.dz
        self.x, self.y, self.z = self.grid.x, self.grid.y, self.grid.z
        self.tx, self.ty, self.tz = self.grid.tx, self.grid.ty, self.grid.tz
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
        if type(bg) is str:
            bg = material_lib[bg.lower()]

        if len(bg) == 3 and bg[2] > 0.0:
            self.eps_bg, self.mu_bg, self.sigma_bg = (
                bg[0] * eps_0,
                bg[1] * mu_0,
                bg[2],
            )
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
