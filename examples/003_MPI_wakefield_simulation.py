# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

# Run with:
# mpiexec -n 4 python -i 003_MPI_wakefield_simulation.py
# where 4 is the number of cores

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from mpl_toolkits.axes_grid1 import make_axes_locatable

sys.path.append("../")

# ---------- MPI setup ------------
# can be skipped since it is handled inside GridFIT3D
from mpi4py import MPI
from tqdm import tqdm

from wakis import GridFIT3D, SolverFIT3D, WakeSolver

comm = MPI.COMM_WORLD  # Get MPI communicator
rank = comm.Get_rank()  # Process ID
size = comm.Get_size()  # Total number of MPI processes

# ---------- Domain setup ---------

# Geometry & Materials
solid_1 = "data/001_vacuum_cavity.stl"
solid_2 = "data/001_lossymetal_shell.stl"

stl_solids = {"cavity": solid_1, "shell": solid_2}

stl_materials = {
    "cavity": "vacuum",
    "shell": [30, 1.0, 30],  # [eps_r, mu_r, sigma[S/m]]
}

# Extract domain bounds from geometry
solids = pv.read(solid_1) + pv.read(solid_2)
xmin, xmax, ymin, ymax, ZMIN, ZMAX = solids.bounds

# Number of grid nodes
Nx = 81  # use odd mesh for transverse calculations
Ny = 81
NZ = 140

grid = GridFIT3D(
    xmin,
    xmax,
    ymin,
    ymax,
    ZMIN,  # global zmin, to be subdivided among MPI ranks
    ZMAX,  # global zmax, to be subdivided among MPI ranks
    Nx,
    Ny,
    NZ,  # global cells in z to be subdivided among MPI ranks
    use_mpi=True,  # Enables MPI subdivision of the domain
    stl_solids=stl_solids,
    stl_materials=stl_materials,
    stl_scale=1.0,
    stl_rotate=[0, 0, 0],
    stl_translate=[0, 0, 0],
    verbose=1 if rank == 0 else 0,
)

print(
    f"Process {rank}: Handling Z range {grid.zmin} to {grid.zmax} with {grid.Nz} cells"
)

# ------------ Beam source & Wake ----------------
# Beam parameters
sigmaz = 10e-2  # RMS bunch length [m]
q = 1e-9  # [C]
beta = 1.0  # beam beta
xs = 0.0  # x source position [m]
ys = 0.0  # y source position [m]
xt = 0.0  # x test position [m]
yt = 0.0  # y test position [m]
# [DEFAULT] tinj = 8.53*sigmaz/c_light  # injection time offset [s]

from scipy.constants import c

from wakis.sources import Beam, source

beam = Beam(q=q, sigmaz=sigmaz, beta=beta, xsource=xs, ysource=ys, ti=6 * sigmaz / c)

results_folder = f"003_results_n{rank}/"

# ----------- Solver & Simulation ----------
# boundary conditions
bc_low = ["pec", "pec", "pec"]
bc_high = ["pec", "pec", "pec"]

# Solver setup
solver = SolverFIT3D(
    grid,
    bc_low=bc_low,
    bc_high=bc_high,
    use_mpi=True,  # Activate MPI
    bg="pec",  # Background material,
    verbose=1 if rank == 0 else 0,
    source_type="tfsf",
)

img_folder = "003_img/"
os.makedirs(img_folder, exist_ok=True)

# -------------- Custom time loop  -----------------
run_timeloop = True

if run_timeloop:
    if rank == 0:
        print("\n=== Running EM time loop ===", flush=True)

    Nt = 3000
    # Plot beam current vs time
    # beam.plot(np.linspace(0, solver.dt*Nt, Nt+1))

    plot_inspect = True
    plot_2D = False
    plot_1D = False

    # -------------- Time loop --------------
    for n in tqdm(range(Nt)):
        beam.update(solver, n * solver.dt)

        solver.one_step()

        # Plot inspect every 20 timesteps
        if n % 100 == 0 and plot_inspect:
            E = solver.mpi_gather_asField("E")
            if rank == 0:
                print(f"[*] Display the electric field at timestep {n}")
                fig, ax = E.inspect(
                    figsize=[20, 6],
                    plane="ZY",
                    cmap="bwr",
                    off_screen=True,
                    handles=True,
                )
                fig.savefig(img_folder + "Einspect_" + str(n).zfill(4) + ".png")
                plt.close(fig)

        # Plot E abs in 2D every 20 timesteps
        if n % 100 == 0 and plot_2D:
            if rank == 0:
                print(f"[*] Display a 2D electric field slice at timestep {n}")
            solver.plot2D(
                field="E",
                component="Abs",
                plane="YZ",
                pos=0.5,
                cmap="rainbow",
                vmin=0,
                vmax=500.0,
                interpolation="hanning",
                off_screen=True,
                title=img_folder + "Ez2d",
                n=n,
            )

        # Plot E z in 1D at different transverse positions `pos` every 20 timesteps
        if n % 20 == 0 and plot_1D:
            if rank == 0:
                print(
                    f"[*] Display the longitudinal electric field profile at timestep {n}"
                )
            solver.plot1D(
                field="E",
                component="z",
                line="z",
                pos=[0.45, 0.5, 0.55],
                xscale="linear",
                yscale="linear",
                off_screen=True,
                title=img_folder + "Ez1d",
                n=n,
            )

# -------------- using Wakefield routine  -----------------
run_wakefield = True

if run_wakefield:
    if rank == 0:
        print("\n=== Running wakefield simulation ===", flush=True)

    # ------------ Beam source ----------------
    # Beam parameters
    sigmaz = 10e-2  # RMS bunch length [m]
    q = 1e-9  # [C]
    beta = 1.0  # beam beta
    xs = 0.0  # x source position [m]
    ys = 0.0  # y source position [m]
    xt = 0.0  # x test position [m]
    yt = 0.0  # y test position [m]
    # [DEFAULT] tinj = 8.53*sigmaz/c_light  # injection time offset [s]

    # ----------- Wake Solver  setup  ----------
    # Wakefield post-processor
    wakelength = 10.0  # [m] -> Partially decayed
    skip_cells = 10  # no. cells to skip at zlo/zhi for wake integration
    results_folder = "003_results/"
    wake = WakeSolver(
        q=q,
        sigmaz=sigmaz,
        beta=beta,
        xsource=xs,
        ysource=ys,
        xtest=xt,
        ytest=yt,
        skip_cells=skip_cells,
        results_folder=results_folder,
        Ez_file=results_folder + "Ez.h5",
        verbose=1 if rank == 0 else 0,
    )

    # ----------- Solver & Simulation ----------
    # boundary conditions
    bc_low = ["pec", "pec", "pec"]
    bc_high = ["pec", "pec", "pec"]

    # Solver setup
    solver = SolverFIT3D(
        grid,
        wake,
        bc_low=bc_low,
        bc_high=bc_high,
        use_mpi=True,  # Activate MPI
        bg="pec",  # Background material
        verbose=1 if rank == 0 else 0,
    )

    # Solver run
    plotkw2D = {
        "title": img_folder + "Ez",
        "add_patch": "cavity",
        "patch_alpha": 1.0,
        "patch_reverse": True,  # patch logical_not('cavity')
        "vmin": -1e3,
        "vmax": 1e3,  # colormap limits
        "cmap": "bwr",
        "plane": [
            int(Nx / 2),  # x
            slice(0, Ny),  # y
            slice(skip_cells, -skip_cells),
        ],
    }  # z

    solver.wakesolve(
        wakelength=wakelength,
        wake=wake,
        plot=True,  # turn False for speedup
        plot_every=100,
        plot_until=3000,
        **plotkw2D,
    )

    # ----------- 1d plot results --------------------
    if solver.rank == 0:
        # Plot longitudinal wake potential and impedance
        print("[*] Display the longitudinal wake potential and impedance")
        fig1, ax = plt.subplots(1, 2, figsize=[12, 4], dpi=150)
        ax[0].plot(wake.s * 1e2, wake.WP, c="r", lw=1.5, label="Wakis")
        ax[0].set_xlabel("s [cm]")
        ax[0].set_ylabel("Longitudinal wake potential [V/pC]", color="r")
        ax[0].legend()
        ax[0].set_xlim(xmax=wakelength * 1e2)

        ax[1].plot(wake.f * 1e-9, np.abs(wake.Z), c="b", lw=1.5, label="Wakis")
        ax[1].set_xlabel("f [GHz]")
        ax[1].set_ylabel("Longitudinal impedance [Abs][Ω]", color="b")
        ax[1].legend()

        fig1.tight_layout()
        fig1.savefig("003_results/longitudinal.png")
        plt.show()

        # Plot transverse x wake potential and impedance
        print("[*] Display the horizontal wake potential and impedance")
        fig2, ax = plt.subplots(1, 2, figsize=[12, 4], dpi=150)
        ax[0].plot(wake.s * 1e2, wake.WPx, c="r", lw=1.5, label="Wakis")
        ax[0].set_xlabel("s [cm]")
        ax[0].set_ylabel("Transverse wake potential X [V/pC]", color="r")
        ax[0].legend()
        ax[0].set_xlim(xmax=wakelength * 1e2)

        ax[1].plot(wake.fx * 1e-9, np.abs(wake.Zx), c="b", lw=1.5, label="Wakis")
        ax[1].set_xlabel("f [GHz]")
        ax[1].set_ylabel("Transverse impedance X [Abs][Ω]", color="b")
        ax[1].legend()

        fig2.tight_layout()
        fig2.savefig("003_results/transverse_x.png")
        plt.show()

        # Plot transverse y wake potential and impedance
        print("[*] Display the vertical wake potential and impedance")
        fig3, ax = plt.subplots(1, 2, figsize=[12, 4], dpi=150)
        ax[0].plot(wake.s * 1e2, wake.WPy, c="r", lw=1.5, label="Wakis")
        ax[0].set_xlabel("s [cm]")
        ax[0].set_ylabel("Transverse wake potential Y [V/pC]", color="r")
        ax[0].legend()
        ax[0].set_xlim(xmax=wakelength * 1e2)

        ax[1].plot(wake.fy * 1e-9, np.abs(wake.Zy), c="b", lw=1.5, label="Wakis")
        ax[1].set_xlabel("f [GHz]")
        ax[1].set_ylabel("Transverse impedance Y [Abs][Ω]", color="b")
        ax[1].legend()

        fig3.tight_layout()
        fig3.savefig("003_results/transverse_y.png")
        plt.show()

    # Plot Electric field component in 1D for several transverse positions
    if rank == 0:
        print("[*] Display the longitudinal electric field profile")
    solver.plot1D(
        field="E",
        component="z",
        line="z",
        pos=[0.4, 0.5, 0.6],
        xscale="linear",
        yscale="linear",
        off_screen=True,
        title=img_folder + "Ez1d",
    )
    plt.show()

    # ----------- 2d plots results --------------------
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list(
        "name", plt.cm.jet(np.linspace(0.1, 0.9))
    )  # CST's colormap

    # Plot Electric field component in 2D using imshow
    if rank == 0:
        print("[*] Display a 2D electric field slice")
    solver.plot2D(
        field="E",
        component="z",
        plane="XY",
        pos=0.5,
        cmap=cmap,
        vmin=-500,
        vmax=500.0,
        interpolation="hanning",
        add_patch="cavity",
        patch_reverse=True,
        patch_alpha=0.8,
        off_screen=True,
        title=img_folder + "Ez2d",
    )
    plt.show()

    # BONUS: Generate an animation from the plots generated during the simulation
    #        Needs imagemagick package -> `apt install imagemagick`
    # os.system('convert -loop 0 -delay 5 001_img/Ez_*.png 001_img/Ez_sim.gif')
