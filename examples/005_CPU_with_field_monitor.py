# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

import os

import numpy as np
import pyvista as pv

from wakis import Field, GridFIT3D, SolverFIT3D, WakeSolver
from wakis.field_monitors import FieldMonitor

# ---------- Domain setup ---------

# Geometry & Materials
solid_1 = "../examples/data/001_vacuum_cavity.stl"
solid_2 = "../examples/data/001_lossymetal_shell.stl"

stl_solids = {"cavity": solid_1, "shell": solid_2}

stl_materials = {
    "cavity": "vacuum",
    "shell": [30, 1.0, 30],  # [eps_r, mu_r, sigma[S/m]]
}


# Extract domain bounds from geometry
solids = pv.read(solid_1) + pv.read(solid_2)
xmin, xmax, ymin, ymax, zmin, zmax = solids.bounds

# Number of grid nodes
Nx = 40
Ny = 40
Nz = 141

# set grid and geometry
grid = GridFIT3D(
    xmin,
    xmax,
    ymin,
    ymax,
    zmin,
    zmax,
    Nx,
    Ny,
    Nz,
    stl_solids=stl_solids,
    stl_materials=stl_materials,
    stl_scale=1.0,
    stl_rotate=[0, 0, 0],
    stl_translate=[0, 0, 0],
    verbose=1,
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

# Simulation
wakelength = 10.0  # [m]
skip_cells = 10  # no. cells to skip from boundaries - removes BC artifacts

wake = WakeSolver(
    q=q,
    sigmaz=sigmaz,
    beta=beta,
    xsource=xs,
    ysource=ys,
    xtest=xt,
    ytest=yt,
    skip_cells=skip_cells,
    results_folder="005_results/",
)

# ----------- Solver & Simulation ----------
# Boundary conditions
bc_low = ["pec", "pec", "pec"]
bc_high = ["pec", "pec", "pec"]


# Solver setup
solver = SolverFIT3D(
    grid,
    wake,
    bc_low=bc_low,
    bc_high=bc_high,
    bg="pec",  # Background material
)

# CREATE field monitor
monitor = FieldMonitor(
    frequencies=[0.549e9]
)  # we assume we already found the fundamental mode frequency

# Solver run with on-the-fly plots
plot_kwargs = solver.get_plotting_kwargs("plot2D")
plot_kwargs["title"] = "005_results/Ez"
print("On-the-fly plotting keyword arguments (kwargs)")
print(plot_kwargs)

print("[*] Display electric field snapshots during the wakefield simulation")
solver.wakesolve(
    wakelength=wakelength,
    plot=True,  # turn False for speedup
    plot_every=30,
    plot_until=3000,
    plot_func=solver.plot2D,  # Default
    use_field_monitor=True,  # Enable the field monitor
    field_monitor=monitor,  # add field monitor
    **plot_kwargs,
)

freq_field = monitor.get_components()
np.savez(
    "./005_results/field_at_frequencies.npz",
    Ex=freq_field["Ex"],
    Ey=freq_field["Ey"],
    Ez=freq_field["Ez"],
)

# Use the primal coordinates to display the physical Ez samples.
phasor = Field(grid.Nx, grid.Ny, grid.Nz, coordinates=grid.primal_coords)
for frequency, ez in zip(monitor.frequencies, freq_field["Ez"]):
    print(f"[*] Display Re(Ez) at {frequency / 1e9:.3f} GHz")
    phasor[:, :, :, "z"] = ez.real
    clim = np.percentile(np.abs(ez.real[:, :, :-1]), 99) * np.array([-1, 1])
    phasor.inspect3D(
        field="z", grid=grid, xmax=0.0, zmax=0.0, cmap="inferno", clim=clim
    )
