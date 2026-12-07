# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv

from wakis import Field, GridFIT3D, SolverFIT3D, WakeSolver
from wakis.field_monitors import FieldMonitor

# ---------- Geometry parameters (in m) ----------
rc = 100e-3  # Cavity radius
rp = 10e-3  # Beam pipe radius
L = 60e-3  # Cavity length
l = 10e-3  # Beam pipe length
shell_thickness = 1e-3  # Shell thickness
pipe_length = L + 2 * l
cylinder_options = dict(direction=(0, 0, 1), resolution=128)

# Assign the lossy envelope first, then overwrite its interior with vacuum.
cylinders = {
    "outer_pipe": pv.Cylinder(
        radius=rp + shell_thickness, height=pipe_length, **cylinder_options
    ),
    "outer_chamber": pv.Cylinder(
        radius=rc + shell_thickness, height=L + 2 * shell_thickness, **cylinder_options
    ),
    "pipe": pv.Cylinder(radius=rp, height=pipe_length, **cylinder_options),
    "cavity": pv.Cylinder(radius=rc, height=L, **cylinder_options),
}
stl_solids = {name: f"data/hollow_{name}.stl" for name in cylinders}
for name, surface in cylinders.items():
    surface.triangulate().clean().save(stl_solids[name])

lossy_metal = [1e3, 1.0, 1e3]  # [eps_r, mu_r, sigma[S/m]]
stl_materials = {
    "outer_pipe": lossy_metal,
    "outer_chamber": lossy_metal,
    "pipe": "vacuum",
    "cavity": "vacuum",
}

# ------------ Building the simulation grid ----------------
xmin, xmax, ymin, ymax, zmin, zmax = pv.MultiBlock(cylinders).bounds

# Number of grid nodes
Nx = 52
Ny = 52
Nz = 41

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
    stl_scale=1,
    stl_rotate=[0, 0, 0],
    stl_translate=[0, 0, 0],
    verbose=1,
)

# ------------ Beam source & Wake ----------------
# Beam parameters
sigmaz = 20e-3  # RMS bunch length [m]
q = 4.5e-8  # [C]
beta = 1.0  # beam beta
xs = 0.0  # x source position [m]
ys = 0.0  # y source position [m]
xt = 0.0  # x test position [m]
yt = 0.0  # y test position [m]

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
    counter_moving=True,
    results_folder="006_results/",
    Ez_file="006_results/006_Ez.h5",
)

# ----------- Solver & Simulation ----------
# Boundary conditions
bc_low = ["pec", "pec", "pec"]
bc_high = ["pec", "pec", "pec"]


frequencies = [
    1.14325797e09,
    2.60602907e09,
    3.55458372e09,
    4.06380779e09,
    4.70782647e09,
]


monitor = FieldMonitor(
    frequencies=frequencies
)  # we assume we already found the fundamental mode frequency


# Solver setup
solver = SolverFIT3D(
    grid,
    wake,
    bc_low=bc_low,
    bc_high=bc_high,
    bg="pec",  # Background material
)
print("[*] Display the inverse permittivity")
solver.ieps.inspect()

# Solver run
solver.wakesolve(
    wakelength=wakelength,
    plot=False,  # turn False for speedup
    plot_every=30,
    plot_until=3000,
    use_field_monitor=True,
    field_monitor=monitor,
)


# ------------ Plotting of results ----------------
print("[*] Display the inverse permittivity")
solver.ieps.inspect()
plt.show(block=True)

freq_field = monitor.get_components()
np.savez(
    "./006_results/field_at_frequencies.npz",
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
