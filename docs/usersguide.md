# 🕹️ User's Guide

This section shows how to use `wakis` in a simulation script.

Since `wakis` has been developed for computing beam-coupling impedance for particle accelerator components, the example that will serve as a conductive thread for the explanation is a **pillbox cavity with a passing proton beam**.

The guide will go into detailed step-by-step on how to write the simulation script and visualize or access the computed data.

```{contents}
:depth: 3
```

## ⏩ Quick start

This is the pillbox example from the README. Run it in a writable directory with Wakis 0.9.0 installed. It generates `cavity.stl` and saves field snapshots and wake results in `quickstart/`.

```python
import matplotlib.pyplot as plt
import pyvista as pv

import wakis

# Generate the vacuum beam pipe and chamber.
axis = (0, 0, 1)
pipe = pv.Cylinder(direction=axis, radius=0.10, height=0.90, resolution=48)
chamber = pv.Cylinder(direction=axis, radius=0.20, height=0.40, resolution=48)
cavity = pipe.triangulate().clean() | chamber.triangulate().clean()
cavity.clean(tolerance=1e-7).save("cavity.stl")

grid = wakis.GridFIT3D(
    -0.25, 0.25,  # x bounds [m]
    -0.25, 0.25,  # y bounds [m]
    -0.40, 0.40,  # z bounds [m]
    Nx=33, Ny=33, Nz=51,
    stl_solids={"cavity": "cavity.stl"},
    stl_materials={"cavity": "vacuum"},
)
wake = wakis.WakeSolver(q=1e-9, sigmaz=0.1, results_folder="quickstart/")

# Surround the vacuum cavity with lossy material and use PEC outer faces.
walls = ["pec"] * 3
solver = wakis.SolverFIT3D(
    grid, wake, bc_low=walls, bc_high=walls,
    bg=[30.0, 1.0, 30.0],  # Relative permittivity, relative permeability, conductivity [S/m]
)
solver.wakesolve(wakelength=0.5)

plt.figure("Longitudinal wake potential")
plt.plot(wake.s, wake.WP)
plt.xlabel("Distance behind the bunch [m]")
plt.ylabel("Wake potential [V/pC]")

plt.figure("Longitudinal impedance magnitude")
plt.plot(wake.f, abs(wake.Z))
plt.xlabel("Frequency [Hz]")
plt.ylabel("Impedance magnitude [Ω]")
plt.show()
```

## 🪜 Simulation step-by-step
### Import modules

The first part of a python script always includes importing external sources of code e.g., `packages` or `modules`. In `wakis`, we use:

* `numpy`: Used for numerical operations, especially for matrix operations.
* `scipy.constants`: to import physical constants easily like vacuum permittivity `eps_0` or the speed of light `c`
* `matplotlib`: Used for 1d and 2d plotting and visualization.
* `h5py`: To store data in the memory-efficient format HDF5
* `tqdm`: This package is used for displaying progress bars in loops.
* `pyvista`: For handling and visualizing 3D CAD geometries and vtk-based 3D plotting.

Optionally, one can use `pathlib` to work with file paths. The first part of a simulation script could look similar to:

```python
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from scipy.constants import c as c_light
from tqdm import tqdm
```

Next step is to import the `wakis` classes that will allow to run the electromagnetic simulations:

```python
from wakis import GridFIT3D, SolverFIT3D, WakeSolver
from wakis.sources import Beam
```

### Simulation domain, geometry and materials setup

`wakis` is a numerical electromagnetic solver that uses the Finite Integration Technique. The grid used is a structured grid composed by rectangular cells. The simulation domain is a rectangular box that will be broken into cells where the electromagnetic fields will be computed. Notice that all the input parameters for Wakis must be in SI Base Units.

#### Grid resolution

The pillbox example uses the same grid as the README quick start. Set the number of stored nodes in each direction:

```python
Nx, Ny, Nz = 33, 33, 51
```

A finer grid increases memory use and typically requires a smaller timestep.

### `STL` geometry importing

```{note}
**Added in v0.9.0:** component-wise material masks at the staggered E and H locations.
```

Choose a **meshing method**:

- `"auto"` (default) uses `"voxelize_rectilinear"` for uniform grids and `"legacy"` for nonuniform grids.
- `"voxelize_rectilinear"` requires uniform spacing along each axis.
- `"legacy"` uses PyVista's signed-distance classifier on uniform or
  nonuniform grids. Use closed STL surfaces with outward-facing triangle
  winding. Samples exactly on the surface are included.

```{warning}
**Removed in v0.9.0.** The `"implicit_distance"` and `"interior_points"` meshing
methods now raise `NotImplementedError` with a migration message.
Use `stl_method="auto"` and omit the `stl_tol` argument.
```

Both methods produce two boolean `Field` objects per solid:

| Mask                     | Material coefficients                 | Coordinates                          |
| ------------------------ | ------------------------------------- | ------------------------------------ |
| `grid.primal_masks[key]` | Inverse permittivity and conductivity | `grid.primal_coords` (E/J locations) |
| `grid.dual_masks[key]`   | Inverse permeability                  | `grid.dual_coords` (H locations)     |

Each Field stores `3 * Nx * Ny * Nz` values, one block per component. Both masks come from a **shared 2× sampling lattice**, reused for all solids. Masks include vacuum solids and are preserved by grid HDF5 save/load.

**Material assignment:** later solids take precedence in overlaps; other samples retain the background material. Piecewise constant scalar permeability is supported.

**TF/SF only:** only longitudinal (z-directed) PEC edges are completed, using an existing three-edge PEC path around an adjacent grid face. This cannot join separate sampled conductors; transverse coefficients and stored masks remain unchanged. The longitudinal staircase wall can still extend locally, including across a slot in a connected conductor. Direct-source simulations retain the sampled coefficients. Check curved walls and narrow gaps under mesh refinement.

**Thin material features:** grid construction prints one `[!]` diagnostic per solid, reporting the
number of edges whose midpoint is inside a solid while both endpoint nodes are
outside. These under-resolved features can misrepresent the material response;
PEC sheets may leave tangential electric fields unconstrained and appear
transparent to direct sources. Refine the mesh to resolve their thickness. The diagnostic uses the existing sampling lattice;
it does not alter the masks and is printed when `verbose > 0`. Features
missed by all samples cannot be detected by this check.

With uniform axes and `stl_method="auto"` or `"voxelize_rectilinear"`, pass `subpixel_smoothing=True` to `GridFIT3D` to classify non-vacuum STL samples by sub-cell occupancy. Use a positive even `subpixel_smoothing_factor` (default `4`) and a `subpixel_smoothing_threshold` in $[0,1)$ (default `0.3`). Setting the threshold to `None` uses $1/\mathrm{factor}^3$. See the {ref}`Boolean subpixel smoothing <boolean-subpixel-smoothing>` in the Physics Guide for how the staggered samples are classified.

Smoothing produces a boolean mask that can **preserve continuity along thin features**, such as PEC bellows walls, by recovering edges that point sampling misses.

```{warning}
**Under development in v0.9.0.** Fractional edge and face treatment is temporarily unavailable. With smoothing enabled, `subpixel_smoothing_bool=False` raises `NotImplementedError`.
```

```{warning}
**Temporarily unavailable in v0.9.0.** The surface impedance boundary condition (SIBC) is in development.
Passing `use_sibc=True` raises `NotImplementedError`.
```

**Current limits:**

- Scalar `grid.grid[key]` labels are no longer generated. Plot masks with `grid.plot_stl_mask()` / `grid.plot_stl_mask_slice()`, or inspect their Fields directly.
- Recreate grids saved without staggered masks before using STL material allocation.

In beam-coupling impedance simulations one is usually interested in the geometric impedance, together with the impedance coming from material properties. In `wakis`, the geometry to simulate (sometimes referred as Embedded boundaries) can be imported from a `.stl` file containing a CAD model, and the units should be meters [m].

```python
# Run from the root of a cloned Wakis repository.
data_dir = Path('notebooks/data')
stl_cavity = data_dir / '001_vacuum_cavity.stl'
stl_shell = data_dir / '001_lossymetal_shell.stl'
stl_solids = {'cavity': str(stl_cavity), 'shell': str(stl_shell)}

# Optional: plot the geometry imported using PyVista
geometry = pv.read(stl_shell) + pv.read(stl_cavity)
geometry.plot() # add pyvista **kwargs to make a fancier plot
```
![geometry plot example using a few pyvista **kwargs](img/geometry_plot.png)

Some [example `.stl` files](https://github.com/ImpedanCEI/wakis/tree/main/notebooks/data) are available in the GitHub repository for the `notebooks/` and `examples` folders. However, `PyVista` allows to generate importable geometry really easy through Constructive Solid Geometry (CSG). CSG is a modeling technique where complex geometries are built by combining simple primitives (like cubes, spheres, cylinders, cones) using Boolean operations: Union (+) combines two solids, Intersection (*) keeps only the overlapping volume or Difference (−): subtracts one solid from another.

An example on how to generate a pillbox cavity using CSG is shown bellow:

```python
pipe = pv.Cylinder(direction=(0, 0, 1), radius=0.10, height=0.90, resolution=48)
chamber = pv.Cylinder(direction=(0, 0, 1), radius=0.20, height=0.40, resolution=48)
cavity = pipe.triangulate().clean() | chamber.triangulate().clean()
cavity.clean(tolerance=1e-7).save("cavity.stl")

stl_solids = {"cavity": "cavity.stl"}
```

```{seealso}
Check [PyVista's documentation](https://docs.pyvista.org/version/stable/user-guide/simple.html#plotting) for more advanced 3d plotting
```

Imported `.stl` files can also be transformed with the `stl_scale`, `stl_rotate`, and `stl_translate` arguments to `GridFIT3D`. Each accepts a value applied to all solids or a dictionary keyed by solid name. When transforming solids, choose domain bounds that enclose the transformed geometry.

### Associating a material to each solid
Each `stl` solid can be associated with a material by indicating `[eps, mu, conductivity]`. In `materials.py`, the most used materials are available in the material library. The user can specify a value for the relative permittivity $\varepsilon$, the relative permeability $\mu$ and the value for the conductivity $\sigma$ in [S/m] or use the material name from the library:

```python
# Indicate relative permittivity, relative permeability and conductivity [S/m]
stl_materials = {"cavity": [30, 1.0, 30]} # [eps_r, mu_r, conductivity in S/m]
stl_materials = {"cavity": "vacuum"} # or the material name from the library
```

For the imported two-solid example, add a material entry for `shell`.

### Defining the `grid` object
The pillbox example uses explicit domain bounds in metres. The pipe caps lie outside the domain:

``` python
# Domain bounds from solids
geometry = pv.read(stl_shell) + pv.read(stl_cavity)
xmin, xmax, ymin, ymax, zmin, zmax = geometry.bounds

# Or explicit bounds
xmin, xmax = -0.25, 0.25
ymin, ymax = -0.25, 0.25
zmin, zmax = -0.40, 0.40
```

Finally, we can build our simulation grid using `GridFIT3D` class including all the information above:

```python
# initialize grid object
grid = GridFIT3D(xmin, xmax, ymin, ymax, zmin, zmax,
                Nx, Ny, Nz,
                stl_solids=stl_solids,
                stl_materials=stl_materials,
                )
```

`Nx`, `Ny`, and `Nz` count stored primal nodes, including the high boundary
node. There are `Nx - 1`, `Ny - 1`, and `Nz - 1` physical intervals.
The same convention applies to refined grids and grids restored with
`GridFIT3D(load_from_h5=...)`.

`grid.save_to_h5("grid.h5")` saves the primal nodes and any STL cell masks in the current stencil layout. Loading rebuilds the dual coordinates and FIT metrics from those nodes; the file does not store separate metric arrays.

Optionally, the `grid` of the simulation can be inspected interactively in 3D (thanks to PyVista):

```python
grid.inspect(
    add_stl=['cavity'],
    stl_opacity=0.5,
)
```

 ![Gif showing how the grid.inspect() method works](img/grid_inspect.gif)

The grid coordinates and cell sizes are available as attributes. For example, `grid.dx` contains the cell widths in $x$, and the total physical cell count is `(Nx - 1) * (Ny - 1) * (Nz - 1)`.

```{tip}
Thanks to a fully exposed python API, all (relevant) class attributes can be checked by typing the class instance (e.g., `grid` or `solver`) followed a dot `.` and the name of the attribute.

When running on `ipython` all attributes and functions() can be viewed by typing the name of the class instance + `.` and then pressing `TAB`. Similarly, when writing code on a IDE (e.g., Visual Studio), a list with all the attributes and functions will be shown when typing e.g., `solver.`.
```

### Staircase or conformal geometry

By default, every cell is assigned to one material (`geometry_mode="staircase"`), so curved and slanted walls become steps. With `geometry_mode="conformal"`, the STL surfaces are intersected exactly with the grid, and the solver uses the cut edge lengths, face areas and effective materials (see section *Conformal geometry (cut cells)* of the [Physics guide](physicsguide.md) for the method):

```python
grid = GridFIT3D(xmin, xmax, ymin, ymax, zmin, zmax,
                Nx, Ny, Nz,
                stl_solids=stl_solids,
                stl_materials=stl_materials,
                geometry_mode='conformal',
                background_material='pec',  # background; the solver takes it from the grid
                )
```

- Solids and background with a PEC material (`'pec'`, i.e. `eps_r = inf`) are PEC walls that cut the mesh; all other materials are normal materials with effective values at their interfaces. `background_material` sets the background material on the grid (a material key or `[eps_r, mu_r, sigma]`, default vacuum); `SolverTD` takes it from there and needs no `bg`. A different `bg` given to the solver raises an error, since the cuts depend on the background.
- Very small cut cells at PEC walls lower the stable timestep. The default stabilization, `conformal_options={'stabilization': 'area_floor'}`, limits this (see *Simulation timestep*); `{'stabilization': None}` keeps the exact cut areas. `'area_floor'` (default 0.1) and `'min_edge_fraction'` (default: the floor) tune it.
- Layers thinner than a cell enter the cut edge lengths and the averaged materials along the edges, but the face areas use at most one interface per edge. Such structures and inconsistent STL crossings (e.g. open surfaces) are reported when the grid is built (with `verbose`, the default); `solver.plot_mesh_materials()` shows where they are (see *Checking the geometry on the mesh*).
- Conducting sheets thinner than a cell (e.g. bellows convolutions or RF fingers, as PEC or as a normal material with `sigma > 0`) are closed on the node plane nearest to them with their material, like a staircase wall. Thin dielectric sheets (`sigma = 0`) are not filled; only their component normal to the sheet is averaged. Slots narrower than a cell (e.g. between RF fingers) are not resolved: depending on the grid they stay open as a cell-sized hole or are closed; refine the mesh if their coupling matters. The solver reports the number of closed edges with `verbose`. A thin wall of the background between two parts of one solid (e.g. a PEC background between the folds of a vacuum bellows) is filled the same way; a gap of background material thinner than a cell between two *different* solids, e.g. a wall shared by two separately exported STL solids, is closed and reported. Define a thin gap or conductor that matters as an STL solid of its own. Objects thinner than a cell in at least two directions that lie between the grid lines (thin wires, small particles) are not detected: refine the mesh around them, e.g. with `use_mesh_refinement=True` or `snap_points`.
- `conformal_options={'method': ...}` selects how the intersections are computed; the default `'raytracing'` intersects the grid lines exactly with the STL triangles. `'tol'` (default `1e-3`, a fraction of an edge) merges crossings closer than it, e.g. on shared triangle edges.
- The validated options and the cut data are kept in `grid.conformal` (`None` for staircase grids) and are saved and loaded with the grid (`save_to_h5`, `load_from_h5`).
- Surface impedance walls (SIBC) are not supported yet: lossy metals are normal materials.

The notebook `004_Conformal-geometry.ipynb` walks through a complete example and compares it with the staircase geometry.

### Setting up the electromagnetic solver

Once the simulation domain has been defined through the geometry and the grid, the electromagnetic (EM) solver can be created. The solver implemented in `wakis` uses the Finite Integration Technique (FIT) [^1]. The recipe on how to instantiate the `SolverFIT3D` class is given below:

```python
bc_low = ['pec', 'pec', 'pec']
bc_high = ['pec', 'pec', 'pec']
solver = SolverFIT3D(
    grid=grid,
    cfln=0.5,
    bc_low=bc_low,
    bc_high=bc_high,
    bg=[30.0, 1.0, 30.0],  # Relative permittivity, relative permeability, conductivity [S/m]
)

```

The solver applies STL materials automatically when the grid contains STL solids. Pass `use_stl=False` to skip STL material assignment. The pillbox example uses vacuum inside the STL and a lossy background outside it.

#### Simulation timestep
The solver calculates `solver.dt` from the smallest cell width in each direction and the CFL number. Conductivity can impose a smaller timestep. To specify a timestep explicitly, pass `dt=...` when constructing `SolverFIT3D`.

On conformal grids with PEC cut cells, `cfln` is replaced by $\min(\mathrm{cfln}, \sqrt{a_\text{min}})$ (`solver.dt_factor` $=\sqrt{a_\text{min}}$), with $a_\text{min}$ the smallest area fraction of the cut faces, which keeps the time step stable (see section *Conformal geometry (cut cells)* of the [Physics guide](physicsguide.md)). With the default area floor, $a_\text{min}$ is at least the floor (default 0.1, so `dt_factor` $\ge 0.32$); with `conformal_options={'stabilization': None}`, tiny cut faces can make the time step very small. The factor is conservative: `stable_timestep(solver)` from `wakis.conformal.stabilization` computes the exact limit, and a larger stable time step can be passed with `SolverTD(dt=...)`.

### Boundary conditions
The required parameters `bc_low` and `bc_high` allow to choose the 6 boundary conditions for our simulation box. For the lower-end boundaries bc_low = [x-, y-, z-] and for the high-end boundaries bc_high = [x+, y+, z+] is used. The supported values to give for -/+ boundaries are:

* `pec` stands for Perfect Electric Conductor: it is a Dirichlet boundary conditions that forces the tangent electric $E$ field at the boundary to be 0.
* `pmc` stands for Perfect Magnetic Conductor: similarly to pec, it is a Dirichlet boundary conditions that forces the tangent magnetic $H$ field at the boundary to be 0.
* `periodic`: The field values of the high-end boundary are passed to the lower-end boundary, simulating a periodic structure where the fields re-enter the simulation domain.
* `abc`: First-order Mur absorbing boundary condition (ABC)[^2], suited to waves approaching the boundary near normal incidence.
* `pml`: Graded conductive absorbing layer. Its reflection depends on layer thickness and the conductivity profile; see the [physics guide](physicsguide.md).
* `cpml`: Convolutional perfectly matched layer, the preferred absorbing boundary for broadband and oblique waves [^3].

An example of the boundary conditions that are typically used for the pillbox cavity example are:

```python
# To absorb waves at both longitudinal ends instead of using PEC:
bc_low = ['pec', 'pec', 'cpml']
bc_high = ['pec', 'pec', 'cpml']
# Pass these lists when constructing SolverFIT3D.
```
For CPML, `n_pml` counts physical cells. Electric and magnetic absorption
profiles follow their staggered node and edge-midpoint positions, including
on nonuniform grids; terminal storage is excluded from magnetic corrections.

### Accessing `solver`'s fields, matrices and simulation parameters
Similarly to `grid`, the solver exposes its fields and parameters as attributes. Inspect the calculated timestep with:

```python
print(solver.dt)  # [s]
```

#### Electromagnetic fields `E`, `J`, `H`
Once the solver has been instantiated, the electromagnetic fields electric $E$, magnetic $H$ and current $J$ can be accessed and modified to e.g., add initial conditions to the simulation. The fields are 3D vectorial matrices of sizes [Nx, Ny, Nz]x3. The times 3 comes from their vectorial nature, since there are values for each simulation cell in $x$, $y$, and $z$ direction. Below an example on how to access the electric field component $E_z$ to add an initial condition to the field:

```python
# modify the lower left bottom corner (cell [0,0,0]) of the simulation domain.
solver.E[0,0,0,'z'] = c_light

# modify the x component of H for a XY plane at a particular z
iz = Nz//3
solver.H[:, :, iz, 'x'] = np.ones((Nx, Ny))

# access the y component of J along z at a particular x, y
ix, iy = Nx//2, Ny//2
solver.J[ix, iy, :,'y']

# get the absolute value of the electric field
E_abs = solver.E.get_abs() #size [Nx-1, Ny-1, Nz-1], at the cell centres
```

The three components stored at index `(i, j, k)` of the staggered FIT grid sit at different points. Fields that carry coordinates (the solver attaches them to `E`, `H`, `J` and the material fields) are therefore averaged to the physical cell centres `(grid.tx[1:-1], grid.ty[1:-1], grid.tz[1:-1])` before the norm is taken; terminal ghost storage is excluded. A `Field` created without coordinates keeps the index-wise norm, of size `[Nx, Ny, Nz]`. Indexing with `'abs'` (e.g. `solver.E[ix, iy, :, 'abs']`) still uses the storage layout.

The `inspect()` and `inspect3D()` methods allow quick visualization of field values:
``` python
solver.E.inspect(plane='YZ',            # 2d plane, cut at the domain center
                 cmap='bwr',            # colormap
                 dpi=100,               # plot DPI value (pixel resolution)
                 # also, the plane can be specified as a 2D slice in x,y,z
                 # e.g., for the YZ plane at x = Nx//2
                 x=Nx//2,
                 y=slice(0,Ny),
                 z=slice(0,Nz)
                )

```

#### Material tensors `ieps`, `imu`, `sigma`

The same applies for the material tensors for permittivity $\varepsilon$, permeability $\mu$, and conductivity $\sigma$. For computational cost reasons, the values saved in memory correspond to $\varepsilon^{-1}$ and $\mu^{-1}$.  To access a specific value or a slice of values (and modify them if desired):

```python
# permittivity(^-1) tensor in x direction
solver.ieps[:, :, :, 'x']

# permeability(^-1) tensor in y direction
solver.imu[:, :, :, 'y']

# Check the conductivity along one component:
print(np.max(solver.sigma[:, :, :, 'z']))
```

Since `wakis` supports anisotropy, each material tensor stores $x$, $y$, and $z$ components on the 3D grid. Use `solver.sigma.inspect()` to view a slice. Set material properties through `stl_materials` or `bg` when constructing the solver.


```{tip}
Material tensors and electromagnetic fields are `Field` objects. Use their `inspect()` method to check a 2D slice before running the simulation.
```

### Field coordinates and inspection

```{note}
**Added in v0.9.0:** physical sample coordinates and coordinate-aware Field inspection.
```

The **primal grid** uses `grid.x`, `grid.y`, `grid.z`; the **dual (tilde) grid** uses `grid.tx`, `grid.ty`, `grid.tz`. Dual arrays include the domain endpoints, so field coordinates use their interior entries (`[1:-1]`).

The grid provides component-specific axes in metres:

- **`grid.primal_coords`:** E, J, inverse permittivity, conductivity, and primal masks.
- **`grid.dual_coords`:** H, inverse permeability, and dual masks.

Each dictionary maps `"x"`, `"y"`, or `"z"` to an `(x, y, z)` tuple of one-dimensional arrays. Axes are shared by reference and rebuilt on HDF5 load. Interior dual axes omit inactive terminal storage planes. Solver fields, including TF/SF fields, receive the matching coordinates automatically; arithmetic preserves the left operand's metadata.

For a standalone Field, pass `coordinates=grid.primal_coords` or `coordinates=grid.dual_coords`.

**`inspect()` and `inspect3D()`** use physical coordinates when available and hide inactive terminal storage. Without coordinates, they use indices or the supplied grid geometry.

- **2D orientation:** the first letter of `plane` is horizontal and the second is vertical. For example, `"XY"` and `"YX"` give different orientations. Physical `position` selects the nearest sample in Matplotlib.
- **3D components:** use an individual component or `field="all"` for separate panels. Pass `clim=(low, high)` to fix the colour scale. PyVista clipping uses physical positions when coordinates or grid geometry are available.
- **STL overlays:** pass `grid` to PyVista. `inspect()` draws slice outlines; `inspect3D()` draws surfaces in `grid.stl_colors` with silhouettes. Set `stl_opacity` (default `0.2`) for surface transparency.
- **Matplotlib:** supports nonuniform 2D coordinates and 3D voxels, without STL overlays. Use PyVista for large 3D meshes.

In scripts, `solver.plot3D()` and `solver.plot3DonSTL()` open an interactive window and wait for you to close it. Pass `off_screen=True` to save a PNG instead.

**STL mask plots** select one component and either grid:

```python
# Occupied voxels with the matching STL overlay and a clipping box.
grid.plot_stl_mask("cavity", component="x", grid_type="primal", add_stl=True)

# A flat 2D mask plane with a physical-position slider and STL outline.
grid.plot_stl_mask_slice("cavity", component="z", grid_type="dual", plane="XZ")
```

Both default to `component="x"` and `grid_type="primal"`. The 3D plot starts with all occupied voxels visible; resize or move its axis-aligned box to retain voxels whose centres are inside. Display voxels surround the component samples and end at the domain boundaries. **Use the slice plot for large grids:** it builds only one 2D plane; the 3D plot extracts all occupied voxels. Neither changes the stored masks or `grid.grid` data.

The old `plot_stl_mask(clip_plane=...)` option raises `NotImplementedError`.
Remove that argument to use interactive box clipping, or use
`plot_stl_mask_slice()` for a 2D view.

With `field="abs"`, both `inspect()` and `inspect3D()` use `get_abs()` to compute the magnitude at physical cell centres when the field has coordinates. For fields without coordinates, they use the index-wise norm.

### Checking the geometry on the mesh

`solver.plot_mesh_materials()` shows one grid plane with the mesh, the effective material of every face and the exact STL cross-section (black lines), so you can check how the mesh represents the geometry. It works for `geometry_mode="staircase"` and `"conformal"` grids.

The material of a FIT DOF belongs to the face its edge pierces, so the view depends on the grid:

- `grid_type="primal"`: primal faces coloured by $\mu_r$. In conformal mode, faces cut by a PEC wall are coloured only in their part inside the normal material (the PEC part is grey), and cut edges are drawn only up to the wall.
- `grid_type="dual"`: dual faces coloured by $\varepsilon_r$ or $\sigma$ (`quantity="eps"` or `"sigma"`). Faces whose electric edge lies in PEC are grey.

The plane normal selects the tensor component (an $x$-normal plane shows the $x$-components). Red marks show the conformal stabilization: faces raised by the area floor and eliminated edges. In conformal mode, markers locate the edges counted in the geometry diagnostics: orange circles for structure thinner than the mesh (`thin feature`), magenta crosses where the STL crossings disagree with the point classification (`inconsistent`, e.g. an open STL surface), blue squares where a background gap between two solids was closed (`closed gap`). The legend gives their number in the plane; `show_diagnostics=False` hides them.

```python
# static view of the dual z-plane with index 10
fig, ax = solver.plot_mesh_materials(grid_type="dual", normal="z", index=10, quantity="eps")

# interactive: buttons for the material (mu: primal grid, eps/sigma: dual
# grid) and the normal, slider for the plane (redraws when released)
# (in Jupyter, enable an interactive backend first: %matplotlib widget)
fig, ax = solver.plot_mesh_materials(grid_type="primal", interactive=True)
```

### Running a simulation

With an initial field or a source, advance the simulation one timestep at a time with `solver.one_step()`:
```python
for step in tqdm(range(100)):
    solver.one_step()
```

The `emsolve()` routine runs the loop and can optionally save fields to HDF5 or plot them:

```python
source = Beam(sigmaz=0.02)
solver.emsolve(Nt=100, source=source, save=False, plot=False)
```

To save fields, pass `save=True`, `fields=['E']`, `components=['z']`, and `save_every=10`. The optional `subdomain` argument selects an $x$, $y$, $z$ slice.

```{tip}
All the functions inside `wakis` are documented with `docstrings` explaining each input parameter. To access it (after instantiating the class) simply type a question mark at the end, e.g.:
`solver.emsolve?` or `solver.plot3D?`
```

### Adding other time-dependent sources

In most time-domain simulations, when the field is not excited by initial conditions, a time-dependent source is used that to update the field values at a particular region in the simulation domain. In `wakis`, several time-dependent sources are available inside `sources.py`. They can be passed to the `solver` object in order for them to be added to the time-stepping routine.

Sources in `wakis` can be:
* Point sources: only modifying the field or field component at one specific location $(x_s, y_s, z_s)$
* Line sources: modifying the field over a line $(x_s, y_s, \forall z)$
* Plane or port sources: modifying the field on a 2d plane e.g., $z=z_s \forall x,y$
* Volume sources: modify the field in a 3d subdomain: e.g., $z=slice(0, Nz-30) \forall x,y$.

The sources can modify components of the $E$ and $H$ fields or the current $J$. Each source updates the solver once per timestep.

All waveform sources use hard injection by default, assigning their evaluated values to the selected components. Pass `injection="soft"` to add the values to the existing fields instead. The `Beam` source uses its own moving-current and TF/SF injection path:

- **Injection planes:** use straight vacuum pipe cross-sections at both ends when using CPML.
- **Injection cutoff:** incident fields remain active until the bunch centre passes the exit plane by **8σ**, reducing offsets from truncating the Gaussian tail.

To add a time-dependent source, one can simply setup a time-loop and run the routine `solver.one_step()` after the source has been applied (see [Running a simulation](#running-a-simulation) section). However, a more optimized way is to pass a `source` to the EM solver. The `source` objects available inside `sources.py` are:
* `Beam`: a line source for $J_z$ that adds a Gaussian current traversing the domain from z- to z+. Its longitudinal size $\sigma_z$, total charge $q$, and transverse position are constructor arguments.
* `PlaneWave`: a port source that excites a sinusoidal TM plane wave at angle `theta` from +$z$ towards +$x$ by modifying $E_x$, $E_z$, and $H_y$ in an $xy$ plane. The default `theta=0` gives propagation along +$z$.
* `WavePacket`: a port source for a TM Gaussian wave packet travelling in the $x$-$z$ plane, with configurable angle from +$z$, frequency or wavelength, longitudinal size, transverse size, and speed.
* `Dipole`: Updates the user-defined field and component every timestep to introduce a dipole-like sinusoidal excitation
* `Pulse`: Injects an electromagnetic pulse at the given source point (xs, ys, zs), with the selected shape {"Harris", "Gaussian", "Rectangular"}, length, and amplitude

Custom sources provide an `update(solver, t)` method. For example:
```python
class CustomSource:
    def __init__(self, frequency):
        self.frequency = frequency

    def update(self, solver, t):
        solver.J[solver.Nx // 2, solver.Ny // 2, :, 'z'] = np.sin(
            2 * np.pi * self.frequency * t
        )

solver.emsolve(Nt=100, source=CustomSource(frequency=1e9))
```

Combining `wakis` sources, geometry capabilities and material tensors, many different physical phenomena can be simulated with `wakis`: laser pulses, interaction with plasma, waveguides... For particle accelerators, the `Beam` class was created but the profile and trajectory can be easily modified to simulate advanced impedance effects.


## 🕹️ Using `wakis` as a Wakefield solver for beam-coupling impedance

### A few words about beam-coupling impedance and wakefields

The determination of electromagnetic wakefields and their impact on accelerator performance is a significant issue in current accelerator components. These wakefields, which are generated within the accelerator vacuum chamber as a result of the interaction between the structure and a passing beam, can have significant effects on the machine.

These effects can be characterized through the beam coupling impedance in the frequency domain, and wake potential in the time domain. Accurate evaluation of these properties is essential for predicting dissipated power and maintaining beam stability. `wakis` project was conceived at CERN, in the ABP-CEI group, to provide the accelerator community with a python based, open-source tool able to compute the beam-coupling impedance for present and future accelerator components.

### Setting up the wake solver

`wakis` can compute wake potential and impedance for both longitudinal and transverse planes for general 3D structures. The wake computation is performed right after the electromagnetic simulation, and the dedicated routines are encapsulated in the class `WakeSolver`, inside `wakeSolver.py`. The recipe on how to instantiate the `WakeSolver`class is:

```python
wake = WakeSolver(
    q=1e-9,              # total beam charge [C]
    sigmaz=0.1,          # RMS bunch length [m]
    beta=1.0,
    xsource=0.0,         # beam source displacement
    ysource=0.0,
    xtest=0.0,           # test particle / integration displacement
    ytest=0.0,
    save=True,
    results_folder='quickstart/',
)
```

As can be deduced from the instantiation, the `wake` object contains the information of the beam source. When `wake` is passed to the `solver` object, a `Beam` source will be automatically added using `wake` attributes.

* The RMS bunch length `sigmaz` sets the default upper frequency for the impedance calculation, $f_{\max}=\beta c/(3\sigma_z)$. With `sigmaz=0.1` m and `beta=1`, this is about 1 GHz. Set `fmax` in `WakeSolver` to override the default.

* Wakis places the beam and test paths on the nearest primal grid nodes in $x$ and $y$. **Dipolar impedance** can be obtained by moving the beam off-axis with `xsource` and `ysource`. **Quadrupolar impedance** can be computed by displacing the test path `xtest`, `ytest`.

* Use `skip_cells` to trim the wake integration near the domain ends. For example, `skip_cells=10` excludes ten cells from each end while keeping the same beam flight-time reference. `wakesolve()` also accepts the older `add_space` argument.

### Running a wakefield simulation
A wakefield simulation can be run using `solver.wakesolve()`. It advances the electromagnetic fields until the requested `wakelength` is reached, saves the longitudinal electric field to the wake solver's `Ez_file`, and computes wake potentials and impedances. Reset the fields if reusing the solver from the preceding examples:

```python
# Plotting parameters
plot_kwargs = solver.get_plotting_kwargs("plot2D")
plot_kwargs.update(add_patch="cavity", title="quickstart/Ez")

# Run the wakefield simulations with plots
solver.reset_fields()
solver.wakesolve(
    wakelength=0.5,  # Simulated wake length [m]
    wake=wake,
    plot=True,
    plot_every=25,
    plot_func=solver.plot2D,
    **plot_kwargs,
)
```

#### Suppressing the short-bunch numerical self-wake

TF/SF automatically corrects the short-bunch numerical self-wake for a $\beta=1$ bunch traveling along $z$ at fixed `xsource` and `ysource`, including off-axis paths. The scattered wake and impedance still depend on mesh resolution. See {ref}`Short-bunch self-wake suppression <short-bunch-self-wake-suppression>` for the field update corrections.

### Recomputing some magnitudes
Once the simulation is finished and the data is safely stored in the HDF5 file, any result of wake potential and/or impedance can be re-computed and optimized. For instance, the longitudinal or transverse impedance can be recomputed using a higher number of samples or a different maximum frequency:

```python
# re-calculate longitudinal impedance from the wake.WP result
wake.calc_long_Z(samples=10001, fmax=2e9)
plt.plot(wake.f, np.real(wake.Z)) #plot real part
plt.plot(wake.f, np.imag(wake.Z)) #plot imaginary part
plt.plot(wake.f, np.abs(wake.Z))  #plot absolute

# re-calculate transverse impedance from the wake.WPx and WPy result
wake.calc_trans_Z(samples=10001, fmax=2e9)
plt.plot(wake.fx, np.abs(wake.Zx)) #plot absolute of Zx
plt.plot(wake.fy, np.abs(wake.Zy)) #plot absolute of Zy
```

* **Reading saved fields.** with `WakeSolverread_Ez()`. The HDF5 datasets `z` and `dz` store the longitudinal edge midpoints and lengths. `Ez` snapshots are recorded at $t=n\Delta t$, and optional `Jz` snapshots at $t=(n+\tfrac12)\Delta t$. `WakeSolver.zf` contains the saved sample positions. If a field monitor covered only part of the domain, set `WakeSolver.z` to the full-domain coordinates before recomputing the wake so Wakis can use the correct beam flight time.

## 📈 Extrapolate a partially decayed wake with IDDEFIX

Fit a broadband resonator model to a simulated impedance with [IDDEFIX](https://github.com/ImpedanCEI/IDDEFIX). Install IDDEFIX 0.4.0 or newer, or install Wakis with the `all` extra.

```{note}
**Deprecated in Wakis v0.9.0.** The `WakeSolver` methods `get_SmartBounds()`, `get_DEmodel_fitting()`, and the three `get_extrapolated_*` methods remain callable. Use IDDEFIX directly for new fits. When maintaining an existing wrapper call, specify `fres_bounds` in multiples of the estimated resonance half-width.
```

This example fits the longitudinal impedance from a saved `wakesolve()` run with `compute_plane="both"` and a relativistic bunch ($\beta=1$). Replace `sigmaz` and `wake_length` with the RMS bunch length and simulated wake length from your run.

```python
import numpy as np
from scipy.constants import c

import iddefix
import wakis

saved_wake = wakis.WakeSolver(sigmaz=0.1, save=False)
saved_wake.load_results("results_wl30/")

model = iddefix.EvolutionaryAlgorithm(
    saved_wake.f,
    saved_wake.Z,
    plane="longitudinal",
    wake_length=30.0,  # simulated wake length [m]
    sigma=saved_wake.sigmaz / c,
)
model.estimate_bounds(show_inspect=False)
model.run_differential_evolution()
model.run_minimization_algorithm()
```

Pass the simulation length to `get_impedance()` to compare the fitted finite-length impedance with the simulated spectrum. Omit it to evaluate the fully decayed model. For the longitudinal Gaussian wake potential, multiply the IDDEFIX result by $-10^{-12}$ to use Wakis's sign convention and convert V/C to V/pC.

```python
impedance_finite = model.get_impedance(saved_wake.f, wake_length=30.0)
impedance_full = model.get_impedance(saved_wake.f)

s = np.linspace(saved_wake.s[0], 100.0, 10001)  # extrapolation distance [m]
wake_potential = -1e-12 * model.get_wake_potential(s / c)  #[V/pC]
```

See the [IDDEFIX user guide](https://iddefix.readthedocs.io/) for peak selection, optimizer settings, and fitting wake data directly.

## 🧮 Convert between wake functions and impedances

Use IDDEFIX for standalone transforms. A **wake function** is the response to a point charge. The **wake potential** `wake.WP` from `wakesolve()` is the response to a finite bunch, so recovering the impedance from it requires dividing out the bunch spectrum. The examples below use longitudinal data.

```{note}
**Deprecated in Wakis v0.9.0.** `WakeSolver.calc_wake_from_impedance()` and `WakeSolver.calc_impedance_from_wake()` remain callable. IDDEFIX uses its own transform normalization and sample grids. Review units, sign conventions, and the time or frequency grid when migrating.
```

* **Impedance to wake function**: `compute_ineffint()` uses [Neffint](https://github.com/ImpedanCEI/neffint) to evaluate a point-charge wake function in V/C on the requested time grid. Pass the complex impedance in ohms and its frequency grid in Hz. Use Neffint 1.2.0 or newer to include $t=0$. The wake is reconstructed from the available frequency band.

```python
import iddefix
import numpy as np
from scipy.constants import c

times, wake_function = iddefix.compute_ineffint(
    wake.f,
    wake.Z,
    times=np.linspace(0.0, 50e-9, 10000),  # [s]
    plane="longitudinal",
    adaptative=False,
)
```

* **Wake function to impedance**: Use `compute_fft()` with uniformly spaced time samples. Divide the wake function in V/C by $c$ because IDDEFIX's FFT includes a spatial step in its normalization.

```python
frequency, impedance = iddefix.compute_fft(times, wake_function / c)
```

* **Gaussian wake potential to impedance**: For a relativistic Gaussian bunch ($\beta=1$), `s / c` gives the time relative to the bunch centre, and `sigmaz / c` gives the RMS duration. Convert `wake.WP` from V/pC to V/C and reverse its sign to match the IDDEFIX convention. The time grid should cover the bunch on both sides of its centre. Limit the frequency band to where the bunch spectrum is appreciable, since deconvolution amplifies noise where that spectrum is small.

```python
frequency, impedance = iddefix.compute_deconvolution(
    wake.s / c,
    -wake.WP * 1e12 / c,
    sigma=wake.sigmaz / c,
)
```

To recompute impedance using the charge distribution stored by Wakis, see [Recomputing some magnitudes](#recomputing-some-magnitudes).

## 🌡️ Estimate beam-induced heating with BIHC

Use [BIHC](https://github.com/ImpedanCEI/BIHC) to estimate the power dissipated by a beam from Wakis's longitudinal impedance. Install `bihc` or use the Wakis `all` extra, then run this example with `wake` from the pillbox simulation above. The example uses BIHC's standard **LHC 25 ns filling scheme** with nine injections of four 72-bunch trains. The Gaussian bunches have the same RMS length as the relativistic bunch in Wakis. The estimate covers the frequency band of the supplied impedance.

```python
import bihc
from scipy.constants import c

impedance = bihc.Impedance(f=wake.f, Z=wake.Z)
beam = bihc.Beam(
    machine="LHC",
    fillingScheme=bihc.fillingschemes.fillingSchemeLHC_standard(ninj=9),
    Np=1e11,  # Protons per bunch
    bunchLength=4 * wake.sigmaz / c,  # BIHC uses four RMS durations [s]
    fmax=float(wake.f[-1]),
)
power, power_density = beam.getPloss(impedance)
print(f"Single-beam power loss: {power:.3g} W")
```

For [custom filling schemes](https://bihc.readthedocs.io/usersguide.html#user-defined-beam-filling-scheme) and [impedance shifts](https://bihc.readthedocs.io/usersguide.html#statistical-min-max-power-loss), see the BIHC User Guide. The [BIHC Physics Guide](https://bihc.readthedocs.io/physicsguide.html#single-beam-and-two-counter-rotating-beams-scenarios) covers counter-rotating beams.
