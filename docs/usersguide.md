# 🕹️ User's Guide

This section shows how to use `wakis` in a simulation script.

Since `wakis` has been developed for computing beam-coupling impedance for particle accelerator components, the example that will serve as a conductive thread for the explanation is a **pillbox cavity with a passing proton beam**.

The guide will go into detailed step-by-step on how to write the simulation script and visualize or access the computed data.

```{contents}
:depth: 3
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

#### Number of mesh cells

 In every `wakis` simulation example, the script starts specifying the number of mesh cells per direction the user wants to use:

```python
# ---------- Domain setup ---------
# Number of mesh cells
Nx = 50
Ny = 50
Nz = 100
```

```{note}
Note that the number of cells will heavily affect the simulation time (in particular, the timestep due to CFL condition), and also the memory requirements.
```

### `STL` geometry importing

```{note}
**Added in v0.9.0:** component-wise material masks at the staggered E and H locations.
```

Choose a **meshing method**:

- `"legacy"` (default): supports uniform and nonuniform grids; uses PyVista's `select_interior_points`.
- `"voxelize_rectilinear"`: requires a uniform grid.
- `"implicit_distance"` and `"interior_points"` have been removed and raise
  `NotImplementedError` with a migration message.

Both methods produce two boolean `Field` objects per solid:

| Mask | Material coefficients | Coordinates |
| --- | --- | --- |
| `grid.primal_masks[key]` | Inverse permittivity and conductivity | `grid.primal_coords` (E/J locations) |
| `grid.dual_masks[key]` | Inverse permeability | `grid.dual_coords` (H locations) |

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

**Current limits:**

- Subpixel smoothing and its `GridFIT3D` configuration options have been removed. Use binary staggered masks; interface averaging is not supported.
- `use_sibc=True` raises `NotImplementedError`. The old SIBC implementation has been removed.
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

Some [example `.stl` files](https://github.com/ImpedanCEI/wakis/tree/main/notebooks/data) are available in the GitHub repository for the `notebooks/` and `examples` folders. However, `PyVista` allows to generate importable geometry really easy through Constructive Solid Geometry (CSG). CSG is a modeling technique where complex geometries are built by combining simple primitives (like cubes, spheres, cylinders, cones) using Boolean operations: Union (+) combines two solids, Intersection (*) keeps only the overlapping volume or Difference (−): subtracts one solid from another. An example on how to generate a pillbox cavity using CSG is shown bellow:

```
import pyvista as pv

# create 2 cylinders oriented in the z-direction
pipe = pv.Cylinder(direction=(0,0,1.), radius=0.12, height=1)
cavity = pv.Cylinder(direction=(0,0,1.), radius=0.5, height=0.3)

# combine them and plot
surf = pipe + cavity
surf.plot()

# save
surf.save('geometry.stl', binary=False)
```


```{seealso}
Check [PyVista's documentation](https://docs.pyvista.org/version/stable/user-guide/simple.html#plotting) for more advanced 3d plotting
```

Imported `.stl` files can also be transformed with the `stl_scale`, `stl_rotate`, and `stl_translate` arguments to `GridFIT3D`. Each accepts a value applied to all solids or a dictionary keyed by solid name. When transforming solids, choose domain bounds that enclose the transformed geometry.

### Associating a material to each solid
Each `stl` solid can be associated with a material by indicating `[eps, mu, conductivity]`. In `materials.py`, the most used materials are available in the material library. The user can specify a value for the relative permittivity $\varepsilon$, the relative permeability $\mu$ and the value for the conductivity $\sigma$ in [S/m] or use the material name from the library:

```python
# Indicate relative permittivity, relative permeability and conductivity [S/m]
# [eps_r, mu_r, conductivity]
# or the material name from the library:
stl_materials = {'cavity': 'vacuum', 'shell': 'pec'}
```

### Defining the `grid` object
After this, the user needs to indicate the domain bounds to simulate, in [m]. They can be calculated from the imported geometry or just hardcoded with `float` values:

``` python
# Domain bounds
geometry = pv.read(stl_shell) + pv.read(stl_cavity)
xmin, xmax, ymin, ymax, zmin, zmax = geometry.bounds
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
    add_stl=['cavity', 'shell'],
    stl_opacity=0.5,
    stl_colors=['blue', 'red'],
)
```

 ![Gif showing how the grid.inspect() method works](img/grid_inspect.gif)

The grid coordinates and cell sizes are available as attributes. For example, `grid.dx` contains the cell widths in $x$, while `grid.Nx * grid.Ny * grid.Nz` gives the total cell count.

```{tip}
Thanks to a fully exposed python API, all (relevant) class attributes can be checked by typing the class instance (e.g., `grid` or `solver`) followed a dot `.` and the name of the attribute.

When running on `ipython` all attributes and functions() can be viewed by typing the name of the class instance + `.` and then pressing `TAB`. Similarly, when writing code on a IDE (e.g., Visual Studio), a list with all the attributes and functions will be shown when typing e.g., `solver.`.
```

#### Conformal geometry

By default, every cell is assigned to one material (`geometry_mode="staircase"`), so curved and slanted walls become steps. With `geometry_mode="conformal"`, the STL surfaces are intersected exactly with the grid, and the solver uses the cut edge lengths, face areas and effective materials (see the [physics guide](physicsguide.md) for the method):

```python
grid = GridFIT3D(xmin, xmax, ymin, ymax, zmin, zmax,
                Nx, Ny, Nz,
                stl_solids=stl_solids,
                stl_materials=stl_materials,
                geometry_mode='conformal',
                stl_material_types={'cavity': 'normal'},  # 'normal' or 'pec'
                bg_material_type='pec',  # type of the solver background `bg`
                conformal_stabilization='area_floor',
                )
```

- `stl_material_types` tells the grid which solids are PEC walls; solids with the `'pec'` material are detected automatically. `bg_material_type` must match the `bg` passed to `SolverFIT3D`; if it is omitted, the grid treats the background as a normal material, so set it to `'pec'` for a PEC background.
- Very small cut cells at PEC walls lower the stable timestep. `conformal_stabilization='area_floor'` limits this and is recommended whenever PEC walls cut through the cells.
- Layers thinner than a cell enter the cut edge lengths and the averaged materials along the edges, but the face areas use at most one interface per edge. Such structures and inconsistent STL crossings (e.g. open surfaces) are reported in a warning; `solver.plot_mesh_materials()` shows where they are.
- `conformal_method` selects how the intersections are computed; the default `'raytracing'` intersects the grid lines exactly with the STL triangles.
- SIBC is not yet supported in conformal mode.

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
    use_stl=True,
    bg='vacuum',
)

```

#### Simulation timestep
The solver calculates `solver.dt` from the smallest cell width in each direction and the CFL number. Conductivity can impose a smaller timestep. To specify a timestep explicitly, pass `dt=...` when constructing `SolverFIT3D`. With conformal cut cells this estimate is not guaranteed to be stable; `solver.compute_stable_timestep()` computes the exact limit and reports whether `solver.dt` is stable.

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

#### Checking the geometry on the mesh

`solver.plot_mesh_materials()` shows one grid plane with the mesh, the effective material of every face and the exact STL cross-section (black lines), so you can check how the mesh represents the geometry. It works for `geometry_mode="staircase"` and `"conformal"` grids.

The material of a FIT DOF belongs to the face its edge pierces, so the view depends on the grid:

- `grid_type="primal"`: primal faces coloured by $\mu_r$. In conformal mode, faces cut by a PEC wall are coloured only in their part inside the normal material (the PEC part is grey), and cut edges are drawn only up to the wall.
- `grid_type="dual"`: dual faces coloured by $\varepsilon_r$ or $\sigma$ (`quantity="eps"` or `"sigma"`). Faces whose electric edge lies in PEC are grey.

The plane normal selects the tensor component (an $x$-normal plane shows the $x$-components). Red marks show the conformal stabilization: faces raised by the area floor and eliminated edges. In conformal mode, markers locate the edges counted in the geometry diagnostics warning: orange circles for structure thinner than the mesh (`thin feature`), magenta crosses where the STL crossings disagree with the point classification (`inconsistent`, e.g. an open STL surface). The legend gives their number in the plane; `show_diagnostics=False` hides them.

```python
# static view of the dual z-plane with index 10
fig, ax = solver.plot_mesh_materials(grid_type="dual", normal="z", index=10, quantity="eps")

# interactive: buttons for the material (mu: primal grid, eps/sigma: dual
# grid) and the normal, slider for the plane (redraws when released)
# (in Jupyter, enable an interactive backend first: %matplotlib widget)
fig, ax = solver.plot_mesh_materials(grid_type="primal", interactive=True)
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
- **3D components:** use an individual component or `field="all"` for separate panels. PyVista clipping uses physical positions when coordinates or grid geometry are available.
- **STL overlays:** pass `grid` to PyVista. `inspect()` draws slice outlines; `inspect3D()` draws surfaces in `grid.stl_colors` with silhouettes. Set `stl_opacity` (default `0.2`) for surface transparency.
- **Matplotlib:** supports nonuniform 2D coordinates and 3D voxels, without STL overlays. Use PyVista for large 3D meshes.

**STL mask plots** select one component and either grid:

```python
# Occupied voxels with the matching STL overlay and a clipping box.
grid.plot_stl_mask("pipe", component="x", grid_type="primal", add_stl=True)

# A flat 2D mask plane with a physical-position slider and STL outline.
grid.plot_stl_mask_slice("pipe", component="z", grid_type="dual", plane="XZ")
```

Both default to `component="x"` and `grid_type="primal"`. The 3D plot starts with all occupied voxels visible; resize or move its axis-aligned box to retain voxels whose centres are inside. Display voxels surround the component samples and end at the domain boundaries. **Use the slice plot for large grids:** it builds only one 2D plane; the 3D plot extracts all occupied voxels. Neither changes the stored masks or `grid.grid` data.

The old `plot_stl_mask(clip_plane=...)` option raises `NotImplementedError`.
Remove that argument to use interactive box clipping, or use
`plot_stl_mask_slice()` for a 2D view.

**Magnitude plots remain approximate:** `field="abs"` uses the existing index-wise norm on the x-component display axes. Interpolation to common locations is tracked in [issue #116](https://github.com/ImpedanCEI/Wakis/issues/116).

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
    sigmaz=0.02,         # longitudinal beam size [m]
    beta=1.0,
    xsource=0.0,
    ysource=0.0,
    xtest=0.0,
    ytest=0.0,
    skip_cells=10,
    save=True,
    results_folder='results/',
)
```

As can be deduced from the instantiation, the `wake` object contains the information of the beam source. When `wake` is passed to the `solver` object, a `Beam` source will be automatically added using `wake` attributes.

```{tip}
The `skip_cells` parameter excludes the specified number of cells at each end of the wake integration path. For example, `skip_cells=10` can avoid perturbations near the beam injection or reflections from the domain boundaries. The older `add_space` argument to `wakesolve` remains available for compatibility.
```

The beam and test positions snap to the nearest primal x/y nodes. Longitudinal
`Jz` and `Ez` samples lie at the midpoints of the physical z-edges. In the saved
HDF5 file, `z` holds these midpoints and `dz` their integration lengths.
The domain boundaries are recovered from the end midpoints and half-lengths.
When reading this file, `WakeSolver.zf` holds the saved field positions;
`WakeSolver.z` optionally supplies full-domain coordinates to define the beam's
flight-time reference. Supply `z` explicitly for a field monitor covering only
part of the longitudinal domain. `skip_cells` trims the integration path without
changing that reference.
`Ez` snapshots use
`t=n*dt`; optional `Jz` snapshots use `t=(n+1/2)*dt`. Transverse wakes require
neighboring x/y nodes around the selected test position.

### Running a wakefield simulation
A wakefield simulation can be run using `solver.wakesolve()`. It advances the electromagnetic fields until the requested `wakelength` is reached, saves the longitudinal electric field to the wake solver's `Ez_file`, and computes wake potentials and impedances. Reset the fields if reusing the solver from the preceding examples:

```python
solver.reset_fields()
solver.wakesolve(
    wakelength=1.0,  # simulated wake length [m]
    wake=wake,
    plot=False,
)
```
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
plt.plot(wake.f, np.abs(wake.Zx)) #plot absolute of Zx
plt.plot(wake.f, np.abs(wake.Zy)) #plot absolute of Zy
```

## 📈 Extrapolate a partially decayed wake with [`IDDEFIX`](https://github.com/ImpedanCEI/IDDEFIX)
IDDEFIX is a physics-informed evolutionary optimization framework that fits a resonator-based model (parameterized by R, f, Q) to wakefield simulation data. It leverages Differential Evolution to optimize these parameters, enabling efficient classification and extrapolation of electromagnetic wakefield behavior. This allows for reduced simulation time while maintaining long-term accuracy, akin to time-series forecasting in machine learning. Developed by Sebastien Joly and Malthe Raschke, it is part of the Wakis ecosystem of python packages developed at CERN, and available in the [ImpedanCEI](https://github.com/ImpedanCEI/) organization.

```{seealso}
Specific documentation for [`IDDEFIX`](https://github.com/ImpedanCEI/IDDEFIX) is available at [http://iddefix.readthedocs.io/](http://iddefix.readthedocs.io/)
```

### Import simulation results
This example assumes a separate 30 m wake run was saved to `results_wl30/`. Import IDDEFIX and load those Wakis results:
```python
import wakis
import iddefix

# Load partially decayed wake results
wake30 = wakis.WakeSolver()
wake30.load_results('results_wl30/')
wake_length = 30  # [m]

# Plot imported results
fig, ax = plt.subplots()
ax.plot(wake30.s, wake30.WP, c='tab:red', label='Wake length = 30 m')
ax.set_xlabel('s [m]')
```

One can recompute impedance from the partially decayed wakes using `iddefix.compute_fft()` and `compute_deconvolution()` routines. Note that `Wakis` simulations compute the **Wake potential**, since the excitation is not a delta but a distributed current source (gaussian bunch). Therefore, to get the impedance, a deconvolution is needed:
```python
fig, ax = plt.subplots()

# Plot wakis impedance
ax.plot(wake30.f, np.abs(wake30.Z), c='k', lw=2, label='Impedance from Wakis')

# Plot iddefix FFT and deconvolution results
f, WP_fft = iddefix.compute_fft(wake30.s/c_light, wake30.WP*1e12/c_light, fmax=1.5e9)
ax.plot(f, np.abs(WP_fft), c='tab:red', alpha=0.7, label='Impedance from FFT')
f, Z = iddefix.compute_deconvolution(wake30.s/c_light, wake30.WP*1e12/c_light, fmax=1.5e9, sigma=10e-2/c_light)
ax.plot(f, np.abs(Z), c='tab:green', alpha=0.7, label='Impedance from deconvolution')
ax.set_xlabel('frequency [Hz]')
ax.legend()
```

### Parameter bounds determination
To estimate the parameter bounds of the resonators in the impedance data, one can use the `SmartBoundDetermination` class:
```python
# Compute impedance through deconvolution
# To improve algorithm speed and convergence, it is advised to keep the data to about 1000 samples
f,Z = iddefix.compute_deconvolution(wake30.s/c_light, wake30.WP*1e12/c_light, samples=1000, fmax=1.2e9, sigma=10e-2/c_light)
Z *= -1.0 # longitudinal impedance normalization

# Control the heigths to be passed to the peak finder routine
heights = np.zeros_like(Z)
heights[:] = 450
heights[np.logical_and(f>0.70e9,f<0.8e9)] = 3000

bounds = iddefix.SmartBoundDetermination(f, np.real(Z),
                                        Rs_bounds=[0.8, 10],    # bound multipliers for peak Rs
                                        Q_bounds=[0.5, 5],      # bound multipliers for estimated Q
                                        fres_bounds=[-0.01e9, +0.01e9]) # bound margins for estimated fres

bounds.find(minimum_peak_height=heights, distance=10 )
bounds.inspect()        # plot the found peaks and estimated Q
bounds.to_table()       # print as a table the estimated bounds
```

### Run differential evolution (DE) and minimization
Now it is time to pass the data to the `EvolutionaryAlgorithm` class. The available fit founctions use the Broadband Resonator Formalism, and the evolutionary algorithm find the list of parameters (Rs, Q, fr) that better describe the impedance. To run the Differential Evolution algorithm, follow:
```python
DE_model = iddefix.EvolutionaryAlgorithm(f,
                                         Z.real,
                                         N_resonators=bounds.N_resonators,
                                         parameterBounds=bounds.parameterBounds,
                                         plane='longitudinal',
                                         fitFunction='impedance',
                                         wake_length=wake_length, # in [m]
                                         objectiveFunction=iddefix.ObjectiveFunctions.sumOfSquaredErrorReal
                                         )

# Run the differential evolution
DE_model.run_differential_evolution(maxiter=30000,
                                    popsize=150,
                                    tol=0.001,
                                    mutation=(0.3, 0.8),
                                    crossover_rate=0.5)
print(DE_model.warning)
```

Additionally, we can ran a second-step optimization using the Nelder-Mead minimization for local refinement:
```python
DE_model.run_minimization_algorithm()
```

### Asses the DE fitting
To asses the fitting, one can compare the partially decayed with the analytically fitted one:
```python
#%matplotlib ipympl

# Retrieve partially decayed wake portential (30 m)
WP_pd = DE_model.get_wake_potential(wake30.s/c_light)

# Retreieve partially decayed  fittted impedance
f_pd = np.linspace(0, 1.2e9, 10000)
Z_pd = DE_model.get_impedance_from_fitFunction(f_pd, use_minimization=False)  # use only evolutionary parameters
Z_pd_min = DE_model.get_impedance_from_fitFunction(f_pd, use_minimization=True) # use minimization parameters

# Plot comparison
fig1, ax = plt.subplots(1,2, figsize=[12,4], dpi=150)
ax[0].plot(wake30.s, wake30.WP, c='k', alpha=0.8,label='Wakis wl=30 m')
ax[0].plot(wake30.s, -WP_pd*1e-12, c='tab:red', lw=1.5, label='iddefix')
ax[0].set_xlabel('s [m]')
ax[0].set_ylabel('Longitudinal wake potential [V/pC]', color='tab:red')
ax[0].legend()

#ax[1].plot(wake30.f*1e-9, np.abs(wake30.Z), c='k', label='Wakis wl=30 m')
ax[1].plot(wake30.f*1e-9, np.real(wake30.Z), ls='-', c='k', lw=1.5, label=' Wakis wl=30 m Real')
#ax[1].plot(wake30.f*1e-9, np.imag(wake30.Z), ls=':', c='k', lw=1.5, label='Imag')

ax[1].plot(f_pd*1e-9, np.real(Z_pd), ls='-', c='tab:blue', alpha=0.8, lw=1.5, label='DE wl=30 m Real')
#ax[1].plot(f_pd*1e-9, np.imag(Z_pd), ls=':', c='tab:blue', alpha=0.6, lw=1.5, label='DE Imag')

ax[1].plot(f_pd*1e-9, np.real(Z_pd_min), ls='-', c='tab:red', alpha=0.6, lw=1.5, label='DE+min wl=30 m Real')
#ax[1].plot(f_pd*1e-9, np.imag(Z_pd_min), ls=':', c='tab:red', alpha=0.6, lw=1.5, label='DE+min Imag')

ax[1].set_xlabel('f [GHz]')
ax[1].set_ylabel('Longitudinal impedance [Ω]', color='tab:blue')
ax[1].legend()

fig1.tight_layout()
```

### Fully decayed impedance
Once the fitting is satisfactory, the fully decayed impedance can be computed via de Broadband resonator formalism using the (Rs, Q, fr) parameters fitted with the differential evolution:

```python
# Fully decayed wake, wakelength 1000 m
t_fd = np.linspace(wake30.s[0]/c_light, 1000/c_light, 10000)
WP_fd = DE_model.get_wake_potential(t_fd, sigma=1e-2/c_light)

# Fully decayed wake, wakelength inf m
f_fd = np.linspace(0, 1.5e9, 10000)
Z_fd = DE_model.get_impedance(f_fd)

# Plot
fig1, ax = plt.subplots(1,2, figsize=[12,4], dpi=150)
ax[0].plot(t_fd*c_light, WP_fd*1e-12*c_light, c='tab:red', lw=1.5, label='iddefix')
ax[0].set_xlabel('s [m]')
ax[0].set_ylabel('Longitudinal wake potential [V/pC]', color='tab:red')
ax[0].legend()

ax[1].plot(f_fd*1e-9, np.abs(Z_fd), c='tab:blue', alpha=0.8, lw=2, label='Fully decayed, Abs')
ax[1].plot(f_fd*1e-9, np.real(Z_fd), ls='--', c='tab:blue', lw=1.5, label='Fully decayed, Real')
ax[1].plot(f_fd*1e-9, np.imag(Z_fd), ls=':', c='tab:blue', lw=1.5, label='Fully decayed, Imag')
ax[1].set_xlabel('f [GHz]')
ax[1].set_ylabel('Longitudinal impedance [Ω]', color='tab:blue')
ax[1].legend()

fig1.tight_layout()
```

## 🧮 Compute non-equidistant Fourier Transforms with [`neffint`](https://github.com/ImpedanCEI/neffint)
Neffint is an acronym for Non-equidistant Filon Fourier integration. This is a python package for computing Fourier integrals using a method based on Filon's rule with non-equidistant grid spacing. Developed by Eskil Vik and Nicolas Mounet, it is part of the Wakis ecosystem of python packages developed at CERN, and available in the [ImpedanCEI](https://github.com/ImpedanCEI/) organization.

`neffint` has been integrated in `IDDEFIX` as an alternative method to compute Fourier Transforms:
```python
time, wake_function = iddefix.compute_ineffint(wake30.f, wake30.Z,
                                 times=np.linspace(1e-11, 50e-9, 1000), #avoid starting at zero
                                 plane='longitudinal',
                                 adaptative=True, # refines the sampling, but can be slow/unstable
                                 )

frequency, wake_spectrum = iddefix.compute_neffint(
                                 wake30.s / c_light, wake30.WP * 1e12 / c_light,
                                 frequencies=np.linspace(0, 5e9, 1000),
                                 plane='longitudinal',
                                 adaptative=True, # refines the sampling, but can be slow/unstable
                                 )
```

```{seealso}
Check out `IDDEFIX`'s [test_001](https://github.com/ImpedanCEI/IDDEFIX/blob/main/tests/001_test_fft.py) for a comparison of all the different FFT methods available
```

## 🌡️ Estimate the beam induced heating of the simulated impedance with [`BIHC`](https://github.com/ImpedanCEI/BIHC)
Beam Induced Heating Computation (BIHC) tool is a package that allows the estimation of the dissipated power due to the passage of a particle beam inside an accelerator component. The dissipated power value depends on the characteristics of the particle beam (**beam spectrum and intensity**) and on the characteristics of the consdiered accelerator component (**beam-coupling impedance**). BIHC helps generating different beam filling schemes, bunch profiles, bunch intensities, and load machine parameters for the different accelerators at CERN.

```{seealso}
Specific documentation for [`BIHC`](https://github.com/ImpedanCEI/BIHC) is available at [https://bihc.readthedocs.io/](https://bihc.readthedocs.io/)
```

### Generate beam parameters
To generate the beam spectrum, we need the filling scheme used in the machine, containing the number and spacing between bunches. An example of a CERN LHC filling scheme is given bellow:

```python
def fillingSchemeLHC(ninj, ntrain=5, nbunches=36):
    '''
    Returns the filling scheme for the LHC
    using the standard pattern

    Parameters
    ----------
    ninj: number of injections (batches)
    '''

    # Define filling scheme: parameters
    #ninj = 11 # Defining number of injections
    nslots = 3564 # Defining total number of slots for LHC
    #ntrain = 5 # Defining the number of trains
    #nbunches = 36 # Defining a number of bunchs e.g. 18, 36, 72..
    batchS = 7 # Batch spacing in 25 ns slots
    injspacing = 37 # Injection spacing in 25 ns slots

    # Defining the trains as lists of True/Falses
    bt = [True]*nbunches
    st = [False]*batchS
    stt = [False]*injspacing
    sc = [False]*(nslots-(ntrain*nbunches*ninj+((ntrain-1)*(batchS)*ninj)+((1)*injspacing*(ninj))))
    an1 = bt+ st +bt+ st+ bt+ st+ bt+ stt
    an = an1 * ninj + sc # This is the final true false sequence that is the beam distribution

    return an
```
With this information, we can use `BIHC` to fill the `Beam` class:
```python
import bihc

# Create beam object
fillingScheme = fillingSchemeLHC(ninj=9, ntrain=4, nbunches=72)
bl = 1.2e-9                 # bunch length [s]
Np = 2.3e11                 # bunch intensity [protons/bunch]
bunchShape = 'q-GAUSSIAN'   # bunch profile shape in time
qvalue = 3/5                # value of q parameter in the q-gaussian distribution
fillMode = 'FLATTOP'        # Energy
fmax = 2e9                  # Maximum frequency of the beam spectrum [Hz]

beam = bihc.Beam(Np=Np, bunchLength=bl, fillingScheme=fillingScheme,
                bunchShape=bunchShape, qvalue=qvalue,
                machine='LHC', fillMode=fillMode, spectrum='numeric', fmax=fmax)

print(f'* Number of bunches used: {np.sum(fillingScheme)}')
print(f'* Total intensity: {np.sum(fillingScheme)*Np:.2e} protons')
```
And plot the beam longitudinal profile (time-domain) and beam spectrum (frequency domain):
```python
fig, ax = plt.subplots(1,2, figsize=[14,6])

t, prof = beam.longitudinalProfile
ax[0].plot(t*1e6, prof*beam.Np,)
ax[0].set_xlabel('Time [µs]')
ax[0].set_ylabel('Profile Intensity [protons]')

f, spectrum = beam.spectrum
ax[1].plot(f*1e-9, spectrum*beam.Np*np.sum(fillingScheme), c='r')
ax[1].set_xlabel('Frequency [GHz]')
ax[1].set_ylabel('Spectrum Intensity [protons]')
ax[1].set_xlim((0, 2.0))
```

### The impedance object
To compute the power loss, we need to fill the `Impedance` class with the impedance data of the accelerator device under study:
```python
Z = bihc.Impedance(f=wake30.f, Z=wake30.Z)

# To load a CST file instead, use:
# Z = bihc.Impedance(CST_file='impedance.txt')
```

### Power loss calculation, 1 beam case
With `BIHC` we can simply calculate the power loss by `beam.getPloss(Z)`. However, due to inacuracies in the wakefield simulation or the CAD model, or to account for changes in the revolution frequency during operation, `BIHC` also performs a statistical analysis by rigidly shifting the impedance curve in piece-wise shifts `beam.getShiftedPloss(Z, shift=shift)` to account for different overlaps with the beam spectral lines.
A basic **power loss calculation** can be done by:
```python
print('Calculate beam-induced power loss')
print('---------------------------------')
# Get unshifted ploss
ploss, ploss_density = beam.getPloss(Z)
print(f'Dissipated power (no-shift): {ploss:.3} W')

# Get min/max power loss with rigid shift
shift = 20e6  # distance between shift steps [Hz]
shifts, power = beam.getShiftedPloss(Z, shift=shift)

print(f'Minimum dissipated power: P_min = {np.min(power):.3} W, at step {shifts[np.argmin(power)]}')
print(f'Maximum dissipated power: P_max = {np.max(power):.3} W, at step {shifts[np.argmax(power)]}')
print(f'Average dissipated power: P_mean = {np.mean(power):.3} W')

# Retrieve impedance that gave the maximum Ploss
Z_max = beam.Zmax
```
One can also plot the **power loss density** across the frequencies of interest:
```python
# Unshifted impedance
ploss, ploss_density = beam.getPloss(Z)

# Shifted impedance
ploss_max, ploss_density_max = beam.getPloss(Z_max)

fig, ax = plt.subplots(figsize=[10,7])
l1, = ax.plot(np.linspace(0, Z_max.f.max()/1e9, len(ploss_density_max )), ploss_density_max , color='r', marker='v', lw=3, alpha=0.8)
l0, = ax.plot(np.linspace(0, Z.f.max()/1e9, len(ploss_density )), ploss_density , color='k', marker='v', lw=3, alpha=0.8)

ax.set_ylabel('Power by frequency [W]', color='k')
ax.set_yscale('log')
ax.set_xlabel('Frequency [GHz]')
ax.set_xlim((0, 1.5))
ax.set_ylim(ymin=1e-1, ymax=1e4)
ax.grid(which='minor', axis='y', alpha=0.8, ls=':')
ax.legend([l0, l1], ['Power loss', 'Maximum shifted power loss'], loc=1)
```

### Power loss calculation, 2 counter-rotating beams
If the accelerator component of interested was placed in a collider's common-beam chamber, it would see the effect of **2 beam power loss**. The beam-induced heating in this case is a function of the distance with the interaction point (IP) and can be greater than a factor 2 of the 1-beam case. We can compute this with `BIHC` too:

```python
#       2 beam case
# ----------------------
# Defining the phase shift array for LHC
c = 299792458 # Speed of light in vacuum [m/s]
ring_circumference =  26658.883   #[m]

start = -3.5 #m
stop = 3.5 #m
resolution = 0.001 #m power2b

s = np.arange(start, stop, resolution)
tau_s = 2*s/c # Phase shift array [s]

power2b = beam.get2BeamPloss(Z, tau_s=tau_s)
power2b_max = beam.get2BeamPloss(Z_max, tau_s=tau_s)

# Plot power los vs distance from IP
fig, ax = plt.subplots(figsize=[12,5])

ax.plot(s, power2b_max, label="2-b Ploss Max.", c='b', ls='-', alpha=0.7)
ax.plot(s, power2b, label="2-b Ploss ", c='deepskyblue', ls='-', alpha=0.7)

ax.set_ylabel('Dissipated power [W]')
ax.set_xlabel('s Distance from IP [m]')

ax.axhline(np.max(power), c='b', ls='--', alpha=0.5, label='Max. 1-b power')
ax.axhline(np.mean(power), c='deepskyblue', ls='--', alpha=0.5, label='1-b power')

ax.set_ylim(ymin=0)
ax.set_title(f'2 beam power loss vs s')
fig.legend(bbox_to_anchor=(0.55, 0.0), fontsize=14, loc='lower center', ncol=2)
fig.tight_layout(rect=[0, 0.2, 1, 1])
```
