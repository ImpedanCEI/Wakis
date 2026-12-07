# 📐 Conformal geometry: user's guide

This page extends the [User's guide](usersguide.md) with the conformal
(cut-cell) geometry. The physics behind it is described in the
[conformal physics guide](physicsguide_conformal.md).

## Setting up a conformal grid

By default, every cell is assigned to one material (`geometry_mode="staircase"`), so curved and slanted walls become steps. With `geometry_mode="conformal"`, the STL surfaces are intersected exactly with the grid, and the solver uses the cut edge lengths, face areas and effective materials (see the [conformal physics guide](physicsguide_conformal.md) for the method):

```python
grid = GridFIT3D(xmin, xmax, ymin, ymax, zmin, zmax,
                Nx, Ny, Nz,
                stl_solids=stl_solids,
                stl_materials=stl_materials,
                geometry_mode='conformal',
                stl_material_types={'cavity': 'normal'},  # 'normal' or 'pec'
                bg_material='pec',  # background; the solver takes it from the grid
                conformal_stabilization='area_floor',
                )
```

- `stl_material_types` tells the grid which solids are PEC walls; solids with the `'pec'` material are detected automatically. `bg_material` sets the background material on the grid (a material key or `[eps_r, mu_r, sigma]`); `SolverFIT3D` takes it from there and needs no `bg`. Its type is inferred like that of the solids (PEC for `eps_r = inf`).
- Very small cut cells at PEC walls lower the stable timestep. `conformal_stabilization='area_floor'` limits this and is recommended whenever PEC walls cut through the cells.
- Layers thinner than a cell enter the cut edge lengths and the averaged materials along the edges, but the face areas use at most one interface per edge. Such structures and inconsistent STL crossings (e.g. open surfaces) are reported in a warning; `solver.plot_mesh_materials()` shows where they are.
- PEC sheets thinner than a cell (e.g. bellows convolutions or RF fingers) are closed by filling the cells around them with PEC, like a staircase wall one cell thick; the solver reports the number of filled edges with `verbose`. Objects thinner than a cell in at least two directions that lie between the grid lines (thin wires, small particles) are not detected: refine the mesh around them, e.g. with `use_mesh_refinement=True` or `snap_points`.
- `conformal_method` selects how the intersections are computed; the default `'raytracing'` intersects the grid lines exactly with the STL triangles.
- Surface impedance walls (SIBC) are not supported yet: the material types are `'normal'` and `'pec'`.

The notebook `004_Conformal-geometry.ipynb` walks through a complete example and compares it with the staircase geometry.

## Simulation timestep

The solver estimates `solver.dt` from the smallest cell width and the CFL number (see the [User's guide](usersguide.md)). With conformal cut cells this estimate is not guaranteed to be stable; `solver.compute_stable_timestep()` computes the exact limit and reports whether `solver.dt` is stable.

## Checking the geometry on the mesh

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
