# 📣 Releases

Highlights from published Wakis releases. Each entry links to the original
GitHub release for the full changelog and contributor credits.

```{contents}
:depth: 1
```

## Wakis v0.8.0

Wakis 0.8.0 expanded STL meshing, added absorbing boundaries and beam injection
options, and made wake factors available directly from the wake solver.

### What's changed

- **STL meshing and inspection.** Added `stl_method` to select the STL sampling
  method, plus `subpixel_smoothing`, `subpixel_smoothing_factor`,
  `subpixel_smoothing_threshold`, and `subpixel_smoothing_bool` to control
  sub-cell smoothing. Added mask overlap checks, `plot_stl_mask_slice()` for
  2D mask inspection, and `measure_stl_slice()` for interactive STL measurements.
- **Boundary conditions and sources.** Added CPML with `kappa_max`, `alpha_max`,
  `sigma_factor`, and `pml_exp`. Added TF/SF beam injection via
  `source_type="tfsf"` and an initial surface impedance boundary condition via
  `use_sibc` and `fmax`. Fixed periodic closure in all three directions.
- **Wake analysis.** Added `calc_loss_factor()`, `calc_kick_factors()`, and
  `reset()`. Fixed transverse wake indexing, gradient scaling, and processing
  of one-dimensional field traces with `skip_cells`.
- **Restart and plotting.** Improved MPI restart support and added a PyVista
  backend for `plot2D()`.

### API changes

- `bg` material lists gained a third entry for conductivity in S/m.
- `abc` changed from FOEXTRAP to first-order Mur on the longitudinal faces.
- `plot_stl_mask()` replaced `show_grid`, `xmax`, `ymax`, and `zmax` with a
  simpler interface that included `clip_plane`.
- Omitting `Ez_file` now places the field file in `results_folder`, and
  `wakesolve()` passes the configured `ti` to the beam source.
- `wakesolve()` accepts `wakelength=None` and defaults to `plot_func=None`.
  `WakeSolver.log()` accepts a verbosity `level`.

[Full v0.8.0 release notes on GitHub](https://github.com/ImpedanCEI/Wakis/releases/tag/v0.8.0)

## Wakis v0.7.0

Wakis 0.7.0 improved simulation setup and reproducibility and expanded support
for newer Python and NumPy versions.

### What's changed

- **Geometry and grid setup.** The smart mesh follows geometry boundaries.
  `get_stp_unit_scale()` supports scaling exported geometry to metres, and
  `GridFIT3D.save_to_h5()` and `GridFIT3D.load_from_h5()` save and restore grids.
- **Simulation monitoring.** `FieldMonitor`, `WakeSolver(counter_moving=True)`,
  and automatic logging made it easier to diagnose and reproduce simulations.
- **Inspection and boundaries.** `SolverFIT3D.inspect()` shows the geometry and
  beam path. PML supports beam paths through non-vacuum material.
- **Distribution.** Added PyPI publishing on tags and support for NumPy 2.x
  and Python 3.13–3.14. The installation guide gained ROCm setup instructions.

[Full v0.7.0 release notes on GitHub](https://github.com/ImpedanCEI/Wakis/releases/tag/v0.7.0)

## Wakis v0.6.2

Wakis 0.6.2 focused on geometry-aware meshing and simulation inspection.

### What's changed

- **Meshing.** Made the smart mesh based on snappy edges operational and added
  `GridFIT3D.save_to_h5()` and `GridFIT3D.load_from_h5()`.
- **Inspection and callbacks.** Added `SolverFIT3D.inspect()` for interactive
  geometry inspection and `plot_func` support for `plot1D()`, `plot2D()`,
  `plot3D()`, and `plot3DonSTL()` in `wakesolve()`.
- **Monitoring and setup.** Added `FieldMonitor`, `counter_moving` for
  counter-rotating test charges, and simulation logs. PML gained settings for
  non-vacuum beam paths, and the installation guide gained ROCm and multithreading
  instructions.

[Full v0.6.2 release notes on GitHub](https://github.com/ImpedanCEI/Wakis/releases/tag/v0.6.2)

## Wakis v0.6.1

Wakis 0.6.1 added single-precision runs and an optional multithreaded CPU backend.

### What's changed

- **Solver performance.** Added `dtype=np.float32` for CPU and GPU simulations,
  optional Intel MKL sparse operations, and a `callback` parameter for time-step
  hooks.
- **Geometry and visualization.** Added `get_stp_unit_scale()` for STEP unit
  detection and STL scaling, experimental adaptive mesh refinement, and 3D
  inspection with `Field.inspect3D()` and `GridFIT3D.plot_stl_mask()`.
- **Wake analysis and reliability.** Added IDDEFIX-based extrapolation with
  `get_extrapolated_wake()`, `get_extrapolated_wake_function()`, and
  `get_extrapolated_impedance()`. Improved GPU field transfer, `load_results()`,
  and transverse impedance logging.

[Full v0.6.1 release notes on GitHub](https://github.com/ImpedanCEI/Wakis/releases/tag/v0.6.1)

## Wakis v0.6.0

Wakis 0.6.0 introduced MPI domain decomposition along the beam direction.

### What's changed

- **Distributed simulations.** Added boundary field exchange with
  `mpi_communicate()`, gathering with `mpi_gather_asField()` and
  `mpi_gather_asGrid()`, and MPI checkpointing with `save_state()` and
  `load_state()`. The release included examples of CUDA-aware MPI on Linux.
- **Wake analysis.** Retained the full longitudinal grid for wake
  post-processing and fixed an indexing error in wake integration.
  [GitHub issue #12](https://github.com/ImpedanCEI/Wakis/issues/12)
- **Documentation and plotting.** Added the Physics Guide and unified plotting
  across standalone and MPI runs.

### API changes

- For trimming the wake integration path, use `skip_cells` in place of
  `add_space`.
- MPI became opt-in through `use_mpi=True`.

[Full v0.6.0 release notes on GitHub](https://github.com/ImpedanCEI/Wakis/releases/tag/v0.6.0)

## Wakis v0.5.1

Wakis 0.5.1 made a small set of plotting and packaging fixes.

### What's changed

- **Plotting.** Added `camera_position` to `plot3D()` and `plot3DonSTL()`, fixed
  opacity handling in `plot_solids()`, and corrected the `grid.inspect()` call in
  the CPU example.
- **Packaging.** Aligned `wakis.__version__` with the release tag and PyPI.

[Full v0.5.1 release notes on GitHub](https://github.com/ImpedanCEI/Wakis/releases/tag/v0.5.1)

## Wakis v0.5.0

Wakis 0.5.0 added tools to import CAD geometry, inspect fields, and restart
simulations.

### What's changed

- **CAD and field inspection.** Added `generate_stl_solids_from_stp()` for
  STEP-to-STL export and `extract_materials_from_stp()` for material extraction.
  Introduced `plot3DonSTL()` for sampling fields on imported surfaces.
- **Solver controls.** Added the first PML implementation, a conductivity-based
  time-step constraint, and `save_state()`, `load_state()`, and `reset_fields()`.
- **Wakefield workflows.** Documented how to use IDDEFIX for wake extrapolation,
  Neffint for non-equidistant Fourier transforms, and BIHC for beam-induced
  power-loss estimates.

[Full v0.5.0 release notes on GitHub](https://github.com/ImpedanCEI/Wakis/releases/tag/v0.5.0)
