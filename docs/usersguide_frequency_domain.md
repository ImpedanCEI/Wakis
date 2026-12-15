# 🔁 Frequency domain: user's guide

This page extends the [User's guide](usersguide.md) with the frequency-domain
solver. The method and its limits are described in the
[frequency-domain physics guide](physicsguide_frequency_domain.md).

`SolverFrequencyDomain` solves the same discrete Maxwell equations as
`SolverTD`, but for one frequency at a time: one sparse linear system per
frequency instead of time stepping. It is useful for

- the impedance at chosen frequencies, e.g. around a narrow resonance,
  without a long wake and without truncation of slowly decaying fields,
- high-Q and lossy structures alike, since conductive materials need no
  time-step condition,
- eigenmodes of closed lossless structures.

## Setting up the solver

The grid, the geometry and the materials are set up exactly as for the
time-domain solver, in any geometry mode of the grid. The solver takes the
boundary and material arguments of `SolverTD` (`bc_low`, `bc_high`,
`use_stl`, `bg`, `dtype`, `verbose`):

```python
from wakis import GridFIT3D, SolverFrequencyDomain, WakeSolver

grid = GridFIT3D(xmin, xmax, ymin, ymax, zmin, zmax, Nx, Ny, Nz,
                 stl_solids=stl_solids, stl_materials=stl_materials)

solver = SolverFrequencyDomain(grid,
                               bc_low=['pec', 'pec', 'pec'],
                               bc_high=['pec', 'pec', 'pec'],
                               use_stl=True, bg='pec')
```

- Supported boundary conditions are `pec`, `pmc` and `periodic`. Absorbing
  boundaries (ABC, PML, CPML) are not supported yet.
- The memory of a direct solve grows much faster than in time domain, about
  `1 kB * N**(4/3)` for `N` unknowns (roughly three per cell): 4.6 GB for
  100 000 and 100 GB for one million unknowns. The solver prints this
  estimate of the factor size (`solver.memory_estimate`, in bytes) before
  any solve; compare it with the memory available to your machine or job,
  and start with coarser meshes than in time domain. It is accurate to about
  a factor of two: PARDISO stays below it, while SciPy's SuperLU can need
  about twice as much at its peak, so use PARDISO for large problems.

## Faster linear solver (optional)

By default the systems are solved with SciPy's sparse direct solver. With
the package `pypardiso` (Intel MKL PARDISO), the solves are multithreaded
and typically more than ten times faster:

```bash
pip install wakis[pardiso]
```

The solver then uses PARDISO automatically. `use_pardiso=False` forces
SciPy, `use_pardiso=True` requires PARDISO.

## Beam-coupling impedance

The longitudinal and transverse impedances are computed directly at the
requested frequencies. A `WakeSolver` provides the beam velocity and the
source and test positions:

```python
import numpy as np

wake = WakeSolver(beta=1.0, xsource=0.0, ysource=0.0, xtest=0.0, ytest=0.0)
frequencies = np.linspace(0.1e9, 2e9, 200)
f, Z, Zx, Zy = solver.impedance_sweep(frequencies, wake=wake)
```

`Z`, `Zx` and `Zy` are complex [Ω], with the same sign conventions as the
time-domain `wake.Z`, `wake.Zx` and `wake.Zy`, and are also stored there
(and in `solver.Z_long`, `solver.Zx`, `solver.Zy`). As in time domain, the
transverse impedances follow from the Panofsky–Wenzel theorem, from the
longitudinal impedance on the Ez grid lines next to the test position, and
are not divided by the beam offset: for a dipolar impedance, displace the
source and divide by its offset. They need no extra solves, but the test
position needs a grid line on each side in x and y. As in time domain,
`wake.skip_cells` trims the integration path of the test particle at both
ends; the beam still drives the whole line. The beam line must not
cross a perfect conductor. With `verbose`, a progress bar is shown.

To look at the fields, pass a `FieldMonitor`; its frequencies are solved in
addition and the complex E field [V/m] of a 1 A beam-current harmonic is
stored as for a time-domain DFT (scale it with the beam-current spectrum):

```python
from wakis.field_monitors import FieldMonitor

monitor = FieldMonitor(frequencies=[1.2e9])
f, Z, Zx, Zy = solver.impedance_sweep(frequencies, wake=wake,
                                      field_monitor=monitor)
Ez = monitor.get_components()['Ez'][0]  # shape (Nx, Ny, Nz)
```

## Eigenmodes

For lossless structures (no conductivity), the eigenmodes nearest to a
target frequency are found with

```python
frequencies, modes, eigenvalues = solver.solve_eigenmodes(n_modes=6,
                                                          target_frequency=1e9)
```

Static gradient fields of the curl–curl operator can appear with frequency
0 or NaN near small targets; they are not resonances and can be discarded.
`modes` are the reduced eigenvectors (one column per mode, grid voltages of
the free electric DOFs), which the modal impedance below takes directly. For
the fields, `eigenmode_fields` returns them like a `FieldMonitor`, as
`{'Ex', 'Ey', 'Ez'}` arrays [V/m] of shape `(n_modes, Nx, Ny, Nz)`:

```python
fields = solver.eigenmode_fields(modes)
Ez_first_mode = fields['Ez'][0]  # shape (Nx, Ny, Nz)
```

The longitudinal and transverse impedances of a set of modes follow from
the modal expansion:

```python
keep = np.isfinite(frequencies) & (frequencies > 0)
Z, Zx, Zy = solver.eigenmode_impedance(
    f, frequencies[keep], modes[:, keep], wake=wake)
```

The notebook `005_Frequency-domain-solver.ipynb` walks through a complete
example: a cavity with a lossy shell, compared with the time-domain wake
impedance, and the eigenmodes of its lossless version.
