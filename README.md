<img src="https://github.com/ImpedanCEI/wakis/blob/main/docs/img/wakis-logo-pink.png" alt="wakis-logo-light-background" width="240">

> Open-source **Wak**e and **I**mpedance **S**olver

[![Documentation Status](https://readthedocs.org/projects/wakis/badge/?version=latest)](https://wakis.readthedocs.io/)
[![nightly_tests_CPU_py3.14](https://github.com/ImpedanCEI/Wakis/actions/workflows/nightly_tests_CPU_p3.14.yml/badge.svg)](https://github.com/ImpedanCEI/Wakis/actions/workflows/nightly_tests_CPU_p3.14.yml)
[![codecov](https://codecov.io/github/elenafuengar/wakis/graph/badge.svg?token=7QPYJC23A0)](https://codecov.io/github/elenafuengar/wakis)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
![LoC](https://raw.githubusercontent.com/ImpedanCEI/wakis/gh-pages/badge.svg)

![PyPI - Version](https://img.shields.io/pypi/v/wakis?style=flat-square&color=fuchsia)
![PyPI - Downloads](https://img.shields.io/pypi/dm/wakis)
![PyPI - License](https://img.shields.io/pypi/l/wakis?style=flat-square&color=orange)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.14988676.svg)](https://doi.org/10.5281/zenodo.14988676)


`wakis` is a **3D Time-domain Electromagnetic solver** that solves the Integral form of Maxwell's equations using the Finite Integration Technique (FIT) numerical method. It computes the longitudinal and transverse **wake potential and beam-coupling impedance** from the simulated electric and magnetic fields. It is also a multi-purpose solver, capable of simulating planewaves interaction with nano-structures, optical diffraction, and much more!

## About
🚀 Some of `wakis` features:
* Wake potential and impedance calculations for particle beams with different relativistic $\beta$
* Material tensors: permittivity $\varepsilon$, permeability $\mu$, conductivity $\sigma$. Possibility of anisotropy.
* STL geometry import with PyVista, upgraded in [v0.9.0](https://github.com/ImpedanCEI/wakis/releases/tag/v0.9.0) with staggered material masks supporting uniform or non-uniform meshing.
* Snappy Smart mesh added in [v0.6.2](https://github.com/ImpedanCEI/wakis/releases/tag/v0.6.2)
* Boundary conditions: PEC, PMC, periodic, first-order Mur absorbing boundaries (`abc`), PML and CPML, added in [v0.8.0](https://github.com/ImpedanCEI/wakis/releases/tag/v0.8.0)
* Different time-domain sources: particle beam, planewave, gaussian wavepacket
* 100% Python, fully exposed API (material tensors and fields $E$, $H$, $J$), with matrix operations based on `numpy` and `scipy.sparse`. Routines ensure multithreaded calculations using Intel's `mkl-service`.
* 1d, 2d, 3d built-in plotting on-the-fly
* Optimized memory consumption & GPU acceleration using `cupy/cupyx` on double and *single* precision: added in [v0.6.1](https://github.com/ImpedanCEI/wakis/releases/tag/v0.6.1)
* CUDA-aware MPI parallelization with `mpi4py` and `ipyparallel`: added in [v0.6.0](https://github.com/ImpedanCEI/wakis/releases/tag/v0.6.0)


🧩 Other complementary tools in the ecosystem:
* Wakefield extrapolation via broadband resonator fitting with PIML [`iddefix`](https://github.com/ImpedanCEI/IDDEFIX) evolutionary algorithms
* Non-equidistant Filon Fourier integration with [`neffint`](https://github.com/ImpedanCEI/neffint)
* Beam-induced heating estimation due to impedance with [`bihc`](https://github.com/ImpedanCEI/BIHC)

📣 Tag and version changes are described in each Wakis [GitHub release](https://github.com/ImpedanCEI/wakis/releases).

* For specific needs, please contact the developer 👩‍💻👋: elena.de.la.fuente.garcia@cern.ch

## How to use


<details>
<summary><strong>📖 Documentation</strong>, powered by <code>Sphinx</code>, is available at <a href="https://wakis.readthedocs.io/">wakis.readthedocs.io</a></summary>


- Install Wakis and configure GPU or MPI support with the [Installation Guide](https://wakis.readthedocs.io/installation.html)
- Set up a simulation, import geometry, and compute wake potentials and impedances following the [Users Guide](https://wakis.readthedocs.io/usersguide.html)
- Explore the FIT formulation, boundary conditions, and wakefield theory in the [Physics Guide](https://wakis.readthedocs.io/physicsguide.html)
- Look up classes, methods, and parameters in the [API Reference](https://wakis.readthedocs.io/wakis_api.html)

</details>

<br>

<details>
<summary><strong>⏩ Show a minimal runnable Wakefield simulation snippet</strong></summary>

This quick start uses **Wakis 0.9.0**. Install that version before running the example.

```bash
python -m pip install "wakis==0.9.0"
```

```python
import matplotlib.pyplot as plt
import pyvista as pv
import wakis

# Generate STL geometry
pipe = pv.Cylinder(direction=(0, 0, 1), radius=0.10, height=0.90, resolution=48)
chamber = pv.Cylinder(direction=(0, 0, 1), radius=0.20, height=0.40, resolution=48)
cavity = pipe.triangulate().clean() | chamber.triangulate().clean() # boolean union
cavity.clean(tolerance=1e-7).save("cavity.stl")

# Define simulation grid
grid = wakis.GridFIT3D(
    -0.25, 0.25,  # x bounds [m]
    -0.25, 0.25,  # y bounds [m]
    -0.40, 0.40,  # z bounds [m]
    Nx=33, Ny=33, Nz=51,
    stl_solids={"cavity": "cavity.stl"},
    stl_materials={"cavity": "vacuum"},
)
grid.inspect()
grid.plot_stl_mask("cavity", component="z", add_stl=True)

# Define the wakefield and beam settings
wake = wakis.WakeSolver(
    q=1e-9,        # beam charge [C]
    sigmaz=10e-2,  # beam bunch length [m] -> defines fmax
    results_folder="quickstart"
)

# Define the electromagnetic solver settings
solver = wakis.SolverFIT3D(
    grid,
    wake,
    bc_low=["pec", "pec", "pec"],
    bc_high=["pec", "pec", "pec"],
    bg=[30.0, 1.0, 30.0] # background material: εr, μr, σ [S/m]
)
solver.inspect()

# Run the wakefield simulation
solver.wakesolve(wakelength=0.5)

# Inspect the EM fields and wakefield metrics
solver.H.inspect()
solver.E.inspect3D()

plt.figure("Wake potential [V/pC] vs distance [m]")
plt.plot(wake.s, wake.WP)

plt.figure("Impedance magnitude [Ω] vs frequency [Hz]")
plt.plot(wake.f, abs(wake.Z))

plt.show()
```

</details>
<br>

Check 📁 [`examples/`](https://github.com/ImpedanCEI/wakis/tree/main/examples) and [`notebooks/`](https://github.com/ImpedanCEI/wakis/tree/main/notebooks) for different physical applications:
* Planewave interacting with a PEC or dielectric sphere
* Gaussian wavepacket travelling through vacuum / dielectric
* Custom perturbation interacting with PEC geometry
* And of course, **full Wakefield simulation** of different accelerator components on CPU, GPU and with MPI.

Check 🌐📁 [`SWAN_tutorial/`](https://github.com/ImpedanCEI/SWAN_tutorial) for hands-on notebook examples ready to run on CERN's SWAN service's GPUs (A100, Tesla T4):

[<img class="open_in_swan" data-path="your_submodule_name" alt="Open this Gallery in SWAN" src="https://swanserver.web.cern.ch/swanserver/images/badge_swan_white_150.png">][gallery_url]

[gallery_url]:https://cern.ch/swanserver/cgi-bin/go?projurl=https://github.com/ImpedanCEI/SWAN_tutorial.git

Check 🌐📁 [`BE-Seminar-demo/`](https://indico.cern.ch/event/1608797/) for a complete live demonstration of Wakis usage.

## Installation

Wakis supports Python 3.10–3.14.

```bash
pip install wakis
```

For interactive Jupyter plots and companion packages, install `wakis[all]`:

```bash
pip install "wakis[all]"
```

For GPU, MPI, and editable installs, see the [Installation Guide](https://wakis.readthedocs.io/installation.html). A [Docker image](https://hub.docker.com/r/edelafue/wakis) is also available.

## Contribute

💡 **Have a bug, feature request, or suggestion?** Open a [GitHub Issue](https://github.com/ImpedanCEI/wakis/issues) so the community can track it.

🛠️ **Want to contribute?**  To merge your changes into `main`, create a **Pull Request (PR)** following our [PR template](https://github.com/ImpedanCEI/wakis/blob/main/.github/pull_request_template.md).

## Motivation
🎯 The determination of electromagnetic wakefields and their impact on accelerator performance is a significant issue in current accelerator components. These wakefields, which are generated within the accelerator vacuum chamber as a result of the interaction between the structure and a passing beam, can have significant effects on the machine.
These effects can be characterized through the beam coupling impedance in the frequency domain and wake potential in the time domain. Accurate evaluation of these properties is essential for predicting dissipated power and maintaining beam stability.
`wakis` is an open-source tool that can compute wake potential and impedance for both longitudinal and transverse planes for general 3D structures.

* 🌱 `wakis` was firstly presented at the **International Particle Accelerator Conference in 2023** (IPAC23) as a post-processing tool: https://doi.org/10.18429/JACoW-IPAC2023-WEPL170

* 🌳 It has now evolved from a post-processing tool to a full 3D electromagnetic, time domain solver; and has been presented at the **ICAP24: The 14th International Computational Accelerator Physics Conference in 2024**: https://indico.gsi.de/event/19249/contributions/82636/

* 🌸 A dedicated contribution was presented at **IPAC'25: The 16th International Particle Accelerator Conference**: https://inspirehep.net/literature/3101186

## Citing `Wakis`
🔖 Each Wakis release is archived on [Zenodo](https://zenodo.org/records/14988676) with a version-specific DOI. For a citation that points to the latest archived version, use the [concept DOI](https://doi.org/10.5281/zenodo.14988676):

> E. de la Fuente Garcia et al., “Wakis”. Zenodo. https://doi.org/10.5281/zenodo.14988676

---
### Tests badges
[![nightly_tests_CPU_py3.10](https://github.com/ImpedanCEI/Wakis/actions/workflows/nightly_tests_CPU_p3.10.yml/badge.svg)](https://github.com/ImpedanCEI/Wakis/actions/workflows/nightly_tests_CPU_p3.10.yml)
[![nightly_tests_CPU_py3.11](https://github.com/ImpedanCEI/Wakis/actions/workflows/nightly_tests_CPU_p3.11.yml/badge.svg)](https://github.com/ImpedanCEI/Wakis/actions/workflows/nightly_tests_CPU_p3.11.yml)
[![nightly_tests_CPU_py3.12](https://github.com/ImpedanCEI/Wakis/actions/workflows/nightly_tests_CPU_p3.12.yml/badge.svg)](https://github.com/ImpedanCEI/Wakis/actions/workflows/nightly_tests_CPU_p3.12.yml)
[![nightly_tests_CPU_py3.13](https://github.com/ImpedanCEI/Wakis/actions/workflows/nightly_tests_CPU_p3.13.yml/badge.svg)](https://github.com/ImpedanCEI/Wakis/actions/workflows/nightly_tests_CPU_p3.13.yml)
[![nightly_tests_CPU_py3.14](https://github.com/ImpedanCEI/Wakis/actions/workflows/nightly_tests_CPU_p3.14.yml/badge.svg)](https://github.com/ImpedanCEI/Wakis/actions/workflows/nightly_tests_CPU_p3.14.yml)
