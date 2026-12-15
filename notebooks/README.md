# Wakis notebooks

Clone the repository, install Wakis, and launch JupyterLab:

```bash
git clone https://github.com/ImpedanCEI/Wakis.git
cd Wakis
python -m pip install -e ".[all]"
cd notebooks
python -m jupyterlab
```

Open a notebook of your choice in JupyterLab and run its cells in order. For MPI setup, see the [Installation Guide](../docs/installation.md).

> [!TIP]
> For interactive PyVista plots in JupyterLab, change `pv.set_jupyter_backend("static")` to `pv.set_jupyter_backend("trame")` in the notebook's imports cell before running it.

## Wakefield simulations
- [001 Wakefield tutorial](001_Wakefield-simulation.ipynb) runs a lossy cavity wakefield simulation and showcases Wakis visualization capabilities.
  - Later sections cover how to use [IDDEFIX](https://github.com/ImpedanCEI/IDDEFIX) resonator fitting, [BIHC](https://bihc.readthedocs.io/) power loss, and frequency-domain field monitoring.
- [001b · MPI cavity simulation](001b_Wakefield-MPI-simulation.ipynb) runs a cavity wakefield simulation across multiple ranks.
- [001c · Mesh refinement](001c_Wakefield-mesh-refinement.ipynb) uses a geometry-aware mesh for an LHC bellows.
- [001d · Kick and loss factors](001d_Wakefield-kick-loss-factors.ipynb) computes the longitudinal loss factor and transverse kick factors for an Elettra component.
- [001e · CPML and TF/SF injection](001e_Wakefield-CPML-TFSF.ipynb) applies absorbing boundaries and beam injection to an SPS flange model.

## Electromagnetic sources and boundaries

- [002 · Dielectric barriers](002_Laser-pulse-through-barriers.ipynb) follows a Gaussian pulse through dielectric layers.
- [002b · PML absorption](002b_Laser-pulse-absorption-PML.ipynb) shows how a PML absorbs an incident laser pulse.
- [003a · Harris pulse and CPML](003a_Harris-Pulse-Absorption-CPML.ipynb) examines a Harris pulse absorption with CPML.
- [003b · Broadband boundaries](003b_Broadband-Pulse-Longitudinal-Boundaries.ipynb) compares longitudinal boundaries with pulsed sources.
- [003c · Monochromatic boundaries](003c_Monochromatic-Wave-Longitudinal-Boundaries.ipynb) compares longitudinal boundaries with sinusoidal sources.
- [003d · PMC symmetry](003d_PMC-Symmetry-Plane.ipynb) shows how to use a magnetic symmetry plane.
