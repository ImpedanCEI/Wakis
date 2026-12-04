# Wakis examples

Clone the repository and run the CPU wakefield example:

```bash
git clone https://github.com/ImpedanCEI/Wakis.git
cd Wakis
python -m pip install -e .
cd examples
python -i 001_CPU_wakefield_simulation.py
```

The availble examples demonstrate different Wakis features:

| Script                                                               | What it demonstrates                                             |
| -------------------------------------------------------------------- | ---------------------------------------------------------------- |
| [001 · CPU wakefield](001_CPU_wakefield_simulation.py)               | Wake potential and impedance for an STL cavity, with field plots |
| [002 · GPU wakefield](002_GPU_wakefield_simulation.py)               | The cavity workflow on a single GPU                              |
| [003 · MPI wakefield](003_MPI_wakefield_simulation.py)               | CPU domain decomposition and distributed field plotting          |
| [004 · MPI + GPU wakefield](004_MPI+GPU_wakefield_simulation.py)     | Distributed wakefield simulation with one GPU per MPI rank       |
| [005 · Field monitor](005_CPU_with_field_monitor.py)                 | Frequency-domain electric fields from a wakefield run            |
| [006 · Counter-moving beam](006_CPU_counter_moving_field_monitor.py) | Counter-moving test charge and frequency-domain mode plots       |

GPU examples require a compatible CuPy build. MPI examples require an MPI runtime and `mpi4py`. See the [Installation Guide](../docs/installation.md) for setup, then launch the CPU MPI example with `mpiexec -n 2 python 003_MPI_wakefield_simulation.py`.
