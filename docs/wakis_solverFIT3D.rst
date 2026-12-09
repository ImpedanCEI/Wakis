solverFIT3D module
==================

``wakis.SolverTD`` inherits its discrete FIT operators from ``wakis.Solver``.
The base class assembles the incidence matrices, boundary-adjusted curl, and
metric matrices and initializes the material fields. Subclasses can assemble
the material diagonals after applying any solver-specific material corrections.

``wakis.SolverFIT3D`` remains available as a deprecated time-domain
constructor. It prints a notice when instantiated. Use ``wakis.SolverTD``
for time-domain simulations.

.. autoclass:: wakis.solver.Solver
   :members:

.. automodule:: wakis.solverFIT3D
   :members:
   :undoc-members:
   :show-inheritance:
