# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Conformal FIT geometry.

An engine measures how the STL solids cut the grid and returns the shared
cut data; the physics modules build the FIT coefficients from that data
alone, so the engines are interchangeable.

- ``conformal``: ``Conformal``, the settings and cut data of a grid
  (``GridFIT3D.conformal``), and the engine selection
- ``intersections``: shared cut data, face split and diagnostics
- ``raytracing``: engine, exact VTK line-triangle intersections
- ``metrics``: cut primal edge lengths and face areas at PEC walls
- ``stabilization``: small cut-cell treatment (area floor) and time step
- ``materials``: effective materials at cut edges and faces
- ``plotting``: mesh and material view of a grid plane
  (``SolverTD.plot_mesh_materials``)

``GridFIT3D`` builds ``grid.conformal`` in conformal mode; ``SolverTD``
applies the physics.
"""

from .conformal import CONFORMAL_BACKENDS, Conformal

__all__ = ["CONFORMAL_BACKENDS", "Conformal"]
