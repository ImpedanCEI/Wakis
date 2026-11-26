# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Conformal FIT geometry.

An engine measures how the STL solids cut the grid and returns the shared
cut data; the physics modules build the FIT coefficients from that data
alone, so the engines are interchangeable.

- ``intersections``: shared cut data, face split and diagnostics
- ``raytracing``: engine, exact VTK line-triangle intersections
- ``metrics``: cut primal edge lengths and face areas at PEC/SIBC walls
- ``stabilization``: small cut-cell treatment (area floor)
- ``materials``: effective materials at cut edges and faces

``GridFIT3D`` selects the engine (``conformal_method``); ``SolverFIT3D``
applies the physics.
"""
