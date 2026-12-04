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
- ``plotting``: mesh and material view of a grid plane
  (``SolverFIT3D.plot_mesh_materials``)

``GridFIT3D`` selects the engine (``conformal_method``) and builds the
geometry with ``build_conformal_geometry``; ``SolverFIT3D`` applies the
physics.
"""

from .intersections import split_faces, warn_diagnostics
from .raytracing import trace_intersections

# Engines computing the STL intersections: each takes the grid (with its
# node classification, ``grid.region_ids``) and returns its edge fractions,
# its represented crossings and its geometry diagnostics.
CONFORMAL_BACKENDS = {"raytracing": trace_intersections}


def check_conformal_method(method):
    """Validate ``conformal_method`` and return it in lower case."""
    method = str(method).lower()
    if method not in CONFORMAL_BACKENDS:
        raise ValueError(
            f"conformal_method must be one of {tuple(CONFORMAL_BACKENDS)}, "
            f"got {method!r}."
        )
    return method


def build_conformal_geometry(grid):
    """
    Run the selected engine on a grid with classified nodes
    (``grid.region_ids``), split the cut faces along its crossings and warn
    about the geometry diagnostics.

    Returns
    -------
    edge_fractions, edge_intersections, face_fractions, diagnostics : dict
        The cut data per grid type (see ``intersections.py``).
    """
    engine = CONFORMAL_BACKENDS[grid.conformal_method]
    edge_fractions, edge_intersections, diagnostics = engine(grid)
    face_fractions = {
        grid_type: split_faces(grid, grid_type, edges)
        for grid_type, edges in edge_intersections.items()
    }
    warn_diagnostics(diagnostics)
    return edge_fractions, edge_intersections, face_fractions, diagnostics
