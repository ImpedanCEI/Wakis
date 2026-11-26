# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Cut primal metrics of the conformal geometry.

At PEC/SIBC walls the primal edge lengths ``L`` and face areas ``A`` keep
only their part in the normal material (Dey and Mittra); the dual metrics
are never cut. Normal-normal interfaces keep their grid metric and are
handled through the effective materials (``materials.py``).
"""

import numpy as np

from ..field import Field
from .intersections import cut_edge_regions


def conductor_cuts(grid):
    """
    Primal edges and faces cut by a PEC/SIBC wall.

    Returns
    -------
    edge, edge_fraction : ndarray
        Flat indices of the cut edges and their fraction in the normal
        material.
    face, face_fraction, face_normal_region : ndarray
        Flat indices of the cut faces, the area fraction of their normal
        part and its solid ID.
    """
    is_normal, is_conductor = grid._region_type_flags()

    edges, edge_fractions = [], []
    for direction, cuts in grid.edge_intersections["primal"].items():
        start, end = cut_edge_regions(grid, "primal", direction, cuts.index)
        to_conductor = is_normal[start] & is_conductor[end]
        from_conductor = is_conductor[start] & is_normal[end]
        selected = to_conductor | from_conductor
        edges.append(
            grid._flat_field_index("primal", "edge", direction, cuts.index[selected])
        )
        edge_fractions.append(
            np.where(to_conductor, cuts.alpha, 1.0 - cuts.alpha)[selected]
        )

    faces = grid.face_intersections["primal"]
    a_normal = is_normal[faces.region_a] & is_conductor[faces.region_b]
    b_normal = is_conductor[faces.region_a] & is_normal[faces.region_b]
    conductor_face = a_normal | b_normal
    face_fraction = np.where(a_normal, faces.fraction_a, 1.0 - faces.fraction_a)
    normal_region = np.where(a_normal, faces.region_a, faces.region_b)
    return (
        np.concatenate(edges),
        np.concatenate(edge_fractions),
        faces.face[conductor_face],
        face_fraction[conductor_face],
        normal_region[conductor_face],
    )


def cut_metrics(grid, L, iA, edge, edge_fraction, face, face_fraction):
    """
    Cut the primal metrics L and iA at PEC/SIBC walls.

    Edges and faces cut by a wall keep only their fraction in the normal
    material (``conductor_cuts``; the face fractions possibly raised by
    ``stabilization.area_floor``). All other edges and faces keep their
    grid metric.

    Parameters
    ----------
    grid : GridFIT3D
    L, iA : Field
        Uncut primal edge lengths and inverse face areas; not modified.
    edge, edge_fraction : ndarray
        Flat indices of the cut edges and their fraction in the normal
        material.
    face, face_fraction : ndarray
        Flat indices of the cut faces and their area fraction in the normal
        material.

    Returns
    -------
    L_cut, iA_cut : Field
        The cut metrics.
    """
    L_cut = Field(grid.Nx, grid.Ny, grid.Nz)
    L_cut.fromarray(L.toarray().copy())
    L_cut.array[edge] = L_cut.array[edge] * edge_fraction

    # The grid stores inverse face areas.
    iA_cut = Field(grid.Nx, grid.Ny, grid.Nz)
    iA_cut.fromarray(iA.toarray().copy())
    iA_cut.array[face] = 1.0 / ((1.0 / iA_cut.array[face]) * face_fraction)

    return L_cut, iA_cut
