# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Small cut-cell treatment of the conformal geometry.

Faces cut by a PEC/SIBC wall with a small area fraction lower the stable
time step. The area floor (``GridFIT3D(conformal_stabilization=
"area_floor")``) raises their fraction to a minimum value, a constant-floor
form of the area limitation of Benkler et al. (2006), and removes nearly
covered conductor-cut edges that would otherwise form spurious
low-frequency modes.
"""

import numpy as np


def stabilization_settings(method, fraction, min_edge_fraction):
    """
    Validate the small-cut-cell treatment of ``GridFIT3D``.

    Parameters
    ----------
    method : {None, "area_floor"}
        ``conformal_stabilization``.
    fraction : float or None
        Area floor, 0 < value <= 1; None gives 0.1.
    min_edge_fraction : float or None
        Conductor-cut edges with a smaller active fraction are eliminated,
        0 <= value < 0.5; None gives the area floor (at most 0.49).

    Returns
    -------
    method, area_floor, min_edge_fraction
        ``method`` as "none" or "area_floor"; the two values are 0 without
        the area floor.
    """
    method = "none" if method is None else str(method).lower()
    if method not in ("none", "area_floor"):
        raise ValueError("conformal_stabilization must be None or 'area_floor'.")
    if method == "none":
        return method, 0.0, 0.0

    fraction = 0.1 if fraction is None else float(fraction)
    min_edge_fraction = (
        min(fraction, 0.49) if min_edge_fraction is None else float(min_edge_fraction)
    )
    if not (0.0 < fraction <= 1.0):
        raise ValueError(
            "Area floor requires 0 < conformal_stabilization_fraction <= 1."
        )
    if not (0.0 <= min_edge_fraction < 0.5):
        raise ValueError("conformal_min_edge_fraction must satisfy 0 <= value < 0.5.")
    return method, fraction, min_edge_fraction


def area_floor(face_fraction, floor):
    """
    Raise the area fractions of conductor-cut faces to ``floor``.

    Parameters
    ----------
    face_fraction : ndarray
        Area fractions of the conductor-cut faces in the normal material.
    floor : float
        Minimum area fraction, 0 for none.

    Returns
    -------
    fraction : ndarray
        The raised area fractions.
    floored : ndarray of bool
        Faces raised to the floor.
    """
    floored = face_fraction < floor
    return np.where(floored, floor, face_fraction), floored


def select_small_edges(edge, edge_fraction, min_edge_fraction):
    """
    Conductor-cut edges whose fraction in the normal material is below
    ``min_edge_fraction`` (flat indices), for ``eliminate_small_edges``.
    """
    return edge[edge_fraction < min_edge_fraction]


def eliminate_small_edges(ieps, small_edges):
    """
    Area-floor treatment: remove nearly covered conductor-cut edges.

    Primal edges cut by a PEC/SIBC wall whose active fraction is below the
    minimum edge fraction are treated as inside the conductor (ieps = 0).
    With raised face areas, such edges would otherwise couple only weakly
    to the field and form spurious low-frequency modes. Modifies ``ieps``
    in place and returns the flat indices of the eliminated edges.
    """
    edge = small_edges[ieps.array[small_edges] != 0.0]
    ieps.array[edge] = 0.0
    return edge
