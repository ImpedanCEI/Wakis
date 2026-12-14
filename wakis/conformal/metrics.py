# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Cut primal metrics of the conformal geometry.

At PEC walls the primal edge lengths ``L`` and face areas ``A`` keep
only their part in the normal material (Dey and Mittra); the dual metrics
are never cut. Normal-normal interfaces keep their grid metric and are
handled through the effective materials (``materials.py``).
"""

import numpy as np

from ..field import Field
from ..materials import material_values
from .intersections import (
    edge_region_ids,
    flat_field_index,
    group_rows,
    region_type_flags,
)


def _normal_fraction(grid, keys, regions, fractions):
    """
    Per item (edge or face): its fraction in normal material, summed over
    its rows, and whether it has parts both in a normal material and in a
    conductor. A part counts by its region, also with a zero fraction (a
    crossing on a node).
    """
    is_normal, is_conductor = region_type_flags(grid)
    items, row_item = group_rows(keys)
    n = len(items)
    normal_fraction = np.bincount(
        row_item, weights=fractions * is_normal[regions], minlength=n
    )
    has_normal = np.bincount(row_item, weights=is_normal[regions], minlength=n) > 0
    has_conductor = (
        np.bincount(row_item, weights=is_conductor[regions], minlength=n) > 0
    )
    return items, row_item, normal_fraction, has_normal & has_conductor


def conductor_cuts(grid):
    """
    Primal edges and faces cut by a PEC wall: the edges and faces with
    parts both in a normal material and in a conductor.

    Returns
    -------
    edge, edge_fraction : ndarray
        Flat indices of the cut edges and their fraction in the normal
        material.
    face, face_fraction, face_normal_region : ndarray
        Flat indices of the cut faces, the area fraction of their normal
        part and the solid ID of its largest normal part.
    """
    is_normal, _ = region_type_flags(grid)

    edges, edge_fractions = [], []
    for direction, parts in grid.conformal.edge_fractions["primal"].items():
        flat = flat_field_index(grid, "primal", "edge", direction, parts.index)
        edge, _, edge_fraction, cut = _normal_fraction(
            grid, flat, parts.region, parts.fraction
        )
        edges.append(edge[cut])
        edge_fractions.append(edge_fraction[cut])

    parts = grid.conformal.face_fractions["primal"]
    face, row_face, face_fraction, cut = _normal_fraction(
        grid, parts.face, parts.region, parts.fraction
    )
    # Largest normal part of each face: after sorting the rows by face and
    # normal part fraction, the last row of each face.
    part_fraction = np.where(is_normal[parts.region], parts.fraction, -1.0)
    order = np.lexsort((part_fraction, row_face))
    last = np.ones(len(order), dtype=bool)
    last[:-1] = row_face[order][1:] != row_face[order][:-1]
    normal_region = parts.region[order][last]
    return (
        np.concatenate(edges),
        np.concatenate(edge_fractions),
        face[cut],
        face_fraction[cut],
        normal_region[cut],
    )


def _edges(axis):
    """Index of the edges along ``axis`` in a node-shaped array: all nodes
    but the last along it (field layout, the last one is a ghost)."""
    index = [slice(None)] * 3
    index[axis] = slice(-1)
    return tuple(index)


def thin_sheet_fill(grid):
    """
    Edges closed at conducting sheets thinner than a cell.

    One E DOF per edge cannot resolve both sides of a sheet thinner than
    the cell: the cut metric (PEC) or the material average (normal
    material) keeps the outside share of an edge on both sides of it, so
    the sheet would be electrically transparent. The sheet is instead
    closed on one node plane, like a staircase wall: at a node, the four
    edges across an axis ``a`` (a cross in the plane normal to ``a``) take
    the sheet's material. Sheets of PEC (together) and of each normal
    material with a conductivity (separately) are closed; dielectric
    sheets keep their averaged material. Crosses are placed

    - for a primal edge along ``a`` with a part in the sheet whose end
      nodes both lie outside it (the edge pierces the sheet): at its end
      node nearer to the sheet's centre (``layer_crossings``, or the
      represented crossing if the ends lie in different regions). The edge
      itself is closed too: it joins the crosses where neighbouring edges
      pick different node planes;
    - at a sheet node whose neighbours on both sides along ``a`` lie
      outside (the sheet passes through the node).

    Sheets are moved to node planes, so slots between them (e.g. between
    RF fingers) are quantized to the grid.

    Returns
    -------
    edge, region : ndarray of int64
        Sorted flat field indices of the closed edges and the solid ID
        whose material they take (PEC wins where sheets meet).
    face : ndarray of int64
        Sorted flat field indices of the faces whose edges are all closed
        by PEC.
    """
    conformal = grid.conformal
    _, is_conductor = region_type_flags(grid)
    sigma = [0.0] + [
        material_values(grid.stl_materials[key])[2]
        for key in list(conformal.region_id_to_key.values())[1:]
    ]
    # Per sheet: its solid ID and which solid IDs belong to it.
    ids = np.arange(len(sigma))
    sheets = [(r, ids == r) for r in ids[1:] if not is_conductor[r] and sigma[r] > 0.0]
    if is_conductor.any():  # last: PEC wins
        sheets.append((np.flatnonzero(is_conductor)[0], is_conductor))

    # Per edge component in field layout: the solid ID closing it, -1 if open.
    shape = (grid.Nx, grid.Ny, grid.Nz)
    region = np.full((3, *shape), -1, dtype=np.int64)
    for sheet_region, in_sheet in sheets:
        inside = in_sheet[conformal.region_ids["primal"]]
        closed = np.zeros((3, *shape), dtype=bool)
        cross = np.zeros((3, *shape), dtype=bool)  # per normal axis a
        # Outside the domain counts as sheet: no outside neighbours there.
        padded = np.pad(inside, 1, constant_values=True)
        core = (slice(1, -1),) * 3
        for a, direction in enumerate("xyz"):
            parts = conformal.edge_fractions["primal"][direction]
            start, end = edge_region_ids(grid, "primal", direction)
            pierced = np.zeros(start.shape, dtype=bool)
            has_part = in_sheet[parts.region] & (parts.fraction > 0.0)
            pierced[tuple(parts.index[has_part].T)] = True
            pierced &= ~in_sheet[start] & ~in_sheet[end]
            alpha = np.zeros(start.shape, dtype=np.float32)
            for crossings in (conformal.edge_intersections, conformal.layer_crossings):
                hits = crossings["primal"][direction]
                alpha[tuple(hits.index.T)] = hits.alpha
            node = np.argwhere(pierced)
            node[:, a] += alpha[pierced] >= 0.5
            cross[a][tuple(node.T)] = True
            closed[a][_edges(a)] |= pierced

            outside_low = ~np.roll(padded, 1, a)[core]
            outside_high = ~np.roll(padded, -1, a)[core]
            cross[a] |= inside & outside_low & outside_high

        # An edge along b lies in the crosses at its end nodes normal to the
        # other two axes.
        for b in range(3):
            plane = np.any([cross[a] for a in range(3) if a != b], axis=0)
            closed[b][_edges(b)] |= plane[_edges(b)] | np.roll(plane, -1, b)[_edges(b)]
        region[closed] = sheet_region

    # A face is closed by PEC if its four edges are (ghost edges never are).
    pec = (region >= 0) & is_conductor[region]
    faces = []
    for a in range(3):
        b, c = (axis for axis in range(3) if axis != a)
        faces.append(pec[b] & np.roll(pec[b], -1, c) & pec[c] & np.roll(pec[c], -1, b))
    region = np.concatenate([r.ravel(order="F") for r in region])
    edge = np.flatnonzero(region >= 0)
    face = np.flatnonzero(np.concatenate([f.ravel(order="F") for f in faces]))
    return edge, region[edge], face


def cut_metrics(grid, L, iA, edge, edge_fraction, face, face_fraction):
    """
    Cut the primal metrics L and iA at PEC walls.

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
