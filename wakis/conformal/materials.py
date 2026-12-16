# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Effective materials of the conformal geometry.

Every FIT DOF takes the material of its edge, and at cut edges and faces an
effective material from the measured cut data, which takes precedence over
the node classification: at PEC walls the series value over the
normal parts of an edge (the material of the normal part of a face), and
at normal-normal interfaces the diagonal average of the series (harmonic)
value along the DOF edge and the parallel (arithmetic) value over its face,
weighted by the interface normal.
"""

import numpy as np

from . import intersections, metrics


def region_material_table(grid, eps_r_bg, mu_r_bg, sigma_bg):
    """
    Relative permittivity, permeability and conductivity per solid ID
    (index 0: the background).
    """
    table = np.array(
        [[eps_r_bg, mu_r_bg, sigma_bg]]
        + [grid.stl_materials[key] for key in grid.conformal.region_key_to_id],
        dtype=float,
    )
    return {"eps_r": table[:, 0], "mu_r": table[:, 1], "sigma": table[:, 2]}


def _first_row(row_item, n_items):
    """Position of the first row of every item (each item has a row)."""
    order = np.argsort(row_item, kind="stable")
    return order[np.searchsorted(row_item[order], np.arange(n_items))]


def _edge_parts(grid, region_values, axis, line_grid):
    """
    Cut edges of one DOF component with a field DOF, from their fraction
    rows.

    Returns
    -------
    edge_dof : ndarray of int
        DOF indices within the component of the cut edges (any type: their
        normal and midpoint region also serve an uncut face).
    normal_normal : ndarray of bool
        Edges with all parts in normal materials.
    series : ndarray of float
        Series (harmonic) value along the part of the edge in normal
        materials, open length over the sum of fraction / value; a zero
        value (an insulator for sigma) makes it zero, NaN without an open
        part.
    open_share : ndarray of float
        Fraction of the edge in normal materials.
    midpoint_region : ndarray of int
        Region of the part longer than half the edge, -1 if none (a
        crossing exactly at the midpoint).
    normal : ndarray of float, shape (n, 3)
        Interface normal of the edge (of its first part).
    """
    is_normal, _ = intersections.region_type_flags(grid)
    N = grid.Nx * grid.Ny * grid.Nz
    direction = "xyz"[axis]
    parts = grid.conformal.edge_fractions[line_grid][direction]
    # Dual edges in the boundary planes have no DOF.
    flat = intersections.flat_field_index(
        grid, line_grid, "edge", direction, parts.index
    )
    has_dof = flat >= 0
    region = parts.region[has_dof]
    fraction = parts.fraction[has_dof]
    edge_dof, row_edge = intersections.group_rows(flat[has_dof] - axis * N)
    n = len(edge_dof)

    def per_edge(weights):
        return np.bincount(row_edge, weights=weights, minlength=n)

    in_normal = is_normal[region]
    normal_normal = per_edge(~in_normal) == 0
    values = region_values[region]
    open_share = per_edge(fraction * in_normal)
    # Parts shorter than the snapping tolerance stem from interfaces on node
    # planes (single-precision STL vertices) and are left out of the series
    # value, so that e.g. a 1e-7 insulating part does not zero the
    # conductivity of an otherwise lossy edge; an edge with only such parts
    # keeps all of them.
    significant = in_normal & (fraction > grid.conformal.tol)
    significant |= in_normal & (per_edge(significant) == 0)[row_edge]
    with np.errstate(divide="ignore", invalid="ignore"):
        series = open_share / per_edge(np.where(significant, fraction / values, 0.0))
    series = np.where(per_edge(significant & (values == 0.0)) > 0, 0.0, series)
    series = np.where(open_share > 0.0, series, np.nan)
    midpoint_region = np.full(n, -1, dtype=np.int64)
    longer = fraction > 0.5
    midpoint_region[row_edge[longer]] = region[longer]
    normal = parts.normal[has_dof][_first_row(row_edge, n)]
    return edge_dof, normal_normal, series, midpoint_region, normal, open_share


def _face_parts(grid, region_values, axis, face_grid):
    """
    Normal-normal cut faces of one DOF component, from their fraction rows:
    DOF indices within the component, area-weighted arithmetic (parallel)
    value and interface normal (of the first part).
    """
    is_normal, _ = intersections.region_type_flags(grid)
    N = grid.Nx * grid.Ny * grid.Nz
    parts = grid.conformal.face_fractions[face_grid]
    in_component = parts.face // N == axis
    region = parts.region[in_component]
    fraction = parts.fraction[in_component]
    face_dof, row_face = intersections.group_rows(parts.face[in_component] % N)
    n = len(face_dof)

    def per_face(weights):
        return np.bincount(row_face, weights=weights, minlength=n)

    normal_normal = per_face(~is_normal[region]) == 0
    total = per_face(fraction)
    mean = per_face(fraction / total[row_face] * region_values[region])
    normal = parts.normal[in_component][_first_row(row_face, n)]
    return face_dof[normal_normal], mean[normal_normal], normal[normal_normal]


def _diagonal_material(grid, region_values, axis, line_grid, face_grid, tol=1e-12):
    """
    Diagonal effective material of one DOF component at normal-normal
    interfaces.

    For the DOF component along x_i, with n the interface normal,

        m_ii = n_i^2 * m_perp + (1 - n_i^2) * m_parallel,

    where m_perp is the harmonic (series) value along the DOF edge and
    m_parallel the area-weighted arithmetic (parallel) value over its face:

        eps, sigma: primal edge (perp) and dual face (parallel)
        mu:         dual edge (perp) and primal face (parallel)

    Parameters
    ----------
    region_values : ndarray
        The material value per solid ID.

    Returns
    -------
    dof : ndarray of int
        DOF indices within the component (Fortran order) whose edge or face
        is cut by a normal-normal interface.
    values : ndarray of float
        The diagonal material there; NaN where it cannot be formed.
    """
    shape = (grid.Nx, grid.Ny, grid.Nz)
    edge_dof, edge_nn, edge_series, edge_midpoint, edge_normal, _ = _edge_parts(
        grid, region_values, axis, line_grid
    )
    face_dof, face_mean, face_normal = _face_parts(grid, region_values, axis, face_grid)

    dof = np.union1d(edge_dof[edge_nn], face_dof)
    at_edge = intersections.sparse_lookup(edge_dof, dof)
    at_face = intersections.sparse_lookup(face_dof, dof)
    has_edge = at_edge >= 0
    face_cut = at_face >= 0

    # The DOF's own edge: its end regions, and whether it exists (high ghost
    # E DOFs have none).
    index = np.column_stack(np.unravel_index(dof, shape, order="F"))
    if line_grid == "dual":
        offset = np.ones(3, dtype=np.int64)
        offset[axis] = 0
        index = index + offset
    region_ids = grid.conformal.region_ids[line_grid]
    exists = index[:, axis] < region_ids.shape[axis] - 1
    last = np.array(region_ids.shape) - 1
    node = np.minimum(index, last)
    node_end = np.minimum(index + np.eye(3, dtype=np.int64)[axis], last)
    dof_start = region_ids[tuple(node.T)]
    dof_end = region_ids[tuple(node_end.T)]

    normal = np.where(
        has_edge[:, None],
        intersections.gather_or_fill(edge_normal, at_edge, np.nan),
        intersections.gather_or_fill(face_normal, at_face, np.nan),
    )
    with np.errstate(invalid="ignore"):
        n2 = (normal[:, axis] / np.linalg.norm(normal, axis=1)) ** 2

    # Where only one of edge and face is cut, the uncut one lies in a single
    # region: an uncut edge in its endpoint region, an uncut face in the
    # region of the edge midpoint, which it passes through. A cut edge
    # always takes its measured parts, never its endpoint regions.
    perp = np.where(
        has_edge,
        intersections.gather_or_fill(edge_series, at_edge, np.nan),
        np.where(dof_start == dof_end, region_values[dof_start], np.nan),
    )
    perp = np.where(exists, perp, np.nan)
    # The region holding more than half of the edge holds its midpoint; an
    # uncut edge and a crossing exactly at the midpoint give the start
    # region.
    midpoint = intersections.gather_or_fill(edge_midpoint, at_edge, -1).astype(np.int64)
    midpoint_region = np.where(midpoint >= 0, midpoint, dof_start)
    parallel = np.where(
        face_cut,
        intersections.gather_or_fill(face_mean, at_face, np.nan),
        np.where(exists, region_values[midpoint_region], np.nan),
    )

    cut = np.isfinite(n2)
    n2 = np.clip(n2, 0.0, 1.0)
    values = np.full(len(dof), np.nan)
    both = cut & np.isfinite(perp) & np.isfinite(parallel)
    values[both] = n2[both] * perp[both] + (1.0 - n2[both]) * parallel[both]
    # Purely normal or tangential interfaces need only one of the values.
    pure_normal = cut & np.isfinite(perp) & (1.0 - n2 <= tol)
    values[pure_normal] = perp[pure_normal]
    pure_tangential = cut & np.isfinite(parallel) & (n2 <= tol)
    values[pure_tangential] = parallel[pure_tangential]
    return dof, values


def _assign(target, dof, values):
    """Set the DOFs ``dof`` (Fortran order) of a component array."""
    target[np.unravel_index(dof, target.shape, order="F")] = values


def _endpoint_material(values, is_normal, start, end):
    """
    Material of edges from the regions of their end nodes: the mean over the
    normal-material endpoints, as a conductor endpoint carries no volumetric
    material of the edge.
    """
    only_start = is_normal[start] & ~is_normal[end]
    only_end = is_normal[end] & ~is_normal[start]
    return np.where(
        only_start,
        values[start],
        np.where(only_end, values[end], 0.5 * (values[start] + values[end])),
    )


def _electric_materials(grid, region_values, axis):
    """
    ``eps_r`` and ``sigma`` of the electric DOFs (primal edges) along
    ``axis`` from the edge endpoints and the cut edges, before the diagonal
    correction; interior PEC DOFs get eps_r = inf.
    """
    is_normal, is_conductor = intersections.region_type_flags(grid)
    shape = (grid.Nx, grid.Ny, grid.Nz)
    direction = "xyz"[axis]
    # Ghost edges copy the nearest region IDs; their length is zero.
    start, end = (
        intersections.geometry_array_to_field_component(
            ids, "primal_edge", direction, shape, "nearest"
        )
        for ids in intersections.edge_region_ids(grid, "primal", direction)
    )
    fully_conductor = is_conductor[start] & is_conductor[end]
    component = {}
    for name in ("eps_r", "sigma"):
        component[name] = _endpoint_material(region_values[name], is_normal, start, end)
        # Cut edges with an open part take the series value of their
        # parts in normal materials. The measured parts win over the
        # endpoints: an edge between two conductor nodes stays open
        # across a gap thinner than a cell.
        dof, _, series, _, _, open_share = _edge_parts(
            grid, region_values[name], axis, "primal"
        )
        is_open = open_share > 0.0
        _assign(component[name], dof[is_open], series[is_open])
    fully_conductor[np.unravel_index(dof[is_open], shape, order="F")] = False

    # Interior PEC electric DOFs are eliminated through ieps = 0.
    component["eps_r"][fully_conductor] = np.inf
    component["sigma"][fully_conductor] = 0.0
    return component["eps_r"], component["sigma"]


def _magnetic_materials(grid, region_values, axis, conductor_face, normal_region):
    """
    ``mu_r`` of the magnetic DOFs (dual edges) along ``axis`` from the edge
    endpoints, before the diagonal correction. A DOF whose primal face is
    cut by a conductor takes the material of the normal part of the face
    (``conductor_face`` and ``normal_region`` of ``metrics.conductor_cuts``).
    """
    is_normal, _ = intersections.region_type_flags(grid)
    shape = (grid.Nx, grid.Ny, grid.Nz)
    N = grid.Nx * grid.Ny * grid.Nz
    direction = "xyz"[axis]
    start, end = (
        intersections.geometry_array_to_field_component(
            ids, "dual_edge", direction, shape
        )
        for ids in intersections.edge_region_ids(grid, "dual", direction)
    )
    mu_r = _endpoint_material(region_values["mu_r"], is_normal, start, end)
    in_component = conductor_face // N == axis
    _assign(
        mu_r,
        conductor_face[in_component] % N,
        region_values["mu_r"][normal_region[in_component]],
    )
    return mu_r


def conformal_materials(grid, region_values):
    """
    Effective relative materials of every DOF from the conformal geometry.

    Every DOF first takes the material of its edge endpoints (primal edges
    for E, dual edges for H): the region material if both lie in one region,
    the mean over the normal-material endpoints otherwise, and a conductor
    (eps_r = inf) if both lie in PEC. Measured cut data takes
    precedence over the endpoints: a cut E edge with a part in normal
    materials takes the series value over these parts, also between two
    conductor nodes (a gap thinner than a cell stays open); only E edges
    without such a part are eliminated. H DOFs at faces cut by a conductor
    take the material of the normal part of the face, and normal-normal
    interfaces the diagonal effective material (``_diagonal_material``),
    which takes precedence. Only edges without a listed crossing, which the
    conformal diagnostics warn about, keep the endpoint value at a material
    transition.

    Parameters
    ----------
    grid : GridFIT3D
        Conformal grid with ``edge_fractions`` and ``face_fractions``.
    region_values : dict
        ``eps_r``, ``mu_r`` and ``sigma`` per solid ID
        (``region_material_table``).

    Returns
    -------
    dict
        ``materials[name][direction]``: arrays of shape (Nx, Ny, Nz) for
        ``eps_r``, ``mu_r`` and ``sigma``.
    """
    _, _, conductor_face, _, normal_region = metrics.conductor_cuts(grid)
    materials = {"eps_r": {}, "mu_r": {}, "sigma": {}}
    for axis, direction in enumerate("xyz"):
        eps_r, sigma = _electric_materials(grid, region_values, axis)
        mu_r = _magnetic_materials(
            grid, region_values, axis, conductor_face, normal_region
        )
        component = {"eps_r": eps_r, "sigma": sigma, "mu_r": mu_r}

        # The diagonal approximation at normal-normal interfaces takes
        # precedence; NaN marks DOFs where it cannot be formed.
        for name, line_grid, face_grid in (
            ("eps_r", "primal", "dual"),
            ("sigma", "primal", "dual"),
            ("mu_r", "dual", "primal"),
        ):
            dof, values = _diagonal_material(
                grid, region_values[name], axis, line_grid, face_grid
            )
            valid = np.isfinite(values)
            _assign(component[name], dof[valid], values[valid])
            materials[name][direction] = component[name]
    return materials
