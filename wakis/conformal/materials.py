# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Effective materials of the conformal geometry.

Every FIT DOF takes the material of its edge, and at cut edges and faces an
effective material: the material of the normal part at PEC/SIBC walls, and
at normal-normal interfaces the diagonal average of the series (harmonic)
value along the DOF edge and the parallel (arithmetic) value over its face,
weighted by the interface normal.
"""

import numpy as np

from .intersections import (
    _gather,
    _sparse_lookup,
    cut_edge_regions,
    geometry_array_to_field_component,
)
from .metrics import conductor_cuts


def region_material_table(grid, eps_r_bg, mu_r_bg, sigma_bg):
    """
    Relative permittivity, permeability and conductivity per solid ID
    (index 0: the background).
    """
    table = np.array(
        [[eps_r_bg, mu_r_bg, sigma_bg]]
        + [grid.stl_materials[key] for key in grid.region_key_to_id],
        dtype=float,
    )
    return {"eps_r": table[:, 0], "mu_r": table[:, 1], "sigma": table[:, 2]}


def _harmonic_mean(alpha, start_values, end_values):
    """
    Series average along an edge, ``alpha`` of it in the start region.
    A zero value (an insulator for sigma) makes the average zero.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = 1.0 / (alpha / start_values + (1.0 - alpha) / end_values)
    return np.where((start_values == 0.0) | (end_values == 0.0), 0.0, mean)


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
    N = grid.Nx * grid.Ny * grid.Nz
    is_normal, _ = grid._region_type_flags()

    # Cut edges of this component (any type: their normal and position also
    # serve an uncut face) and the normal-normal ones among them.
    direction = "xyz"[axis]
    edges = grid.edge_intersections[line_grid][direction]
    # Dual edges in the boundary planes have no DOF.
    flat = grid._flat_field_index(line_grid, "edge", direction, edges.index)
    has_dof = flat >= 0
    edge_dof = flat[has_dof] - axis * N
    edge_alpha = edges.alpha[has_dof]
    edge_normal = edges.normal[has_dof]
    start, end = cut_edge_regions(grid, line_grid, direction, edges.index[has_dof])
    edge_nn = is_normal[start] & is_normal[end]

    # Normal-normal cut faces of this component.
    faces = grid.face_intersections[face_grid]
    face_nn = (
        (faces.face // N == axis)
        & is_normal[faces.region_a]
        & is_normal[faces.region_b]
    )
    face_dof = faces.face[face_nn] % N
    fraction_a = faces.fraction_a[face_nn]
    fraction_b = 1.0 - fraction_a
    total = fraction_a + fraction_b
    face_mean = (
        fraction_a / total * region_values[faces.region_a[face_nn]]
        + fraction_b / total * region_values[faces.region_b[face_nn]]
    )
    face_normal = faces.normal[face_nn]

    dof = np.union1d(edge_dof[edge_nn], face_dof)
    at_edge = _sparse_lookup(edge_dof, dof)
    at_face = _sparse_lookup(face_dof, dof)
    has_edge = at_edge >= 0
    line_cut = _gather(edge_nn, at_edge, False).astype(bool)
    face_cut = at_face >= 0

    # The DOF's own edge: its end regions, and whether it exists (high ghost
    # E DOFs have none).
    index = np.column_stack(np.unravel_index(dof, shape, order="F"))
    if line_grid == "dual":
        offset = np.ones(3, dtype=np.int64)
        offset[axis] = 0
        index = index + offset
    region_ids = grid.region_ids[line_grid]
    exists = index[:, axis] < region_ids.shape[axis] - 1
    last = np.array(region_ids.shape) - 1
    node = np.minimum(index, last)
    node_end = np.minimum(index + np.eye(3, dtype=np.int64)[axis], last)
    dof_start = region_ids[tuple(node.T)]
    dof_end = region_ids[tuple(node_end.T)]

    alpha = _gather(edge_alpha, at_edge, np.nan)
    normal = np.where(
        has_edge[:, None],
        _gather(edge_normal, at_edge, np.nan),
        _gather(face_normal, at_face, np.nan),
    )
    with np.errstate(invalid="ignore"):
        n2 = (normal[:, axis] / np.linalg.norm(normal, axis=1)) ** 2

    # Where only one of edge and face is cut, the uncut one lies in a single
    # region: an uncut edge in its endpoint region, an uncut face in the
    # region of the edge midpoint, which it passes through.
    perp = np.where(
        line_cut,
        _harmonic_mean(alpha, region_values[dof_start], region_values[dof_end]),
        np.where(dof_start == dof_end, region_values[dof_start], np.nan),
    )
    perp = np.where(exists, perp, np.nan)
    # Crossing before the midpoint (alpha < 0.5): midpoint in the end region.
    # NaN alpha (uncut edge) compares False and selects the start region.
    midpoint_region = np.where(alpha < 0.5, dof_end, dof_start)
    parallel = np.where(
        face_cut,
        _gather(face_mean, at_face, np.nan),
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


def conformal_materials(grid, region_values):
    """
    Effective relative materials of every DOF from the conformal geometry.

    Every DOF first takes the material of its edge endpoints (primal edges
    for E, dual edges for H): the region material if both lie in one region,
    the mean over the normal-material endpoints otherwise, and a conductor
    (eps_r = inf) if both lie in PEC/SIBC; at a cut E edge this is already
    the material of its normal part. H DOFs at faces cut by a conductor take
    the material of the normal part of the face, and normal-normal
    interfaces the diagonal effective material (``_diagonal_material``),
    which takes precedence. Only edges without a listed crossing, which the
    conformal diagnostics warn about, keep the endpoint value at a material
    transition.

    Parameters
    ----------
    grid : GridFIT3D
        Conformal grid with ``edge_intersections`` and ``face_intersections``.
    region_values : dict
        ``eps_r``, ``mu_r`` and ``sigma`` per solid ID
        (``region_material_table``).

    Returns
    -------
    dict
        ``materials[name][direction]``: arrays of shape (Nx, Ny, Nz) for
        ``eps_r``, ``mu_r`` and ``sigma``.
    """
    is_normal, is_conductor = grid._region_type_flags()
    shape = (grid.Nx, grid.Ny, grid.Nz)
    N = grid.Nx * grid.Ny * grid.Nz

    def endpoint_material(name, start, end):
        # A conductor endpoint carries no volumetric material of the edge.
        values = region_values[name]
        only_start = is_normal[start] & ~is_normal[end]
        only_end = is_normal[end] & ~is_normal[start]
        return np.where(
            only_start,
            values[start],
            np.where(only_end, values[end], 0.5 * (values[start] + values[end])),
        )

    def assign(target, dof, values):
        target[np.unravel_index(dof, shape, order="F")] = values

    # H DOFs at faces cut by a conductor: material of the normal part.
    _, _, conductor_face, _, normal_region = conductor_cuts(grid)

    materials = {"eps_r": {}, "mu_r": {}, "sigma": {}}
    for axis, direction in enumerate("xyz"):
        # Electric DOFs: primal edges. Ghost edges copy the nearest region
        # IDs; their length is zero.
        start, end = grid._get_edge_region_ids("primal", direction)
        start = geometry_array_to_field_component(
            start, "primal_edge", direction, shape, "nearest"
        )
        end = geometry_array_to_field_component(
            end, "primal_edge", direction, shape, "nearest"
        )
        fully_conductor = is_conductor[start] & is_conductor[end]
        for name in ("eps_r", "sigma"):
            materials[name][direction] = endpoint_material(name, start, end)

        # Interior PEC/SIBC electric DOFs are eliminated through ieps = 0.
        materials["eps_r"][direction][fully_conductor] = np.inf
        materials["sigma"][direction][fully_conductor] = 0.0

        # Magnetic DOFs: dual edges, conductor cuts through primal faces.
        start, end = grid._get_edge_region_ids("dual", direction)
        start = geometry_array_to_field_component(start, "dual_edge", direction, shape)
        end = geometry_array_to_field_component(end, "dual_edge", direction, shape)
        materials["mu_r"][direction] = endpoint_material("mu_r", start, end)
        in_component = conductor_face // N == axis
        assign(
            materials["mu_r"][direction],
            conductor_face[in_component] % N,
            region_values["mu_r"][normal_region[in_component]],
        )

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
            assign(materials[name][direction], dof[valid], values[valid])

    return materials
