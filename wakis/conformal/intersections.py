# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Shared cut data of the conformal geometry.

A conformal engine (``raytracing.py``) intersects the STL solids with the
primal and dual grid. The result is described by sparse cut data, which is
all the physics (``metrics.py``, ``stabilization.py``, ``materials.py``)
reads:

- ``EdgeFractions``: per grid and direction, one row per part of a cut edge
  in one region, with its share of the edge length (from the engine);
- ``FaceFractions``: per grid, one row per part of a cut face in one
  region, with its share of the face area (from the face split below).

Edges and faces that are not listed lie in the region of their nodes.
Where solids overlap, the fractions describe the material after
precedence (later solids overwrite earlier ones), as in the node
classification; an engine that cannot resolve overlaps must raise an error
instead.
The engine also provides the represented crossing of every cut edge
(``EdgeIntersections``); the grid splits the cut faces along the straight
line between these crossings (``split_faces``, ``face_polygons``), and the
mesh plot draws them. This module further holds the
geometry diagnostics (``edge_diagnostic_masks``, ``report_diagnostics``) and
the mapping of geometry arrays to field DOFs
(``geometry_array_to_field_component``).

Edges are given by their geometry index (i, j, k) within their edge family,
faces by their flat field index (see ``flat_field_index``).
Region IDs are the solid IDs of ``GridFIT3D.conformal.region_ids``, 0 being
the background.

The fractions, positions and normals are stored in single precision
(~1e-7): the cut data lives as long as the grid, and the geometry is
resolved only to the relative tolerance ``conformal_options["tol"]``
(default 1e-3) anyway.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class EdgeFractions:
    """
    Cut edges of one grid (primal or dual) and one direction, one row per
    part of an edge in one region.

    The fractions of the rows of one edge add up to 1; an edge that is not
    listed lies in the region of its two end nodes. On the dual grid only
    edges between normal materials are listed, since conductor walls never
    cut the dual metric. Dual edges in the domain boundary planes are
    included: they have no field DOF but bound the boundary dual faces.

    Attributes
    ----------
    index : ndarray of int32, shape (n, 3)
        Geometry index (i, j, k) of the edge in its edge family, e.g.
        shape (Nx-1, Ny, Nz) for primal x-edges.
    region : ndarray of int, shape (n,)
        Region ID of the part.
    fraction : ndarray of float32, shape (n,)
        Share of the edge length in that region, 0 to 1.
    normal : ndarray of float32, shape (n, 3)
        Unit normal of the interface bounding the part; its sign is not
        used.
    """

    index: np.ndarray
    region: np.ndarray
    fraction: np.ndarray
    normal: np.ndarray

    def __post_init__(self):
        self.index = np.asarray(self.index, dtype=np.int32)
        self.fraction = np.asarray(self.fraction, dtype=np.float32)
        self.normal = np.asarray(self.normal, dtype=np.float32)
        n = len(self.fraction)
        if (
            np.shape(self.index) != (n, 3)
            or len(self.region) != n
            or np.shape(self.normal) != (n, 3)
        ):
            raise ValueError(
                "EdgeFractions needs index (n, 3), region (n,), fraction (n,) "
                "and normal (n, 3)."
            )


@dataclass
class FaceFractions:
    """
    Cut faces of one grid (primal or dual), one row per part of a face in
    one region.

    The fractions of the rows of one face add up to 1; a face that is not
    listed lies in the region of its corners. Where they differ, a surface
    only touches the face along its boundary, and the face lies in the
    region at the centre of the edge piercing it. On the dual grid only
    faces between normal materials are listed.

    Attributes
    ----------
    face : ndarray of int64, shape (m,)
        Flat field index of the face.
    region : ndarray of int, shape (m,)
        Region ID of the part.
    fraction : ndarray of float32, shape (m,)
        Share of the face area in that region, 0 to 1.
    normal : ndarray of float32, shape (m, 3)
        Unit normal of the interface in the face (NaN if unknown); its sign
        is not used.
    """

    face: np.ndarray
    region: np.ndarray
    fraction: np.ndarray
    normal: np.ndarray

    def __post_init__(self):
        self.fraction = np.asarray(self.fraction, dtype=np.float32)
        self.normal = np.asarray(self.normal, dtype=np.float32)
        m = len(self.face)
        if len(self.region) != m or len(self.fraction) != m:
            raise ValueError(
                "FaceFractions needs face, region and fraction of equal length."
            )
        if np.shape(self.normal) != (m, 3):
            raise ValueError("FaceFractions needs normal of shape (m, 3).")


@dataclass
class EdgeIntersections:
    """
    Represented crossings of the cut edges of one grid and one direction
    (optional engine output).

    One crossing per edge, for engines that resolve them (ray tracing):
    the straight-line face split and the mesh plot use them. Dual edges in
    the domain boundary planes are included.

    Attributes
    ----------
    index : ndarray of int32, shape (n, 3)
        Geometry index (i, j, k) of the edge in its edge family, e.g.
        shape (Nx-1, Ny, Nz) for primal x-edges.
    alpha : ndarray of float32, shape (n,)
        Crossing position along the edge, 0 to 1, from its start node.
    normal : ndarray of float32, shape (n, 3)
        Unit normal of the interface at the crossing; its sign is not used.
    """

    index: np.ndarray
    alpha: np.ndarray
    normal: np.ndarray

    def __post_init__(self):
        self.index = np.asarray(self.index, dtype=np.int32)
        self.alpha = np.asarray(self.alpha, dtype=np.float32)
        self.normal = np.asarray(self.normal, dtype=np.float32)
        n = len(self.alpha)
        if np.shape(self.index) != (n, 3) or np.shape(self.normal) != (n, 3):
            raise ValueError(
                "EdgeIntersections needs index (n, 3), alpha (n,) and normal (n, 3)."
            )


def node_coordinates(grid, grid_type):
    """Node coordinates (x, y, z) of the primal or dual grid."""
    if grid_type == "primal":
        return grid.x, grid.y, grid.z
    return grid.tx, grid.ty, grid.tz


def region_type_flags(grid):
    """
    Boolean arrays indexed by region ID: normal material, and conductor
    (PEC).
    """
    types = grid.conformal.region_material_types
    types = np.array([types[r] for r in range(len(types))])
    return types == "normal", types == "pec"


def is_conductor_region(grid, region_id):
    """Whether the region is a conductor (PEC)."""
    return grid.conformal.region_material_types[region_id] == "pec"


def edge_region_ids(grid, grid_type, direction):
    """Start and end region IDs of all edges in one direction (views)."""
    region_ids = grid.conformal.region_ids[grid_type]
    if direction == "x":
        return (region_ids[:-1, :, :], region_ids[1:, :, :])
    if direction == "y":
        return (region_ids[:, :-1, :], region_ids[:, 1:, :])
    return (region_ids[:, :, :-1], region_ids[:, :, 1:])


def flat_field_index(grid, grid_type, kind, direction, index):
    """
    Flat field index of primal/dual edges or faces.

    Parameters
    ----------
    grid : GridFIT3D
    grid_type : {"primal", "dual"}
    kind : {"edge", "face"}
        Edges are given by their direction, faces by their normal.
    direction : {"x", "y", "z"}
    index : array_like of int, shape (..., 3)
        Indices (i, j, k) into the geometry array of that edge or face
        family, e.g. shape (Nx-1, Ny, Nz) for primal x-edges.

    Returns
    -------
    ndarray of int64
        Index into ``Field.array``, ``c * N + i + Nx * (j + Ny * k)`` for
        the field component c of the DOF, or -1 where the edge or face has
        no field DOF (dual edges and faces on the low domain boundary).

    Notes
    -----
    Primal edges and faces carry the E and H DOFs at their own index. The
    dual grid has one more node per axis, starting on the boundary, so the
    midpoint between primal nodes i and i+1 is dual node i+1: the dual
    x-edge (i, j+1, k+1) belongs to Hx(i, j, k), the dual x-face
    (i+1, j, k) to Ex(i, j, k), and likewise for y and z.
    """
    axis = "xyz".index(direction)
    offset = np.zeros(3, dtype=np.int64)
    if grid_type == "dual" and kind == "edge":
        offset[:] = 1
        offset[axis] = 0
    elif grid_type == "dual":
        offset[axis] = 1

    field = np.asarray(index, dtype=np.int64) - offset
    shape = np.array([grid.Nx, grid.Ny, grid.Nz])
    valid = np.all((field >= 0) & (field < shape), axis=-1)
    flat = (
        axis * grid.Nx * grid.Ny * grid.Nz
        + field[..., 0]
        + grid.Nx * (field[..., 1] + grid.Ny * field[..., 2])
    )
    return np.where(valid, flat, -1)


def group_rows(keys):
    """
    Group fraction rows by their item (edge or face): the sorted unique
    keys and, per row, the position of its item among them. Sums over the
    rows of an item (``np.bincount`` with this position) add the rows in
    their order.
    """
    return np.unique(keys, return_inverse=True)


def sparse_lookup(keys, query):
    """Positions of ``query`` in the (unsorted, unique) ``keys``, -1 where
    absent."""
    if len(keys) == 0:
        return np.full(np.shape(query), -1, dtype=np.int64)
    order = np.argsort(keys)
    position = np.minimum(np.searchsorted(keys[order], query), len(keys) - 1)
    return np.where(keys[order][position] == query, order[position], -1)


def gather_or_fill(values, position, fill):
    """``values[position]``, and ``fill`` where ``position`` is -1."""
    result = np.full((len(position),) + np.shape(values)[1:], fill, dtype=float)
    found = position >= 0
    result[found] = values[position[found]]
    return result


def normal_normal_edge_mask(grid, grid_type, direction):
    """Edges whose two endpoints lie in different normal-material regions."""
    start, end = edge_region_ids(grid, grid_type, direction)
    is_normal, _ = region_type_flags(grid)
    return (start != end) & is_normal[start] & is_normal[end]


def _face_corners(grid, grid_type, face, a, b):
    """
    Corners of the faces, counter-clockwise about the face normal
    (e_a x e_b = e_n), so that boundary edge m runs from corner m to corner
    m + 1. Returns their coordinates (n, 4, 3) and region IDs (n, 4).
    """
    coordinates = node_coordinates(grid, grid_type)
    region_ids = grid.conformal.region_ids[grid_type]
    unit = np.eye(3, dtype=np.int64)
    corner_index = np.stack(
        [face, face + unit[a], face + unit[a] + unit[b], face + unit[b]], axis=1
    )
    corners = np.stack(
        [coordinates[d][corner_index[:, :, d]] for d in range(3)], axis=-1
    )
    corner_regions = region_ids[
        corner_index[:, :, 0], corner_index[:, :, 1], corner_index[:, :, 2]
    ]
    return corners, corner_regions


def _boundary_cut_points(grid, grid_type, face, a, b, corners, edges):
    """
    Cut points of the four boundary edges of the faces, from the
    ``EdgeIntersections`` ``edges``. Returns their position (n, 4, 3), their
    boundary parameter m + t (n, 4), with t measured from corner m, and the
    interface normal (n, 4, 3). An uncut boundary edge gives a NaN position
    and normal and an infinite parameter.
    """
    shape = np.array(grid.conformal.region_ids[grid_type].shape)
    unit = np.eye(3, dtype=np.int64)
    # The four boundary edges: their axis, geometry index, and whether
    # they run along the boundary direction (forward) or against it.
    boundary = ((a, face, True), (b, face + unit[a], True),
                (a, face + unit[b], False), (b, face, False))  # fmt: skip
    points = np.full((len(face), 4, 3), np.nan)
    parameter = np.full((len(face), 4), np.inf)
    normals = np.full((len(face), 4, 3), np.nan)
    for m, (axis, index, forward) in enumerate(boundary):
        # Look the boundary edges up among the cut edges of their axis,
        # sorted by raveled geometry index.
        cut = edges["xyz"[axis]]
        edge_shape = shape - unit[axis]
        key = np.ravel_multi_index(cut.index.T, edge_shape)
        order = np.argsort(key)
        position = sparse_lookup(key[order], np.ravel_multi_index(index.T, edge_shape))
        found = position >= 0
        row = order[position[found]]
        alpha = np.full(len(face), np.nan)
        alpha[found] = cut.alpha[row]
        normals[found, m] = cut.normal[row]

        start, end = (m, (m + 1) % 4) if forward else ((m + 1) % 4, m)
        points[:, m] = corners[:, start] + alpha[:, None] * (
            corners[:, end] - corners[:, start]
        )
        t = alpha if forward else 1.0 - alpha
        parameter[:, m] = np.where(np.isfinite(alpha), m + t, np.inf)
    return points, parameter, normals


def _merge_cut_points(points, parameter, corners):
    """
    Merge the cut points of two edges at their shared corner into one.

    Going along the boundary, a point joins the first earlier group whose
    first point lies within the tolerance. Returns the position (n, 4, 3)
    and boundary parameter (n, 4) of each group, in boundary order, and
    the number of groups (n,).
    """
    n = len(points)
    length = np.linalg.norm(np.roll(corners, -1, axis=1) - corners, axis=2)
    tolerance = 1e-8 * np.max(length, axis=1)
    order = np.argsort(parameter, axis=1, kind="stable")
    rows = np.arange(n)[:, None]
    sorted_points = points[rows, order]
    sorted_parameter = parameter[rows, order]
    group_point = np.full((n, 4, 3), np.nan)
    group_parameter = np.full((n, 4), np.inf)
    n_groups = np.zeros(n, dtype=np.int64)
    for k in range(4):
        valid = np.isfinite(sorted_parameter[:, k])
        distance = np.linalg.norm(group_point - sorted_points[:, k, None], axis=2)
        matches = (distance <= tolerance[:, None]) & (
            np.arange(4)[None, :] < n_groups[:, None]
        )
        new_group = valid & ~matches.any(axis=1)
        target = n_groups[new_group]
        group_point[new_group, target] = sorted_points[new_group, k]
        group_parameter[new_group, target] = sorted_parameter[new_group, k]
        n_groups += new_group
    return group_point, group_parameter, n_groups


def _single_region(side, corner_regions):
    """
    Region of the first corner on each side, and whether the side has
    corners that all share it.
    """
    first_corner = np.argmax(side, axis=1)[:, None]
    first = np.take_along_axis(corner_regions, first_corner, axis=1)[:, 0]
    uniform = np.all(~side | (corner_regions == first[:, None]), axis=1)
    return side.any(axis=1) & uniform, first


def _polygon_area(vertices, a, b):
    """Polygon area in the a-b face plane (shoelace); repeated vertices add
    nothing."""
    u, v = vertices[:, :, a], vertices[:, :, b]
    return np.abs(
        0.5
        * (
            np.sum(u * np.roll(v, -1, axis=1), axis=1)
            - np.sum(v * np.roll(u, -1, axis=1), axis=1)
        )
    )


def _side_vertices(side, key, first, last, corners):
    """
    Polygon of one side: the cut point ``first``, the corners of the side in
    boundary order (sorted by ``key``) and the cut point ``last``. Unused
    corner slots repeat the previous vertex and add no area.
    """
    order = np.argsort(np.where(side, key, np.inf), axis=1, kind="stable")
    chosen = np.take_along_axis(side, order, axis=1)
    middle = np.take_along_axis(corners, order[:, :, None], axis=1)
    vertices = np.empty_like(middle)
    previous = first
    for k in range(4):
        vertices[:, k] = np.where(chosen[:, k, None], middle[:, k], previous)
        previous = vertices[:, k]
    return np.concatenate([first[:, None], vertices, last[:, None]], axis=1)


def _split_along_line(corners, corner_regions, normals, start, end, a, b):
    """
    Split faces with two distinct cut points along the straight line
    between them.

    ``start`` and ``end`` hold the boundary parameter and position of the
    first and second cut point. A face is split when each side holds
    corners of a single region, the two regions differ and both sides have
    an area. Returns the mask of the split faces and, for these, the
    ``regions``, ``fractions``, ``vertices`` and ``normal`` of
    ``face_polygons``.
    """
    (t_start, p_start), (t_end, p_end) = start, end
    # Side A runs from the first cut point to the second through the
    # corners between them, side B on through the remaining corners.
    corner_number = np.arange(4)[None, :]
    side_a = (corner_number > t_start[:, None]) & (corner_number < t_end[:, None])
    side_b = (corner_number > t_end[:, None]) | (corner_number < t_start[:, None])
    uniform_a, region_side_a = _single_region(side_a, corner_regions)
    uniform_b, region_side_b = _single_region(side_b, corner_regions)

    face_area = _polygon_area(corners, a, b)
    # Side B runs on through the corners after the second cut point and
    # then, past the boundary start, through those before the first.
    key_b = np.where(corner_number > t_end[:, None], corner_number, corner_number + 4)
    vertices_a = _side_vertices(side_a, corner_number, p_start, p_end, corners)
    vertices_b = _side_vertices(side_b, key_b, p_end, p_start, corners)
    area_a = _polygon_area(vertices_a, a, b)
    area_b = _polygon_area(vertices_b, a, b)

    valid = (
        uniform_a
        & uniform_b
        & (region_side_a != region_side_b)
        & (area_a > 1e-12 * face_area)
        & (area_b > 1e-12 * face_area)
    )
    # Order the two sides by region ID.
    swap = (region_side_a > region_side_b)[valid]
    regions = np.stack([region_side_a, region_side_b], axis=1)[valid]
    fractions = np.stack([area_a, area_b], axis=1)[valid] / face_area[valid, None]
    vertices = np.stack([vertices_a, vertices_b], axis=1)[valid]
    regions[swap] = regions[swap, ::-1]
    fractions[swap] = fractions[swap, ::-1]
    vertices[swap] = vertices[swap, ::-1]
    mean_normal = np.nanmean(normals[valid], axis=1)
    norm = np.linalg.norm(mean_normal, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        normal = np.where(norm > 0.0, mean_normal / norm, np.nan)
    return valid, {
        "regions": regions,
        "fractions": fractions,
        "vertices": vertices,
        "normal": normal,
    }


def face_polygons(grid, grid_type, face_direction, face, edges):
    """
    Split faces of one grid along the straight line between their cut points.

    The cut points of the four boundary edges are found, points at a shared
    corner are merged, and a face with exactly two distinct cut points is
    split when each side holds corners of a single region and the two
    regions differ. The interface normal of a face is the mean normal at its
    cut points. ``split_faces`` uses this for all faces of a grid, the mesh
    plot for the faces of one plane.

    Parameters
    ----------
    grid : GridFIT3D
    grid_type : {"primal", "dual"}
    face_direction : {"x", "y", "z"}
        Normal direction of the faces.
    face : ndarray of int, shape (n, 3)
        Geometry indices of the faces (index of their lowest corner).
    edges : dict
        ``EdgeIntersections`` of this grid per direction.

    Returns
    -------
    dict
        For the split faces only: ``position`` (n_split,) into ``face``;
        ``regions`` (n_split, 2), the region IDs of both sides in
        increasing order; ``fractions`` (n_split, 2), their area fractions;
        ``vertices`` (n_split, 2, 6, 3), the polygon of each side, padded by
        repeating vertices; ``normal`` (n_split, 3), NaN where no cut edge
        carries a normal.
    """
    face = np.asarray(face, dtype=np.int64).reshape(-1, 3)
    normal_axis = "xyz".index(face_direction)
    a, b = (normal_axis + 1) % 3, (normal_axis + 2) % 3

    corners, corner_regions = _face_corners(grid, grid_type, face, a, b)
    points, parameter, normals = _boundary_cut_points(
        grid, grid_type, face, a, b, corners, edges
    )
    point, parameter, n_points = _merge_cut_points(points, parameter, corners)
    two = np.flatnonzero(n_points == 2)
    valid, split = _split_along_line(
        corners[two],
        corner_regions[two],
        normals[two],
        (parameter[two, 0], point[two, 0]),
        (parameter[two, 1], point[two, 1]),
        a,
        b,
    )
    return {"position": two[valid], **split}


def _faces_next_to_cut_edges(shape, normal_axis, edges):
    """
    Geometry indices of the faces normal to ``normal_axis`` that border a
    cut edge, unique and sorted; ``shape`` is the node shape of the grid.
    """
    a, b = (normal_axis + 1) % 3, (normal_axis + 2) % 3
    face_shape = shape - 1
    face_shape[normal_axis] += 1
    # An edge along a borders the faces at its own index and one below
    # along b, and vice versa.
    candidates = []
    for edge_axis, other in ((a, b), (b, a)):
        for shift in (0, -1):
            face = edges["xyz"[edge_axis]].index.copy()
            face[:, other] += shift
            inside = np.all((face >= 0) & (face < face_shape), axis=1)
            candidates.append(face[inside])
    return np.unique(np.concatenate(candidates), axis=0)


def split_faces(grid, grid_type, edges):
    """
    Split the faces of one grid along the cut points of their edges.

    Every face next to a cut edge is split with ``face_polygons``. This is
    the same for every backend: the cut lengths and the cut areas then
    describe the same geometry.

    Parameters
    ----------
    grid : GridFIT3D
    grid_type : {"primal", "dual"}
    edges : dict
        ``EdgeIntersections`` of this grid per direction.

    Returns
    -------
    FaceFractions
        Two rows per split face, the lower region ID first.
    """
    shape = np.array(grid.conformal.region_ids[grid_type].shape)
    records = {"face": [], "regions": [], "fraction_a": [], "normal": []}
    for normal_axis, face_direction in enumerate("xyz"):
        face = _faces_next_to_cut_edges(shape, normal_axis, edges)
        split = face_polygons(grid, grid_type, face_direction, face, edges)
        records["face"].append(
            flat_field_index(
                grid, grid_type, "face", face_direction, face[split["position"]]
            )
        )
        records["regions"].append(split["regions"])
        records["fraction_a"].append(split["fractions"][:, 0])
        records["normal"].append(split["normal"])

    # Faces without a field DOF (dual faces on the low domain boundary) are
    # not listed.
    face = np.concatenate(records["face"]).astype(np.int64)
    keep = face >= 0
    regions = np.concatenate(records["regions"])[keep]
    fraction_a = np.concatenate(records["fraction_a"])[keep]
    normal = np.concatenate(records["normal"])[keep]
    dtype = grid.conformal.region_ids[grid_type].dtype
    return FaceFractions(
        face=np.repeat(face[keep], 2),
        region=regions.reshape(-1).astype(dtype),
        fraction=np.column_stack((fraction_a, 1.0 - fraction_a)).reshape(-1),
        normal=np.repeat(normal, 2, axis=0),
    )


def edge_diagnostic_masks(grid, grid_type, direction):
    """
    Edges on which the conformal geometry is approximated or unreliable.

    The backend stores them in ``grid.conformal.diagnostics[grid_type]
    [direction]`` as geometry indices (n, 3) under ``"thin_feature"``
    (material structure thinner than the mesh) and ``"inconsistent"``
    (STL crossings and node classification disagree, e.g. open
    surfaces). Returns both as boolean edge masks.
    """
    start, _ = edge_region_ids(grid, grid_type, direction)
    masks = []
    for key in ("thin_feature", "inconsistent"):
        mask = np.zeros(start.shape, dtype=bool)
        index = grid.conformal.diagnostics[grid_type][direction][key]
        mask[tuple(index.T)] = True
        masks.append(mask)
    return tuple(masks)


def report_diagnostics(diagnostics, verbose):
    """
    Print, if ``verbose``, the edges with geometry thinner than the mesh
    resolution, edges where the STL crossings and point classification
    disagree, and edges where a background gap between two solids was
    closed.

    ``diagnostics[grid_type][direction]`` holds the ``thin_feature``,
    ``inconsistent`` and ``closed_gap`` edges of the backend as geometry
    indices (n, 3).
    """
    if not verbose:
        return
    counts = {"thin_feature": 0, "inconsistent": 0, "closed_gap": 0}
    for grid_type in ("primal", "dual"):
        for direction in ("x", "y", "z"):
            for key in counts:
                counts[key] += len(diagnostics[grid_type][direction][key])

    messages = []
    if counts["thin_feature"]:
        messages.append(
            f"{counts['thin_feature']} edges contain material layers thinner "
            "than the mesh resolution; their edge lengths include the layers, "
            "but the face areas use at most one interface per edge. Refine "
            "the mesh there if these layers matter."
        )
    if counts["inconsistent"]:
        messages.append(
            f"{counts['inconsistent']} edges have STL crossings that disagree "
            "with the grid point classification and receive no or an ambiguous "
            "conformal correction. Check that the STL solids are closed "
            "and not tangent to grid points."
        )
    if counts["closed_gap"]:
        messages.append(
            f"{counts['closed_gap']} edges cross a background gap thinner than "
            "the mesh between two different solids, e.g. a wall shared by two "
            "STL solids; the gap is closed. Define a thin gap that matters as "
            "an STL solid."
        )
    for message in messages:
        print(f"[!] Conformal geometry: {message}")


# Geometry array -> stored DOF mapping (symmetric FIT stencil)
#
# Nx, Ny, Nz count primal nodes. Every field component stores Nx * Ny * Nz
# values; entries without a geometric counterpart are zero-size ghost DOFs
# on the high side (L = 0 or iA = 0).
#
#   primal x-edge (Nx-1, Ny,   Nz  )  (i,j,k)     -> Ex(i,j,k)
#   primal x-face (Nx,   Ny-1, Nz-1)  (i,j,k)     -> Hx(i,j,k)
#   dual   x-edge (Nx,   Ny+1, Nz+1)  (i,j+1,k+1) -> Hx(i,j,k)
#   dual   x-face (Nx+1, Ny,   Nz  )  (i+1,j,k)   -> Ex(i,j,k)
#
# and cyclically for y and z (see flat_field_index).


def geometry_array_to_field_component(values, kind, direction, shape, fill_value=None):
    """
    Map a full primal/dual edge or face array to stored DOFs.

    ``kind`` is "primal_edge", "primal_face", "dual_edge" or "dual_face",
    ``shape`` the field component shape (Nx, Ny, Nz). Ghost DOFs without a
    geometric counterpart get ``fill_value``: None (default) gives False for
    boolean and NaN for floating-point arrays, "nearest" copies the nearest
    stored value (used for region IDs), any scalar is used as it is.
    """
    values = np.asarray(values)
    offset = [0, 0, 0]
    if kind == "dual_edge":
        offset = [1, 1, 1]
        offset["xyz".index(direction)] = 0
    elif kind == "dual_face":
        offset["xyz".index(direction)] = 1

    oi, oj, ok = offset
    source = values[oi : oi + shape[0], oj : oj + shape[1], ok : ok + shape[2]]

    if source.shape == tuple(shape):
        return source.copy()

    if isinstance(fill_value, str) and fill_value == "nearest":
        padding = [(0, n - m) for n, m in zip(shape, source.shape)]
        return np.pad(source, padding, mode="edge")

    if fill_value is None:
        if values.dtype == bool:
            fill_value = False
        elif np.issubdtype(values.dtype, np.floating):
            fill_value = np.nan
        else:
            raise ValueError(
                f"Ghost DOFs of a {values.dtype} array need an explicit "
                "fill_value (a constant or 'nearest')."
            )

    dtype = np.result_type(values.dtype, np.asarray(fill_value).dtype)
    result = np.full(shape, fill_value, dtype=dtype)
    result[: source.shape[0], : source.shape[1], : source.shape[2]] = source
    return result
