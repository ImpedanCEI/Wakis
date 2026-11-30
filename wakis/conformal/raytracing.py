# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Ray-tracing engine of the conformal geometry.

Every primal grid line, and every dual grid line holding an edge between two
normal materials, is intersected exactly with the STL triangles (VTK
``IntersectWithLine``). Per edge, the crossings are grouped, checked against
the node classification and reduced to one represented crossing. The result
is the shared cut data of ``intersections.py`` (``EdgeIntersections`` per
grid and direction) plus the geometry diagnostics; the faces are split in
``intersections.py``.

The entry point is ``trace_intersections(grid)``, called by
``GridFIT3D._build_intersections`` for ``conformal_method="raytracing"``.

Limits: faces are split along one straight line between two cut points, so
a face pierced by an edge or tip of a solid, or crossed by two separate
pieces of a surface, gets an approximate area. Dual grid lines are traced
only where neighbouring nodes lie in different regions: a dual edge that
passes through a solid with both end nodes outside it is not seen, and not
reported. ``tests/test_022_conformal_geometry.py`` marks both cases as
expected failures.
"""

import numpy as np

# Import only the needed VTK modules: the full ``import vtk`` loads modules
# whose factory overrides can change the results of PyVista filters used
# elsewhere in Wakis (see ImpedanCEI/Wakis#123).
from vtkmodules.vtkCommonCore import vtkIdList, vtkPoints
from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator

from .intersections import (
    EdgeFractions,
    EdgeIntersections,
    normal_normal_edge_mask,
)


def _trace_grid_line(
    grid,
    grid_type,
    direction,
    transverse_index,
    surfaces,
    alpha_tolerance=1e-8,
):
    """
    Trace one complete primal or dual grid line through all STL surfaces.

    ``surfaces`` maps region ID -> (STL surface, VTK cell locator).
    Returns all geometric intersections, already assigned to their
    corresponding grid edges.
    """
    coordinates = grid._get_grid_coordinates(grid_type)
    axis = "xyz".index(direction)
    axis_coordinates = np.asarray(coordinates[axis], dtype=float)

    # Extend the line beyond the grid so that hits on the outer grid
    # points are found.
    line_extension = np.min(np.diff(axis_coordinates))
    transverse_axes = [a for a in range(3) if a != axis]
    start_point = np.empty(3)
    for a, t in zip(transverse_axes, transverse_index):
        start_point[a] = coordinates[a][t]
    end_point = start_point.copy()
    start_point[axis] = axis_coordinates[0] - line_extension
    end_point[axis] = axis_coordinates[-1] + line_extension

    edge_hits = {}
    n_edges = len(axis_coordinates) - 1

    for surface_id, (locator, normals) in surfaces.items():
        vtk_points = vtkPoints()
        vtk_cell_ids = vtkIdList()
        locator.IntersectWithLine(
            start_point, end_point, 1e-8, vtk_points, vtk_cell_ids
        )
        n_hits = vtk_points.GetNumberOfPoints()
        if n_hits == 0:
            continue

        coordinate = np.array([vtk_points.GetPoint(n)[axis] for n in range(n_hits)])
        cell_ids = [vtk_cell_ids.GetId(n) for n in range(n_hits)]

        # Edge containing each hit; a hit exactly on the last grid point
        # belongs to the final edge. Hits on the line extension beyond
        # the grid are dropped.
        edge = np.searchsorted(axis_coordinates, coordinate, side="right") - 1
        edge = np.minimum(edge, n_edges - 1)
        start = axis_coordinates[np.maximum(edge, 0)]
        alpha = (coordinate - start) / (
            axis_coordinates[np.maximum(edge, 0) + 1] - start
        )
        inside = (
            (edge >= 0) & (alpha >= -alpha_tolerance) & (alpha <= 1.0 + alpha_tolerance)
        )

        for n in np.nonzero(inside)[0]:
            edge_alphas = [(int(edge[n]), float(np.clip(alpha[n], 0.0, 1.0)))]
            # A hit on a grid node (within the STL tolerance) belongs to
            # both edges at that node.
            if edge_alphas[0][1] <= grid.stl_tol and edge[n] > 0:
                edge_alphas.append((int(edge[n]) - 1, 1.0))
            elif edge_alphas[0][1] >= 1.0 - grid.stl_tol and edge[n] < n_edges - 1:
                edge_alphas.append((int(edge[n]) + 1, 0.0))
            for edge_axis_index, edge_alpha in edge_alphas:
                edge_index = list(transverse_index)
                edge_index.insert(axis, edge_axis_index)
                hit = {
                    "alpha": edge_alpha,
                    "surface_id": int(surface_id),
                    "cell_id": int(cell_ids[n]),
                    "normal": normals[cell_ids[n]],
                }
                edge_hits.setdefault(tuple(edge_index), []).append(hit)

    return edge_hits


def _group_crossings(hits, axis, node_tolerance, alpha_tolerance=1e-8):
    """
    Group the STL hits of one edge by position and keep the crossings.

    Hits within ``alpha_tolerance`` belong to one geometric point (a
    line through a shared triangle edge or vertex, or coincident
    surfaces of different solids). A surface crosses the edge there if
    its facet normals have a component along the edge, all with the same
    sign. Hits of a surface lying in the line (no component) or touching
    it (both signs: the line enters and leaves at the same point, e.g.
    tangent to a cylinder) are dropped, and so are groups left empty. A
    touch on a grid node (within ``node_tolerance`` of an edge end) is
    kept; the caller drops it if it contradicts the node classification.
    """

    def position(hit):
        # Hits within the node tolerance of an edge end are on that node.
        if hit["alpha"] <= node_tolerance:
            return 0.0
        if hit["alpha"] >= 1.0 - node_tolerance:
            return 1.0
        return hit["alpha"]

    hits = sorted(hits, key=position)
    groups = [[hits[0]]]

    for hit in hits[1:]:
        reference = np.mean([position(grouped) for grouped in groups[-1]])
        if abs(position(hit) - reference) <= alpha_tolerance:
            groups[-1].append(hit)
        else:
            groups.append([hit])

    # VTK can report a hit for a facet coplanar with the grid line (e.g.
    # an axis-aligned wall on a grid plane), and a line grazing a curved
    # surface hits the facets on both sides of the contact. Counted as
    # crossings, both would toggle inside/outside wrongly. The normals
    # are unit vectors, so 1e-8 separates "line in the facet plane up to
    # rounding" from any real tilt.
    crossings = []
    for group in groups:
        signs = {}
        for hit in group:
            if abs(hit["normal"][axis]) > 1e-8:
                signs.setdefault(hit["surface_id"], set()).add(hit["normal"][axis] > 0)
        # A touch on a grid node is kept: the node classification may
        # put the node inside, and the consistency check drops it if not.
        at_node = not (node_tolerance < group[0]["alpha"] < 1.0 - node_tolerance)
        crossing = [
            hit
            for hit in group
            if len(signs.get(hit["surface_id"], ())) == 1
            or (at_node and hit["surface_id"] in signs)
        ]
        if crossing:
            crossings.append(crossing)
    return crossings


# Interior pieces of an edge shorter than this fraction of the edge and
# bounded by the surfaces of two different STL solids are not treated as
# material of their own: coincident surfaces (the same wall triangulated
# twice) leave such slivers. Measured spreads of coincident surfaces are a
# few percent of an edge. Pieces bounded twice by the same surface are real
# thin layers (a coating, a clipped corner) and are kept.
_SLIVER_FRACTION = 0.1


def _resolve_edge_interfaces(crossing_groups, start_inside):
    """
    Reconstruct the material along one edge and return its interfaces.

    Every crossing of a solid's surface toggles whether the edge is
    inside that solid; the material at a point is the last-listed solid
    containing it (later solids overwrite earlier ones), or the
    background. Interior pieces shorter than ``_SLIVER_FRACTION`` of the
    edge between the surfaces of two different solids (coincident walls)
    are removed, so that their two bounding crossings form a single
    interface. Crossings of surfaces covered by a later solid do not
    change the material and drop out.

    Parameters
    ----------
    crossing_groups : list
        Crossing groups of the edge, sorted by position.
    start_inside : dict
        Region ID -> whether the edge start lies inside that STL solid.

    Returns
    -------
    regions : list of int
        Material regions along the edge (first = start, last = end).
    interfaces : list of list
        For each change between consecutive regions, the crossing groups
        that form it.
    widths : list of float
        Share of the edge of each region piece.
    thin_layer : bool
        True if an interior piece thinner than the sliver limit remains: a
        real layer (a coating, a clipped corner).
    """
    inside = dict(start_inside)

    def region():
        return max((rid for rid, flag in inside.items() if flag), default=0)

    regions = [region()]
    positions = [0.0]
    interfaces = []

    for group in crossing_groups:
        for surface_id in {hit["surface_id"] for hit in group}:
            inside[surface_id] = not inside[surface_id]
        positions.append(float(np.mean([hit["alpha"] for hit in group])))
        regions.append(region())
        interfaces.append([group])

    positions.append(1.0)
    widths = list(np.diff(positions))

    def merge_equal_neighbours():
        t = 0
        while t < len(regions) - 1:
            if regions[t] == regions[t + 1]:
                widths[t] += widths.pop(t + 1)
                regions.pop(t + 1)
                interfaces.pop(t)
            else:
                t += 1

    def surfaces(groups):
        return {hit["surface_id"] for group in groups for hit in group}

    merge_equal_neighbours()

    while len(regions) > 2:
        # Slivers between two different surfaces: coincident walls.
        slivers = [
            t
            for t in range(1, len(regions) - 1)
            if widths[t] < _SLIVER_FRACTION
            and not surfaces(interfaces[t - 1]) & surfaces(interfaces[t])
        ]
        if not slivers:
            break
        t = min(slivers, key=lambda t: widths[t])
        # The sliver's two bounding crossings form one interface.
        interfaces[t - 1] = interfaces[t - 1] + interfaces.pop(t)
        widths[t - 1] += 0.5 * widths[t]
        widths[t + 1] += 0.5 * widths[t]
        widths.pop(t)
        regions.pop(t)
        merge_equal_neighbours()

    thin_layer = any(widths[t] < _SLIVER_FRACTION for t in range(1, len(regions) - 1))
    return regions, interfaces, widths, thin_layer


def _select_interface_hit(grid, groups, left_region, right_region):
    """
    Choose the STL hit that represents one interface: its position,
    surface and facet normal.

    Hits on the surfaces of the two adjacent regions come first, and
    among them a conductor surface, which defines the cut wall of a
    normal-conductor interface. Then the surface of the later solid wins,
    as it does in the point classification. Remaining ties go to the
    first crossing along the edge and the lowest facet ID.
    """

    def priority(hit):
        surface_id = hit["surface_id"]
        side = surface_id in (left_region, right_region)
        side_conductor = side and grid._is_conductor_region(surface_id)
        return (
            not side_conductor,
            not side,
            -surface_id,
            hit["alpha"],
            hit["cell_id"],
        )

    return min((hit for group in groups for hit in group), key=priority)


def _load_stl_surfaces(grid):
    """
    One static cell locator, the unit facet normals and the axis-aligned
    facet planes per solid, reused for all grid lines. STL facets are
    triangles.
    """
    surfaces = {}
    facet_planes = {}
    for key, region_id in grid.region_key_to_id.items():
        surface = grid.read_stl(key)
        locator = vtkStaticCellLocator()
        locator.SetDataSet(surface)
        locator.BuildLocator()
        points = np.asarray(surface.points, dtype=float)  # STL stores float32
        triangles = points[surface.faces.reshape(-1, 4)[:, 1:]]
        normals = np.cross(
            triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        )
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        surfaces[region_id] = (locator, normals)
        # Coordinates of the axis-aligned planes holding facets, e.g. a
        # flat end cap: a grid line in such a plane runs along the solid.
        aligned = np.abs(normals) > 1.0 - 1e-8
        facet_planes[region_id] = [
            np.unique(triangles[aligned[:, k], 0, k]) for k in range(3)
        ]
    return surfaces, facet_planes


def _resolve_edge(grid, hits, axis, start, end, start_inside, planar, alpha_tolerance):
    """
    Reduce the STL hits of one edge to its represented crossing.

    Returns
    -------
    crossing : dict or None
        The representative hit (``alpha``, ``normal``), or None if the
        edge has no crossing to represent.
    parts : list of tuple
        ``(region, fraction, normal)`` per region along the edge, empty if
        the edge lies in one region. With one interface the parts follow
        from the represented crossing; with several interfaces, or a layer
        inside an edge with the same region at both ends, from the
        reconstructed pieces (``normal``: of the first interface bounding
        the region). Normal layers inside an edge between two conductor
        nodes are not listed.
    thin_feature, inconsistent : bool
        Diagnostics of the edge.
    """
    crossing_groups = _group_crossings(
        hits, axis, grid.stl_tol, alpha_tolerance=alpha_tolerance
    )
    if not crossing_groups:
        return None, [], False, False

    regions, interfaces, widths, thin_layer = _resolve_edge_interfaces(
        crossing_groups, start_inside
    )

    # Where the surface passes through a grid node or the line runs
    # along a surface, the line touches the surface rather than
    # crossing it, and the node classification already decided the
    # side. If such crossings contradict it, they must not toggle the
    # material again.
    consistent = regions[0] == start and regions[-1] == end
    if not consistent:
        clean = [
            group
            for group in crossing_groups
            if grid.stl_tol
            < np.mean([hit["alpha"] for hit in group])
            < 1.0 - grid.stl_tol
            and not {hit["surface_id"] for hit in group} <= planar
        ]
        retry = _resolve_edge_interfaces(clean, start_inside)
        if retry[0][0] == start and retry[0][-1] == end:
            crossing_groups = clean
            regions, interfaces, widths, thin_layer = retry
            consistent = True

    # Crossings that contradict the point classification (an open
    # surface) cannot be resolved: keep all of them as one ambiguous
    # interface.
    if not consistent:
        regions, interfaces = [start, end], [crossing_groups]

    # Only covered surfaces or slivers: no material change.
    if not interfaces:
        return None, [], thin_layer, not consistent

    # A layer thinner than the mesh: a thin coating, a feature inside one
    # material (same material at both ends), or several interfaces of
    # which only one is represented by the crossing.
    thin_feature = consistent and (thin_layer or start == end or len(interfaces) > 1)

    candidates = [
        _select_interface_hit(grid, groups, left, right)
        for groups, left, right in zip(interfaces, regions[:-1], regions[1:])
    ]
    parts = {}
    if len(regions) > 2:
        # Several interfaces: every region keeps its share of the edge.
        for t, (region, width) in enumerate(zip(regions, widths)):
            boundary = candidates[max(t - 1, 0)]
            share, normal = parts.get(region, (0.0, boundary["normal"]))
            parts[region] = (share + width, normal)
    parts = [(region, share, normal) for region, (share, normal) in parts.items()]
    # A normal layer between two conductor nodes would open the edge, but
    # the faces around it cannot follow: their areas are reconstructed
    # from one interface per edge. The edge stays closed in its conductor
    # endpoints rather than combining an open edge with full face areas.
    closed = grid._is_conductor_region(start) and grid._is_conductor_region(end)
    if closed:
        parts = []

    # Same material at both ends: no interface to represent.
    if start == end:
        return None, parts, thin_feature, not consistent
    # Several interfaces in one edge: only one can be represented. A
    # conductor endpoint keeps its own wall (a coating on it is dropped,
    # not the wall moved); otherwise use the interface nearest the edge
    # midpoint.
    if grid._is_conductor_region(end):
        representative = candidates[-1]
    elif grid._is_conductor_region(start):
        representative = candidates[0]
    else:
        representative = min(candidates, key=lambda hit: abs(hit["alpha"] - 0.5))
    crossing = {"alpha": representative["alpha"], "normal": representative["normal"]}
    if len(regions) == 2 or closed:
        parts = [
            (start, crossing["alpha"], crossing["normal"]),
            (end, 1.0 - crossing["alpha"], crossing["normal"]),
        ]
    return crossing, parts, thin_feature, not consistent


def _trace_edges(grid, grid_type, direction, surfaces, facet_planes, alpha_tolerance):
    """
    Trace the grid lines of one direction and resolve their edges.

    Primal grid: all lines and edges. Dual grid: only edges between two
    different normal materials, and only the lines holding them; dual
    intersections serve the effective materials only, PEC/SIBC walls
    never cut the dual metric. Each line is resolved right after it is
    traced, so only the represented crossings are kept.

    Returns
    -------
    cuts : EdgeIntersections
        The cut edges with their represented crossing.
    fractions : EdgeFractions
        The parts of the cut edges per region.
    diagnostics : dict of ndarray
        ``thin_feature`` and ``inconsistent`` edges as geometry indices
        (n, 3); inconsistent includes material transitions without a
        crossing.
    """
    axis = "xyz".index(direction)
    coordinates = grid._get_grid_coordinates(grid_type)
    transverse_axes = [k for k in range(3) if k != axis]
    start_regions, end_regions = grid._get_edge_region_ids(grid_type, direction)
    transition = start_regions != end_regions
    transverse_shape = np.delete(grid.region_ids[grid_type].shape, axis)
    lines = np.ndindex(*transverse_shape)
    if grid_type == "dual":
        transition &= normal_normal_edge_mask(grid, grid_type, direction)
        traced = np.any(transition, axis=axis)
        lines = (line for line in lines if traced[line])
    node_masks = (
        grid.primal_node_masks if grid_type == "primal" else grid.dual_node_masks
    )
    # A plane closer to a grid line than the STL tolerance contains it.
    plane_tolerance = grid.stl_tol * min(
        np.min(np.diff(c)) for c in grid._get_grid_coordinates("primal")
    )

    records = {"index": [], "alpha": [], "normal": []}
    part_records = {"index": [], "region": [], "fraction": [], "normal": []}
    diagnostics = {"thin_feature": [], "inconsistent": []}
    for line in lines:
        line_hits = _trace_grid_line(
            grid, grid_type, direction, line, surfaces, alpha_tolerance=alpha_tolerance
        )
        if not line_hits:
            continue

        # Surfaces with a facet in the plane of this line: the line runs
        # along them, and its crossings of them are at the rim of that
        # planar part. Axis-aligned facet planes are matched by
        # coordinate; VTK also reports coplanar hits for other planes.
        line_coordinates = [
            (k, coordinates[k][index]) for k, index in zip(transverse_axes, line)
        ]
        planar = {
            surface_id
            for surface_id, planes in facet_planes.items()
            if any(
                np.any(np.abs(planes[k] - value) <= plane_tolerance)
                for k, value in line_coordinates
            )
        } | {
            hit["surface_id"]
            for hits in line_hits.values()
            for hit in hits
            if abs(hit["normal"][axis]) <= 1e-8
        }

        for edge_index, hits in line_hits.items():
            if grid_type == "dual" and not transition[edge_index]:
                continue
            start_inside = {
                grid.region_key_to_id[key]: bool(node_masks[key][edge_index])
                for key in grid.stl_solids
            }
            crossing, parts, thin, inconsistent = _resolve_edge(
                grid,
                hits,
                axis,
                int(start_regions[edge_index]),
                int(end_regions[edge_index]),
                start_inside,
                planar,
                alpha_tolerance,
            )
            if thin:
                diagnostics["thin_feature"].append(edge_index)
            if inconsistent:
                diagnostics["inconsistent"].append(edge_index)
            for region, fraction, normal in parts:
                part_records["index"].append(edge_index)
                part_records["region"].append(region)
                part_records["fraction"].append(fraction)
                part_records["normal"].append(normal)
            if crossing is None:
                continue
            records["index"].append(edge_index)
            records["alpha"].append(crossing["alpha"])
            records["normal"].append(crossing["normal"])

    cuts = EdgeIntersections(
        index=np.array(records["index"], dtype=np.int64).reshape(-1, 3),
        alpha=np.array(records["alpha"], dtype=float),
        normal=np.array(records["normal"], dtype=float).reshape(-1, 3),
    )
    fractions = EdgeFractions(
        index=np.array(part_records["index"], dtype=np.int64).reshape(-1, 3),
        region=np.array(part_records["region"], dtype=start_regions.dtype),
        fraction=np.array(part_records["fraction"], dtype=float),
        normal=np.array(part_records["normal"], dtype=float).reshape(-1, 3),
    )
    # Material transitions without a represented crossing.
    missing = transition.copy()
    missing[tuple(cuts.index.T)] = False
    inconsistent = np.zeros(transition.shape, dtype=bool)
    if diagnostics["inconsistent"]:
        inconsistent[tuple(np.array(diagnostics["inconsistent"]).T)] = True
    diagnostics = {
        "thin_feature": np.array(diagnostics["thin_feature"], dtype=np.int64).reshape(
            -1, 3
        ),
        "inconsistent": np.argwhere(inconsistent | missing),
    }

    if grid.verbose:
        print(f"    * {grid_type} {direction}-edges: {len(cuts.alpha)} crossings")
    return cuts, fractions, diagnostics


def trace_intersections(grid):
    """
    Intersect the STL solids of ``grid`` with its primal and dual grid by ray
    tracing.

    Used both after classifying the grid nodes and after loading the node
    masks from HDF5, so that both paths give identical cut-cell geometry.
    The STL surfaces are read again and must be readable.

    Parameters
    ----------
    grid : GridFIT3D
        Conformal grid with classified nodes (``region_ids``).

    Returns
    -------
    edge_fractions : dict
        ``EdgeFractions`` per grid type and direction.
    face_fractions : None
        Ray tracing leaves the face split to ``intersections.split_faces``.
    edge_intersections : dict
        The represented crossings (``EdgeIntersections``) per grid type and
        direction, for the face split and the mesh plot.
    diagnostics : dict
        Per grid type and direction, ``thin_feature`` and ``inconsistent``
        edges as geometry indices (n, 3).
    """
    alpha_tolerance = 1e-8
    surfaces, facet_planes = _load_stl_surfaces(grid)
    edge_fractions, edge_intersections, diagnostics = {}, {}, {}
    for grid_type in ("primal", "dual"):
        edge_fractions[grid_type] = {}
        edge_intersections[grid_type], diagnostics[grid_type] = {}, {}
        for direction in "xyz":
            (
                edge_intersections[grid_type][direction],
                edge_fractions[grid_type][direction],
                diagnostics[grid_type][direction],
            ) = _trace_edges(
                grid, grid_type, direction, surfaces, facet_planes, alpha_tolerance
            )
    return edge_fractions, None, edge_intersections, diagnostics
