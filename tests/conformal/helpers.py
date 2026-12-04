# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Shared geometries and exact references of the conformal tests.
"""

import warnings

import numpy as np
import pytest
import pyvista as pv

from wakis import GridFIT3D, SolverFIT3D
from wakis.conformal.intersections import flat_field_index

# PEC pillbox: radius R, length L (closed by the PEC domain boundaries in z).
R = 0.1
L = 0.1

# Coaxial dielectric rod over the full cavity length: radius ROD_R, eps_r ROD_EPS.
ROD_R = 0.5 * R
ROD_EPS = 2.0


ENGINES = {"raytracing": dict(conformal_method="raytracing")}


def dual(c):
    """Dual node coordinates: domain bounds and primal cell midpoints."""
    return np.concatenate([[c[0]], 0.5 * (c[1:] + c[:-1]), [c[-1]]])


def convex_solid(name, folder):
    """
    STL file, grid nodes and half-spaces ``normals @ p <= offsets`` of a
    convex solid. Its surface avoids grid nodes and dual nodes, so every
    cut is a proper crossing.
    """
    path = str(folder / f"{name}.stl")
    if name == "tilted_plane":
        # Half-space bounded by a plane parallel to z; the other faces of
        # the box lie outside the domain.
        center = np.array([0.513, 0.47, 0.5])
        normal = np.array([np.cos(np.radians(25)), np.sin(np.radians(25)), 0.0])
        box = pv.Box(bounds=(-3, 0, -3, 3, -3, 3)).triangulate()
        box.rotate_z(25).translate(center).save(path)
        nodes = (np.linspace(0, 1, 9),) * 3
        return path, nodes, normal[None], np.array([normal @ center])
    if name == "stretched_box":
        # Box on a grid stretched geometrically along x (finer at the low
        # end) and y (finer at the high end).
        x = np.concatenate([[0], np.cumsum(0.05 * 1.25 ** np.arange(9))])
        nodes = (x, x[-1] - x[::-1], np.linspace(0, 1, 9))
        low, high = np.array([0.37, 0.29, 0.23]), np.array([0.93, 0.81, 0.67])
        pv.Box(bounds=np.ravel(np.column_stack((low, high)))).triangulate().save(path)
        return path, nodes, np.vstack((-np.eye(3), np.eye(3))), np.r_[-low, high]
    # Octahedron |x - c|_1 <= r: eight planar faces meeting in edges and
    # tips that pierce grid faces.
    center, r = np.array([0.513, 0.487, 0.502]), 0.37
    tips = np.vstack((center + r * np.eye(3), center - r * np.eye(3)))
    signs = np.array(
        [[sx, sy, sz] for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)]
    )
    faces = [[3, *(i + 3 * (s[i] < 0) for i in range(3))] for s in signs]
    pv.PolyData(tips, faces=np.ravel(faces)).save(path)
    nodes = (np.linspace(0, 1, 11),) * 3
    return path, nodes, signs.astype(float), r + signs @ center


def conformal_grid(engine, solids, nodes, stl_method="legacy", **kwargs):
    """Conformal grid with the given engine on explicit node coordinates
    (``legacy`` node classification, which also supports stretched axes)."""
    return GridFIT3D(
        x=nodes[0],
        y=nodes[1],
        z=nodes[2],
        stl_solids=solids,
        stl_materials={key: [4.0, 1.0, 0.0] for key in solids},
        geometry_mode="conformal",
        stl_method=stl_method,
        verbose=0,
        **ENGINES[engine],
        **kwargs,
    )


def edges(grid, grid_type, direction):
    """Geometry indices and end points of all edges of one family."""
    nodes = grid._get_grid_coordinates(grid_type)
    shape = np.array([len(c) for c in nodes])
    axis = "xyz".index(direction)
    shape[axis] -= 1
    index = np.indices(shape).reshape(3, -1).T
    start = np.column_stack([nodes[d][index[:, d]] for d in range(3)])
    end = start.copy()
    end[:, axis] = nodes[axis][index[:, axis] + 1]
    return index, start, end


def faces(grid, grid_type, direction):
    """Geometry indices and corners (counter-clockwise) of all faces of one
    family."""
    nodes = grid._get_grid_coordinates(grid_type)
    axis = "xyz".index(direction)
    a, b = (axis + 1) % 3, (axis + 2) % 3
    shape = np.array([len(c) - 1 for c in nodes])
    shape[axis] += 1
    index = np.indices(shape).reshape(3, -1).T
    unit = np.eye(3, dtype=int)
    corner_index = np.stack(
        [index, index + unit[a], index + unit[a] + unit[b], index + unit[b]], axis=1
    )
    corners = np.stack([nodes[d][corner_index[:, :, d]] for d in range(3)], axis=-1)
    return index, corners


def edge_shares(grid, grid_type, direction, index, region):
    """Share of every edge in ``region`` according to the edge fractions;
    edges that are not listed lie in the region of their nodes."""
    regions = grid.region_ids[grid_type]
    share = (regions[tuple(index.T)] == region).astype(float)
    parts = grid.edge_fractions[grid_type][direction]
    shape = np.max(index, axis=0) + 1
    position = np.ravel_multi_index(index.T, shape)
    rows = np.ravel_multi_index(parts.index.T, shape)
    listed = np.isin(position, rows)
    share[listed] = 0.0
    mine = parts.region == region
    total = np.zeros(np.prod(shape))
    np.add.at(total, rows[mine], parts.fraction[mine])
    share[listed] = total[position[listed]]
    return share


def face_shares(grid, grid_type, direction, index, region):
    """
    Share of every face in ``region`` according to the face fractions
    (faces without a DOF: NaN). An unlisted face lies in the region of its
    corners; where they differ (a face touching a surface along its
    boundary), the side is left to the node classification: -1.
    """
    axis = "xyz".index(direction)
    unit = np.eye(3, dtype=int)
    a, b = unit[(axis + 1) % 3], unit[(axis + 2) % 3]
    regions = grid.region_ids[grid_type]
    corner_regions = np.stack(
        [regions[tuple((index + shift).T)] for shift in (0 * a, a, a + b, b)], axis=1
    )
    share = (corner_regions[:, 0] == region).astype(float)
    share[np.any(corner_regions != corner_regions[:, :1], axis=1)] = -1.0
    flat = flat_field_index(grid, grid_type, "face", direction, index)
    parts = grid.face_fractions[grid_type]
    listed = np.isin(flat, parts.face)
    mine = dict(zip(parts.face[parts.region == region].tolist(),
                    parts.fraction[parts.region == region].tolist()))  # fmt: skip
    share[listed] = [mine.get(face, 0.0) for face in flat[listed].tolist()]
    share[flat < 0] = np.nan
    return share


def exact_edge_shares(start, end, normals, offsets):
    """Share of every edge inside the convex solid, and the index of the
    half-space whose plane the edge crosses (-1 unless cut exactly once)."""
    f0, f1 = start @ normals.T - offsets, end @ normals.T - offsets
    with np.errstate(divide="ignore", invalid="ignore"):
        t = f0 / (f0 - f1)
    enter = np.where((f0 > 0) & (f1 < 0), t, 0.0)
    leave = np.where((f0 < 0) & (f1 > 0), t, 1.0)
    leave = np.where((f0 >= 0) & (f1 >= 0) & ((f0 > 0) | (f1 > 0)), 0.0, leave)
    low, high = enter.max(axis=1), leave.min(axis=1)
    share = np.clip(high - low, 0.0, 1.0)
    once = (share > 0) & (share < 1) & ((low == 0) | (high == 1))
    plane = np.where(low > 0, enter.argmax(axis=1), leave.argmin(axis=1))
    return share, np.where(once, plane, -1)


def area(polygon):
    """Area of a planar polygon in 3D (repeated vertices add nothing)."""
    if len(polygon) < 3:
        return 0.0
    return 0.5 * np.linalg.norm(np.cross(polygon, np.roll(polygon, -1, 0)).sum(0))


def exact_face_share(corners, normals, offsets):
    """
    Share of a face inside the convex solid (Sutherland-Hodgman clipping),
    and whether the cut is a single straight line: False where an edge or
    tip of the solid pierces the face, or where two separate pieces of the
    surface cross it (more than two cut points on its boundary).
    """
    polygon = corners
    for normal, offset in zip(normals, offsets):
        f = polygon @ normal - offset
        kept = []
        for k in range(len(polygon)):
            p, q, fp, fq = (
                polygon[k],
                polygon[k - len(polygon) + 1],
                f[k],
                f[k - len(polygon) + 1],
            )
            if fp <= 0:
                kept.append(p)
            if fp * fq < 0:
                kept.append(p + fp / (fp - fq) * (q - p))
        polygon = np.array(kept).reshape(-1, 3)
        if not len(polygon):
            return 0.0, True
    low, high = corners.min(axis=0), corners.max(axis=0)
    tolerance = 1e-9 * np.max(high - low)
    in_plane = high - low > tolerance
    inside = (polygon[:, in_plane] > low[in_plane] + tolerance) & (
        polygon[:, in_plane] < high[in_plane] - tolerance
    )
    interior = np.all(inside, axis=1)
    # Cut points: polygon vertices on the boundary but not at a corner.
    cut_points = np.count_nonzero(~interior & np.any(inside, axis=1))
    return area(polygon) / area(corners), not interior.any() and cut_points <= 2


def assert_face_share(share, exact, atol, label):
    """Compare a face share with the exact one; a touching face (-1) must
    lie wholly on one side."""
    if share < 0:
        assert min(exact, 1.0 - exact) <= atol, label
    else:
        assert share == pytest.approx(exact, abs=atol), label


def convex_grid(name, folder, engine):
    """Grid with the convex solid ``name`` (dielectric, in vacuum), its
    region ID and half-spaces."""
    path, nodes, normals, offsets = convex_solid(name, folder)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # edges past the octahedron tips
        grid = conformal_grid(engine, {"solid": path}, nodes)
    return grid, grid.region_key_to_id["solid"], normals, offsets


def passes_through(start, end, normals, offsets, exact):
    """Edges with both end nodes outside the solid that pass through it."""
    outside = [np.any(p @ normals.T - offsets > 0, axis=1) for p in (start, end)]
    return outside[0] & outside[1] & (exact > 0)


def pillbox_grid(stls, geometry_mode, rod=False, n_cells=20, **kwargs):
    """Pillbox on a uniform grid in a PEC background; the curved wall cuts
    through the cells.

    With ``rod=True`` a dielectric rod is added inside the vacuum, so the
    grid also has curved dielectric/vacuum interfaces.
    """
    solids = ("cavity", "rod") if rod else ("cavity",)
    materials = {"cavity": [1.0, 1.0, 0.0], "rod": [ROD_EPS, 1.0, 0.0]}
    h = 1.1 * R
    conformal = {}
    if geometry_mode == "conformal":
        conformal = dict(
            stl_material_types={key: "normal" for key in solids},
            conformal_stabilization="area_floor",
        )
    return GridFIT3D(
        -h,
        h,
        -h,
        h,
        -L / 2,
        L / 2,
        n_cells + 1,
        n_cells + 1,
        int(n_cells * L / (2 * h)) + 1,
        stl_solids={key: stls[key] for key in solids},
        stl_materials={key: materials[key] for key in solids},
        stl_method="legacy",
        geometry_mode=geometry_mode,
        bg_material="pec",
        verbose=0,
        **conformal,
        **kwargs,
    )


def slanted_box_grid(stl_file, **kwargs):
    """PEC-bounded box cavity, rotated so its walls cut through the cells."""
    box = pv.Box(bounds=(-0.15, 0.15, -0.11, 0.11, -0.085, 0.085)).triangulate()
    box.rotate_z(20).rotate_x(10).save(stl_file)
    return GridFIT3D(
        -0.2,
        0.2,
        -0.2,
        0.2,
        -0.2,
        0.2,
        13,
        13,
        13,
        stl_solids={"cav": str(stl_file)},
        stl_materials={"cav": "vacuum"},
        stl_material_types={"cav": "normal"},
        bg_material="pec",
        geometry_mode="conformal",
        stl_method="legacy",
        verbose=0,
        **kwargs,
    )


def pec_solver(grid):
    return SolverFIT3D(
        grid, use_stl=True, bc_low=["pec"] * 3, bc_high=["pec"] * 3, verbose=0
    )
