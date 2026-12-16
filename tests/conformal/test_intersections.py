# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Shared cut data (``wakis.conformal.intersections``): the edge and face
fractions of every engine against closed forms, the face split and the
mapping of edges and faces to field DOFs.
"""

import numpy as np
import pytest
import pyvista as pv

from wakis import GridFIT3D, SolverTD
from wakis.conformal.intersections import (
    edge_diagnostic_masks,
    face_polygons,
    flat_field_index,
    geometry_array_to_field_component,
)

from .helpers import (
    ENGINES,
    area,
    assert_face_share,
    conformal_grid,
    convex_grid,
    edge_shares,
    edges,
    exact_edge_shares,
    exact_face_share,
    face_shares,
    faces,
    passes_through,
)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("name", ["tilted_plane", "stretched_box", "octahedron"])
def test_convex_solid_fractions(tmp_path, engine, name):
    """A dielectric convex solid in vacuum: a tilted half-space, a box on a
    stretched grid, an octahedron. On both grids every edge with an end node
    inside the solid, or not reaching it, has the share of its exact chord.
    Faces cut
    along a single straight line have their exact clipped area. Edges
    passing through the solid, faces cut twice and the interface normals are
    tested separately. STL vertices are stored in single precision."""
    grid, solid, normals, offsets = convex_grid(name, tmp_path, engine)

    n_compared = 0
    for grid_type in ("primal", "dual"):
        for direction in "xyz":
            index, start, end = edges(grid, grid_type, direction)
            share = edge_shares(grid, grid_type, direction, index, solid)
            exact, _ = exact_edge_shares(start, end, normals, offsets)
            keep = ~passes_through(start, end, normals, offsets, exact)
            np.testing.assert_allclose(
                share[keep], exact[keep], atol=1e-5, err_msg=grid_type
            )

            index, corners = faces(grid, grid_type, direction)
            share = face_shares(grid, grid_type, direction, index, solid)
            for k in np.flatnonzero(np.isfinite(share)):
                exact, straight = exact_face_share(corners[k], normals, offsets)
                if straight:
                    assert_face_share(share[k], exact, 1e-5, (grid_type, k))
                    n_compared += 0.0 < exact < 1.0
    assert n_compared > 0


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("name", ["tilted_plane", "stretched_box", "octahedron"])
def test_convex_solid_normals(tmp_path, engine, name):
    """On both grids, every edge crossing the surface of a convex solid once
    carries the normal of the facet it crosses (its sign is not used)."""
    grid, _, normals, offsets = convex_grid(name, tmp_path, engine)
    unit = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    for grid_type in ("primal", "dual"):
        for direction in "xyz":
            index, start, end = edges(grid, grid_type, direction)
            _, plane = exact_edge_shares(start, end, normals, offsets)
            parts = grid.conformal.edge_fractions[grid_type][direction]
            shape = np.max(index, axis=0) + 1
            row_plane = plane[np.ravel_multi_index(parts.index.T, shape)]
            once = row_plane >= 0
            alignment = np.abs(
                np.sum(parts.normal[once] * unit[row_plane[once]], axis=1)
            )
            np.testing.assert_allclose(alignment, 1.0, atol=1e-5)


@pytest.mark.parametrize("engine", ENGINES)
def test_face_polygons(tmp_path, engine):
    """The straight-line split of the faces cut by a tilted plane: on both
    grids every face with corners on both sides is split into a polygon in
    the background and one in the solid, whose areas are the face fractions
    (the polygons the mesh plot draws), and every split face with a field
    DOF is listed in the face fractions."""
    grid, solid, normals, offsets = convex_grid("tilted_plane", tmp_path, engine)
    for grid_type in ("primal", "dual"):
        n_listed = 0
        for direction in "xyz":
            index, corners = faces(grid, grid_type, direction)
            side = np.any(corners @ normals.T - offsets > 0, axis=-1)
            crossed = np.flatnonzero(side.any(axis=1) & ~side.all(axis=1))
            split = face_polygons(
                grid,
                grid_type,
                direction,
                index,
                grid.conformal.edge_intersections[grid_type],
            )
            np.testing.assert_array_equal(np.sort(split["position"]), crossed)
            assert np.all(split["regions"] == [0, solid])
            for k, position in enumerate(split["position"]):
                face_area = area(corners[position])
                for polygon, fraction in zip(
                    split["vertices"][k], split["fractions"][k]
                ):
                    assert area(polygon) == pytest.approx(fraction * face_area)
            flat = flat_field_index(grid, grid_type, "face", direction, index[crossed])
            n_listed += np.count_nonzero(flat >= 0)
        assert len(np.unique(grid.conformal.face_fractions[grid_type].face)) == n_listed


@pytest.mark.parametrize("engine", ENGINES)
def test_box_on_node_planes(tmp_path, engine):
    """A dielectric box whose faces lie on primal node planes, exactly
    representable in single precision. Edges and faces in the box surface
    touch it and lie wholly on one side (the node classification decides
    which); all other edges, and the faces cut along a straight line, have
    the exact share inside the box. Dual edges are cut halfway, and no edge
    is reported as inconsistent. (Dual faces pierced by a box edge are cut
    along two lines, the case of test_convex_solid_faces_cut_twice.) Nodes
    on the surface are classified by voxelization: the legacy point
    selection decides them arbitrarily. The tolerance admits engines that
    shift the geometry by a small fraction of a cell off the nodes."""
    low, high = np.array([0.25, 0.375, 0.125]), np.array([0.625, 0.75, 0.875])
    path = str(tmp_path / "box.stl")
    pv.Box(bounds=np.ravel(np.column_stack((low, high)))).triangulate().save(path)
    normals, offsets = np.vstack((-np.eye(3), np.eye(3))), np.r_[-low, high]
    grid = conformal_grid(
        engine,
        {"box": path},
        (np.linspace(0, 1, 9),) * 3,
        stl_method="voxelize_rectilinear",
    )
    box = grid.conformal.region_key_to_id["box"]

    def on_surface(points):
        # All points on one face plane of the box, within its extent.
        f = points @ normals.T - offsets
        inside = np.all(f <= 1e-12, axis=-1)
        return np.any(np.all(np.abs(f) <= 1e-12, axis=-2), axis=-1) & np.all(
            inside, axis=-1
        )

    for grid_type in ("primal", "dual"):
        for direction in "xyz":
            index, start, end = edges(grid, grid_type, direction)
            share = edge_shares(grid, grid_type, direction, index, box)
            exact, _ = exact_edge_shares(start, end, normals, offsets)
            touching = on_surface(np.stack((start, end), axis=1))
            np.testing.assert_allclose(share[~touching], exact[~touching], atol=1e-6)
            assert np.all(np.isin(share[touching], (0.0, 1.0)))
            if grid_type == "dual":
                assert np.any(np.isclose(share, 0.5))

            index, corners = faces(grid, grid_type, direction)
            share = face_shares(grid, grid_type, direction, index, box)
            touching = on_surface(corners)
            for k in np.flatnonzero(np.isfinite(share) & ~touching):
                exact, straight = exact_face_share(corners[k], normals, offsets)
                if straight:
                    assert_face_share(share[k], exact, 1e-6, (grid_type, k))
            assert np.all(np.isin(share[np.isfinite(share) & touching], (-1, 0, 1)))

            _, inconsistent = edge_diagnostic_masks(grid, grid_type, direction)
            assert not inconsistent.any()


def test_flat_field_index():
    """The flat field index of every primal/dual edge and face is the
    field entry the solver assigns it (including the shift of the dual
    grid), and every DOF with a geometric counterpart is reached once."""
    grid = GridFIT3D(0, 1, 0, 1, 0, 1, 4, 5, 6, geometry_mode="conformal", verbose=0)
    solver = SolverTD(grid, verbose=0)
    nodes = np.array([grid.Nx, grid.Ny, grid.Nz])
    for grid_type, kind, shift in (
        ("primal", "edge", [-1, 0]),
        ("primal", "face", [0, -1]),
        ("dual", "edge", [0, 1]),
        ("dual", "face", [1, 0]),
    ):
        for axis, direction in enumerate("xyz"):
            # Geometry shape: (along axis, transverse) offset from the nodes.
            shape = nodes + shift[1]
            shape[axis] = nodes[axis] + shift[0]
            geometry_id = np.arange(np.prod(shape)).reshape(shape)
            expected = geometry_array_to_field_component(
                geometry_id, f"{grid_type}_{kind}", direction, nodes, fill_value=-1
            ).ravel(order="F")

            index = np.indices(shape).reshape(3, -1).T
            flat = flat_field_index(grid, grid_type, kind, direction, index)
            valid = flat >= 0
            local = flat[valid] - axis * solver.N
            assert np.array_equal(expected[local], geometry_id.ravel()[valid])
            assert np.array_equal(np.sort(local), np.flatnonzero(expected >= 0))
