"""
Conformal geometry: the shared cut data (edge and face fractions per
region) of every conformal engine against closed forms, and the handling
of thin layers, coincident walls and surfaces on grid planes.
"""

import warnings

import numpy as np
import pytest
import pyvista as pv
from scipy.constants import epsilon_0

from wakis import GridFIT3D, SolverFIT3D
from wakis.conformal.intersections import (
    edge_diagnostic_masks,
    face_polygons,
    flat_field_index,
    geometry_array_to_field_component,
)

# Grid options selecting each conformal engine; the closed-form tests run
# with all of them.
ENGINES = {"raytracing": dict(conformal_method="raytracing")}

# Known limits of an engine: the tests of these cases are expected to fail
# (strictly, so a lifted limit has to be removed here; see _expect_limit).
LIMITS = {
    "raytracing": {
        "faces_cut_twice": "faces are split along one straight line between "
        "two cut points",
        "edges_through_solid": "dual lines are traced only where neighbouring "
        "nodes lie in different regions",
    }
}


def _expect_limit(request, engine, case):
    """Mark the running test as expected to fail if ``case`` is a known
    limit of ``engine``."""
    reason = LIMITS.get(engine, {}).get(case)
    if reason:
        request.applymarker(pytest.mark.xfail(strict=True, reason=reason))


def _dual(c):
    """Dual node coordinates: domain bounds and primal cell midpoints."""
    return np.concatenate([[c[0]], 0.5 * (c[1:] + c[:-1]), [c[-1]]])


def _convex_solid(name, folder):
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


def _conformal_grid(engine, solids, nodes, stl_method="legacy", **kwargs):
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


def _edges(grid, grid_type, direction):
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


def _faces(grid, grid_type, direction):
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


def _edge_shares(grid, grid_type, direction, index, region):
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


def _face_shares(grid, grid_type, direction, index, region):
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


def _exact_edge_shares(start, end, normals, offsets):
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


def _area(polygon):
    """Area of a planar polygon in 3D (repeated vertices add nothing)."""
    if len(polygon) < 3:
        return 0.0
    return 0.5 * np.linalg.norm(np.cross(polygon, np.roll(polygon, -1, 0)).sum(0))


def _exact_face_share(corners, normals, offsets):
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
    return _area(polygon) / _area(corners), not interior.any() and cut_points <= 2


def _assert_face_share(share, exact, atol, label):
    """Compare a face share with the exact one; a touching face (-1) must
    lie wholly on one side."""
    if share < 0:
        assert min(exact, 1.0 - exact) <= atol, label
    else:
        assert share == pytest.approx(exact, abs=atol), label


def _convex_grid(name, folder, engine):
    """Grid with the convex solid ``name`` (dielectric, in vacuum), its
    region ID and half-spaces."""
    path, nodes, normals, offsets = _convex_solid(name, folder)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # edges past the octahedron tips
        grid = _conformal_grid(engine, {"solid": path}, nodes)
    return grid, grid.region_key_to_id["solid"], normals, offsets


def _passes_through(start, end, normals, offsets, exact):
    """Edges with both end nodes outside the solid that pass through it."""
    outside = [np.any(p @ normals.T - offsets > 0, axis=1) for p in (start, end)]
    return outside[0] & outside[1] & (exact > 0)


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
    grid, solid, normals, offsets = _convex_grid(name, tmp_path, engine)

    n_compared = 0
    for grid_type in ("primal", "dual"):
        for direction in "xyz":
            index, start, end = _edges(grid, grid_type, direction)
            share = _edge_shares(grid, grid_type, direction, index, solid)
            exact, _ = _exact_edge_shares(start, end, normals, offsets)
            keep = ~_passes_through(start, end, normals, offsets, exact)
            np.testing.assert_allclose(
                share[keep], exact[keep], atol=1e-5, err_msg=grid_type
            )

            index, corners = _faces(grid, grid_type, direction)
            share = _face_shares(grid, grid_type, direction, index, solid)
            for k in np.flatnonzero(np.isfinite(share)):
                exact, straight = _exact_face_share(corners[k], normals, offsets)
                if straight:
                    _assert_face_share(share[k], exact, 1e-5, (grid_type, k))
                    n_compared += 0.0 < exact < 1.0
    assert n_compared > 0


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("name", ["tilted_plane", "stretched_box", "octahedron"])
def test_convex_solid_normals(request, tmp_path, engine, name):
    """On both grids, every edge crossing the surface of a convex solid once
    carries the normal of the facet it crosses (its sign is not used)."""
    if name != "tilted_plane":  # a single plane has no edges or corners
        _expect_limit(request, engine, "normal_at_crossing")
    grid, _, normals, offsets = _convex_grid(name, tmp_path, engine)
    unit = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    for grid_type in ("primal", "dual"):
        for direction in "xyz":
            index, start, end = _edges(grid, grid_type, direction)
            _, plane = _exact_edge_shares(start, end, normals, offsets)
            parts = grid.edge_fractions[grid_type][direction]
            shape = np.max(index, axis=0) + 1
            row_plane = plane[np.ravel_multi_index(parts.index.T, shape)]
            once = row_plane >= 0
            alignment = np.abs(
                np.sum(parts.normal[once] * unit[row_plane[once]], axis=1)
            )
            np.testing.assert_allclose(alignment, 1.0, atol=1e-5)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("name", ["stretched_box", "octahedron"])
def test_convex_solid_faces_cut_twice(request, tmp_path, engine, name):
    """Faces whose cut is not one straight line: pierced by an edge or tip
    of the box or octahedron, or crossed by two separate pieces of its
    surface near a tip. Their share inside the solid is the exact clipped
    area."""
    _expect_limit(request, engine, "faces_cut_twice")
    grid, solid, normals, offsets = _convex_grid(name, tmp_path, engine)
    n_compared = 0
    for grid_type in ("primal", "dual"):
        for direction in "xyz":
            index, corners = _faces(grid, grid_type, direction)
            share = _face_shares(grid, grid_type, direction, index, solid)
            for k in np.flatnonzero(np.isfinite(share)):
                exact, straight = _exact_face_share(corners[k], normals, offsets)
                if not straight:
                    _assert_face_share(share[k], exact, 1e-5, (grid_type, k))
                    n_compared += 1
    assert n_compared > 0


@pytest.mark.parametrize("engine", ENGINES)
def test_edges_through_solid(request, tmp_path, engine):
    """Edges passing an octahedron tip with both end nodes outside it (here
    dual edges): their share inside the solid is the exact chord."""
    _expect_limit(request, engine, "edges_through_solid")
    grid, solid, normals, offsets = _convex_grid("octahedron", tmp_path, engine)
    n_through = 0
    for grid_type in ("primal", "dual"):
        for direction in "xyz":
            index, start, end = _edges(grid, grid_type, direction)
            share = _edge_shares(grid, grid_type, direction, index, solid)
            exact, _ = _exact_edge_shares(start, end, normals, offsets)
            through = _passes_through(start, end, normals, offsets, exact)
            np.testing.assert_allclose(
                share[through], exact[through], atol=1e-5, err_msg=grid_type
            )
            n_through += np.count_nonzero(through)
    assert n_through > 0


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
    grid = _conformal_grid(
        engine,
        {"box": path},
        (np.linspace(0, 1, 9),) * 3,
        stl_method="voxelize_rectilinear",
    )
    box = grid.region_key_to_id["box"]

    def on_surface(points):
        # All points on one face plane of the box, within its extent.
        f = points @ normals.T - offsets
        inside = np.all(f <= 1e-12, axis=-1)
        return np.any(np.all(np.abs(f) <= 1e-12, axis=-2), axis=-1) & np.all(
            inside, axis=-1
        )

    for grid_type in ("primal", "dual"):
        for direction in "xyz":
            index, start, end = _edges(grid, grid_type, direction)
            share = _edge_shares(grid, grid_type, direction, index, box)
            exact, _ = _exact_edge_shares(start, end, normals, offsets)
            touching = on_surface(np.stack((start, end), axis=1))
            np.testing.assert_allclose(share[~touching], exact[~touching], atol=1e-6)
            assert np.all(np.isin(share[touching], (0.0, 1.0)))
            if grid_type == "dual":
                assert np.any(np.isclose(share, 0.5))

            index, corners = _faces(grid, grid_type, direction)
            share = _face_shares(grid, grid_type, direction, index, box)
            touching = on_surface(corners)
            for k in np.flatnonzero(np.isfinite(share) & ~touching):
                exact, straight = _exact_face_share(corners[k], normals, offsets)
                if straight:
                    _assert_face_share(share[k], exact, 1e-6, (grid_type, k))
            assert np.all(np.isin(share[np.isfinite(share) & touching], (-1, 0, 1)))

            _, inconsistent = edge_diagnostic_masks(grid, grid_type, direction)
            assert not inconsistent.any()


@pytest.mark.parametrize("engine", ENGINES)
def test_sphere_normals(request, tmp_path, engine):
    """A dielectric sphere of 3-degree facets: at every edge cut once, the
    interface normal of the edge fractions points along the radius at the
    exact crossing, within the facet angle; the face normals, averaged over
    a face, follow the radius at the face to within the angle the face
    spans."""
    _expect_limit(request, engine, "normal_at_crossing")
    center, radius = np.array([0.513, 0.487, 0.502]), 0.33
    path = str(tmp_path / "sphere.stl")
    pv.Sphere(
        radius=radius, center=center, theta_resolution=120, phi_resolution=120
    ).save(path)
    grid = _conformal_grid(engine, {"sphere": path}, (np.linspace(0, 1, 11),) * 3)
    for grid_type in ("primal", "dual"):
        for direction in "xyz":
            parts = grid.edge_fractions[grid_type][direction]
            index, start, end = _edges(grid, grid_type, direction)
            shape = np.max(index, axis=0) + 1
            row = np.ravel_multi_index(parts.index.T, shape)
            p0, p1 = start[row], end[row]
            inside0 = np.linalg.norm(p0 - center, axis=1) < radius
            inside1 = np.linalg.norm(p1 - center, axis=1) < radius
            once = inside0 != inside1
            # Crossing |p0 + t (p1 - p0) - center| = radius with t in (0, 1).
            d, m = p1 - p0, p0 - center
            qa, qb = np.sum(d * d, axis=1), 2 * np.sum(d * m, axis=1)
            qc = np.sum(m * m, axis=1) - radius**2
            root = np.sqrt(np.maximum(qb**2 - 4 * qa * qc, 0.0))
            t = np.where(inside0, -qb + root, -qb - root) / (2 * qa)
            radial = (m + t[:, None] * d) / radius
            alignment = np.abs(np.sum(parts.normal * radial, axis=1))[once]
            assert len(alignment) > 0
            assert np.all(alignment > np.cos(np.radians(3)))

        faces = grid.face_fractions[grid_type]
        N = grid.Nx * grid.Ny * grid.Nz
        offset = np.zeros((len(faces.face), 3), dtype=int)
        if grid_type == "dual":
            offset[np.arange(len(faces.face)), faces.face // N] = 1
        index = (
            np.column_stack(
                np.unravel_index(faces.face % N, (grid.Nx, grid.Ny, grid.Nz), order="F")
            )
            + offset
        )
        nodes = grid._get_grid_coordinates(grid_type)
        # Face centre: midway between the corners along the in-plane axes.
        middle = np.column_stack(
            [np.where(faces.face // N == d, nodes[d][index[:, d]],
                      0.5 * (nodes[d][index[:, d]] + nodes[d][np.minimum(index[:, d] + 1, len(nodes[d]) - 1)]))
             for d in range(3)]
        )  # fmt: skip
        radial = (middle - center) / np.linalg.norm(
            middle - center, axis=1, keepdims=True
        )
        alignment = np.abs(np.sum(faces.normal * radial, axis=1))
        assert np.all(alignment > np.cos(np.radians(15)))


def test_coincident_wall(tmp_path):
    """A dielectric slab sharing one wall with the box cavity, both oblique
    and triangulated differently. At that wall the interface is PEC|slab, so
    it is cut by the slab surface alone: the cut edges and faces there are
    the same as for a cavity ending inside the slab, where only the slab
    surface exists. Mixing in the coincident cavity surface would leave
    faces uncut."""

    def build(cavity_x_max, folder):
        folder.mkdir()
        for name, bounds, level in (
            ("cav", (-0.15, cavity_x_max, -0.11, 0.11, -0.085, 0.085), 1),
            ("slab", (0.05, 0.15, -0.11, 0.11, -0.085, 0.085), 3),
        ):
            box = pv.Box(bounds=bounds, level=level).triangulate()
            box.rotate_z(20).rotate_x(10).save(folder / f"{name}.stl")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # thin features at the slab corners
            return GridFIT3D(
                *(-0.2, 0.2) * 3,
                13,
                13,
                13,
                stl_solids={key: str(folder / f"{key}.stl") for key in ("cav", "slab")},
                stl_materials={"cav": "vacuum", "slab": [4, 1, 0]},
                bg_material_type="pec",
                geometry_mode="conformal",
                stl_method="legacy",
                verbose=0,
            )

    grid = build(0.15, tmp_path / "coincident")
    reference = build(0.10, tmp_path / "reference")
    slab = grid.region_key_to_id["slab"]
    np.testing.assert_array_equal(
        grid.region_ids["primal"], reference.region_ids["primal"]
    )

    def wall(g):
        # Cut edges between PEC (0) and the slab, and the faces split there.
        edges = []
        regions = g.region_ids["primal"]
        for direction, cuts in g.edge_intersections["primal"].items():
            step = np.eye(3, dtype=int)["xyz".index(direction)]
            start = regions[tuple(cuts.index.T)]
            end = regions[tuple((cuts.index + step).T)]
            pair = (np.minimum(start, end) == 0) & (np.maximum(start, end) == slab)
            flat = flat_field_index(g, "primal", "edge", direction, cuts.index[pair])
            edges.append(np.column_stack((flat, cuts.alpha[pair])))
        edges = np.concatenate(edges)
        # PEC parts of the faces split between PEC and the slab.
        parts = g.face_fractions["primal"]
        split = (parts.region == 0) & np.isin(
            parts.face, parts.face[parts.region == slab]
        )
        return (
            edges[:, 0].astype(int),
            edges[:, 1],
            parts.face[split],
            parts.fraction[split],
        )

    edges, alpha, faces, fraction = wall(grid)
    ref_edges, ref_alpha, ref_faces, ref_fraction = wall(reference)
    assert len(faces) > 0
    np.testing.assert_array_equal(np.sort(edges), np.sort(ref_edges))
    np.testing.assert_allclose(
        alpha[np.argsort(edges)], ref_alpha[np.argsort(ref_edges)], atol=1e-6
    )
    np.testing.assert_array_equal(np.sort(faces), np.sort(ref_faces))
    np.testing.assert_allclose(
        fraction[np.argsort(faces)], ref_fraction[np.argsort(ref_faces)], atol=1e-6
    )


def test_surface_on_grid_planes(tmp_path):
    """A coated pillbox with beam pipes, the domain set to the STL bounds and
    the end walls on node planes. Many grid lines then touch surfaces instead
    of crossing them: they run along the end caps, graze the outer cylinder
    at the domain boundary, or meet the surfaces at grid nodes. The node
    classification decides the side there, so no edge is reported as
    inconsistent."""
    pipe = pv.Cylinder(radius=0.025, height=0.3, direction=(0, 0, 1), resolution=100)
    inner = pv.Cylinder(radius=0.0925, height=0.1, direction=(0, 0, 1), resolution=200)
    (pipe.triangulate() | inner.triangulate()).save(tmp_path / "vacuum.stl")
    pv.Cylinder(radius=0.1, height=0.1, direction=(0, 0, 1), resolution=200).save(
        tmp_path / "coating.stl"
    )
    grid = GridFIT3D(
        *(-0.1, 0.1) * 2,
        -0.15,
        0.15,
        41,
        41,
        61,
        stl_solids={key: str(tmp_path / f"{key}.stl") for key in ("coating", "vacuum")},
        stl_materials={"coating": [3.0, 1.0, 0.0], "vacuum": "vacuum"},
        bg_material_type="pec",
        geometry_mode="conformal",
        stl_method="voxelize_rectilinear",
        verbose=0,
    )
    for grid_type in ("primal", "dual"):
        for direction in "xyz":
            _, inconsistent = edge_diagnostic_masks(grid, grid_type, direction)
            assert not inconsistent.any(), (grid_type, direction)


def test_flat_field_index():
    """The flat field index of every primal/dual edge and face is the
    field entry the solver assigns it (including the shift of the dual
    grid), and every DOF with a geometric counterpart is reached once."""
    grid = GridFIT3D(0, 1, 0, 1, 0, 1, 4, 5, 6, geometry_mode="conformal", verbose=0)
    solver = SolverFIT3D(grid, verbose=0)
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


def test_face_split_tilted_plane(tmp_path):
    """A half-space bounded by a tilted plane cuts every face along a
    straight line, so the split is exact: on both grids, all faces with
    corners on both sides are split and listed, with the area fractions of
    the face clipped by the plane, and the returned polygons have these
    areas."""
    center = np.array([0.513, 0.47, 0.5])
    normal = np.array([np.cos(np.radians(25)), np.sin(np.radians(25)), 0.0])
    # Box whose +x face is the plane, reaching beyond the domain elsewhere.
    box = pv.Box(bounds=(-3, 0, -3, 3, -3, 3)).triangulate()
    box.rotate_z(25).translate(center).save(tmp_path / "half.stl")
    grid = GridFIT3D(
        *(0, 1) * 3,
        9,
        9,
        9,
        stl_solids={"half": str(tmp_path / "half.stl")},
        stl_materials={"half": [2, 1, 0]},
        geometry_mode="conformal",
        stl_method="legacy",
        verbose=0,
    )
    solid = grid.region_key_to_id["half"]

    def area(polygon):
        # Area of a planar polygon in 3D; repeated vertices add nothing.
        return 0.5 * np.linalg.norm(np.cross(polygon, np.roll(polygon, -1, 0)).sum(0))

    def outside_fraction(corners):
        # Face clipped to the background side of the plane (one-line
        # Sutherland-Hodgman).
        kept = []
        for p, q in zip(corners, np.roll(corners, -1, axis=0)):
            fp, fq = (p - center) @ normal, (q - center) @ normal
            if fp > 0:
                kept.append(p)
            if (fp > 0) != (fq > 0):
                kept.append(p + fp / (fp - fq) * (q - p))
        return area(np.array(kept)) / area(corners)

    for grid_type in ("primal", "dual"):
        coordinates = np.array(grid._get_grid_coordinates(grid_type))
        n_listed = 0
        for axis, direction in enumerate("xyz"):
            a, b = (axis + 1) % 3, (axis + 2) % 3
            shape = np.full(3, len(coordinates[0]) - 1)
            shape[axis] += 1
            face = np.indices(shape).reshape(3, -1).T
            unit = np.eye(3, dtype=int)
            corner_index = np.stack(
                [face, face + unit[a], face + unit[a] + unit[b], face + unit[b]], axis=1
            )
            corners = np.stack(
                [coordinates[d][corner_index[:, :, d]] for d in range(3)], axis=-1
            )
            side = (corners - center) @ normal > 0
            crossed = np.flatnonzero(side.any(axis=1) & ~side.all(axis=1))

            split = face_polygons(
                grid, grid_type, direction, face, grid.edge_intersections[grid_type]
            )
            np.testing.assert_array_equal(np.sort(split["position"]), crossed)
            assert np.all(split["regions"] == [0, solid])
            for k, position in enumerate(split["position"]):
                face_area = area(corners[position])
                expected = outside_fraction(corners[position])
                # STL vertices are stored in single precision.
                assert split["fractions"][k, 0] == pytest.approx(expected, abs=1e-6)
                for polygon, fraction in zip(
                    split["vertices"][k], split["fractions"][k]
                ):
                    assert area(polygon) == pytest.approx(fraction * face_area)
            flat = flat_field_index(grid, grid_type, "face", direction, face[crossed])
            n_listed += np.count_nonzero(flat >= 0)
        assert len(np.unique(grid.face_fractions[grid_type].face)) == n_listed


def test_thin_layer_inside_edge(tmp_path):
    """A dielectric layer of 5% of a cell lies between two node planes, so
    every node is in vacuum. The x-edges through it keep the layer as a part
    of their own: with the interface normal along x, their permittivity is
    the series value 1 / ((1 - t) + t / eps_r). All other edges stay in
    vacuum, and the layer is reported as a thin feature."""
    eps_r, t = 4.0, 0.05
    x0 = 0.42  # inside the cell [0.4, 0.5]
    pv.Box(bounds=(x0, x0 + t * 0.1, -1, 2, -1, 2)).triangulate().save(
        tmp_path / "layer.stl"
    )
    with pytest.warns(UserWarning, match="thinner than the mesh"):
        grid = GridFIT3D(
            *(0, 1) * 3,
            11,
            11,
            11,
            stl_solids={"layer": str(tmp_path / "layer.stl")},
            stl_materials={"layer": [eps_r, 1, 0]},
            geometry_mode="conformal",
            stl_method="legacy",
            verbose=0,
        )
    assert not grid.region_ids["primal"].any()
    solver = SolverFIT3D(grid, use_stl=True, verbose=0)
    eps = 1.0 / (solver.ieps.to_matrix("x")[:-1, 1:-1, 1:-1] * epsilon_0)
    expected = np.ones_like(eps)
    # STL vertices are stored in single precision.
    expected[4] = 1.0 / ((1.0 - t) + t / eps_r)
    np.testing.assert_allclose(eps, expected, rtol=1e-5)
    for d in "yz":
        eps = 1.0 / (solver.ieps.to_matrix(d)[1:-1, 1:-1, 1:-1] * epsilon_0)
        np.testing.assert_allclose(eps, 1.0)


def test_thin_gap_in_conductor(tmp_path):
    """A dielectric gap of 30% of a cell lies between two node planes of a
    PEC background, so every node is in PEC. Ray tracing reconstructs face
    areas from one interface per edge and cannot give the faces around the
    gap their open area, so it does not list the gap: the edges stay closed
    in their conductor endpoints and all electric DOFs are eliminated
    (ieps = 0). The thin feature is reported."""
    t = 0.3
    x0 = 0.42  # inside the cell [0.4, 0.5]
    pv.Box(bounds=(x0, x0 + t * 0.1, -1, 2, -1, 2)).triangulate().save(
        tmp_path / "gap.stl"
    )
    with pytest.warns(UserWarning, match="thinner than the mesh"):
        grid = GridFIT3D(
            *(0, 1) * 3,
            11,
            11,
            11,
            stl_solids={"gap": str(tmp_path / "gap.stl")},
            stl_materials={"gap": [4.0, 1, 0]},
            stl_material_types={"gap": "normal"},
            bg_material_type="pec",
            conformal_stabilization="area_floor",
            geometry_mode="conformal",
            stl_method="legacy",
            verbose=0,
        )
    assert not grid.region_ids["primal"].any()
    solver = SolverFIT3D(grid, bg="pec", use_stl=True, verbose=0)
    for d in "xyz":
        assert not solver.ieps.to_matrix(d)[1:-1, 1:-1, 1:-1].any()
