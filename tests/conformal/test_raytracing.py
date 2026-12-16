# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Ray-tracing engine (``wakis.conformal.raytracing``): coincident walls,
surfaces touching grid lines and nodes, and thin gaps.
"""

import numpy as np
import pytest
import pyvista as pv

from wakis import GridFIT3D, SolverTD
from wakis.conformal.intersections import (
    edge_diagnostic_masks,
    flat_field_index,
)
from wakis.conformal.plotting import _mesh_slice_data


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
        return GridFIT3D(
            *(-0.2, 0.2) * 3,
            13,
            13,
            13,
            stl_solids={key: str(folder / f"{key}.stl") for key in ("cav", "slab")},
            stl_materials={"cav": "vacuum", "slab": [4, 1, 0]},
            background_material="pec",
            geometry_mode="conformal",
            stl_method="legacy",
            verbose=0,
        )

    grid = build(0.15, tmp_path / "coincident")
    reference = build(0.10, tmp_path / "reference")
    slab = grid.conformal.region_key_to_id["slab"]
    np.testing.assert_array_equal(
        grid.conformal.region_ids["primal"], reference.conformal.region_ids["primal"]
    )

    def wall(g):
        # Cut edges between PEC (0) and the slab, and the faces split there.
        edges = []
        regions = g.conformal.region_ids["primal"]
        for direction, cuts in g.conformal.edge_intersections["primal"].items():
            step = np.eye(3, dtype=int)["xyz".index(direction)]
            start = regions[tuple(cuts.index.T)]
            end = regions[tuple((cuts.index + step).T)]
            pair = (np.minimum(start, end) == 0) & (np.maximum(start, end) == slab)
            flat = flat_field_index(g, "primal", "edge", direction, cuts.index[pair])
            edges.append(np.column_stack((flat, cuts.alpha[pair])))
        edges = np.concatenate(edges)
        # PEC parts of the faces split between PEC and the slab.
        parts = g.conformal.face_fractions["primal"]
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
        background_material="pec",
        geometry_mode="conformal",
        stl_method="voxelize_rectilinear",
        verbose=0,
    )
    for grid_type in ("primal", "dual"):
        for direction in "xyz":
            _, inconsistent = edge_diagnostic_masks(grid, grid_type, direction)
            assert not inconsistent.any(), (grid_type, direction)


@pytest.mark.parametrize("separate", [True, False])
def test_background_gap_between_solids(tmp_path, capsys, separate):
    """Two vacuum boxes in a PEC background leave a PEC wall of 20% of a
    cell between them, inside the cells [0.4, 0.5]. As two STL solids, the
    wall lies between two different surfaces, as at a wall shared by two
    separately triangulated solids: the gap is closed and reported, and the
    edges across it stay open. As one solid with two parts, the wall is
    bounded twice by the same surface, a real thin wall: it is kept and
    closed on a node plane, so the edges across it are eliminated."""
    boxes = [
        pv.Box(bounds=bounds).triangulate()
        for bounds in ((0, 0.43, -1, 2, -1, 2), (0.45, 1, -1, 2, -1, 2))
    ]
    if separate:
        stl_solids = {f"vac{n}": str(tmp_path / f"vac{n}.stl") for n in range(2)}
        for box, path in zip(boxes, stl_solids.values()):
            box.save(path)
    else:
        stl_solids = {"vac": str(tmp_path / "vac.stl")}
        (boxes[0] + boxes[1]).extract_surface(algorithm="dataset_surface").save(
            stl_solids["vac"]
        )
    grid = GridFIT3D(
        *(0, 1) * 3,
        11,
        11,
        11,
        stl_solids=stl_solids,
        stl_materials={key: "vacuum" for key in stl_solids},
        background_material="pec",
        geometry_mode="conformal",
        stl_method="legacy",
        verbose=1,
    )
    message = capsys.readouterr().out
    closed = grid.conformal.diagnostics["primal"]["x"]["closed_gap"]
    solver = SolverTD(grid, use_stl=True, verbose=0)
    across = solver.ieps.to_matrix("x")[4, 1:-1, 1:-1]  # x-edges [0.4, 0.5]
    # The mesh plot marks the closed edges of the plane z = 0.5.
    markers = _mesh_slice_data(solver, "primal", "z", 5, "eps", [])["diagnostics"]
    assert len(markers["closed_gap"]) == np.sum(closed[:, 2] == 5)
    if separate:
        assert "gap is closed" in message and len(closed) > 0
        assert np.all(across > 0)
    else:
        assert "gap is closed" not in message and len(closed) == 0
        assert not across.any()


def test_thin_gap_in_conductor(tmp_path, capsys):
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
    grid = GridFIT3D(
        *(0, 1) * 3,
        11,
        11,
        11,
        stl_solids={"gap": str(tmp_path / "gap.stl")},
        stl_materials={"gap": [4.0, 1, 0]},
        background_material="pec",
        geometry_mode="conformal",
        stl_method="legacy",
        verbose=1,
    )
    assert "thinner than the mesh" in capsys.readouterr().out
    assert not grid.conformal.region_ids["primal"].any()
    solver = SolverTD(grid, bg="pec", use_stl=True, verbose=0)
    for d in "xyz":
        assert not solver.ieps.to_matrix(d)[1:-1, 1:-1, 1:-1].any()
