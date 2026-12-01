# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Ray-tracing engine (``wakis.conformal.raytracing``): coincident walls,
surfaces touching grid lines and nodes, and thin gaps.
"""

import warnings

import numpy as np
import pytest
import pyvista as pv

from wakis import GridFIT3D, SolverFIT3D
from wakis.conformal.intersections import (
    edge_diagnostic_masks,
    flat_field_index,
)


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
