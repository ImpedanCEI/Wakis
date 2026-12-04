# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Cut primal metrics at PEC/SIBC walls (``wakis.conformal.metrics``).
"""

import numpy as np
import pytest

from wakis import GridFIT3D, SolverFIT3D
from wakis.conformal.intersections import flat_field_index

from .helpers import (
    ENGINES,
    area,
    convex_solid,
    edges,
    exact_edge_shares,
    exact_face_share,
    faces,
)


@pytest.mark.parametrize("engine", ENGINES)
def test_cut_metrics_tilted_wall(tmp_path, engine):
    """A PEC half-space bounded by a tilted plane in vacuum, without
    stabilization: every primal edge and face it cuts keeps in L and A
    exactly its part outside the wall; all other edges and faces keep their
    full length and area. STL vertices are stored in single precision."""
    path, nodes, normals, offsets = convex_solid("tilted_plane", tmp_path)
    grid = GridFIT3D(
        x=nodes[0],
        y=nodes[1],
        z=nodes[2],
        stl_solids={"wall": path},
        stl_materials={"wall": "pec"},
        stl_material_types={"wall": "pec"},
        geometry_mode="conformal",
        stl_method="legacy",
        verbose=0,
        **ENGINES[engine],
    )
    solver = SolverFIT3D(grid, use_stl=True, verbose=0)
    L, iA = solver.L.toarray(), solver.iA.toarray()
    for direction in "xyz":
        index, start, end = edges(grid, "primal", direction)
        inside, _ = exact_edge_shares(start, end, normals, offsets)
        full = np.linalg.norm(end - start, axis=1)
        cut = (inside > 0) & (inside < 1)
        expected = np.where(cut, (1 - inside) * full, full)
        flat = flat_field_index(grid, "primal", "edge", direction, index)
        np.testing.assert_allclose(L[flat], expected, rtol=0, atol=1e-6 * full.max())

        index, corners = faces(grid, "primal", direction)
        inside = np.array([exact_face_share(c, normals, offsets)[0] for c in corners])
        full = np.array([area(c) for c in corners])
        cut = (inside > 0) & (inside < 1)
        expected = np.where(cut, (1 - inside) * full, full)
        flat = flat_field_index(grid, "primal", "face", direction, index)
        np.testing.assert_allclose(
            1.0 / iA[flat], expected, rtol=0, atol=1e-6 * full.max()
        )
        assert np.any(cut)
