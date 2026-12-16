# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""Fixtures of the conformal tests."""

import pytest
import pyvista as pv

from .helpers import ROD_R, L, R


@pytest.fixture(scope="session")
def pillbox_stls(tmp_path_factory):
    folder = tmp_path_factory.mktemp("stl")
    # Longer than the domain, so the PEC domain walls form the flat end plates
    # and the rod spans the full cavity length.
    for name, radius in (("cavity", R), ("rod", ROD_R)):
        cylinder = pv.Cylinder(
            radius=radius, height=1.2 * L, direction=(0, 0, 1), resolution=200
        )
        cylinder.triangulate().save(folder / f"{name}.stl")
    return {name: str(folder / f"{name}.stl") for name in ("cavity", "rod")}
