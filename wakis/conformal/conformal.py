# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
``Conformal``, kept as ``GridFIT3D.conformal``: the settings, the node
classification and the cut data of the selected engine.
"""

import numpy as np
from scipy.constants import epsilon_0 as eps_0
from scipy.constants import mu_0

from ..materials import material_values
from .intersections import (
    face_polygons,
    flat_field_index,
    node_coordinates,
    region_type_flags,
    report_diagnostics,
    split_faces,
)
from .materials import conformal_materials, region_material_table
from .metrics import conductor_cuts, cut_metrics, thin_sheet_fill
from .raytracing import trace_intersections
from .stabilization import (
    area_floor,
    eliminate_small_edges,
    select_small_edges,
    stabilization_settings,
    timestep_factor,
)


class Conformal:
    """
    Settings and cut data of a conformal ``GridFIT3D``.

    Parameters
    ----------
    options : dict, optional
        ``GridFIT3D(conformal_options=...)``, all keys optional:

        - ``"method"``: engine computing the STL intersections.
          ``"raytracing"`` (default) intersects the grid lines exactly with
          the STL triangles.
        - ``"tol"``: relative tolerance (fraction of an edge) of the
          intersections, 0 < value < 0.5, default 1e-3. STL crossings this
          close to a grid node are snapped to it, and crossings this close
          to each other count as one point (e.g. a grid line through a
          shared triangle edge), so layers thinner than it drop out.
        - ``"stabilization"``: treatment of small cut cells at PEC walls,
          which otherwise limit the stable time step. ``"area_floor"``
          (default) keeps the geometry; in the time-stepping metric, primal
          faces cut by a conductor use at least ``"area_floor"`` as area
          fraction (a simplified form of the area limitation of Benkler et
          al. 2006, see the physics guide), and edges with an active
          fraction below ``"min_edge_fraction"`` are treated as inside the
          conductor. Without the edge elimination, raised areas next to
          nearly covered edges create spurious low-frequency modes. None
          keeps the exact cut areas, at the cost of a time step that can
          become very small (the solver uses at most sqrt(a_min) of the CFL
          limit, see ``SolverTD``).
        - ``"area_floor"``: minimum area fraction of conductor-cut faces,
          0 < value <= 1, default 0.1.
        - ``"min_edge_fraction"``: conductor-cut edges with a smaller
          active fraction are eliminated (E set to zero), 0 <= value < 0.5;
          default the area floor (at most 0.49).
    background_material : list or None
        Background material [eps_r, mu_r, sigma] of the grid; None is a
        normal material.

    Attributes
    ----------
    method, tol, stabilization, area_floor, min_edge_fraction
        The validated options (``stabilization`` "none" or "area_floor";
        both fractions are 0 without the floor).
    region_id_to_key, region_key_to_id, region_material_types : dict
        Solid ID 0 is the background, the STL solids get 1, 2, ... in their
        order (``set_regions``).
    primal_node_masks, dual_node_masks : dict of ndarray of bool
        Per STL key, which primal and dual nodes lie inside the solid. The
        engines need them where solids overlap.
    region_ids : dict of ndarray
        Per grid type, the solid ID of every node; later solids overwrite
        earlier ones.
    edge_fractions, edge_intersections, face_fractions, diagnostics : dict
        The cut data per grid type (see ``intersections.py``).
    layer_crossings : dict
        Per grid type and direction, the centres of layers inside edges with
        the same region at both ends (``EdgeIntersections``), for the
        thin-sheet fill.
    filled_edges, filled_regions : ndarray or None
        Flat primal edges closed at conducting sheets thinner than a cell,
        and the solid closing each (``metrics.thin_sheet_fill``).
    area_floored_faces, small_cut_edges, eliminated_edges : ndarray or None
        Flat primal faces raised to the area floor, conductor-cut edges
        below ``min_edge_fraction`` and those of them eliminated from the
        field update.

    The last five are set when a solver applies the STL materials
    (``cut_primal_metrics``, ``assign_materials``), otherwise None.
    """

    def __init__(self, options=None, background_material=None):
        defaults = {
            "method": "raytracing",
            "tol": 1e-3,
            "stabilization": "area_floor",
            "area_floor": None,
            "min_edge_fraction": None,
        }
        options = {} if options is None else dict(options)
        unknown = set(options) - set(defaults)
        if unknown:
            raise ValueError(
                f"Unknown conformal_options {sorted(unknown)}; "
                f"valid: {tuple(defaults)}."
            )
        options = {**defaults, **options}

        self.method = str(options["method"]).lower()
        if self.method != "raytracing":
            raise ValueError(
                "conformal_options['method'] must be 'raytracing', "
                f"got {self.method!r}."
            )
        self.tol = float(options["tol"])
        if not 0.0 < self.tol < 0.5:
            raise ValueError(
                f"conformal_options['tol'] must be in (0, 0.5), got {self.tol}."
            )
        self.stabilization, self.area_floor, self.min_edge_fraction = (
            stabilization_settings(
                options["stabilization"],
                options["area_floor"],
                options["min_edge_fraction"],
            )
        )
        self.set_regions({}, {}, background_material)
        self.primal_node_masks = {}
        self.dual_node_masks = {}
        self.region_ids = {}
        self.edge_fractions = {}
        self.edge_intersections = {}
        self.layer_crossings = {}
        self.face_fractions = {}
        self.diagnostics = {}
        self.filled_edges = self.filled_regions = None
        self.area_floored_faces = self.small_cut_edges = self.eliminated_edges = None

    @property
    def options(self):
        """The validated options, as accepted by ``conformal_options``."""
        return {
            "method": self.method,
            "tol": self.tol,
            "stabilization": self.stabilization,
            "area_floor": self.area_floor,
            "min_edge_fraction": self.min_edge_fraction,
        }

    def set_regions(self, stl_keys, stl_materials, background_material):
        """
        Number the background and the STL solids for the engines.

        Solid ID 0 is the background; the STL solids get IDs 1, 2, ... in the
        order of ``stl_keys``, which is also their precedence (later solids
        overwrite earlier ones). Every ID is "pec" for eps_r = inf, else
        "normal"; a background without ``background_material`` is normal.
        Users keep working with the STL keys.
        """

        def material_type(material):
            return "pec" if np.isinf(material_values(material)[0]) else "normal"

        self.region_id_to_key = {0: None}
        self.region_key_to_id = {}
        self.region_material_types = {
            0: "normal"
            if background_material is None
            else material_type(background_material)
        }
        for region_id, key in enumerate(stl_keys, start=1):
            self.region_id_to_key[region_id] = key
            self.region_key_to_id[key] = region_id
            self.region_material_types[region_id] = material_type(stl_materials[key])

    def add_node_masks(self, key, mask):
        """
        Store the node masks of STL solid ``key`` from its mask on the
        interleaved node/midpoint lattice of ``GridFIT3D._mark_cells_in_stl``:
        primal nodes at even indices; dual nodes are the cell centres (odd
        indices) and their projections onto the domain faces.
        """
        self.primal_node_masks[key] = mask[::2, ::2, ::2].astype(bool)
        dual_index = [np.r_[0, 1 : n - 1 : 2, n - 1] for n in mask.shape]
        self.dual_node_masks[key] = mask[np.ix_(*dual_index)].astype(bool)

    def build(self, grid):
        """
        Number the STL solids of ``grid``, classify the nodes from the node
        masks, run the engine, split the cut faces along its crossings and
        report the geometry diagnostics. ``grid.conformal`` must be this
        object: the engines read the classification from there.
        """
        self.set_regions(grid.stl_solids, grid.stl_materials, grid.background_material)
        dtype = np.min_scalar_type(len(self.region_key_to_id))
        for grid_type, node_masks in (
            ("primal", self.primal_node_masks),
            ("dual", self.dual_node_masks),
        ):
            shape = tuple(len(c) for c in node_coordinates(grid, grid_type))
            ids = np.zeros(shape, dtype=dtype)
            for key, region_id in self.region_key_to_id.items():
                ids[node_masks[key]] = region_id
            self.region_ids[grid_type] = ids

        (
            self.edge_fractions,
            self.edge_intersections,
            self.layer_crossings,
            self.diagnostics,
        ) = trace_intersections(grid)
        self.face_fractions = {
            grid_type: split_faces(grid, grid_type, edges)
            for grid_type, edges in self.edge_intersections.items()
        }
        report_diagnostics(self.diagnostics, grid.verbose)

    def cut_primal_metrics(self, grid, L, iA):
        """
        Cut the primal edge lengths and face areas at the conductor walls.

        Only the primal metrics change, as in Dey-Mittra-type schemes: cutting
        the dual metrics as well removes the conductor volume twice, which
        lowers the stable time step and the accuracy. Conducting
        sheets thinner than a cell are closed on a node plane instead of cut
        (``metrics.thin_sheet_fill``; their materials are set in
        ``assign_materials``): cut faces whose edges are all closed by PEC
        would otherwise still lower the stable time step. The remaining cut faces
        are raised to the area floor; their edges below
        ``min_edge_fraction`` are kept for elimination.

        Parameters
        ----------
        grid : GridFIT3D
            The grid of this conformal geometry.
        L, iA : Field
            Uncut primal edge lengths and inverse face areas.

        Returns
        -------
        L, iA : Field
            The cut metrics.
        dt_factor : float
            Stable time-step reduction ``sqrt(a_min)`` of the cut faces
            (``stabilization.timestep_factor``), minimum over MPI ranks.
        """
        edge, edge_fraction, face, face_fraction, _ = conductor_cuts(grid)
        self.filled_edges, self.filled_regions, filled_faces = thin_sheet_fill(grid)
        pec = region_type_flags(grid)[1][self.filled_regions]
        keep = ~np.isin(edge, self.filled_edges[pec])
        edge, edge_fraction = edge[keep], edge_fraction[keep]
        keep = ~np.isin(face, filled_faces)
        face, face_fraction = face[keep], face_fraction[keep]
        face_fraction, floored = area_floor(face_fraction, self.area_floor)
        self.area_floored_faces = face[floored]
        self.small_cut_edges = select_small_edges(
            edge, edge_fraction, self.min_edge_fraction
        )
        L, iA = cut_metrics(grid, L, iA, edge, edge_fraction, face, face_fraction)
        dt_factor = timestep_factor(face_fraction, grid.comm if grid.use_mpi else None)
        return L, iA, dt_factor

    def assign_materials(self, grid, ieps, imu, sigma, background_material):
        """
        Set the material fields from the cut volumes
        (``materials.conformal_materials``), give the edges closed at thin
        sheets their sheet material and eliminate the small cut edges. Call after
        ``cut_primal_metrics``.

        Parameters
        ----------
        grid : GridFIT3D
            The grid of this conformal geometry.
        ieps, imu, sigma : Field
            Inverse permittivity, inverse permeability and conductivity,
            overwritten in place.
        background_material : sequence of float
            Background [eps_r, mu_r, sigma] of the solver.
        """
        region_values = region_material_table(grid, *background_material)
        materials = conformal_materials(grid, region_values)
        for d in ("x", "y", "z"):
            setattr(ieps, f"field_{d}", 1.0 / (materials["eps_r"][d] * eps_0))
            setattr(imu, f"field_{d}", 1.0 / (materials["mu_r"][d] * mu_0))
            setattr(sigma, f"field_{d}", materials["sigma"][d])

        # PEC (eps_r = inf) eliminates the filled edges.
        eps_r = region_values["eps_r"][self.filled_regions]
        ieps.array[self.filled_edges] = 1.0 / (eps_r * eps_0)
        normal = np.isfinite(eps_r)
        sigma.array[self.filled_edges[normal]] = region_values["sigma"][
            self.filled_regions[normal]
        ]
        self.eliminated_edges = eliminate_small_edges(ieps, self.small_cut_edges)

    def mesh_slice(self, grid, grid_type, normal, index):
        """
        Conformal geometry of one grid plane for ``plot_mesh_materials``, in
        the in-plane directions (a, b) of the plane normal to ``normal``.

        Parameters
        ----------
        grid : GridFIT3D
            The grid of this conformal geometry.
        grid_type : {"primal", "dual"}
        normal : {"x", "y", "z"}
        index : int
            Node index of the plane along ``normal``.

        Returns
        -------
        dict
            ``diagnostics``: in-plane positions (n, 2) of the edges flagged by
            the geometry diagnostics (``_slice_diagnostics``). On the dual
            grid also ``eliminated`` (Na, Nb), the eliminated electric DOFs
            along ``normal`` held by the plane. On the primal grid also:

            - ``conductor`` (Na, Nb): nodes in a conductor;
            - ``alpha``: per in-plane direction d, the crossing position of
              the edges along d (NaN if not cut), the edge direction on axis 0;
            - ``mixed`` (n_faces,): faces with conductor and other corners;
            - ``cell``: flat face positions of the split mixed faces, with
              their ``material_polygons`` and ``pec_polygons`` (n, 6, 2);
            - ``floored`` (Na-1, Nb-1): faces raised to the area floor.
        """
        axis = "xyz".index(normal)
        a, b = (d for d in "xyz" if d != normal)
        ia, ib = "xyz".index(a), "xyz".index(b)
        result = {
            "diagnostics": self._slice_diagnostics(grid, grid_type, normal, index)
        }

        if grid_type == "dual":
            # Dual plane t[i] holds the electric DOFs of the primal edges i-1.
            shape = (grid.Nx, grid.Ny, grid.Nz)
            N = np.prod(shape)
            removed = self.eliminated_edges
            removed = removed[removed // N == axis] % N
            edge = np.column_stack(np.unravel_index(removed, shape, order="F"))
            edge = edge[edge[:, axis] == index - 1]
            eliminated = np.zeros((shape[ia], shape[ib]), dtype=bool)
            eliminated[edge[:, ia], edge[:, ib]] = True
            result["eliminated"] = eliminated
            return result

        coords = node_coordinates(grid, "primal")
        ca, cb = coords[ia], coords[ib]
        _, is_conductor = region_type_flags(grid)
        conductor = is_conductor[np.take(self.region_ids["primal"], index, axis=axis)]
        face = np.stack(
            np.meshgrid(np.arange(len(ca) - 1), np.arange(len(cb) - 1), indexing="ij"),
            axis=-1,
        ).reshape(-1, 2)
        face = np.insert(face, axis, index, axis=1)
        flat = flat_field_index(grid, "primal", "face", normal, face)
        floored = np.isin(flat, self.area_floored_faces).reshape(len(ca) - 1, -1)
        corners = np.stack(
            [
                conductor[:-1, :-1],
                conductor[1:, :-1],
                conductor[1:, 1:],
                conductor[:-1, 1:],
            ]
        )
        mixed = (corners.any(axis=0) & ~corners.all(axis=0)).ravel()

        # Faces cut by a conductor wall and split in the face fractions: the
        # part in the normal material and the conductor part.
        listed = mixed & np.isin(flat, self.face_fractions["primal"].face)
        split = face_polygons(
            grid, "primal", normal, face[listed], self.edge_intersections["primal"]
        )
        normal_side = ~is_conductor[split["regions"]]
        drawn = normal_side.any(axis=1)
        cell = np.flatnonzero(listed)[split["position"]][drawn]
        rows = np.arange(len(cell))
        side = np.argmax(normal_side[drawn], axis=1)
        vertices = split["vertices"][drawn][:, :, :, [ia, ib]]

        alpha = {}
        for d, other in ((a, b), (b, a)):
            i_d, i_other = "xyz".index(d), "xyz".index(other)
            cuts = self.edge_intersections["primal"][d]
            on_plane = cuts.index[:, axis] == index
            alpha[d] = np.full((len(coords[i_d]) - 1, len(coords[i_other])), np.nan)
            alpha[d][cuts.index[on_plane, i_d], cuts.index[on_plane, i_other]] = (
                cuts.alpha[on_plane]
            )

        result.update(
            conductor=conductor,
            alpha=alpha,
            mixed=mixed,
            cell=cell,
            material_polygons=vertices[rows, side],
            pec_polygons=vertices[rows, 1 - side],
            floored=floored,
        )
        return result

    def _slice_diagnostics(self, grid, grid_type, normal, index):
        """
        In-plane positions of the edges flagged by the geometry diagnostics:
        the midpoints of the flagged in-plane edges of the shown grid and, on
        the dual grid, the points where a flagged primal edge pierces the
        plane (its midpoint).
        """
        keys = ("thin_feature", "inconsistent", "closed_gap")
        if not self.diagnostics:
            return {key: np.empty((0, 2)) for key in keys}
        axis = "xyz".index(normal)
        a, b = (d for d in "xyz" if d != normal)
        ia, ib = "xyz".index(a), "xyz".index(b)
        coords = node_coordinates(grid, grid_type)
        primal = node_coordinates(grid, "primal")

        def points(edge, plane_index, coords, d):
            # In-plane position of the edges (geometry indices) on the plane:
            # their midpoint along d.
            edge = edge[edge[:, axis] == plane_index]
            point = []
            for k in (ia, ib):
                c = coords[k][edge[:, k]]
                if "xyz"[k] == d:
                    c = 0.5 * (c + coords[k][edge[:, k] + 1])
                point.append(c)
            return np.column_stack(point)

        result = {}
        for key in keys:
            found = [
                points(self.diagnostics[grid_type][d][key], index, coords, d)
                for d in (a, b)
            ]
            # Dual plane t[i] cuts the primal edges i-1 along the normal at
            # their midpoints: these edges pierce the dual faces of the plane.
            if grid_type == "dual":
                found.append(
                    points(
                        self.diagnostics["primal"][normal][key],
                        index - 1,
                        primal,
                        normal,
                    )
                )
            result[key] = np.vstack(found)
        return result

    def save_to_h5(self, group):
        """Write the options and the node masks to an HDF5 group."""
        for name, value in self.options.items():
            group.attrs[name] = value
        for name in ("primal_node_masks", "dual_node_masks"):
            masks = group.create_group(name)
            for key, mask in getattr(self, name).items():
                masks.create_dataset(key, data=mask)

    @classmethod
    def load_from_h5(cls, group, grid):
        """
        Restore the options and node masks of ``save_to_h5`` for ``grid``
        (whose STL dictionaries and coordinates are already loaded). The cut
        data is recomputed with ``build``.
        """
        conformal = cls(dict(group.attrs), grid.background_material)
        for name, grid_type in (
            ("primal_node_masks", "primal"),
            ("dual_node_masks", "dual"),
        ):
            shape = tuple(len(c) for c in node_coordinates(grid, grid_type))
            for key, dataset in group[name].items():
                mask = np.asarray(dataset[()], dtype=bool)
                if mask.shape != shape:
                    raise ValueError(
                        f"Conformal {name} '{key}' has shape {mask.shape}; the "
                        f"grid requires {shape}. Recreate and save the grid."
                    )
                getattr(conformal, name)[key] = mask
        return conformal
