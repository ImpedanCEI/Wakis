# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Plots of the conformal geometry on the FIT mesh.

``plot_mesh_materials`` (``SolverFIT3D.plot_mesh_materials``) shows one grid
plane with the mesh, the effective material of every face, the cut faces and
edges at PEC/SIBC walls, the stabilization and the geometry diagnostics. It
works for staircase grids as well, which show uncut cells only.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import epsilon_0 as eps_0
from scipy.constants import mu_0

from .intersections import face_polygons, flat_field_index, region_type_flags


def plot_mesh_materials(
    solver,
    grid_type="primal",
    normal="z",
    index=None,
    quantity="eps",
    interactive=False,
    show_stl=True,
    show_stabilization=True,
    show_diagnostics=True,
    cmap="viridis",
    ax=None,
):
    """
    2D view of the FIT mesh and its effective materials in one grid plane;
    see ``SolverFIT3D.plot_mesh_materials``.
    """
    if grid_type not in ("primal", "dual"):
        raise ValueError("grid_type must be 'primal' or 'dual'.")
    if normal not in ("x", "y", "z"):
        raise ValueError("normal must be 'x', 'y' or 'z'.")
    if grid_type == "dual" and quantity not in ("eps", "sigma"):
        raise ValueError("quantity must be 'eps' or 'sigma'.")

    from mpl_toolkits.axes_grid1 import make_axes_locatable

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6.5))
    else:
        fig = ax.figure

    # Read once: every redraw slices the same surfaces.
    surfaces = (
        [solver.grid.read_stl(key) for key in solver.grid.stl_solids]
        if show_stl and solver.grid.stl_solids
        else []
    )
    state = {
        "grid_type": grid_type,
        "normal": normal,
        "index": index,
        "quantity": quantity,
        "colorbar": None,
    }

    def draw():
        ax.clear()
        data = _mesh_slice_data(
            solver,
            state["grid_type"],
            state["normal"],
            state["index"],
            state["quantity"],
            surfaces,
        )
        state["index"] = state["shown_index"] = data["index"]
        mappable = _draw_mesh_slice(
            ax, data, cmap, show_stl, show_stabilization, show_diagnostics
        )
        if state["colorbar"] is None:
            colorbar_ax = make_axes_locatable(ax).append_axes(
                "right", size="4%", pad=0.1
            )
            state["colorbar"] = fig.colorbar(mappable, cax=colorbar_ax)
        else:
            state["colorbar"].update_normal(mappable)
        state["colorbar"].set_label(data["label"])
        fig.canvas.draw_idle()

    draw()

    if interactive:
        _add_mesh_slice_widgets(solver, fig, state, draw)

    return fig, ax


def _mesh_slice_range(solver, grid_type, normal):
    """First and last plane index along ``normal`` for plot_mesh_materials."""
    n_nodes = (solver.Nx, solver.Ny, solver.Nz)["xyz".index(normal)]
    # Dual planes 0 and N lie on the domain boundary and carry no DOFs.
    return (0, n_nodes - 1) if grid_type == "primal" else (1, n_nodes - 1)


def _mesh_slice_data(solver, grid_type, normal, index, quantity, surfaces):
    """
    Collect the faces, edges and STL lines of one grid plane.

    Returns plain 2D geometry (in the in-plane coordinates a, b) as
    arrays over the plane: the material value and flags of every face,
    the polygons of cut faces and the edge segments per style, so that
    drawing is separate from the FIT data access. ``surfaces`` are the
    STL surfaces (read once by the caller) to intersect with the plane.
    """
    low, high = _mesh_slice_range(solver, grid_type, normal)
    if index is None:
        index = (low + high) // 2
    index = int(index)
    if not low <= index <= high:
        raise ValueError(
            f"{grid_type} plane index along {normal} must be in "
            f"[{low}, {high}], got {index}."
        )

    axis = "xyz".index(normal)
    a, b = (d for d in "xyz" if d != normal)
    ia, ib = "xyz".index(a), "xyz".index(b)
    grid = solver.grid
    coords = grid._get_grid_coordinates(grid_type)
    ca, cb = coords[ia], coords[ib]

    def plane(values, plane_index=index):
        # 2D (a, b) slice of a 3D array at the plane. A GPU solver keeps its
        # material fields on the GPU (CuPy), which refuses an implicit
        # conversion to NumPy: copy them to the host first.
        values = values.get() if hasattr(values, "get") else np.asarray(values)
        return np.take(values, plane_index, axis=axis)

    def runs(mask, c_along, c_across):
        # One segment per run of consecutive True edges along axis 0 of
        # ``mask`` (edge i spans c_along[i] ... c_along[i + 1], line j
        # lies at c_across[j]): long lines instead of single edges.
        padded = np.zeros((mask.shape[1], mask.shape[0] + 2), dtype=np.int8)
        padded[:, 1:-1] = mask.T
        change = np.diff(padded, axis=1)
        line, first = np.nonzero(change == 1)
        _, stop = np.nonzero(change == -1)
        return np.stack(
            [
                np.column_stack((c_along[first], c_across[line])),
                np.column_stack((c_along[stop], c_across[line])),
            ],
            axis=1,
        )

    def in_plane(segments, d):
        # (along, across) segments of edges along d in (a, b) order.
        return segments if d == a else segments[..., ::-1]

    ieps = {d: solver.ieps.to_matrix(d) for d in "xyz"}
    # The cut-cell metrics only exist when the solver applies the STL
    # materials (use_stl=True); otherwise show the uncut mesh.
    conformal = (
        grid.geometry_mode == "conformal" and solver.area_floored_faces is not None
    )
    empty_polygons = np.empty((0, 6, 2))
    material_polygons, pec_polygons = empty_polygons, empty_polygons
    polygon_values = np.empty(0)
    segments = {"mesh": [], "pec": [], "eliminated": []}

    if grid_type == "primal":
        # Faces (Na-1, Nb-1) and the edges along a (Na-1, Nb) and b
        # (Na, Nb-1) of the plane.
        live = {a: plane(ieps[a])[:-1, :] != 0.0, b: plane(ieps[b])[:, :-1] != 0.0}
        values = 1.0 / (plane(solver.imu.to_matrix(normal))[:-1, :-1] * mu_0)
        # No active edge around the face: no circulation of E drives
        # this H DOF, the face is inside PEC.
        pec = ~live[a][:, :-1] & ~live[a][:, 1:] & ~live[b][:-1, :] & ~live[b][1:, :]
        face = np.stack(
            np.meshgrid(np.arange(len(ca) - 1), np.arange(len(cb) - 1), indexing="ij"),
            axis=-1,
        ).reshape(-1, 2)
        face = np.insert(face, axis, index, axis=1)
        flat = flat_field_index(grid, "primal", "face", normal, face)
        floored = np.zeros(values.shape, dtype=bool)
        unresolved = np.zeros(values.shape, dtype=bool)
        if conformal:
            floored = np.isin(flat, solver.area_floored_faces).reshape(values.shape)
            _, is_conductor = region_type_flags(grid)
            conductor = is_conductor[plane(grid.region_ids["primal"])]
            corners = np.stack(
                [
                    conductor[:-1, :-1],
                    conductor[1:, :-1],
                    conductor[1:, 1:],
                    conductor[:-1, 1:],
                ]
            )
            mixed = (corners.any(axis=0) & ~corners.all(axis=0)).ravel()
            # Faces cut by a conductor wall and split in the contract:
            # draw the part in the normal material and the conductor
            # part separately.
            listed = mixed & np.isin(flat, grid.face_fractions["primal"].face)
            split = face_polygons(
                grid,
                "primal",
                normal,
                face[listed],
                grid.edge_intersections["primal"],
            )
            normal_side = ~is_conductor[split["regions"]]
            drawn = normal_side.any(axis=1)
            cell = np.flatnonzero(listed)[split["position"]][drawn]
            rows = np.arange(len(cell))
            side = np.argmax(normal_side[drawn], axis=1)
            vertices = split["vertices"][drawn][:, :, :, [ia, ib]]
            resolved = np.zeros(mixed.shape, dtype=bool)
            resolved[cell] = True
            unresolved = (mixed & ~resolved).reshape(values.shape)
            # Faces inside PEC stay grey as a whole.
            shown = ~pec.ravel()[cell]
            material_polygons = vertices[rows, side][shown]
            pec_polygons = vertices[rows, 1 - side][shown]
            polygon_values = values.ravel()[cell[shown]]
            resolved[cell[~shown]] = False
            values = np.where(resolved.reshape(values.shape), np.nan, values)

        # In-plane primal edges: E DOFs. The active part (in the normal
        # material) is drawn dark, edges and edge parts in PEC lighter.
        for d, other in ((a, b), (b, a)):
            c_d, c_other = coords["xyz".index(d)], coords["xyz".index(other)]
            # Edge arrays with the edge direction along axis 0.
            orient = (lambda x: x) if d == a else np.transpose
            alive = orient(live[d])
            if not conformal:
                segments["pec"].append(in_plane(runs(~alive, c_d, c_other), d))
                segments["mesh"].append(in_plane(runs(alive, c_d, c_other), d))
                continue
            start = orient(conductor[:-1, :] if d == a else conductor[:, :-1])
            end = orient(conductor[1:, :] if d == a else conductor[:, 1:])
            cuts = grid.edge_intersections["primal"][d]
            on_plane = cuts.index[:, axis] == index
            alpha = np.full(alive.shape, np.nan)
            alpha[
                cuts.index[on_plane, "xyz".index(d)],
                cuts.index[on_plane, "xyz".index(other)],
            ] = cuts.alpha[on_plane]

            full_pec = start & end
            eliminated = ~full_pec & ~alive  # removed entirely
            cut = ~full_pec & alive & (start != end) & np.isfinite(alpha)
            segments["pec"].append(in_plane(runs(full_pec, c_d, c_other), d))
            segments["eliminated"].append(in_plane(runs(eliminated, c_d, c_other), d))
            segments["mesh"].append(
                in_plane(runs(~full_pec & ~eliminated & ~cut, c_d, c_other), d)
            )
            # Cut edges: the active part up to the wall, and the part
            # inside the conductor.
            i, j = np.nonzero(cut)
            t = alpha[i, j]
            from_start = start[i, j]
            p0, p1, q = c_d[i], c_d[i + 1], c_other[j]

            def piece(s0, s1, p0=p0, p1=p1, q=q):
                return np.stack(
                    [
                        np.column_stack((p0 + s0 * (p1 - p0), q)),
                        np.column_stack((p0 + s1 * (p1 - p0), q)),
                    ],
                    axis=1,
                )

            segments["mesh"].append(
                in_plane(
                    piece(np.where(from_start, t, 0.0), np.where(from_start, 1.0, t)),
                    d,
                )
            )
            segments["pec"].append(
                in_plane(
                    piece(np.where(from_start, 0.0, t), np.where(from_start, t, 1.0)),
                    d,
                )
            )

        label = rf"$\mu_{{r,{normal}}}$"
        log_scale = False

    else:
        e_index = index - 1  # dual plane t[i] holds the E DOFs of edge i-1
        eps_plane = plane(ieps[normal], e_index)
        pec = eps_plane == 0.0
        if quantity == "eps":
            with np.errstate(divide="ignore"):  # PEC edges: ieps = 0
                values = 1.0 / (eps_plane * eps_0)
            label = rf"$\varepsilon_{{r,{normal}}}$"
        else:
            values = np.array(plane(solver.sigma.to_matrix(normal), e_index))
            label = rf"$\sigma_{{{normal}}}$ [S/m]"
        values = np.where(pec, np.nan, values)
        floored = np.zeros(pec.shape, dtype=bool)
        if conformal:
            N = solver.N
            removed = solver.eliminated_edges
            removed = removed[removed // N == axis] % N
            edge = np.column_stack(
                np.unravel_index(removed, (solver.Nx, solver.Ny, solver.Nz), order="F")
            )
            edge = edge[edge[:, axis] == e_index]
            floored[edge[:, ia], edge[:, ib]] = True
        unresolved = np.zeros(pec.shape, dtype=bool)
        # Dual edges are never cut: draw them as full grid lines.
        segments["mesh"] += [
            np.array([[(ca[0], q), (ca[-1], q)] for q in cb]),
            np.array([[(p, cb[0]), (p, cb[-1])] for p in ca]),
        ]
        log_scale = quantity == "sigma"

    diagnostics = _mesh_slice_diagnostics(solver, grid_type, normal, index, conformal)

    stl_lines = []
    position = coords[axis][index]
    origin = np.zeros(3)
    origin[axis] = position
    for surface in surfaces:
        section = surface.slice(normal=np.eye(3)[axis], origin=origin)
        for line in range(section.n_cells):
            stl_lines.append(section.get_cell(line).points[:, [ia, ib]])

    return {
        "index": index,
        "nodes": (ca, cb),
        "values": values,
        "pec": pec,
        "floored": floored,
        "unresolved": unresolved,
        "material_polygons": material_polygons,
        "polygon_values": polygon_values,
        "pec_polygons": pec_polygons,
        "edges": {
            style: np.concatenate(parts) if parts else np.empty((0, 2, 2))
            for style, parts in segments.items()
        },
        "stl_lines": stl_lines,
        "diagnostics": diagnostics,
        "label": label,
        "log_scale": log_scale,
        "xlabel": f"{a} [m]",
        "ylabel": f"{b} [m]",
        "limits": ((ca[0], ca[-1]), (cb[0], cb[-1])),
        "title": (f"{grid_type} mesh, {normal} = {position:.4g} m (index {index})"),
    }


def _mesh_slice_diagnostics(solver, grid_type, normal, index, conformal):
    """
    Positions of edges flagged by the conformal geometry diagnostics.

    Returns ``{"thin_feature": points, "inconsistent": points}`` with
    (n, 2) arrays of in-plane coordinates. Marked are the midpoints of
    the flagged in-plane edges of the shown grid and, on the dual grid,
    the points where a flagged primal edge pierces the plane (its
    midpoint). Staircase grids have no diagnostics.
    """
    empty = np.empty((0, 2))
    grid = solver.grid
    if not conformal or not grid.conformal_diagnostics:
        return {"thin_feature": empty, "inconsistent": empty}

    axis = "xyz".index(normal)
    a, b = (d for d in "xyz" if d != normal)
    ia, ib = "xyz".index(a), "xyz".index(b)
    coords = grid._get_grid_coordinates(grid_type)
    primal = grid._get_grid_coordinates("primal")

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
    for key in ("thin_feature", "inconsistent"):
        found = [
            points(grid.conformal_diagnostics[grid_type][d][key], index, coords, d)
            for d in (a, b)
        ]
        # Dual plane t[i] cuts the primal edges i-1 along the normal at
        # their midpoints: these edges pierce the dual faces of the plane.
        if grid_type == "dual":
            found.append(
                points(
                    grid.conformal_diagnostics["primal"][normal][key],
                    index - 1,
                    primal,
                    normal,
                )
            )
        result[key] = np.vstack(found)
    return result


def _draw_mesh_slice(
    ax, data, cmap, show_stl, show_stabilization, show_diagnostics=True
):
    """Draw the output of _mesh_slice_data; return the face mappable."""
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.colors import ListedColormap, LogNorm, Normalize
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    ca, cb = data["nodes"]
    values = data["values"]
    # The colour scale covers all faces outside PEC, cut ones included.
    material = np.concatenate([values[~data["pec"]], data["polygon_values"]])
    polygon_values = data["polygon_values"]

    colormap = plt.get_cmap(cmap).copy()
    colormap.set_bad("white")
    positive = material[material > 0]
    if not np.isfinite(material).any():
        norm = Normalize(0.0, 1.0)  # plane entirely inside PEC
    elif data["log_scale"] and positive.size:
        norm = LogNorm(positive.min(), positive.max())
        values = np.where(values > 0, values, np.nan)
        polygon_values = np.where(polygon_values > 0, polygon_values, np.nan)
    else:
        low, high = np.nanmin(material), np.nanmax(material)
        if high - low < 1e-9 * max(abs(high), 1.0):
            low, high = low - 0.5, high + 0.5
        norm = Normalize(low, high)

    def rectangles(mask):
        i, j = np.nonzero(mask)
        return np.stack(
            [
                np.column_stack((ca[i], cb[j])),
                np.column_stack((ca[i + 1], cb[j])),
                np.column_stack((ca[i + 1], cb[j + 1])),
                np.column_stack((ca[i], cb[j + 1])),
            ],
            axis=1,
        )

    # One mesh for the uncut faces (cut ones are NaN), the cut faces as
    # polygons on top in the same colour scale.
    mappable = ax.pcolormesh(
        ca, cb, np.ma.masked_invalid(values).T, cmap=colormap, norm=norm
    )
    ax.add_collection(
        PolyCollection(
            data["material_polygons"],
            array=polygon_values,
            cmap=colormap,
            norm=norm,
            edgecolors="none",
        )
    )
    ax.pcolormesh(
        ca,
        cb,
        np.ma.masked_where(~data["pec"], np.zeros(data["pec"].shape)).T,
        cmap=ListedColormap(["0.6"]),
    )
    ax.add_collection(
        PolyCollection(data["pec_polygons"], facecolors="0.6", edgecolors="none")
    )
    ax.add_collection(
        PolyCollection(
            rectangles(data["unresolved"]),
            facecolors="none",
            edgecolors="0.3",
            hatch="//",
            linewidths=0.0,
        )
    )
    edges = data["edges"]
    ax.add_collection(LineCollection(edges["pec"], colors="0.45", linewidths=0.6))
    ax.add_collection(LineCollection(edges["mesh"], colors="0.25", linewidths=0.6))

    handles = [Patch(facecolor="0.6", label="PEC")]
    if show_stabilization:
        ax.add_collection(
            PolyCollection(
                rectangles(data["floored"]),
                facecolors="none",
                edgecolors="red",
                linewidths=1.2,
                zorder=2,  # above the mesh lines, below the STL
            )
        )
        ax.add_collection(
            LineCollection(
                edges["eliminated"], colors="red", linewidths=1.2, linestyles="--"
            )
        )
        if data["floored"].any() or len(edges["eliminated"]):
            handles.append(Patch(facecolor="none", edgecolor="red", label="stabilized"))
    if data["unresolved"].any():
        handles.append(
            Patch(facecolor="none", edgecolor="0.3", hatch="//", label="unresolved")
        )
    if show_stl and data["stl_lines"]:
        ax.add_collection(
            LineCollection(data["stl_lines"], colors="black", linewidths=1.8)
        )
        handles.append(Line2D([], [], color="black", linewidth=1.8, label="STL"))

    if show_diagnostics:
        styles = {
            "thin_feature": dict(
                marker="o", markerfacecolor="none", color="darkorange"
            ),
            "inconsistent": dict(marker="x", color="magenta"),
        }
        for key, points in data["diagnostics"].items():
            if not len(points):
                continue
            style = dict(linestyle="none", markersize=7, markeredgewidth=1.6)
            style.update(styles[key])
            ax.plot(points[:, 0], points[:, 1], zorder=5, **style)
            label = f"{key.replace('_', ' ')} ({len(points)})"
            handles.append(Line2D([], [], label=label, **style))

    (x0, x1), (y0, y1) = data["limits"]
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xlabel(data["xlabel"])
    ax.set_ylabel(data["ylabel"])
    ax.set_title(data["title"])
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.15, 1.0), fontsize=8)
    return mappable


def _add_mesh_slice_widgets(solver, fig, state, draw):
    """Material and normal buttons and an index slider for
    plot_mesh_materials."""
    from matplotlib.widgets import RadioButtons, Slider

    fig.subplots_adjust(left=0.22, bottom=0.16)
    low, high = _mesh_slice_range(solver, state["grid_type"], state["normal"])
    slider = Slider(
        fig.add_axes([0.22, 0.04, 0.5, 0.03]),
        "index",
        low,
        high,
        valinit=state["index"],
        valstep=1,
    )

    def update_slider():
        # Primal planes run 0 ... N-1, dual planes 1 ... N-1.
        low, high = _mesh_slice_range(solver, state["grid_type"], state["normal"])
        slider.valmin, slider.valmax = low, high
        slider.ax.set_xlim(low, high)
        slider.eventson = False
        slider.set_val(state["index"])
        slider.eventson = True

    def on_index(value):
        state["index"] = int(value)
        # While the slider is dragged, every index passed would trigger
        # a full redraw; redraw once it is released instead.
        if not slider.drag_active:
            draw()

    def on_release(event):
        if state["index"] != state["shown_index"]:
            draw()

    def on_normal(label):
        state["normal"] = label
        state["index"] = None
        draw()
        update_slider()

    # mu lives on the primal grid, eps and sigma on the dual grid.
    materials = {r"$\mu_r$": "mu", r"$\varepsilon_r$": "eps", r"$\sigma$": "sigma"}

    def on_material(label):
        material = materials[label]
        state["grid_type"] = "primal" if material == "mu" else "dual"
        if material != "mu":
            state["quantity"] = material
        # Stay at the nearest plane of the new grid.
        low, high = _mesh_slice_range(solver, state["grid_type"], state["normal"])
        state["index"] = int(np.clip(state["index"], low, high))
        draw()
        update_slider()

    slider.on_changed(on_index)
    fig.canvas.mpl_connect("button_release_event", on_release)
    normal_axes = fig.add_axes([0.02, 0.38, 0.12, 0.18])
    normal_axes.set_title("normal", fontsize=9)
    normal_buttons = RadioButtons(
        normal_axes, ("x", "y", "z"), active="xyz".index(state["normal"])
    )
    normal_buttons.on_clicked(on_normal)

    current = "mu" if state["grid_type"] == "primal" else state["quantity"]
    material_axes = fig.add_axes([0.02, 0.62, 0.12, 0.18])
    material_axes.set_title("material", fontsize=9)
    material_buttons = RadioButtons(
        material_axes,
        tuple(materials),
        active=list(materials.values()).index(current),
    )
    material_buttons.on_clicked(on_material)

    # Widgets stop responding once garbage collected; keep a reference.
    fig._wakis_mesh_widgets = [slider, normal_buttons, material_buttons]
