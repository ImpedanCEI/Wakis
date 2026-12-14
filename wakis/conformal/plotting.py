# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Plots of the conformal geometry on the FIT mesh.

``plot_mesh_materials`` (``SolverTD.plot_mesh_materials``) shows one grid
plane with the mesh, the effective material of every face, the cut faces and
edges at PEC walls, the stabilization and the geometry diagnostics. It
works for staircase grids as well, which show uncut cells only.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import epsilon_0 as eps_0
from scipy.constants import mu_0

from .intersections import node_coordinates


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
    2D view of the FIT mesh and its effective materials in one grid plane.

    Bound to the solver as ``SolverTD.plot_mesh_materials`` (``solver`` is
    ``self`` there).

    Shows how the STL geometry is represented on the mesh, for conformal
    and staircase grids alike. The material of a FIT DOF belongs to the
    face its edge pierces, so the view depends on the grid:

    - ``"primal"``: primal faces in the plane, coloured by the
      permeability ``mu_r`` of the magnetic DOF through the face. In
      conformal mode, faces cut by a PEC wall are coloured only in
      their part in the normal material (the conductor part is grey),
      and the primal edges are drawn dark only up to the wall. Faces
      without any active edge are grey (inside PEC); edges and edge parts
      inside PEC are drawn in a lighter grey.
    - ``"dual"``: dual faces in the plane, coloured by ``eps_r`` or
      ``sigma`` of the electric DOF piercing the face. Dual metrics are
      never cut, so all faces are drawn in full; faces whose electric
      edge lies in PEC or was eliminated are grey.

    The plane normal selects the material component: in an x-normal
    plane the faces carry the x-components. Faces at dielectric or
    magnetic interfaces show the effective (mixed) value used by the
    solver.

    Parameters
    ----------
    grid_type : {'primal', 'dual'}, optional
        Grid whose faces and edges are shown. Default 'primal'.
    normal : {'x', 'y', 'z'}, optional
        Normal direction of the plane. Default 'z'.
    index : int or None, optional
        Plane index along ``normal``: primal nodes ``0 ... N-1`` or dual
        nodes ``1 ... N-1`` (the dual planes through the primal edge
        midpoints). None selects the middle plane.
    quantity : {'eps', 'sigma'}, optional
        Material shown on the dual grid. Ignored on the primal grid,
        which only carries ``mu``. Default 'eps'.
    interactive : bool, optional
        Add matplotlib widgets: buttons to choose the material (mu on the
        primal grid, eps or sigma on the dual grid, so the buttons also
        switch the grid) and the plane normal, and a slider for the plane
        index. ``grid_type``, ``normal``, ``index`` and ``quantity`` set
        the starting view; the plot is redrawn when the slider is
        released. Requires an interactive backend, e.g.
        ``%matplotlib widget`` in Jupyter (``ipympl``). Default False.
    show_stl : bool, optional
        Draw the intersection of the STL surfaces with the plane as black
        lines (the exact geometry). Default True.
    show_stabilization : bool, optional
        Mark the conformal stabilization in red: faces raised by the
        area floor (outline) and edges eliminated as too short (dashed
        edge on the primal grid, outlined grey face on the dual grid).
        Default True.
    show_diagnostics : bool, optional
        Mark edges flagged by the conformal geometry diagnostics (the
        ones counted in the grid report): orange circles for material
        structure thinner than the mesh (``thin feature``), magenta
        crosses where STL crossings and point classification disagree
        (``inconsistent``), blue squares for background gaps between two
        solids that were closed (``closed gap``). Markers sit at the
        midpoints of the flagged in-plane edges; on the dual grid also
        where a flagged primal edge pierces a face. Legend entries give
        the counts in the plane. Conformal grids only. Default True.
    cmap : str, optional
        Matplotlib colormap for the material values. Default 'viridis'.
    ax : matplotlib.axes.Axes or None, optional
        Axes to draw on. None creates a new figure.

    Returns
    -------
    fig : matplotlib.figure.Figure
    ax : matplotlib.axes.Axes

    Notes
    -----
    Hatched faces are cut by a PEC wall but have no resolved cut
    polygon (e.g. two cuts in one face); the solver keeps their full
    area. Conductivity is shown on a logarithmic scale, with sigma = 0
    in white.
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
    coords = node_coordinates(grid, grid_type)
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
    conformal = grid.geometry_mode == "conformal" and solver.use_stl
    geometry = (
        grid.conformal.mesh_slice(grid, grid_type, normal, index)
        if conformal
        else {"diagnostics": {}}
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
        floored = np.zeros(values.shape, dtype=bool)
        unresolved = np.zeros(values.shape, dtype=bool)
        if conformal:
            # Split faces cut by a conductor wall: draw the part in the
            # normal material and the conductor part separately.
            floored, conductor = geometry["floored"], geometry["conductor"]
            cell = geometry["cell"]
            resolved = np.zeros(geometry["mixed"].shape, dtype=bool)
            resolved[cell] = True
            unresolved = (geometry["mixed"] & ~resolved).reshape(values.shape)
            # Faces inside PEC stay grey as a whole.
            shown = ~pec.ravel()[cell]
            material_polygons = geometry["material_polygons"][shown]
            pec_polygons = geometry["pec_polygons"][shown]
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
            alpha = geometry["alpha"][d]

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
        floored = geometry.get("eliminated", np.zeros(pec.shape, dtype=bool))
        unresolved = np.zeros(pec.shape, dtype=bool)
        # Dual edges are never cut: draw them as full grid lines.
        segments["mesh"] += [
            np.array([[(ca[0], q), (ca[-1], q)] for q in cb]),
            np.array([[(p, cb[0]), (p, cb[-1])] for p in ca]),
        ]
        log_scale = quantity == "sigma"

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
        "diagnostics": geometry["diagnostics"],
        "label": label,
        "log_scale": log_scale,
        "xlabel": f"{a} [m]",
        "ylabel": f"{b} [m]",
        "limits": ((ca[0], ca[-1]), (cb[0], cb[-1])),
        "title": (f"{grid_type} mesh, {normal} = {position:.4g} m (index {index})"),
    }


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
            "closed_gap": dict(marker="s", markerfacecolor="none", color="deepskyblue"),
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
