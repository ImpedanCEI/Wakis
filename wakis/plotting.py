# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from scipy.constants import epsilon_0 as eps_0
from scipy.constants import mu_0

from .conformal.intersections import (
    face_polygons,
    flat_field_index,
    region_type_flags,
)


class PlotMixinSolver:
    """Plotting mixin providing 1D/2D/3D visualization helpers for SolverFIT3D."""

    def plot3D(
        self,
        field="E",
        component="z",
        clim=None,
        hide_solids=None,
        show_solids=None,
        add_stl=None,
        stl_opacity=0.1,
        stl_colors="white",
        title=None,
        cmap="jet",
        clip_interactive=True,
        clip_normal="-y",
        clip_box=False,
        clip_bounds=None,
        off_screen=False,
        zoom=0.5,
        camera_position=None,
        nan_opacity=1.0,
        n=None,
    ):
        """Built-in 3D plotting using PyVista.

        Displays a cell-centered field (E, H or J) on the structured grid using
        PyVista. Optionally overlays STL solids, clipping widgets or a static
        clip box. When rendered off-screen the plot can be saved to a PNG file
        for later composition into animations.

        Parameters
        ----------
        field : str, optional
            3D field magnitude to plot: 'E', 'H', or 'J'. A two-letter value
            (e.g., 'Ex') is accepted to plot a single component; in that case
            ``component`` is overridden. Default 'E'.
        component : str, optional
            Component of the field to plot: 'x', 'y', 'z', or 'Abs'. Default
            'z'. Overridden when ``field`` contains a component.
        clim : sequence, optional
            Colorbar limits for the field plot as ``[min, max]``.
        hide_solids : str, list, or None, optional
            If provided, mask values inside the named STL solids to ``np.nan``.
            NaNs are shown in grey due to a known PyVista opacity limitation.
        show_solids : str, list, or None, optional
            If provided, mask values outside the named STL solids to ``np.nan``.
        add_stl : str or list, optional
            STL solid key or list of keys to add to the scene via ``pv.add_mesh``.
        stl_opacity : float, optional
            Opacity for STL surfaces (0 transparent, 1 opaque). Default 0.1.
        stl_colors : str or list, optional
            Color or list of colors for STL surfaces (default 'white').
        title : str, optional
            Basename used to save screenshots when ``off_screen=True``.
        cmap : str, optional
            Colormap name for the field display (default 'jet').
        clip_interactive : bool, optional
            Enable an interactive clipping plane widget (default False).
        clip_normal : str, optional
            Normal direction for the interactive clip plane (default '-y').
        clip_box : bool, optional
            Enable a static box clipping of the domain (default False).
        clip_bounds : sequence, optional
            Box bounds as ``[xmin,xmax,ymin,ymax,zmin,zmax]`` when ``clip_box``
            is active.
        off_screen : bool, optional
            Render off-screen and save screenshots instead of opening an
            interactive window (default False).
        zoom : float, optional
            Camera zoom factor (default 0.5).
        camera_position : str, sequence, or None, optional
            Camera position preset or coordinates (default None).
        nan_opacity : float, optional
            Opacity for NaN values produced by masking (default 1.0).
        n : int, optional
            Timestep index appended to saved screenshot filenames.

        Returns
        -------
        None

        Notes
        -----
        - When running with MPI (`use_mpi=True`), plotting is not supported.
        - The method modifies the PyVista plotter state and may save screenshots if
          `off_screen=True`.
        """
        if self.use_mpi:
            print("[!] plot3D is not supported when `use_mpi=True`")
            return

        if len(field) == 2:  # support for e.g. field='Ex'
            component = field[1]
            field = field[0]

        if title is None:
            title = field + component + "3d"

        if self.plotter_active and not off_screen:
            self.plotter_active = False

        if not self.plotter_active:
            pl = pv.Plotter(off_screen=off_screen)

            # Plot stl surface(s)
            if add_stl is not None:
                if type(add_stl) is str:
                    key = add_stl
                    surf = self.grid.read_stl(key)
                    pl.add_mesh(
                        surf,
                        color=stl_colors,
                        opacity=stl_opacity,
                        smooth_shading=True,
                    )

                elif type(add_stl) is list:
                    for i, key in enumerate(add_stl):
                        surf = self.grid.read_stl(key)
                        if type(stl_colors) is list:
                            pl.add_mesh(
                                surf,
                                color=stl_colors[i],
                                opacity=stl_opacity,
                                smooth_shading=True,
                            )
                        else:
                            pl.add_mesh(
                                surf,
                                color=stl_colors,
                                opacity=stl_opacity,
                                smooth_shading=True,
                            )
                else:
                    key = self.grid.stl_solids.keys()[0]
                    surf = self.grid.read_stl(key)
                    pl.add_mesh(
                        surf,
                        color=stl_colors,
                        opacity=stl_opacity,
                        smooth_shading=True,
                    )

            if camera_position is None:
                pl.camera_position = "zx"
                pl.camera.azimuth += 30
                pl.camera.elevation += 30
            else:
                pl.camera_position = camera_position

            pl.set_background("mistyrose", top="white")
            self._add_logo_widget(pl)
            pl.camera.zoom(zoom)
            pl.add_axes()
            pl.enable_3_lights()

            if off_screen:
                self.plotter_active = True
        else:
            pl = self.pl

        # Plot field
        if field == "E":
            self.grid.grid.cell_data[field + component] = np.reshape(
                self.E[:, :, :, component], self.N
            )
        elif field == "H":
            self.grid.grid.cell_data[field + component] = np.reshape(
                self.H[:, :, :, component], self.N
            )
        elif field == "J":
            self.grid.grid.cell_data[field + component] = np.reshape(
                self.J[:, :, :, component], self.N
            )
        else:
            print("`field` value not valid")

        points = self.grid.grid.cell_data_to_point_data()  # interpolate

        # Mask the values inside solid to np.nan
        if hide_solids is not None:
            tol = np.min([self.dx, self.dy, self.dz]) * 1e-3
            if type(hide_solids) is str:
                surf = self.grid.read_stl(hide_solids)
                select = self.grid.grid.select_enclosed_points(surf, tolerance=tol)
                mask = select["SelectedPoints"] > 0

            elif type(hide_solids) is list:
                for i, solid in enumerate(hide_solids):
                    surf = self.grid.read_stl(solid)
                    select = self.grid.grid.select_enclosed_points(surf, tolerance=tol)
                    if i == 0:
                        mask = select["SelectedPoints"] > 0
                    else:
                        mask += select["SelectedPoints"] > 0

            points[field + component][mask] = np.nan

        # Mask the values outside solid to np.nan
        if show_solids is not None:
            tol = np.min([self.dx, self.dy, self.dz]) * 1e-3
            if type(show_solids) is str:
                surf = self.grid.read_stl(show_solids)
                select = self.grid.grid.select_enclosed_points(surf, tolerance=tol)
                mask = select["SelectedPoints"] > 0

            elif type(show_solids) is list:
                for i, solid in enumerate(show_solids):
                    surf = self.grid.read_stl(solid)
                    select = self.grid.grid.select_enclosed_points(surf, tolerance=tol)
                    if i == 0:
                        mask = select["SelectedPoints"] > 0
                    else:
                        mask += select["SelectedPoints"] > 0

            points[field + component][np.logical_not(mask)] = np.nan

        # Clip a rectangle of the domain
        if clip_box:
            if clip_bounds is None:
                Lx, Ly = (
                    (self.grid.xmax - self.grid.xmin),
                    (self.grid.ymax - self.grid.ymin),
                )
                clip_bounds = [
                    self.grid.xmax - Lx / 2,
                    self.grid.xmax,
                    self.grid.ymax - Ly / 2,
                    self.grid.ymax,
                    self.grid.zmin,
                    self.grid.zmax,
                ]

            ac1 = pl.add_mesh(
                points.clip_box(bounds=clip_bounds),
                opacity=nan_opacity,
                scalars=field + component,
                cmap=cmap,
                clim=clim,
            )

        # Enable an interactive widget to clip out part of the domain with a plane, with clip_normal
        elif clip_interactive:
            ac1 = pl.add_mesh_clip_plane(
                points,
                normal=clip_normal,
                opacity=1.0,
                scalars=field + component,
                cmap=cmap,
                clim=clim,
                normal_rotation=False,
                nan_opacity=nan_opacity,
            )
        else:
            print("Plotting option inconsistent")

        # Save
        if n is not None:
            pl.add_title(
                field + component + f" field, timestep={n}",
                font="times",
                font_size=12,
            )
            title += "_" + str(n).zfill(6)
        if off_screen:
            pl.screenshot(title + ".png")
            try:
                pl.remove_actor(ac1)
            except Exception:
                pass
            self.pl = pl
        else:
            pl.show(full_screen=False, auto_close=False, interactive_update=True)

    def plot3DonSTL(
        self,
        field="E",
        component="z",
        clim=None,
        cmap="jet",
        log_scale=False,
        stl_with_field=None,
        field_opacity=1.0,
        tolerance=None,
        stl_transparent=None,
        stl_opacity=0.1,
        stl_colors="white",
        clip_plane=False,
        clip_interactive=False,
        clip_normal="-x",
        clip_origin=[0, 0, 0],
        clip_box=False,
        clip_bounds=None,
        title=None,
        off_screen=False,
        n=None,
        zoom=0.5,
        camera_position=None,
        **kwargs,
    ):
        """Built-in 3D plotting sampling fields onto STL surfaces.

        Samples a cell-centered field onto STL surfaces and visualizes the
        sampled field. Supports clipping with a plane or a static box and
        rendering the STL surfaces with or without sampled field data.

        Parameters
        ----------
        field : str, optional
            Field to sample and plot: 'E', 'H', or 'J'. Two-letter values like
            'Ex' are accepted and override ``component``. Default 'E'.
        component : str, optional
            Component to plot ('x', 'y', 'z', 'Abs'). Default 'z'.
        clim : sequence, optional
            Color limits for the plotted field.
        cmap : str, Colormap, optional
            Colormap for field rendering (default 'jet').
        log_scale : bool, optional
            Use logarithmic color scaling when True (default False).
        stl_with_field : str or list, optional
            STL key or list of keys whose surfaces will be sampled with the
            selected field.
        field_opacity : float, optional
            Opacity for the sampled field rendering on STL surfaces.
        tolerance : float, optional
            Sampling tolerance passed to ``pyvista.PolyData.sample``.
        stl_transparent : str or list, optional
            STL solids to add to the scene with transparent rendering.
        stl_opacity : float, optional
            Opacity for non-sampled STL solids (default 0.1).
        stl_colors : str or list, optional
            Colors used for STL solids (default 'white').
        clip_interactive : bool, optional
            Enable an interactive clipping plane for sampled surfaces.
        clip_plane : bool, optional
            Clip the STL surface with a plane and show the field on the plane.
        clip_normal : str, optional
            Normal direction for clipping operations (default '-x').
        clip_origin : sequence, optional
            Origin for planar clipping when ``clip_plane`` is True.
        clip_box : bool, optional
            Clip sampled surfaces using a static box (default False).
        clip_bounds : sequence, optional
            Bounds for the static clip box as
            ``[xmin,xmax,ymin,ymax,zmin,zmax]``.
        title : str, optional
            Basename used to save screenshots when ``off_screen=True``.
        off_screen : bool, optional
            Render off-screen and save screenshots when True.
        n : int, optional
            Timestep index appended to saved filenames.
        zoom : float, optional
            Camera zoom factor (default 0.5).
        camera_position : str, sequence, or None, optional
            Camera position preset or coordinates (default None).
        **kwargs : dict
            Extra keyword arguments forwarded to ``pyvista.Plotter.add_mesh``.

        Returns
        -------
        None

        Notes
        -----
        - When running with MPI (`use_mpi=True`), plotting is not supported.
        - The method modifies the PyVista plotter state and may save screenshots if
          `off_screen=True`.
        """
        if self.use_mpi:
            print("[!] plot3D is not supported when `use_mpi=True`")
            return

        if len(field) == 2:  # support for e.g. field='Ex'
            component = field[1]
            field = field[0]

        if title is None:
            title = field + component + "3d"

        if self.plotter_active and not off_screen:
            self.plotter_active = False

        if not self.plotter_active:
            pl = pv.Plotter(off_screen=off_screen, lighting="none")
            light = pv.Light(light_type="headlight")
            pl.add_light(light)

            # Plot stl surface(s)
            if stl_transparent is not None:
                if type(stl_transparent) is str:
                    key = stl_transparent
                    surf = self.grid.read_stl(key)
                    pl.add_mesh(
                        surf,
                        color=stl_colors,
                        opacity=stl_opacity,
                        smooth_shading=True,
                    )

                elif type(stl_transparent) is list:
                    for i, key in enumerate(stl_transparent):
                        surf = self.grid.read_stl(key)
                        if type(stl_colors) is list:
                            pl.add_mesh(
                                surf,
                                color=stl_colors[i],
                                opacity=stl_opacity,
                                smooth_shading=True,
                            )
                        else:
                            pl.add_mesh(
                                surf,
                                color=stl_colors,
                                opacity=stl_opacity,
                                smooth_shading=True,
                            )

            if off_screen:
                self.plotter_active = True
        else:
            pl = self.pl

        # Plot field
        if field == "E":
            self.grid.grid.cell_data[field + component] = np.reshape(
                self.E[:, :, :, component], self.N
            )

        elif field == "H":
            self.grid.grid.cell_data[field + component] = np.reshape(
                self.H[:, :, :, component], self.N
            )

        elif field == "J":
            self.grid.grid.cell_data[field + component] = np.reshape(
                self.J[:, :, :, component], self.N
            )
        else:
            print("`field` value not valid")

        points = self.grid.grid.cell_data_to_point_data()  # interpolate

        # Interpolate fields on stl
        if stl_with_field is not None:
            if type(stl_with_field) is str:
                key = stl_with_field
                surf = self.grid.read_stl(key)
                if clip_plane:
                    try:
                        surf = surf.clip_closed_surface(
                            normal=clip_normal, origin=clip_origin
                        ).subdivide_adaptive(max_edge_len=3 * np.min(self.dz))
                    except Exception as e:
                        surf = surf.clip(
                            normal=clip_normal,
                            origin=clip_origin,
                            invert=False,
                        ).subdivide_adaptive(max_edge_len=3 * np.min(self.dz))
                        if self.verbose > 1:
                            print(f"[!] '{key}' surface non-manifold: {e}")

                fieldonsurf = surf.sample(points, tolerance=tolerance)

                if clip_interactive:  # interactive plotting with a plane
                    ac1 = pl.add_mesh_clip_plane(
                        fieldonsurf,
                        normal=clip_normal,
                        normal_rotation=False,
                        scalars=field + component,
                        opacity=field_opacity,
                        cmap=cmap,
                        clim=clim,
                        log_scale=log_scale,
                        **kwargs,
                    )

                elif clip_box:  # Clip a rectangle of the domain
                    if clip_bounds is None:
                        Lx, Ly = (
                            (self.grid.xmax - self.grid.xmin),
                            (self.grid.ymax - self.grid.ymin),
                        )
                        clip_bounds = [
                            self.grid.xmax - Lx / 2,
                            self.grid.xmax,
                            self.grid.ymax - Ly / 2,
                            self.grid.ymax,
                            self.grid.zmin,
                            self.grid.zmax,
                        ]

                    ac1 = pl.add_mesh(
                        fieldonsurf.clip_box(bounds=clip_bounds),
                        cmap=cmap,
                        clim=clim,
                        scalars=field + component,
                        opacity=field_opacity,
                        log_scale=log_scale,
                        **kwargs,
                    )

                else:
                    ac1 = pl.add_mesh(
                        fieldonsurf,
                        cmap=cmap,
                        clim=clim,
                        scalars=field + component,
                        opacity=field_opacity,
                        log_scale=log_scale,
                        **kwargs,
                    )

            elif type(stl_with_field) is list:
                for i, key in enumerate(stl_with_field):
                    surf = self.grid.read_stl(key)
                    if clip_plane:
                        try:
                            surf = surf.clip_closed_surface(
                                normal=clip_normal, origin=clip_origin
                            ).subdivide_adaptive(max_edge_len=3 * np.min(self.dz))
                        except Exception as e:
                            surf = surf.clip(
                                normal=clip_normal,
                                origin=clip_origin,
                                invert=False,
                            ).subdivide_adaptive(max_edge_len=3 * np.min(self.dz))
                            if self.verbose > 1:
                                print(f"[!] '{key}' surface non-manifold: {e}")

                    fieldonsurf = surf.sample(points, tolerance=tolerance)

                    if clip_interactive:  # interactive plotting with a plane
                        ac1 = pl.add_mesh_clip_plane(
                            fieldonsurf,
                            normal=clip_normal,
                            normal_rotation=False,
                            scalars=field + component,
                            opacity=field_opacity,
                            cmap=cmap,
                            clim=clim,
                            log_scale=log_scale,
                            **kwargs,
                        )
                    elif clip_box:  # Clip a rectangle of the domain
                        if clip_bounds is None:
                            Lx, Ly = (
                                (self.grid.xmax - self.grid.xmin),
                                (self.grid.ymax - self.grid.ymin),
                            )
                            clip_bounds = [
                                self.grid.xmax - Lx / 2,
                                self.grid.xmax,
                                self.grid.ymax - Ly / 2,
                                self.grid.ymax,
                                self.grid.zmin,
                                self.grid.zmax,
                            ]
                        ac1 = pl.add_mesh(
                            fieldonsurf.clip_box(bounds=clip_bounds),
                            cmap=cmap,
                            clim=clim,
                            scalars=field + component,
                            opacity=field_opacity,
                            log_scale=log_scale,
                            **kwargs,
                        )
                    else:
                        ac1 = pl.add_mesh(
                            fieldonsurf,
                            cmap=cmap,
                            clim=clim,
                            scalars=field + component,
                            opacity=field_opacity,
                            log_scale=log_scale,
                            **kwargs,
                        )
        if camera_position is None:
            pl.camera_position = "zx"
            pl.camera.azimuth += 30
            pl.camera.elevation += 30
        else:
            pl.camera_position = camera_position

        pl.set_background("mistyrose", top="white")
        self._add_logo_widget(pl)
        pl.camera.zoom(zoom)
        pl.add_axes()
        pl.enable_anti_aliasing()
        # pl.enable_3_lights()

        if n is not None:
            pl.add_title(
                field + component + f" field, timestep={n}",
                font="times",
                font_size=12,
            )
            title += "_" + str(n).zfill(6)

        # Save
        if off_screen:
            pl.screenshot(title + ".png")
            pl.remove_actor(ac1)
            self.pl = pl
        else:
            pl.show(full_screen=False, auto_close=False, interactive_update=True)

    def plot2D(
        self,
        field="E",
        component="z",
        plane="ZY",
        pos=0.5,
        norm=None,
        vmin=None,
        vmax=None,
        figsize=[8, 4],
        cmap="jet",
        patch_alpha=0.1,
        patch_reverse=False,
        add_patch=False,
        title=None,
        off_screen=False,
        n=None,
        interpolation="antialiased",
        dpi=100,
        return_handles=False,
        backend="matplotlib",
    ):
        """Built-in 2D plotting of a field slice.

        Renders a 2D cut through the structured grid using either a matplotlib
        (``imshow``) or PyVista (static slice) backend.

        Parameters
        ----------
        field : str, optional
            Field to plot: 'E', 'H', or 'J'. Two-letter values (e.g. 'Ex') are
            accepted and override ``component``. Default 'E'.
        component : str, optional
            Component to plot ('x','y','z','Abs'). Default 'z'.
        plane : str or sequence, optional
            Cut plane specified as 'XY', 'ZY', 'ZX' or a sequence of slices
            and an integer index ``[x,y,z]``. Default 'ZY'.
        pos : float, optional
            Relative position in the normal direction for the cut (0-1).
            Default 0.5 (center).
        norm : str or None, optional
            Color normalization for ``imshow`` ('linear','log','symlog').
            Matplotlib backend only.
        vmin, vmax : scalar, optional
            Color limits for the plot.
        figsize : sequence, optional
            Figure size for the matplotlib figure (default [8,4]).
        cmap : str, optional
            Colormap for the field plot (default 'jet').
        patch_alpha : float, optional
            Alpha value for STL overlays (default 0.1).
        patch_reverse : bool, optional
            If True, reverse the mask for the patch overlay. Matplotlib only.
        add_patch : str or list, optional
            STL key or list of keys to overlay.
            Matplotlib: drawn as a filled mask patch.
            PyVista: drawn as STL contour lines on the slice.
        title : str, optional
            Basename used to save screenshots when ``off_screen=True``.
        off_screen : bool, optional
            Matplotlib: save figure to disk. PyVista: return plotter object.
        n : int, optional
            Timestep index appended to saved filenames. Matplotlib only.
        interpolation : str, optional
            Interpolation method for ``imshow`` (default 'antialiased').
            Matplotlib only.
        dpi : int, optional
            Dots per inch for the figure (default 100). Matplotlib only.
        return_handles : bool, optional
            If True return the ``(fig, ax)`` handles instead of showing.
            Matplotlib only.
        backend : {'matplotlib', 'pyvista'}, optional
            Visualization backend. Default 'matplotlib'.

        Returns
        -------
        None or tuple or pyvista.Plotter
            - ``(fig, ax)`` when ``backend='matplotlib'`` and
              ``return_handles=True`` or ``off_screen=True``.
            - ``pyvista.Plotter`` when ``backend='pyvista'`` and
              ``off_screen=True``.
            - ``None`` otherwise.

        Notes
        -----
        - When running with MPI (`use_mpi=True`), only rank 0 will display or
          save the figure (matplotlib backend only).
        - STL patch overlays are not supported when running under MPI.
        """
        # ------------------------------------------------------------------ #
        # PyVista backend                                                      #
        # ------------------------------------------------------------------ #
        if backend.lower() == "pyvista":
            if self.use_mpi:
                print("[!] plot2D pyvista backend is not supported with `use_mpi=True`")
                return

            if len(field) == 2:
                component = field[1]
                field = field[0]

            pv = __import__("pyvista")

            # Populate the grid cell data with the requested field component
            scalar_key = field + component
            if field == "E":
                self.grid.grid.cell_data[scalar_key] = np.reshape(
                    self.E[:, :, :, component], self.N
                )
            elif field == "H":
                self.grid.grid.cell_data[scalar_key] = np.reshape(
                    self.H[:, :, :, component], self.N
                )
            elif field == "J":
                self.grid.grid.cell_data[scalar_key] = np.reshape(
                    self.J[:, :, :, component], self.N
                )
            else:
                print("`field` value not valid")
                return

            pv_grid = self.grid.grid.cell_data_to_point_data()
            pv_grid.set_active_scalars(scalar_key)

            # Plane → normal mapping (same conventions as matplotlib branch)
            plane_up = plane.upper() if isinstance(plane, str) else ""
            plane_to_normal = {
                "XY": "z",
                "YX": "z",
                "ZY": "x",
                "YZ": "x",
                "ZX": "y",
                "XZ": "y",
            }
            if plane_up not in plane_to_normal:
                raise ValueError(
                    f"plane must be one of 'XY','XZ','YZ','ZX','ZY'; got '{plane}'"
                )
            normal = plane_to_normal[plane_up]

            xlo, xhi = self.grid.xmin, self.grid.xmax
            ylo, yhi = self.grid.ymin, self.grid.ymax
            zlo, zhi = self.grid.zmin, self.grid.zmax

            if normal == "x":
                axis_min, axis_max = xlo, xhi
                _cy, _cz = (ylo + yhi) / 2, (zlo + zhi) / 2
                origin = (axis_min + pos * (axis_max - axis_min), _cy, _cz)
            elif normal == "y":
                axis_min, axis_max = ylo, yhi
                _cx, _cz = (xlo + xhi) / 2, (zlo + zhi) / 2
                origin = (_cx, axis_min + pos * (axis_max - axis_min), _cz)
            else:  # z
                axis_min, axis_max = zlo, zhi
                _cx, _cy = (xlo + xhi) / 2, (ylo + yhi) / 2
                origin = (_cx, _cy, axis_min + pos * (axis_max - axis_min))

            pv.global_theme.allow_empty_mesh = True
            pl = pv.Plotter(off_screen=off_screen)

            # Field slice
            field_slice = pv_grid.slice(normal=normal, origin=origin)
            pl.add_mesh(
                field_slice,
                cmap=cmap,
                clim=[vmin, vmax] if (vmin is not None and vmax is not None) else None,
                name="slice",
            )

            # STL outlines on the slice plane (add_patch)
            if add_patch:
                _stl_colors = getattr(self.grid, "stl_colors", {})
                solids = [add_patch] if isinstance(add_patch, str) else list(add_patch)
                for key in solids:
                    surf = self.grid.read_stl(key)
                    if surf is not None:
                        outline = surf.slice(normal=normal, origin=origin)
                        color = (
                            _stl_colors[key]
                            if isinstance(_stl_colors, dict) and key in _stl_colors
                            else "black"
                        )
                        pl.add_mesh(outline, color=color, name=f"outline_{key}")

            # Camera — enforce correct 2-D view
            _view_fns = {
                "XY": pl.view_xy,
                "YX": pl.view_xy,
                "XZ": pl.view_xz,
                "ZX": pl.view_zx,
                "YZ": pl.view_yz,
                "ZY": pl.view_zy,
            }
            _view_fns.get(plane_up, pl.view_yz)()

            pl.set_background("mistyrose", top="white")
            self._add_logo_widget(pl)
            pl.add_axes()
            pl.enable_anti_aliasing()

            _title = title if title is not None else field + component + "2d"
            if n is not None:
                pl.add_title(
                    field + component + f" field, timestep={n}",
                    font="times",
                    font_size=12,
                )
                _title += "_" + str(n).zfill(6)

            if off_screen:
                pl.screenshot(_title + ".png")
                return None
            elif return_handles:
                return pl
            else:
                pl.show()
                return None

        # ------------------------------------------------------------------ #
        # Matplotlib backend                                                   #
        # ------------------------------------------------------------------ #
        elif backend.lower() == "matplotlib":
            from mpl_toolkits.axes_grid1 import make_axes_locatable

            Nx, Ny, Nz = self.Nx, self.Ny, self.Nz
            xmin, xmax = self.grid.xmin, self.grid.xmax
            ymin, ymax = self.grid.ymin, self.grid.ymax
            zmin, zmax = self.grid.zmin, self.grid.zmax
            _z = self.z

            if self.use_mpi:
                zmin, zmax = self.grid.ZMIN, self.grid.ZMAX
                Nz = self.grid.NZ
                _z = self.grid.Z

            if type(field) is str:
                if len(field) == 2:  # support for e.g. field='Ex'
                    component = field[1]
                    field = field[0]
                elif len(field) == 4:  # support for e.g. field='EAbs'
                    component = field[1:]
                    field = field[0]

            if title is None:
                title = field + component + "2d"

            if type(plane) is not str and len(plane) == 3:
                x, y, z = plane[0], plane[1], plane[2]

                if type(plane[2]) is int:
                    cut = f"(x,y,a) a={round(self.z[z], 3)}"
                    xax, yax = "y", "x"
                    extent = [
                        self.y[y].min(),
                        self.y[y].max(),
                        self.x[x].min(),
                        self.x[x].max(),
                    ]

                if type(plane[0]) is int:
                    cut = f"(a,y,z) a={round(self.x[x], 3)}"
                    xax, yax = "z", "y"
                    extent = [
                        _z[z].min(),
                        _z[z].max(),
                        self.y[y].min(),
                        self.y[y].max(),
                    ]

                if type(plane[1]) is int:
                    cut = f"(x,a,z) a={round(self.y[y], 3)}"
                    xax, yax = "z", "x"
                    extent = [
                        _z[z].min(),
                        _z[z].max(),
                        self.x[x].min(),
                        self.x[x].max(),
                    ]

            elif plane == "XY":
                x, y, z = slice(0, Nx), slice(0, Ny), int(Nz * pos)  # plane XY
                cut = f"(x,y,a) a={round(pos * (zmax - zmin) + zmin, 3)}"
                xax, yax = "y", "x"
                extent = [ymin, ymax, xmin, xmax]

            elif plane == "ZY" or plane == "YZ":
                x, y, z = int(Nx * pos), slice(0, Ny), slice(0, Nz)  # plane ZY
                cut = f"(a,y,z) a={round(pos * (xmax - xmin) + xmin, 3)}"
                xax, yax = "z", "y"
                extent = [zmin, zmax, ymin, ymax]

            elif plane == "ZX" or plane == "XZ":
                x, y, z = slice(0, Nx), int(Ny * pos), slice(0, Nz)  # plane XZ
                cut = f"(x,a,z) a={round(pos * (ymax - ymin) + ymin, 3)}"
                xax, yax = "z", "x"
                extent = [zmin, zmax, xmin, xmax]

            else:
                print(
                    "Plane needs to be an array of slices [x,y,z] or a str 'XY', 'ZY', 'ZX'"
                )

            if self.use_mpi:  # only in rank=0
                _field = self.mpi_gather(field, x=x, y=y, z=z, component=component)

                if self.rank == 0:
                    fig, ax = plt.subplots(1, 1, figsize=figsize, dpi=dpi)
                    im = ax.imshow(
                        _field,
                        cmap=cmap,
                        norm=norm,
                        extent=extent,
                        origin="lower",
                        vmin=vmin,
                        vmax=vmax,
                        interpolation=interpolation,
                    )

                    fig.colorbar(
                        im,
                        cax=make_axes_locatable(ax).append_axes(
                            "right", size="5%", pad=0.05
                        ),
                    )
                    ax.set_title(f"Wakis {field}{component}{cut}")
                    ax.set_xlabel(xax)
                    ax.set_ylabel(yax)

                    if n is not None:
                        fig.suptitle(
                            "$"
                            + str(field)
                            + "_{"
                            + str(component)
                            + "}$ field, timestep="
                            + str(n)
                        )
                        title += "_" + str(n).zfill(6)

                    fig.tight_layout()

                    if off_screen:
                        fig.savefig(title + ".png")
                        plt.clf()
                        plt.close(fig)
                    elif return_handles:
                        return fig, ax
                    else:
                        plt.show(block=False)
            else:
                fig, ax = plt.subplots(1, 1, figsize=figsize, dpi=dpi)
                if field == "E":
                    _field = self.E[x, y, z, component]
                if field == "H":
                    _field = self.H[x, y, z, component]
                if field == "J":
                    _field = self.J[x, y, z, component]

                im = ax.imshow(
                    _field,
                    cmap=cmap,
                    norm=norm,
                    extent=extent,
                    origin="lower",
                    vmin=vmin,
                    vmax=vmax,
                    interpolation=interpolation,
                )

                fig.colorbar(
                    im,
                    cax=make_axes_locatable(ax).append_axes(
                        "right", size="5%", pad=0.05
                    ),
                )
                ax.set_title(f"Wakis {field}{component}{cut}")
                ax.set_xlabel(xax)
                ax.set_ylabel(yax)

                if add_patch:
                    solids = (
                        [add_patch] if isinstance(add_patch, str) else list(add_patch)
                    )
                    masks = (
                        self.grid.dual_masks if field == "H" else self.grid.primal_masks
                    )
                    mask_component = "x" if component.lower() == "abs" else component
                    selection = (x, y, z, mask_component)
                    combined = np.zeros(masks[solids[0]][selection].shape, dtype=bool)
                    # Add solid regions, then carve out the requested vacuum regions.
                    for solid in solids:
                        material = self.grid.stl_materials[solid]
                        if not np.array_equal(material, [1.0, 1.0, 0.0]):
                            combined |= masks[solid][selection]
                    for solid in solids:
                        if np.array_equal(
                            self.grid.stl_materials[solid], [1.0, 1.0, 0.0]
                        ):
                            combined &= ~masks[solid][selection]
                    patch = np.ones(combined.shape)
                    patch[combined if patch_reverse else ~combined] = np.nan
                    ax.imshow(
                        patch,
                        cmap="Greys",
                        extent=extent,
                        origin="lower",
                        alpha=patch_alpha,
                    )

                if n is not None:
                    fig.suptitle(
                        "$"
                        + str(field)
                        + "_{"
                        + str(component)
                        + "}$ field, timestep="
                        + str(n)
                    )
                    title += "_" + str(n).zfill(6)

                fig.tight_layout()

                if off_screen:
                    fig.savefig(title + ".png")
                    plt.clf()
                    plt.close(fig)
                elif return_handles:
                    return fig, ax
                else:
                    plt.show(block=False)

        else:
            raise ValueError(
                "Invalid plotting backend specified. Choose 'matplotlib' or 'pyvista'."
            )

    def plot1D(
        self,
        field="E",
        component="z",
        line="z",
        pos=[0.5],
        xscale="linear",
        yscale="linear",
        xlim=None,
        ylim=None,
        figsize=[8, 4],
        title=None,
        off_screen=False,
        n=None,
        colors=None,
        **kwargs,
    ):
        """Built-in 1D plotting of a field line using matplotlib.

        Plots 1D cuts along a grid line (x, y or z) for the selected field
        component. Supports plotting multiple positions and MPI gathering when
        running in parallel.

        Parameters
        ----------
        field : str, optional
            Field to plot: 'E', 'H', or 'J'. Two-letter values (e.g. 'Ex') are
            accepted and override ``component``. Default 'E'.
        component : str, optional
            Component to plot ('x','y','z','Abs'). Default 'z'.
        line : str or sequence, optional
            Line specification as 'x','y','z' or a sequence of three indices
            or slices (e.g. [0, slice(10,Ny-10), 0]). Default 'z'.
        pos : float or sequence, optional
            Relative position(s) (0-1) used when ``line`` is a single-axis
            specifier. Default 0.5.
        xscale, yscale : str, optional
            Axis scaling passed to matplotlib (default 'linear').
        xlim, ylim : sequence, optional
            Axis limits for the plot.
        figsize : sequence, optional
            Figure size for the matplotlib figure (default [8,4]).
        title : str, optional
            Basename used to save screenshots when ``off_screen=True``.
        off_screen : bool, optional
            If True save the figure to disk instead of showing it interactively.
        n : int, optional
            Timestep index appended to saved filenames.
        colors : sequence, optional
            Colors used for each plotted line when multiple positions are
            requested.
        **kwargs : dict
            Extra keyword arguments forwarded to ``matplotlib.axes.Axes.plot``.

        Returns
        -------
        None

        Notes
        -----
        - When running with MPI (`use_mpi=True`), only rank 0 will display or save the
          figure.
        """
        Nx, Ny, Nz = self.Nx, self.Ny, self.Nz
        xmin, xmax = self.grid.xmin, self.grid.xmax
        ymin, ymax = self.grid.ymin, self.grid.ymax
        zmin, zmax = self.grid.zmin, self.grid.zmax
        _z = self.z

        if self.use_mpi:
            zmin, zmax = self.grid.ZMIN, self.grid.ZMAX
            Nz = self.grid.NZ
            _z = self.grid.Z
            if self.rank == 0:
                fig, ax = plt.subplots(1, 1, figsize=figsize)
        else:
            fig, ax = plt.subplots(1, 1, figsize=figsize)

        plotkw = {"lw": 1.2, "ls": "-"}

        if colors is None:
            colors = [
                "k",
                "#5ccfe6",
                "#bae67e",
                "#ffae57",
                "#fdb6d0",
                "#ffd580",
                "#a2aabc",
            ]
        plotkw.update(kwargs)

        if len(field) == 2:  # support for e.g. field='Ex'
            component = field[1]
            field = field[0]

        if title is None:
            title = field + component + "1d"

        if type(pos) is not list:  # support for a list of cut positions
            pos_arr = [pos]
        else:
            pos_arr = pos

        for i, pos in enumerate(pos_arr):
            if type(line) is not str and len(line) == 3:
                x, y, z = line[0], line[1], line[2]

                # z-axis
                if type(line[2]) is slice:
                    cut = f"(a,b,z) a={round(self.x[x], 3)}, b={round(self.y[y], 3)}"
                    xax = "z"
                    xx = _z[z]
                    xlims = (_z[z].min(), _z[z].max())

                # x-axis
                elif type(line[0]) is slice:
                    cut = f"(x,a,b) a={round(self.y[y], 3)}, b={round(_z[z], 3)}"
                    xax = "x"
                    xx = self.x[x]
                    xlims = (self.x[x].min(), self.x[x].max())

                # y-axis
                elif type(line[1]) is slice:
                    cut = f"(a,y,b) a={round(self.x[x], 3)}, b={round(_z[z], 3)}"
                    xax = "y"
                    xx = self.y[y]
                    xlims = (self.y[y].min(), self.y[y].max())

            elif line.lower() == "x":
                x, y, z = slice(0, Nx), int(Ny * pos), int(Nz * pos)  # x-axis
                cut = f"(x,a,b) a={round(self.y[y], 3)}, b={round(_z[z], 3)}"
                xax = "x"
                xx = self.x[x]
                xlims = (xmin, xmax)

            elif line.lower() == "y":
                x, y, z = int(Nx * pos), slice(0, Ny), int(Nz * pos)  # y-axis
                cut = f"(a,y,b) a={round(self.x[x], 3)}, b={round(_z[z], 3)}"
                xax = "y"
                xx = self.y[y]
                xlims = (ymin, ymax)

            elif line.lower() == "z":
                x, y, z = int(Nx * pos), int(Ny * pos), slice(0, Nz)  # z-axis
                cut = f"(a,b,z) a={round(self.x[x], 3)}, b={round(self.y[y], 3)}"
                xax = "z"
                xx = _z[z]
                xlims = (zmin, zmax)

            else:
                print(
                    "line needs to be an array of slices [x,y,z] or a str 'x', 'y', 'z'"
                )

            if i == 0:  # first one on top
                zorder = 10
            else:
                zorder = i

            if self.use_mpi:  # only in rank=0
                _field = self.mpi_gather(field, x=x, y=y, z=z, component=component)

                if self.rank == 0:
                    ax.plot(
                        xx,
                        _field,
                        color=colors[i],
                        zorder=zorder,
                        label=f"{field}{component}{cut}",
                        **plotkw,
                    )
            else:
                if field == "E":
                    _field = self.E[x, y, z, component]
                if field == "H":
                    _field = self.H[x, y, z, component]
                if field == "J":
                    _field = self.J[x, y, z, component]

                ax.plot(
                    xx,
                    _field,
                    color=colors[i],
                    zorder=zorder,
                    label=f"{field}{component}{cut}",
                    **plotkw,
                )

        if not self.use_mpi:
            yax = f"{field}{component} amplitude"

            ax.set_title(f"Wakis {field}{component}" + (len(pos_arr) == 1) * f"{cut}")
            ax.set_xlabel(xax)
            ax.set_ylabel(yax, color=colors[0])
            ax.set_xlim(xlims)

            ax.set_xscale(xscale)
            ax.set_yscale(yscale)

            if len(pos_arr) > 1:
                ax.legend(loc=1)

            if xlim is not None:
                ax.set_xlim(xlim)
            if ylim is not None:
                ax.set_ylim(ylim)

            if n is not None:
                fig.suptitle(
                    "$" + field + "_{" + component + "}$ field, timestep=" + str(n)
                )
                title += "_" + str(n).zfill(6)

            fig.tight_layout()

            if off_screen:
                fig.savefig(title + ".png")
                plt.clf()
                plt.close(fig)

            else:
                plt.show()

        elif self.use_mpi and self.rank == 0:
            yax = f"{field}{component} amplitude"

            ax.set_title(f"Wakis {field}{component}" + (len(pos_arr) == 1) * f"{cut}")
            ax.set_xlabel(xax)
            ax.set_ylabel(yax, color=colors[0])
            ax.set_xlim(xlims)

            ax.set_xscale(xscale)
            ax.set_yscale(yscale)

            if len(pos_arr) > 1:
                ax.legend(loc=1)

            if xlim is not None:
                ax.set_xlim(xlim)
            if ylim is not None:
                ax.set_ylim(ylim)

            if n is not None:
                fig.suptitle(
                    "$" + field + "_{" + component + "}$ field, timestep=" + str(n)
                )
                title += "_" + str(n).zfill(6)

            fig.tight_layout()

            if off_screen:
                fig.savefig(title + ".png")
                plt.clf()
                plt.close(fig)

            else:
                plt.show()

    def inspect(
        self,
        wake=None,
        window_size=None,
        off_screen=False,
        opacity=1.0,
        inactive_opacity=0.1,
        add_silhouette=False,
        specular=0.5,
        smooth_shading=False,
    ):
        """Interactive inspection of STL solids and optional wake geometry.

        Provides a PyVista-based UI to toggle visibility and highlighting for
        the package STL solids. When a ``wake`` object is provided the method
        also creates a beam and an integration-path actor and exposes check
        boxes to toggle them. A master checkbox toggles all solids at once.

        Parameters
        ----------
        wake : object or None, optional
            Optional wake-like object (for example a ``WakeSolver`` instance)
            that provides ``xsource``, ``ysource``, ``xtest`` and ``ytest``
            attributes used to place a beam and an integration path. When
            provided the object is stored as ``self.wake``. Default ``None``.
        window_size : sequence or None, optional
            Tuple ``(width, height)`` passed to ``pyvista.Plotter`` to set
            the window size. Default ``None`` (use PyVista defaults).
        off_screen : bool, optional
            If True the plotter is not shown interactively and the method
            returns the created ``pyvista.Plotter`` instance for programmatic
            control and screenshot capture. Default ``False``.
        opacity : float, optional
            Opacity applied to solids when they are active/highlighted
            (default 1.0).
        inactive_opacity : float, optional
            Opacity applied to solids when inactive (default 0.1).
        add_silhouette : bool, optional
            When True add a silhouette actor behind each solid for emphasis.
        specular : float, optional
            Specular lighting value forwarded to ``pyvista.Plotter.add_mesh``
            for STL actors (default 0.5).
        smooth_shading : bool, optional
            Enable smooth shading for STL meshes (default False).

        Returns
        -------
        pyvista.Plotter or None
            Returns the created ``pyvista.Plotter`` when ``off_screen`` is
            True so the caller can save screenshots or control rendering
            programmatically. Otherwise shows the interactive window and
            returns ``None``.

        Notes
        -----
        - The method expects ``self.stl_solids`` and ``self.stl_colors`` to
          be populated and uses ``self.grid.read_stl(key)`` to load surfaces.
        - When running under MPI the method prints a warning and returns
          immediately (interactive plotting is not supported under MPI).
        """
        if self.use_mpi:
            print("[!] plot3D is not supported when `use_mpi=True`")
            return
        if wake is not None:
            self.wake = wake

        # Initialize plotter
        pl = pv.Plotter(window_size=window_size, off_screen=off_screen)
        solid_state = {}
        for key, path in self.stl_solids.items():
            surf = self.grid.read_stl(key)
            color = self.stl_colors.get(key, "lightgray")
            actor = pl.add_mesh(
                surf,
                color=color,
                name=key,
                opacity=inactive_opacity,
                silhouette=False,
                smooth_shading=smooth_shading,
                specular=specular,
            )
            sil = None
            if add_silhouette:
                sil = pl.add_silhouette(surf, color="black", line_width=3.0)
                sil.SetVisibility(False)

            solid_state[key] = {
                "actor": actor,
                "silhouette": sil,
                "active_opacity": opacity,
                "inactive_opacity": inactive_opacity,
                "checked": False,
                "highlight": False,
                "button": None,
            }

        # UI scale and solid checkboxes positioning
        w, h = pl.window_size
        ui = h / 800.0
        box = max(16, int(20 * ui))
        font = max(8, int(12 * ui))
        pad = int(10 * ui)
        dy = box + pad
        cx = int(10 * ui)
        cy = h // 2

        # checkboxes callbacks for solids and master (all On/Off)
        color_on = "green"
        color_off = "white"

        def apply(state):
            if state["highlight"]:
                state["actor"].GetProperty().SetOpacity(state["active_opacity"])
                if add_silhouette:
                    state["silhouette"].SetVisibility(True)
            else:
                state["actor"].GetProperty().SetOpacity(state["inactive_opacity"])
                if add_silhouette:
                    state["silhouette"].SetVisibility(False)

        def make_cb(name):
            def _cb(v):
                s = solid_state[name]
                s["checked"] = bool(v)
                s["highlight"] = s["checked"]
                apply(s)

            return _cb

        master_on = True

        def master_cb(v):
            nonlocal master_on
            master_on = bool(v)
            for s in solid_state.values():
                s["checked"] = master_on
                s["highlight"] = master_on
                btn = s["button"]
                if btn:
                    rep = btn.GetRepresentation()
                    if hasattr(rep, "SetState"):
                        rep.SetState(1 if master_on else 0)
                apply(s)

        pl.add_checkbox_button_widget(
            master_cb,
            value=False,
            color_on=color_on,
            color_off=color_off,
            position=(cx, cy),
            size=box,
        )
        pl.add_text("All on", position=(cx + box + pad, cy), font_size=font)

        for i, name in enumerate(solid_state):
            y = cy - (i + 2) * dy
            _color_on = self.stl_colors.get(name, color_on)
            if str(_color_on) == "white" or list(_color_on) == [1.0, 1.0, 1.0]:
                _color_on = "gray"
            btn = pl.add_checkbox_button_widget(
                make_cb(name),
                value=False,
                color_on=_color_on,
                color_off=color_off,
                position=(cx, y),
                size=box,
            )
            solid_state[name]["button"] = btn
            pl.add_text(name, position=(cx + box + pad, y), font_size=font)

        # Add beam & integration path checkboxes if wake object is passed
        if self.wake is not None:
            z_center = 0.5 * (self.grid.zmin + self.grid.zmax)
            z_height = self.grid.zmax - self.grid.zmin
            radius = 0.005 * max(
                self.grid.xmax - self.grid.xmin,
                self.grid.ymax - self.grid.ymin,
            )

            beam = pv.Cylinder(
                center=(self.wake.xsource, self.wake.ysource, z_center),
                direction=(0, 0, 1),
                height=z_height,
                radius=radius * 1.1,
            )
            path = pv.Cylinder(
                center=(self.wake.xtest, self.wake.ytest, z_center),
                direction=(0, 0, 1),
                height=z_height,
                radius=radius,
            )

            beam_actor = pl.add_mesh(beam, color="orange", name="beam", opacity=1.0)
            beam_actor.SetVisibility(True)
            path_actor = pl.add_mesh(
                path, color="blue", name="integration_path", opacity=1.0
            )
            path_actor.SetVisibility(True)

            bx = int(w - box - 200 * ui)
            to = box + pad

            def beam_cb(v):
                beam_actor.SetVisibility(bool(v))

            def path_cb(v):
                path_actor.SetVisibility(bool(v))

            pl.add_checkbox_button_widget(
                path_cb,
                value=True,
                color_off=color_off,
                color_on="blue",
                position=(bx, cy + dy),
                size=box,
            )
            pl.add_text("Integration path", position=(bx + to, cy + dy), font_size=font)

            pl.add_checkbox_button_widget(
                beam_cb,
                value=True,
                color_off=color_off,
                color_on="orange",
                position=(bx, cy),
                size=box,
            )
            pl.add_text("Beam", position=(bx + to, cy), font_size=font)

        pl.set_background("mistyrose", top="white")
        self._add_logo_widget(pl)
        pl.add_axes()

        # Save
        if off_screen:
            return pl
        else:
            pl.show(auto_close=False, interactive_update=True)
            return None

    def _add_logo_widget(self, pl):
        """Add packaged logo via importlib.resources (Python 3.9+)."""
        try:
            from importlib import resources

            # resource inside the installed package (use current package)
            logo_res = resources.files(__package__).joinpath(
                "static", "img", "wakis-logo-pink.png"
            )
            with resources.as_file(logo_res) as logo_path:
                pl.add_logo_widget(str(logo_path))
                return
        except Exception as e:
            # fallback to the legacy relative path for dev installs
            try:
                pl.add_logo_widget("../docs/img/wakis-logo-pink.png")
            except Exception:
                if self.verbose > 1:
                    print(f"[!] Could not add logo widget: {e}")

    def plot_mesh_materials(
        self,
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

        Shows how the STL geometry is represented on the mesh, for conformal
        and staircase grids alike. The material of a FIT DOF belongs to the
        face its edge pierces, so the view depends on the grid:

        - ``"primal"``: primal faces in the plane, coloured by the
          permeability ``mu_r`` of the magnetic DOF through the face. In
          conformal mode, faces cut by a PEC/SIBC wall are coloured only in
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
            ones counted in the grid warning): orange circles for material
            structure thinner than the mesh (``thin feature``), magenta
            crosses where STL crossings and point classification disagree
            (``inconsistent``). Markers sit at the midpoints of the flagged
            in-plane edges; on the dual grid also where a flagged primal
            edge pierces a face. Legend entries give the counts in the
            plane. Conformal grids only. Default True.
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
        Hatched faces are cut by a PEC/SIBC wall but have no resolved cut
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
            [self.grid.read_stl(key) for key in self.grid.stl_solids]
            if show_stl and self.grid.stl_solids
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
            data = self._mesh_slice_data(
                state["grid_type"],
                state["normal"],
                state["index"],
                state["quantity"],
                surfaces,
            )
            state["index"] = state["shown_index"] = data["index"]
            mappable = self._draw_mesh_slice(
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
            self._add_mesh_slice_widgets(fig, state, draw)

        return fig, ax

    def _mesh_slice_range(self, grid_type, normal):
        """First and last plane index along ``normal`` for plot_mesh_materials."""
        n_nodes = (self.Nx, self.Ny, self.Nz)["xyz".index(normal)]
        # Dual planes 0 and N lie on the domain boundary and carry no DOFs.
        return (0, n_nodes - 1) if grid_type == "primal" else (1, n_nodes - 1)

    def _mesh_slice_data(self, grid_type, normal, index, quantity, surfaces):
        """
        Collect the faces, edges and STL lines of one grid plane.

        Returns plain 2D geometry (in the in-plane coordinates a, b) as
        arrays over the plane: the material value and flags of every face,
        the polygons of cut faces and the edge segments per style, so that
        drawing is separate from the FIT data access. ``surfaces`` are the
        STL surfaces (read once by the caller) to intersect with the plane.
        """
        low, high = self._mesh_slice_range(grid_type, normal)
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
        grid = self.grid
        coords = grid._get_grid_coordinates(grid_type)
        ca, cb = coords[ia], coords[ib]

        def plane(values, plane_index=index):
            # 2D (a, b) slice of a 3D array at the plane.
            return np.take(np.asarray(values), plane_index, axis=axis)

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

        ieps = {d: self.ieps.to_matrix(d) for d in "xyz"}
        # The cut-cell metrics only exist when the solver applies the STL
        # materials (use_stl=True); otherwise show the uncut mesh.
        conformal = (
            grid.geometry_mode == "conformal" and self.area_floored_faces is not None
        )
        empty_polygons = np.empty((0, 6, 2))
        material_polygons, pec_polygons = empty_polygons, empty_polygons
        polygon_values = np.empty(0)
        segments = {"mesh": [], "pec": [], "eliminated": []}

        if grid_type == "primal":
            # Faces (Na-1, Nb-1) and the edges along a (Na-1, Nb) and b
            # (Na, Nb-1) of the plane.
            live = {a: plane(ieps[a])[:-1, :] != 0.0, b: plane(ieps[b])[:, :-1] != 0.0}
            values = 1.0 / (plane(self.imu.to_matrix(normal))[:-1, :-1] * mu_0)
            # No active edge around the face: no circulation of E drives
            # this H DOF, the face is inside PEC.
            pec = (
                ~live[a][:, :-1] & ~live[a][:, 1:] & ~live[b][:-1, :] & ~live[b][1:, :]
            )
            face = np.stack(
                np.meshgrid(
                    np.arange(len(ca) - 1), np.arange(len(cb) - 1), indexing="ij"
                ),
                axis=-1,
            ).reshape(-1, 2)
            face = np.insert(face, axis, index, axis=1)
            flat = flat_field_index(grid, "primal", "face", normal, face)
            floored = np.zeros(values.shape, dtype=bool)
            unresolved = np.zeros(values.shape, dtype=bool)
            if conformal:
                floored = np.isin(flat, self.area_floored_faces).reshape(values.shape)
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
                segments["eliminated"].append(
                    in_plane(runs(eliminated, c_d, c_other), d)
                )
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
                        piece(
                            np.where(from_start, t, 0.0), np.where(from_start, 1.0, t)
                        ),
                        d,
                    )
                )
                segments["pec"].append(
                    in_plane(
                        piece(
                            np.where(from_start, 0.0, t), np.where(from_start, t, 1.0)
                        ),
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
                values = np.array(plane(self.sigma.to_matrix(normal), e_index))
                label = rf"$\sigma_{{{normal}}}$ [S/m]"
            values = np.where(pec, np.nan, values)
            floored = np.zeros(pec.shape, dtype=bool)
            if conformal:
                N = self.N
                removed = self.eliminated_edges
                removed = removed[removed // N == axis] % N
                edge = np.column_stack(
                    np.unravel_index(removed, (self.Nx, self.Ny, self.Nz), order="F")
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

        diagnostics = self._mesh_slice_diagnostics(grid_type, normal, index, conformal)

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

    def _mesh_slice_diagnostics(self, grid_type, normal, index, conformal):
        """
        Positions of edges flagged by the conformal geometry diagnostics.

        Returns ``{"thin_feature": points, "inconsistent": points}`` with
        (n, 2) arrays of in-plane coordinates. Marked are the midpoints of
        the flagged in-plane edges of the shown grid and, on the dual grid,
        the points where a flagged primal edge pierces the plane (its
        midpoint). Staircase grids have no diagnostics.
        """
        empty = np.empty((0, 2))
        grid = self.grid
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

    @staticmethod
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
                handles.append(
                    Patch(facecolor="none", edgecolor="red", label="stabilized")
                )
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
        ax.legend(
            handles=handles, loc="upper left", bbox_to_anchor=(1.15, 1.0), fontsize=8
        )
        return mappable

    def _add_mesh_slice_widgets(self, fig, state, draw):
        """Material and normal buttons and an index slider for
        plot_mesh_materials."""
        from matplotlib.widgets import RadioButtons, Slider

        fig.subplots_adjust(left=0.22, bottom=0.16)
        low, high = self._mesh_slice_range(state["grid_type"], state["normal"])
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
            low, high = self._mesh_slice_range(state["grid_type"], state["normal"])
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
            low, high = self._mesh_slice_range(state["grid_type"], state["normal"])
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


class PlotMixinGrid:
    """Plotting mixin providing 1D/2D/3D visualization helpers for GridFIT3D."""

    def _add_logo_widget(self, pl):
        """
        Add packaged logo to a PyVista plotter via importlib.resources.

        Attempts to load a packaged logo image from the installed package
        resources. Falls back to a local development path when resources are
        not available (typical in editable/dev installs).
        """
        try:
            from importlib import resources

            # resource inside the installed package (use current package)
            logo_res = resources.files(__package__).joinpath(
                "static", "img", "wakis-logo-pink.png"
            )
            with resources.as_file(logo_res) as logo_path:
                pl.add_logo_widget(str(logo_path))
                return
        except Exception as e:
            # fallback to the legacy relative path for dev installs
            try:
                pl.add_logo_widget("../docs/img/wakis-logo-pink.png")
            except Exception:
                if self.verbose > 2:
                    print(f"[!] Could not add logo widget: {e}")

    def plot_solids(
        self,
        bounding_box=False,
        show_grid=False,
        anti_aliasing=None,
        opacity=1.0,
        specular=0.5,
        smooth_shading=False,
        off_screen=False,
        **kwargs,
    ):
        """
        Generate a 3D visualization of imported STL geometries using PyVista.

        Parameters
        ----------
        bounding_box : bool, optional
            If True, adds a bounding box around the plotted geometry (default False).
        show_grid : bool, optional
            If True, overlays the grid wireframe on the scene (default False).
        anti_aliasing : str or None, optional
            Anti-aliasing mode passed to PyVista (default: None).
        opacity : float, optional
            Opacity for solids (1.0 opaque, 0.0 transparent). Default 1.0.
        specular : float, optional
            Specular lighting strength, higher is shinier (default 0.5).
        smooth_shading : bool, optional
            Enable smooth shading for surface rendering (default False).
        off_screen : bool, optional
            If True, return the plotter instead of opening an interactive window.
        **kwargs : dict
            Additional keyword args forwarded to ``pyvista.add_mesh``.

        Notes
        -----
        - Colors come from ``self.stl_colors`` when available.
        - Solids labeled 'vacuum' are rendered with reduced opacity by default.
        """
        pl = pv.Plotter(off_screen=off_screen)
        for key in self.stl_solids:
            color = self.stl_colors[key]
            if self.stl_materials[key] == [1.0, 1.0, 0.0] or self.stl_materials[
                key
            ] == [1.0, 1.0]:
                _opacity = 0.3  # vacuum
            else:
                _opacity = opacity
            pl.add_mesh(
                self.read_stl(key),
                color=color,
                opacity=_opacity,
                specular=specular,
                smooth_shading=smooth_shading,
                **kwargs,
            )

        pl.set_background("mistyrose", top="white")
        self._add_logo_widget(pl)
        pl.camera_position = "zx"
        pl.camera.azimuth += 30
        pl.camera.elevation += 30
        pl.add_axes()

        if anti_aliasing is not None:
            pl.enable_anti_aliasing(anti_aliasing)

        if bounding_box:
            pl.add_bounding_box()

        if show_grid:
            pl.add_mesh(
                pv.RectilinearGrid(self.x, self.y, self.z),
                style="wireframe",
                color="grey",
                opacity=0.3,
                name="grid",
            )

        if off_screen:
            return pl
            # pl.export_html("grid_plot_solids.html")
        else:
            pl.show()

    def _stl_mask_plot_data(self, stl_solid, component, grid_type):
        """Return one component's physical mask and display voxel boundaries."""
        component = component.lower()
        if component not in ("x", "y", "z"):
            raise ValueError("component must be 'x', 'y', or 'z'.")
        if grid_type == "primal":
            field = self.primal_masks[stl_solid]
        elif grid_type == "dual":
            field = self.dual_masks[stl_solid]
        else:
            raise ValueError("grid_type must be 'primal' or 'dual'.")
        coords = field.coordinates[component]
        physical = tuple(slice(0, len(axis)) for axis in coords)
        values = field[:, :, :, component][physical]
        # Sample-centred display voxels, truncated at the domain boundaries.
        edges = tuple(
            np.r_[nodes[0], (axis[:-1] + axis[1:]) / 2, nodes[-1]]
            for axis, nodes in zip(coords, (self.x, self.y, self.z))
        )
        return values, coords, edges

    def _add_stl_mask_surfaces(
        self, pl, stl_solid, add_stl, stl_opacity, stl_colors, smooth_shading
    ):
        """Add each requested STL once and return surfaces/colors for slice outlines."""
        if add_stl is None or add_stl is False:
            return {}
        if add_stl is True:
            keys = [stl_solid]
        elif isinstance(add_stl, str):
            keys = list(self.stl_solids) if add_stl.lower() == "all" else [add_stl]
        else:
            keys = list(add_stl)
        colors = self.stl_colors if stl_colors is None else stl_colors
        surfaces = {}
        for index, key in enumerate(dict.fromkeys(keys)):
            if isinstance(colors, dict):
                color = colors.get(key, "white")
            elif isinstance(colors, list):
                color = colors[index]
            else:
                color = colors
            surface = self.read_stl(key)
            pl.add_mesh(
                surface,
                color=color,
                opacity=stl_opacity,
                silhouette={"color": color},
                smooth_shading=smooth_shading,
                name=f"stl_{key}",
            )
            surfaces[key] = (surface, color)
        return surfaces

    def plot_stl_mask(
        self,
        stl_solid,
        cmap="viridis",
        bounding_box=True,
        add_stl=True,
        stl_opacity=0.1,
        stl_colors=None,
        anti_aliasing="ssaa",
        smooth_shading=False,
        off_screen=False,
        component="x",
        grid_type="primal",
        *,
        clip_plane=None,  # temporary, just for deprecation error
    ):
        """Plot nonzero mask voxels with an optional STL overlay.

        Parameters
        ----------
        stl_solid : str
            Solid key in primal_masks or dual_masks.
        cmap : str, optional
            Mask colormap, with fixed limits [0, 1].
        bounding_box : bool, optional
            Show the simulation-domain bounding box. Default True.
        add_stl : bool, str, or list of str, optional
            True adds the selected solid; 'all' adds every solid. A key or list
            selects other solids. False or None disables the overlay.
        stl_opacity : float, optional
            STL surface opacity. Default 0.1.
        stl_colors : str, list, dict, or None, optional
            Overlay colors; defaults to the solid colors configured on the grid.
        anti_aliasing : str or None, optional
            PyVista anti-aliasing mode. Default 'ssaa'.
        smooth_shading : bool, optional
            Smooth STL surface shading. Default False.
        off_screen : bool, optional
            Return the plotter without opening a window. Default False.
        component : {'x', 'y', 'z'}, optional
            Component to display. Default 'x'.
        grid_type : {'primal', 'dual'}, optional
            Select electric or magnetic material masks. Default 'primal'.
        clip_plane : bool, optional
            Removed option. Omit it to use interactive box clipping.

        Returns
        -------
        pyvista.Plotter or None
            Plotter when off_screen is True.

        Raises
        ------
        NotImplementedError
            If the removed clip_plane option is specified as True or False.

        Notes
        -----
        Display voxels surround the selected component's physical samples and
        end at the domain boundaries. Only occupied voxels are extracted; the
        axis-aligned clip box retains voxels whose centres lie inside it.
        Grid data and masks are unchanged.
        For large grids, use plot_stl_mask_slice to avoid a 3D voxel extraction.
        """
        if clip_plane is not None:
            raise NotImplementedError(
                "plot_stl_mask(clip_plane=...) was deprecated in v0.9.0; omit clip_plane "
                "to use interactive box clipping."
            )
        values, _, edges = self._stl_mask_plot_data(stl_solid, component, grid_type)
        volume = pv.RectilinearGrid(*edges)
        volume.cell_data[stl_solid] = np.asarray(
            values, dtype=np.uint8, order="F"
        ).ravel(order="F")
        cells_inside = volume.threshold(0.5, scalars=stl_solid, preference="cell")
        del volume

        pv.global_theme.allow_empty_mesh = True
        pl = pv.Plotter(off_screen=off_screen)
        if cells_inside.n_cells:
            centers = cells_inside.cell_centers().points

            def update_box(box):
                bounds = np.asarray(box.bounds)
                # Select whole voxels by their centres, avoiding geometric
                # clipping that would subdivide them into tetrahedra.
                selected = np.all(
                    (centers >= bounds[::2]) & (centers <= bounds[1::2]), axis=1
                )
                if np.any(selected):
                    clipped = cells_inside
                    if not np.all(selected):
                        clipped = cells_inside.extract_cells(selected)
                    pl.add_mesh(
                        clipped,
                        scalars=stl_solid,
                        cmap=cmap,
                        clim=(0, 1),
                        show_edges=True,
                        reset_camera=False,
                        name="mask",
                    )
                else:
                    pl.remove_actor("mask")

            pl.add_box_widget(
                update_box,
                bounds=cells_inside.bounds,
                factor=1.0,
                rotation_enabled=False,
                color="white",
            )
        self._add_stl_mask_surfaces(
            pl, stl_solid, add_stl, stl_opacity, stl_colors, smooth_shading
        )
        if bounding_box:
            pl.add_mesh(
                pv.Box(bounds=self.grid.bounds),
                style="wireframe",
                color="black",
                name="domain_box",
            )
        pl.camera_position = "zy"
        pl.camera.azimuth += 30
        pl.camera.elevation += 30
        pl.set_background("mistyrose", top="white")
        self._add_logo_widget(pl)
        pl.add_axes()
        if anti_aliasing is not None:
            pl.enable_anti_aliasing(anti_aliasing)
        if off_screen:
            return pl
        pl.show()
        return None

    def plot_stl_mask_slice(
        self,
        stl_solid,
        plane="ZX",
        position=None,
        cmap="viridis",
        bounding_box=False,
        show_grid=True,
        add_stl=False,
        stl_opacity=0.1,
        stl_colors=None,
        smooth_shading=False,
        off_screen=False,
        component="x",
        grid_type="primal",
    ):
        """Plot a 2D mask plane without constructing or slicing a 3D mesh.

        Parameters
        ----------
        stl_solid : str
            Solid key in primal_masks or dual_masks.
        plane : {'XY', 'YX', 'XZ', 'ZX', 'YZ', 'ZY'}, optional
            First axis is horizontal; second is vertical. Default 'ZX'.
        position : float or None, optional
            Physical slice position [m], snapped to the nearest component sample.
            None selects the centre of the sample range.
        cmap : str, optional
            Binary mask colormap, with fixed limits [0, 1].
        bounding_box : bool, optional
            Show the simulation-domain bounding box. Default False.
        show_grid : bool, optional
            Show voxel edges on the 2D plane. Default True.
        add_stl : bool, str, or list of str, optional
            Optional 3D STL overlays, as in plot_stl_mask. Default False.
            The selected solid's slice outline is always shown.
        stl_opacity : float, optional
            STL surface opacity. Default 0.1.
        stl_colors : str, list, dict, or None, optional
            Overlay colors; defaults to the grid's solid colors.
        smooth_shading : bool, optional
            Smooth STL surface shading. Default False.
        off_screen : bool, optional
            Return the plotter without opening a window. Default False.
        component : {'x', 'y', 'z'}, optional
            Component to display. Default 'x'.
        grid_type : {'primal', 'dual'}, optional
            Select electric or magnetic material masks. Default 'primal'.

        Returns
        -------
        pyvista.Plotter or None
            Plotter when off_screen is True.
        """
        values, coords, edges = self._stl_mask_plot_data(
            stl_solid, component, grid_type
        )
        plane = plane.upper()
        if plane not in ("XY", "YX", "XZ", "ZX", "YZ", "ZY"):
            raise ValueError("plane must be XY, YX, XZ, ZX, YZ, or ZY.")
        horizontal, vertical = plane.lower()
        normal = next(axis for axis in "xyz" if axis not in (horizontal, vertical))
        coords = dict(zip("xyz", coords))
        axis = coords[normal]
        if position is None:
            position = (axis[0] + axis[-1]) / 2
        position = float(axis[np.argmin(abs(axis - position))])

        pv.global_theme.allow_empty_mesh = True
        pl = pv.Plotter(off_screen=off_screen)
        surfaces = self._add_stl_mask_surfaces(
            pl, stl_solid, add_stl, stl_opacity, stl_colors, smooth_shading
        )
        if stl_solid in surfaces:
            surface, outline_color = surfaces[stl_solid]
        else:
            surface = self.read_stl(stl_solid)
            colors = self.stl_colors if stl_colors is None else stl_colors
            if isinstance(colors, dict):
                outline_color = colors.get(stl_solid, "white")
            elif isinstance(colors, list):
                outline_color = colors[0]
            else:
                outline_color = colors

        def update_slice(value):
            index = int(np.argmin(abs(axis - value)))
            location = float(axis[index])
            selection = dict.fromkeys("xyz", slice(None))
            selection[normal] = index
            slice_axes = dict(zip("xyz", edges))
            slice_axes[normal] = np.array([location])
            section = pv.RectilinearGrid(*slice_axes.values())
            section.cell_data[stl_solid] = np.asarray(
                values[tuple(selection.values())], dtype=np.uint8, order="F"
            ).ravel(order="F")
            pl.add_mesh(
                section,
                scalars=stl_solid,
                cmap=cmap,
                clim=(0, 1),
                show_edges=show_grid,
                name="slice",
            )
            origin = {name: (a[0] + a[-1]) / 2 for name, a in coords.items()}
            origin[normal] = location
            outline = surface.slice(normal=normal, origin=tuple(origin.values()))
            if outline.n_points:
                pl.add_mesh(outline, color=outline_color, name="stl_outline")
            else:
                pl.remove_actor("stl_outline")
            pl.render()

        if axis[0] != axis[-1]:
            pl.add_slider_widget(
                update_slice,
                (axis[0], axis[-1]),
                value=position,
                title=f"{normal.upper()} Position [m]",
                pointa=(0.8, 0.6),
                pointb=(0.95, 0.6),
                style="modern",
            )
        else:
            update_slice(position)
        if bounding_box:
            pl.add_mesh(
                pv.Box(bounds=self.grid.bounds),
                style="wireframe",
                color="black",
                name="domain_box",
            )
        directions = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}
        pl.view_vector(
            np.cross(directions[horizontal], directions[vertical]),
            viewup=directions[vertical],
        )
        pl.enable_parallel_projection()
        pl.set_background("mistyrose", top="white")
        self._add_logo_widget(pl)
        pl.add_axes()
        if off_screen:
            return pl
        pl.show()
        return None

    def plot_snap_points(self, snap_solids=None, snap_tol=1e-8):
        """
        Plot snap points extracted from STL feature edges for mesh refinement.

        Parameters
        ----------
        snap_solids : list or None, optional
            STL solids to use for snap point extraction. Default is all.
        snap_tol : float, optional
            Tolerance for snap point detection.
        """
        # Support for user-defined stl_keys as list
        if snap_solids is None:
            snap_solids = self.stl_solids.keys()

        # Union of all the surfaces
        model = None
        for key in snap_solids:
            solid = self.read_stl(key)
            if model is None:
                model = solid
            else:
                model = model + solid

        edges = model.extract_feature_edges(boundary_edges=True, manifold_edges=False)

        # Extract points lying in the X-Z plane (Y ≈ 0)
        xz_plane_points = edges.points[np.abs(edges.points[:, 1]) < snap_tol]
        # Extract points lying in the Y-Z plane (X ≈ 0)
        yz_plane_points = edges.points[np.abs(edges.points[:, 0]) < snap_tol]
        # Extract points lying in the X-Y plane (Z ≈ 0)
        xy_plane_points = edges.points[np.abs(edges.points[:, 2]) < snap_tol]

        xz_cloud = pv.PolyData(xz_plane_points)
        yz_cloud = pv.PolyData(yz_plane_points)
        xy_cloud = pv.PolyData(xy_plane_points)

        pv.global_theme.allow_empty_mesh = True
        pl = pv.Plotter()
        pl.add_mesh(model, color="white", opacity=0.5, label="base STL")
        pl.add_mesh(
            edges,
            color="black",
            line_width=5,
            opacity=0.8,
        )
        pl.add_mesh(
            xz_cloud,
            color="green",
            point_size=20,
            render_points_as_spheres=True,
            label="XZ plane points",
        )
        pl.add_mesh(
            yz_cloud,
            color="orange",
            point_size=20,
            render_points_as_spheres=True,
            label="YZ plane points",
        )
        pl.add_mesh(
            xy_cloud,
            color="magenta",
            point_size=20,
            render_points_as_spheres=True,
            label="XY plane points",
        )
        pl.add_legend()
        pl.show()

    def inspect(
        self,
        add_stl=None,
        stl_opacity=0.5,
        stl_colors=None,
        anti_aliasing="ssaa",
        smooth_shading=True,
        off_screen=False,
    ):
        """
        Interactive 3D inspector showing grid and STL geometries.

        Parameters
        ----------
        add_stl : str or list, optional
            Key or list of keys of STL solids to include. If None, all solids are shown.
        stl_opacity : float, optional
            Opacity for STL surfaces (0 transparent, 1 opaque). Default 0.5.
        stl_colors : list or dict, optional
            Colors for STL surfaces. Use a list in the same order as ``add_stl``
            or a dictionary keyed by solid name. Defaults to ``self.stl_colors``.
        anti_aliasing : str or None, optional
            Anti-aliasing mode to enable in the plotter (default 'ssaa').
        smooth_shading : bool, optional
            Enable smooth shading for surfaces (default True).
        off_screen : bool, optional
            If True, return the off-screen plotter object instead of showing an
            interactive window.

        Returns
        -------
        pl : pyvista.Plotter or None
            The plotter object if off_screen is True, otherwise None.
        """
        if stl_colors is None:
            stl_colors = self.stl_colors

        pv.global_theme.allow_empty_mesh = True
        pl = pv.Plotter(off_screen=off_screen)
        pl.add_mesh(
            pv.RectilinearGrid(self.x, self.y, self.z),
            show_edges=True,
            color="white",
            name="grid",
        )
        keys = (
            list(self.stl_solids)
            if add_stl is None
            else ([add_stl] if isinstance(add_stl, str) else list(add_stl))
        )
        surfaces = {key: self.read_stl(key) for key in keys}

        def clip(widget):
            # Plot structured grid
            b = widget.bounds
            x = self.x[np.logical_and(self.x >= b[0], self.x <= b[1])]
            y = self.y[np.logical_and(self.y >= b[2], self.y <= b[3])]
            z = self.z[np.logical_and(self.z >= b[4], self.z <= b[5])]
            grid = pv.RectilinearGrid(x, y, z)

            pl.add_mesh(grid, show_edges=True, cmap=["white", "white"], name="grid")
            # Plot stl surface(s)
            if add_stl is not None:  # add 1 selected stl solid
                if type(add_stl) is str:
                    key = add_stl
                    surf = surfaces[key]
                    surf = surf.clip_box(widget.bounds, invert=False)
                    pl.add_mesh(
                        surf,
                        color=stl_colors[key],
                        opacity=stl_opacity,
                        silhouette=True,
                        smooth_shading=smooth_shading,
                        name=key,
                    )

                elif type(add_stl) is list:  # add selected list of stl solids
                    for i, key in enumerate(add_stl):
                        surf = surfaces[key]
                        surf = surf.clip_box(widget.bounds, invert=False)
                        if type(stl_colors) is dict:
                            pl.add_mesh(
                                surf,
                                color=stl_colors[key],
                                opacity=stl_opacity,
                                silhouette=True,
                                smooth_shading=smooth_shading,
                                name=key,
                            )
                        elif type(stl_colors) is list:
                            pl.add_mesh(
                                surf,
                                color=stl_colors[i],
                                opacity=stl_opacity,
                                silhouette=True,
                                smooth_shading=smooth_shading,
                                name=key,
                            )
                        else:
                            pl.add_mesh(
                                surf,
                                color="white",
                                opacity=stl_opacity,
                                silhouette=True,
                                smooth_shading=smooth_shading,
                                name=key,
                            )

            else:  # add all stl solids
                for i, key in enumerate(self.stl_solids):
                    surf = surfaces[key]
                    surf = surf.clip_box(widget.bounds, invert=False)
                    if type(stl_colors) is dict:
                        pl.add_mesh(
                            surf,
                            color=stl_colors[key],
                            opacity=stl_opacity,
                            silhouette=True,
                            smooth_shading=smooth_shading,
                            name=key,
                        )
                    elif type(stl_colors) is list:
                        pl.add_mesh(
                            surf,
                            color=stl_colors[i],
                            opacity=stl_opacity,
                            silhouette=True,
                            smooth_shading=smooth_shading,
                            name=key,
                        )
                    else:
                        pl.add_mesh(
                            surf,
                            color="white",
                            opacity=stl_opacity,
                            silhouette=True,
                            smooth_shading=smooth_shading,
                            name=key,
                        )

        _ = pl.add_box_widget(callback=clip, rotation_enabled=False)

        # Camera orientation
        pl.camera_position = "zx"
        pl.camera.azimuth += 30
        pl.camera.elevation += 30
        pl.set_background("mistyrose", top="white")
        self._add_logo_widget(pl)
        pl.add_axes()
        pl.enable_3_lights()
        if anti_aliasing is not None:
            pl.enable_anti_aliasing(anti_aliasing)

        if off_screen:
            return pl
            # pl.export_html('grid_inspect.html')
        else:
            pl.show()
            return None
