# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

import glob
import math
import os
import shutil
import time

import h5py
import numpy as np
from scipy.constants import c as c_light
from scipy.fft import dct, dst
from scipy.integrate import trapezoid
from tqdm import tqdm

from .logger import Logger


class WakeSolver:
    """Class for wake potential and impedance calculation from 3D time domain E fields"""

    def __init__(
        self,
        wakelength=None,
        q=1e-9,
        sigmaz=1e-3,
        beta=1.0,
        xsource=0.0,
        ysource=0.0,
        xtest=0.0,
        ytest=0.0,
        chargedist=None,
        ti=None,
        fmax=None,
        compute_plane="both",
        skip_cells=0,
        add_space=None,
        Ez_file=None,
        save=True,
        results_folder="results/",
        verbose=1,
        counter_moving=False,
    ):
        """
        Parameters
        ----------
        wakelength : float, optional
            Wakelength to be simulated.
            If not provided, it will be calculated from the Ez field data.
        q : float
            Beam total charge in [C]
        sigmaz : float
            Beam sigma in the longitudinal direction [m]
        beta : float, deafult 1.0
            Ratio of beam's velocity to the speed of light c [a.u.]
        xsource : float, default 0.
            Beam center in the transverse plane, x-dir [m]
        ysource : float, default 0.
            Beam center in the transverse plane, y-dir [m]
        xtest : float, default 0.
            Integration path center in the transverse plane, x-dir [m]
        ytest : float, default 0.
            Integration path center in the transverse plane, y-dir [m]
        ti : float, optional
            Injection time, when beam enters domain [s]. If not provided,
            the default value ti=8.53*sigmaz will be used
        fmax : float, optional
            Maximum frequency for impedance calculation [Hz]. If not provided,
            it will be calculated from the beam `sigmaz` as fmax=beta*c/(3*sigmaz)
        chargedist : dict or str, default None
            If not provided, an analytic gaussian with sigmaz and q will be used.
            When str, specifies the filename containing the charge distribution data
            When dict, should contain the charge distribution data in keys (e.g.): {'X','Y'}
            'X' : longitudinal coordinate [m]
            'Y' : charge distribution in [C/m]
        Ez_file : str, default 'Ez.h5'
            hdf5 file containing Ez(x,y,z) data for every timestep
        save: bool, default True
            Flag to enable saving the wake potential, impedance and charge distribution
            results in `.txt` files.
            - Longitudinal: WP.txt, Z.txt.
            - Transverse: WPx.txt, WPy.txt, Zx.txt, Zy.txt
            - Charge distribution: lambda.txt, spectrum.txt
        verbose: bool, default 0
            Controls the level of verbose in the terminal output
        counter_moving: bool, default False
            If the test charge is moving in the same or opposite direction to the source

        Attributes
        ----------
        Ezt : ndarray
            Matrix (nz x nt) containing Ez(x_test, y_test, z, t)
            where nz = len(z), nt = len(t)
        s : ndarray
            Wakelegth vector s=c_light*t-z [m] representing the distance between
            the source and the integration point. Goes from -ti*c_light
            to the simulated wakelength where ti is the beam injection time.
        WP : ndarray
            Longitudinal wake potential WP(s) [V/pC]
        WP_3d : ndarray
            Longitudinal wake potential in 3d WP(x,y,s). Shape = (2*n+1, 2*n+1, len(s))
            where n = n_transverse_cells and s the wakelength array [V/pC]
        Z : ndarray
            Longitudinal impedance [Ohm] computed by the fourier-transformation of the
            longitudinal component of the wake potential, which is divided by the
            fourier-transformed charge distribution line function lambda(s) using a
            single-sided DFT with 1000 samples.
        WPx : ndarray
            Trasnverse wake potential in x direction WPx(s) [V/pC]
        WPy : ndarray
            Transverse wake potential in y direction WPy(s) [V/pC]
        Zx : ndarray
            Trasnverse impedance in x-dir Zx(f) [Ohm]
        Zy : ndarray
            Transverse impedance in y-dir Zy(f) [Ohm]
        lambdas : ndarray
            Charge-normalized bunch profile λ(s) [1/m]
        lambdaf : ndarray
            Fourier transform of the normalized bunch profile [dimensionless]
        k_loss : float or None
            Signed longitudinal bunch loss factor [V/pC]
        kx, ky : float or None
            Signed transverse bunch kick factors [V/pC/m]. None when the
            corresponding source offset is zero.
        dx : float
            Ez field mesh step in transverse plane, x-dir [m]
        dy : float
            Ez field mesh step in transverse plane, y-dir [m]
        x : ndarray
            vector containing x-coordinates for field monitor [m]
        y : ndarray
            vector containing y-coordinates for field monitor [m]
        n_transverse_cells : int, default 1
            Number of transverse cells used for the 3d calculation: 2*n+1
            This determines de size of the 3d wake potential
        """

        self.verbose = verbose
        self.log("Initializing Wakefield parameters...")
        t0 = time.time()

        # beam
        self.q = q
        self.sigmaz = sigmaz
        self.beta = beta
        self.v = self.beta * c_light
        self.xsource, self.ysource = xsource, ysource
        self.xtest, self.ytest = xtest, ytest
        self.chargedist = chargedist
        self.ti = ti
        if fmax is None:
            self.fmax = self.v / (3.0 * self.sigmaz)
        else:
            self.fmax = fmax
        self.skip_cells = skip_cells
        self.compute_plane = compute_plane
        self.DE_model = None

        self.log(
            f"    * Beam longitudinal sigma sigmaz={self.sigmaz * 1e3} mm, sigmat={self.sigmaz / self.v * 1e9} ns",
            level=2,
        )
        self.log(
            f"    * Maximum frequency of interest fmax={self.fmax / 1e9} GHz",
            level=2,
        )
        self.counter_moving = counter_moving

        if add_space is not None:  # legacy support for add_space
            self.skip_cells = add_space
        self.log(
            f"    * Field values skipped from boundaries: {self.skip_cells} cells",
            level=2,
        )

        # Injection time
        if ti is not None:
            self.ti = ti
        else:
            # ti = 8.548921333333334*self.sigmaz/self.v  #injection time as in CST for beta = 1
            ti = (
                8.548921333333334 * self.sigmaz / (np.sqrt(self.beta) * self.v)
            )  # injection time as in CST for beta <=1
            self.ti = ti
        self.log(
            f"    * Beam source injection time ti={self.ti} s",
            level=2,
        )

        # field
        self.Ez_file = Ez_file
        self.Ez_hf = None
        self.Ezt = None  # Ez(x_t, y_t, z, t)
        self.t = None
        self.xf, self.yf, self.zf = None, None, None  # field subdomain
        self.x, self.y, self.z = None, None, None  # full simulation domain

        # solver init
        self.wakelength = wakelength
        self.s = None
        self.lambdas = None
        self.WP = None
        self.WP_3d = None
        self.n_transverse_cells = 1
        self.WPx, self.WPy = None, None
        self.f = None
        self.Z = None
        self.Zx, self.Zy = None, None
        self.lambdaf = None
        self.k_loss = None
        self.kx, self.ky = None, None

        # user
        self.logger = Logger()
        self.save = save
        self.folder = results_folder
        if not self.folder.endswith("/"):
            self.folder += "/"
        if self.Ez_file is None:
            self.Ez_file = self.folder + "Ez.h5"
        if self.save:
            os.makedirs(self.folder, exist_ok=True)

        self.assign_logs()
        self.log(f"Total solver initialization time: {time.time() - t0} s")

    def solve(self, compute_plane=None, **kwargs):
        """
        Perform the wake potential and impedance calculation for longitudinal and
        transverse planes.

        Parameters
        ----------
        compute_plane : str, optional
            Which planes to compute: 'both', 'longitudinal', or 'transverse'.
            Default is None (uses self.compute_plane).
        **kwargs
            Additional parameters to set as attributes.
        """
        if compute_plane is None:
            compute_plane = self.compute_plane

        for key, val in kwargs.items():
            setattr(self, key, val)

        t0 = time.time()

        if compute_plane.lower() in ["both", "transverse"]:
            # Obtain longitudinal Wake potential
            self.calc_long_WP_3d()

            # Obtain transverse Wake potential
            self.calc_trans_WP()

            # Obtain the longitudinal impedance
            self.calc_long_Z()

            # Obtain transverse impedance
            self.calc_trans_Z()

        elif compute_plane.lower() == "longitudinal":
            # Obtain longitudinal Wake potential
            self.calc_long_WP()

            # Obtain the longitudinal impedance
            self.calc_long_Z()

        # Elapsed time
        t1 = time.time()
        totalt = t1 - t0
        self.log("Calculation terminated in %ds" % totalt)

    def update_long_WP(self, t):
        """
        Calculate the wake potential on the fly for a given time step.

        Parameters
        ----------
        t : float
            Current simulation time [s].

        Notes
        -----
        Work in progress. Calculation of wake potential on the fly.
        """
        dt = float(self.dt)
        t = float(t)
        it = int(t / dt)
        if it == 0:
            self.s = np.arange(-self.ti * self.v, self.wake.wakelength, dt * self.v)
            self.WP = np.zeros_like(self.s, dtype=np.float64)

        Ez_curr = self.E[self.Nx // 2, self.Ny // 2, :, "z"]
        s_vals = self.v * t - self.v * self.ti + np.min(self.z) - self.z

        # convert to fractional index in s-array
        idxf = (s_vals - self.s[0]) / (self.v * dt)
        mask = (idxf >= 0.0) & (idxf <= (len(self.s) - 1))

        # count contributions that fall in the valid s range
        if np.any(mask):
            idxf_m = idxf[mask]
            Ez_m = Ez_curr[mask]
            i0 = np.floor(idxf_m).astype(int)
            frac = idxf_m - i0

            last_bin_mask = i0 >= len(self.s) - 1
            if np.any(last_bin_mask):
                self.WP[-1] += np.sum(Ez_m[last_bin_mask]) * self.dz
                keep = ~last_bin_mask
                i0, frac, Ez_m = i0[keep], frac[keep], Ez_m[keep]

            if i0.size:
                self.WP += np.bincount(
                    i0,
                    weights=Ez_m * (1.0 - frac) * self.dz,
                    minlength=len(self.s),
                ) + np.bincount(
                    i0 + 1,
                    weights=Ez_m * frac * self.dz,
                    minlength=len(self.s),
                )

        if it == self.Nt - 1:
            self.WP = self.WP / (self.q * 1e12)

    def calc_long_WP(self, Ezt=None, **kwargs):
        """
        Obtain the wake potential from the pre-computed longitudinal Ez(z,t) field.

        Parameters
        ----------
        t : ndarray
            Vector containing time values [s].
        z : ndarray, optional
            Full simulation-domain coordinates [m]. Their extrema define the
            beam's flight-time reference boundaries; they are not Ez positions.
        zf : ndarray, optional
            Longitudinal positions of saved Ez samples [m], loaded from the HDF5
            z dataset. Wakis output uses physical primal-edge midpoints.
        dz : ndarray, optional
            Primal-edge lengths [m], one per zf sample, loaded from HDF5.
            These are integration weights, not dual-edge lengths.
        sigmaz : float
            Beam longitudinal sigma, to calculate injection time [m].
        q : float
            Beam charge, to normalize wake potential.
        ti : float, optional
            Injection time needed to set the negative part of s vector and wakelength.
        Ezt : ndarray, optional
            Matrix (nz x nt) containing Ez(x_test, y_test, z, t).
        Ez_file : str, optional
            HDF5 file containing the Ez(x, y, z) field data for every timestep.
        **kwargs
            Additional parameters to set as attributes.

        Notes
        -----
        If z is absent, the field monitor must cover the full longitudinal
        domain: its boundaries are inferred from the end midpoints and dz/2.
        Supply z explicitly for a monitor covering only part of the domain.
        For compatibility, if zf is absent, z is also used as the field positions.
        skip_cells trims zf, dz, and Ez together without moving the domain origin.
        Ez is interpolated linearly in time between the two saved steps
        bracketing the test-charge arrival at each zf[k].
        """
        for key, val in kwargs.items():
            setattr(self, key, val)

        # Read h5
        if Ezt is not None:
            self.Ezt = Ezt

        elif self.Ez_hf is None:
            self.read_Ez()

        # time variables
        self.t = np.asarray(self.t, dtype=np.float64)
        nt = len(self.t)
        dt = self.t[2] - self.t[1]
        ti = self.ti

        # zf locates the saved Ez samples; z optionally describes the full
        # simulation domain. Keep the legacy z-only input convention.
        if self.zf is None:
            self.zf = self.z

        # The beam's flight-time reference is the domain boundary, not the
        # first retained field sample. Find boundaries before applying skip_cells.
        if self.z is not None:
            zmin = np.min(self.z)
            zmax = np.max(self.z)
        else:
            # With full-domain midpoint data, recover the outer edge boundaries.
            zmin = self.zf[0] - self.dz[0] / 2
            zmax = self.zf[-1] + self.dz[-1] / 2

        # Local z contains retained field positions from zf, not domain nodes.
        # Apply the same slice to their primal-edge integration lengths.
        if self.skip_cells != 0:
            zz = slice(self.skip_cells, -self.skip_cells)
        else:
            zz = np.s_[:]
        z = self.zf[zz]
        dz = self.dz[zz]
        nz = len(z)

        # Set Wake length and s
        if self.wakelength is not None:
            wakelength = self.wakelength
        else:
            wakelength = nt * dt * self.v - (zmax - zmin) - ti * self.v
            self.wakelength = wakelength

        s = np.arange(-self.ti * self.v, wakelength, dt * self.v)

        self.log("Max simulated time = " + str(round(self.t[-1] * 1.0e9, 4)) + " ns")
        self.log("Wakelength = " + str(round(wakelength, 3)) + "m")

        # Initialize
        WP = np.zeros_like(s)
        keys = sorted(
            k for k in self.Ez_hf.keys() if isinstance(k, str) and k.startswith("#")
        )
        nt = min(nt, len(keys))

        # Assembly Ez field
        self.log("Assembling Ez field...")
        Ezt = np.zeros((nz, nt))  # Assembly Ez field
        Ez = self.Ez_hf[keys[0]]

        if len(Ez.shape) == 3:
            for n in range(nt):
                Ez = self.Ez_hf[keys[n]]
                Ezt[:, n] = Ez[Ez.shape[0] // 2, Ez.shape[1] // 2, zz]

        elif len(Ez.shape) == 1:
            for n in range(nt):
                Ezt[:, n] = self.Ez_hf[keys[n]][zz]
        self.Ezt = Ezt

        # Sample the moving test charge at ti + (z - zmin + s)/v.
        # ts is measured from the first saved field time. Ez is stored at t[n]
        # while the test charge passes z[k] between two stored steps; linear
        # interpolation is second order in dt (nearest-earlier is O(dt)).
        print("Calculating longitudinal wake potential WP(s)...")
        with tqdm(total=len(s) * len(z)) as pbar:
            for n in range(len(s)):
                for k in range(nz):
                    ts = (z[k] + s[n]) / self.v - zmin / self.v - self.t[0] + ti
                    x = ts / dt
                    it = math.floor(x)
                    if 0 <= it < nt - 1:
                        w = x - it
                        ez = (1.0 - w) * Ezt[k, it] + w * Ezt[k, it + 1]
                        WP[n] = WP[n] + ez * dz[k]
                    elif it == nt - 1:
                        WP[n] = WP[n] + Ezt[k, it] * dz[k]
                    pbar.update(1)

        WP = WP / (self.q * 1e12)  # [V/pC]

        self.s = s
        self.WP = WP

        if self.save:
            np.savetxt(
                self.folder + "WP.txt",
                np.c_[self.s, self.WP],
                header="   s [m]" + " " * 20 + "WP [V/pC]" + "\n" + "-" * 48,
            )

        # Close h5 file
        self.Ez_hf.close()
        self.Ez_hf = None

    def calc_long_WP_3d(self, **kwargs):
        """
        Obtain the 3D wake potential from the pre-computed Ez(x,y,z) field.

        Parameters
        ----------
        Ez_file : str, optional
            HDF5 file containing the Ez(x,y,z) field data for every timestep.
        t : ndarray
            Vector containing time values [s].
        z : ndarray, optional
            Full simulation-domain coordinates [m]. Their extrema define the
            beam's flight-time reference boundaries; they are not Ez positions.
        zf : ndarray, optional
            Longitudinal positions of saved Ez samples [m], loaded from the HDF5
            z dataset. Wakis output uses physical primal-edge midpoints.
        dz : ndarray, optional
            Primal-edge lengths [m], one per zf sample, loaded from HDF5.
            These are integration weights, not dual-edge lengths.
        q : float
            Total beam charge in [C].
        n_transverse_cells : int, optional
            Number of transverse cells used for the 3d calculation: 2*n+1.
        **kwargs
            Additional parameters to set as attributes.

        Notes
        -----
        If z is absent, the field monitor must cover the full longitudinal
        domain: its boundaries are inferred from the end midpoints and dz/2.
        Supply z explicitly for a monitor covering only part of the domain.
        For compatibility, if zf is absent, z is also used as the field positions.
        skip_cells trims zf, dz, and Ez together without moving the domain origin.
        Ez is interpolated linearly in time between the two saved steps
        bracketing the test-charge arrival at each zf[k].
        """
        for key, val in kwargs.items():
            setattr(self, key, val)

        # Read h5
        if self.Ez_hf is None:
            self.read_Ez()

        # time variables
        self.t = np.asarray(self.t, dtype=np.float64)
        nt = len(self.t)
        dt = self.t[2] - self.t[1]
        ti = self.ti

        # zf locates the saved Ez samples; z optionally describes the full
        # simulation domain. Keep the legacy z-only input convention.
        if self.zf is None:
            self.zf = self.z

        # The beam's flight-time reference is the domain boundary, not the
        # first retained field sample. Find boundaries before applying skip_cells.
        if self.z is not None:
            zmin = np.min(self.z)
            zmax = np.max(self.z)
        else:
            # With full-domain midpoint data, recover the outer edge boundaries.
            zmin = self.zf[0] - self.dz[0] / 2
            zmax = self.zf[-1] + self.dz[-1] / 2

        # Local z contains retained field positions from zf, not domain nodes.
        # Apply the same slice to their primal-edge integration lengths.
        if self.skip_cells != 0:
            zz = slice(self.skip_cells, -self.skip_cells)
        else:
            zz = np.s_[:]
        z = self.zf[zz]
        dz = self.dz[zz]
        nz = len(z)

        # Set Wake length and s
        if self.wakelength is not None:
            wakelength = self.wakelength
        else:
            wakelength = nt * dt * self.v - (zmax - zmin) - ti * self.v
            self.wakelength = wakelength

        s = np.arange(-self.ti * self.v, wakelength, dt * self.v)

        if self.verbose > 1:
            self.log(
                f"    * Max simulated time = {np.max(self.t)} s",
                level=2,
            )
            self.log(
                f"    * Wakelength = {wakelength} m",
                level=2,
            )

        # field subvolume in No.cells for x, y
        i0, j0 = self.n_transverse_cells, self.n_transverse_cells
        WP_3d = np.zeros((i0 * 2 + 1, j0 * 2 + 1, len(s)))
        Ezt = np.zeros((nz, nt))
        keys = sorted(
            k for k in self.Ez_hf.keys() if isinstance(k, str) and k.startswith("#")
        )
        nt = min(nt, len(keys))

        print("Calculating longitudinal wake potential WP(s)")
        with tqdm(total=len(s) * (i0 * 2 + 1) * (j0 * 2 + 1)) as pbar:
            for i in range(-i0, i0 + 1, 1):
                for j in range(-j0, j0 + 1, 1):
                    # Each transverse point needs its own accumulator; reusing
                    # it leaks the previous point's wake into WP_3d
                    WP = np.zeros_like(s)

                    # Assembly Ez field
                    for n in range(nt):
                        Ez = self.Ez_hf[keys[n]]
                        Ezt[:, n] = Ez[Ez.shape[0] // 2 + i, Ez.shape[1] // 2 + j, zz]

                    # Follow the test charge from zmin (+z) or zmax (-z).
                    # ts is relative to the first saved field time. Ez is stored
                    # at t[n] while the test charge passes z[k] between stored
                    # steps; linear interpolation is second order in dt.
                    if self.counter_moving:
                        for n in range(len(s)):
                            for k in range(nz):
                                ts = (
                                    (z[-k - 1] - s[n]) / (-1 * self.v)
                                    - zmax / (-1 * self.v)
                                    - self.t[0]
                                    + ti
                                )
                                x = ts / dt
                                it = math.floor(x)
                                if 0 <= it < nt - 1:
                                    w = x - it
                                    ez = (1.0 - w) * Ezt[-k - 1, it] + w * Ezt[
                                        -k - 1, it + 1
                                    ]
                                    WP[n] = WP[n] + ez * (-1 * dz[-k - 1])
                                elif it == nt - 1:
                                    WP[n] = WP[n] + Ezt[-k - 1, it] * (-1 * dz[-k - 1])
                            pbar.update(1)

                    else:
                        for n in range(len(s)):
                            for k in range(nz):
                                ts = (
                                    (z[k] + s[n]) / self.v
                                    - zmin / self.v
                                    - self.t[0]
                                    + ti
                                )
                                x = ts / dt
                                it = math.floor(x)
                                if 0 <= it < nt - 1:
                                    w = x - it
                                    ez = (1.0 - w) * Ezt[k, it] + w * Ezt[k, it + 1]
                                    WP[n] = WP[n] + ez * dz[k]
                                elif it == nt - 1:
                                    WP[n] = WP[n] + Ezt[k, it] * dz[k]

                            pbar.update(1)

                    WP = WP / (self.q * 1e12)  # [V/pC]
                    WP_3d[i0 + i, j0 + j, :] = WP

        self.s = s
        self.WP = WP_3d[i0, j0, :]
        self.WP_3d = WP_3d

        self.log(f"Elapsed time {pbar.format_dict['elapsed']} s")

        if self.save:
            np.savetxt(
                self.folder + "WP.txt",
                np.c_[self.s, self.WP],
                header="   s [m]" + " " * 20 + "WP [V/pC]" + "\n" + "-" * 48,
            )

        # Close h5 file
        self.Ez_hf.close()
        self.Ez_hf = None

    def calc_trans_WP(self, **kwargs):
        """
        Obtain the transverse wake potential from the longitudinal wake potential in 3d
        using the Panofsky-Wenzel theorem.

        Parameters
        ----------
        WP_3d : ndarray
            Longitudinal wake potential in 3d WP(x,y,s).
        s : ndarray
            Wakelength vector s=c*t-z.
        dx : float
            Ez field mesh step in transverse plane, x-dir [m].
        dy : float
            Ez field mesh step in transverse plane, y-dir [m].
        x : ndarray, optional
            Vector containing x-coordinates [m].
        y : ndarray, optional
            Vector containing y-coordinates [m].
        n_transverse_cells : int, optional
            Number of transverse cells used for the 3d calculation: 2*n+1.
        **kwargs
            Additional parameters to set as attributes.
        """
        for key, val in kwargs.items():
            setattr(self, key, val)

        t0 = time.time()
        ds = self.s[2] - self.s[1]
        i0, j0 = self.n_transverse_cells, self.n_transverse_cells

        print("Calculating transverse wake potential WPx, WPy...")
        # Integral of the wake potential over s, excluding the current sample
        int_WP = np.zeros_like(self.WP_3d)
        int_WP[:, :, 1:] = np.cumsum(self.WP_3d[:, :, :-1], axis=-1) * ds

        # Gradient on the integration path (second order also for non-uniform grids)
        wx = self._central_diff_weights(self.xf[i0 - 1 : i0 + 2])
        wy = self._central_diff_weights(self.yf[j0 - 1 : j0 + 2])
        WPx = -np.tensordot(wx, int_WP[i0 - 1 : i0 + 2, j0, :], axes=1)
        WPy = -np.tensordot(wy, int_WP[i0, j0 - 1 : j0 + 2, :], axes=1)

        self.WPx = WPx
        self.WPy = WPy

        self.log(f"Elapsed time {time.time() - t0} s")

        if self.save:
            np.savetxt(
                self.folder + "WPx.txt",
                np.c_[self.s, self.WPx],
                header="   s [m]" + " " * 20 + "WP [V/pC]" + "\n" + "-" * 48,
            )
            np.savetxt(
                self.folder + "WPy.txt",
                np.c_[self.s, self.WPy],
                header="   s [m]" + " " * 20 + "WP [V/pC]" + "\n" + "-" * 48,
            )

    @staticmethod
    def _central_diff_weights(nodes):
        """
        Weights of the 3-point first derivative at nodes[1].

        Second-order accurate for unequal spacings; reduces to
        (-1, 0, 1) / (2h) on a uniform grid.
        """
        h1, h2 = nodes[1] - nodes[0], nodes[2] - nodes[1]
        return np.array(
            [
                -h2 / (h1 * (h1 + h2)),
                (h2 - h1) / (h1 * h2),
                h1 / (h2 * (h1 + h2)),
            ]
        )

    def calc_long_Z(self, samples=1001, fmax=None, **kwargs):
        """
        Obtain the longitudinal impedance from the longitudinal wake potential and the
        beam charge distribution using a single-sided DFT.

        Parameters
        ----------
        WP : ndarray
            Longitudinal wake potential WP(s).
        s : ndarray
            Wakelength vector s=c*t-z.
        lambdas : ndarray
            Charge distribution λ(s) interpolated to s axis and normalized by
            the beam charge [1/m].
        chargedist : ndarray, optional
            Charge distribution λ(z).
        q : float, optional
            Total beam charge in [C].
        z : ndarray
            Vector containing z-coordinates [m].
        sigmaz : float
            Beam sigma in the longitudinal direction [m].
        samples : int, optional
            Number of DFT samples. Default is 1001.
        fmax : float, optional
            Maximum frequency of interest.
        **kwargs
            Additional parameters to set as attributes.
        """
        for key, val in kwargs.items():
            setattr(self, key, val)

        print("Calculating longitudinal impedance Z...")

        # setup charge distribution in s
        if self.lambdas is None and self.chargedist is not None:
            self.calc_lambdas()
        elif self.lambdas is None and self.chargedist is None:
            self.calc_lambdas_analytic()
            try:
                self.log(
                    "[!] Using analytic charge distribution λ(s) since no data was provided"
                )
            except Exception:  # ascii encoder error handling
                self.log(
                    "[!] Using analytic charge distribution since no data was provided"
                )

        # Set up the DFT computation
        ds = np.mean(self.s[1:] - self.s[:-1])
        fmax = self.fmax if fmax is None else fmax
        N = int(
            (self.v / ds) // fmax * samples
        )  # to obtain a 1000 sample single-sided DFT

        self.log(
            f"    * Single sided DFT with number of samples = {samples} and fmax = {fmax * 1e-9:.3f} GHz",
            level=2,
        )
        self.log(f"    * Zero-padding to N = {N} points with ds = {ds:.3e} m", level=2)
        self.log(
            f"    * Frequency resolution df = {self.v / (N * ds) / 1e6:.3f} MHz",
            level=2,
        )

        # Transform the spatial, charge-normalized bunch profile. Its spectrum
        # is dimensionless; velocity enters the impedance conversion below.
        lambdafft = np.fft.fft(self.lambdas, n=N)
        WPfft = np.fft.fft(self.WP * 1e12, n=N)
        ffft = np.fft.fftfreq(len(WPfft), ds / self.v)

        # Mask invalid frequencies
        mask = np.logical_and(ffft >= 0, ffft < fmax)
        WPf = WPfft[mask] * ds
        lambdaf = lambdafft[mask] * ds
        self.f = ffft[mask]  # Positive frequencies

        # Compute the impedance
        self.Z = -WPf / (self.v * lambdaf)
        self.lambdaf = lambdaf

        if self.save:
            np.savetxt(
                self.folder + "Z.txt",
                np.c_[self.f, self.Z],
                header="   f [Hz]" + " " * 20 + "Z [Ohm]" + "\n" + "-" * 48,
            )
            np.savetxt(
                self.folder + "spectrum.txt",
                np.c_[self.f, self.lambdaf],
                header="   f [Hz]"
                + " " * 20
                + "Normalized charge distribution spectrum [dimensionless]"
                + "\n"
                + "-" * 48,
            )

    def calc_trans_Z(self, samples=1001, fmax=None):
        """
        Obtain the transverse impedance from the transverse wake potential and the beam
        charge distribution using a single-sided DFT.

        Parameters
        ----------
        samples : int, optional
            Number of DFT samples. Default is 1001.
        fmax : float, optional
            Maximum frequency of interest.
        """
        print("Calculating transverse impedance Zx, Zy...")

        # Set up the DFT computation
        ds = np.mean(self.s[1:] - self.s[:-1])
        fmax = self.fmax if fmax is None else fmax
        N = int(
            (self.v / ds) // fmax * samples
        )  # to obtain a 1000 sample single-sided DFT

        self.log(
            f"    * Single sided DFT with number of samples = {samples} and fmax = {fmax * 1e-9:.3f} GHz",
            level=2,
        )
        self.log(f"    * Zero-padding to N = {N} points with ds = {ds:.3e} m", level=2)
        self.log(
            f"    * Frequency resolution df = {self.v / (N * ds) / 1e6:.3f} MHz",
            level=2,
        )

        # setup charge distribution in s
        if self.lambdas is None and self.chargedist is not None:
            self.calc_lambdas()
        elif self.lambdas is None and self.chargedist is None:
            self.calc_lambdas_analytic()
            try:
                self.log(
                    "[!] Using analytic charge distribution λ(s) since no data was provided"
                )
            except Exception:  # ascii encoder error handling
                self.log(
                    "[!] Using analytic charge distribution since no data was provided"
                )

        # Obtain DFTs

        # Normalized charge distribution λ(w)
        lambdafft = np.fft.fft(self.lambdas, n=N)
        ffft = np.fft.fftfreq(len(lambdafft), ds / self.v)
        mask = np.logical_and(ffft >= 0, ffft < fmax)
        lambdaf = lambdafft[mask] * ds

        # Horizontal impedance Zx⊥(w)
        WPxfft = np.fft.fft(self.WPx * 1e12, n=N)
        WPxf = WPxfft[mask] * ds

        self.Zx = 1j * WPxf / (self.v * lambdaf)

        # Vertical impedance Zy⊥(w)
        WPyfft = np.fft.fft(self.WPy * 1e12, n=N)
        WPyf = WPyfft[mask] * ds

        self.Zy = 1j * WPyf / (self.v * lambdaf)

        self.fx = ffft[mask]
        self.fy = ffft[mask]

        if self.save:
            np.savetxt(
                self.folder + "Zx.txt",
                np.c_[self.fx, self.Zx],
                header="   f [Hz]" + " " * 20 + "Zx [Ohm]" + "\n" + "-" * 48,
            )
            np.savetxt(
                self.folder + "Zy.txt",
                np.c_[self.fy, self.Zy],
                header="   f [Hz]" + " " * 20 + "Zy [Ohm]" + "\n" + "-" * 48,
            )

    def calc_lambdas(self, **kwargs):
        """
        Obtain normalized charge distribution in terms of s λ(s) for impedance calculation.

        Parameters
        ----------
        s : ndarray
            Wakelength vector s=c*t-z.
        chargedist : ndarray, optional
            Charge distribution λ(z).
        q : float, optional
            Total beam charge in [C].
        z : ndarray, optional
            Vector containing z-coordinates of the domain [m].
        zf : ndarray, optional
            Vector containing z-coordinates of the field monitor [m].
        **kwargs
            Additional parameters to set as attributes.
        """
        for key, val in kwargs.items():
            setattr(self, key, val)

        if type(self.chargedist) is str:
            d = self.read_txt(self.chargedist)
            keys = list(d.keys())
            z = d[keys[0]]
            chargedist = d[keys[1]]

        elif (self.chargedist) is dict:
            keys = list(self.chargedist.keys())
            z = self.chargedist[keys[0]]
            chargedist = self.chargedist[keys[1]]

        else:
            chargedist = self.chargedist
            if len(self.z) == len(self.chargedist):
                z = self.z
            elif len(self.zf) == len(self.chargedist):
                z = self.zf
            else:
                raise ValueError("Dimension error: check input dimensions")

        self.lambdas = np.interp(self.s, z, chargedist / self.q)

        if self.save:
            np.savetxt(
                self.folder + "lambda.txt",
                np.c_[self.s, self.lambdas],
                header="   s [m]"
                + " " * 20
                + "Normalized charge distribution [1/m]"
                + "\n"
                + "-" * 48,
            )

    def calc_lambdas_analytic(self, **kwargs):
        """
        Obtain normalized charge distribution in s λ(z) as an analytical gaussian.

        Parameters
        ----------
        s : ndarray
            Wakelength vector s=c*t-z.
        sigmaz : float
            Beam sigma in the longitudinal direction [m].
        **kwargs
            Additional parameters to set as attributes.
        """

        for key, val in kwargs.items():
            setattr(self, key, val)

        self.lambdas = (
            1
            / (self.sigmaz * np.sqrt(2 * np.pi))
            * np.exp(-(self.s**2) / (2 * self.sigmaz**2))
        )

        if self.save:
            np.savetxt(
                self.folder + "lambda.txt",
                np.c_[self.s, self.lambdas],
                header="   s [m]"
                + " " * 20
                + "Normalized charge distribution [1/m]"
                + "\n"
                + "-" * 48,
            )

    def _factor_profile(self):
        """Return the longitudinal coordinate and normalized bunch profile."""
        if self.s is None:
            raise ValueError("s must be calculated before wake factors")
        if self.lambdas is None:
            if self.chargedist is None:
                self.calc_lambdas_analytic()
            else:
                self.calc_lambdas()

        s = np.asarray(self.s)
        profile = np.asarray(self.lambdas)

        if s.ndim != 1 or profile.ndim != 1 or len(s) < 2 or len(s) != len(profile):
            raise ValueError(
                "s and lambdas must be one-dimensional arrays of equal length"
            )
        if not np.all(np.isfinite(s)) or not np.all(np.isfinite(profile)):
            raise ValueError("s and lambdas must contain finite values")
        if not np.all(np.diff(s) > 0):
            raise ValueError("s must be strictly increasing")

        integral = trapezoid(profile, s)
        if not np.isfinite(integral) or integral <= 0:
            raise ValueError("lambdas must have a positive integral")

        return s, profile / integral

    @staticmethod
    def _factor_wake(wake, s, name):
        if wake is None:
            raise ValueError(f"{name} must be calculated before its wake factor")

        wake = np.asarray(wake)
        if wake.ndim != 1 or len(wake) != len(s) or not np.all(np.isfinite(wake)):
            raise ValueError(
                f"{name} must be a finite one-dimensional array matching s"
            )

        return wake

    def calc_loss_factor(self, save=None):
        """Calculate the signed bunch loss factor [V/pC].

        If neither ``s`` nor ``WP`` is available, calculate them from the
        longitudinal field first. The bunch profile is calculated if needed.
        The bunch profile is normalized over the available s samples, so a
        truncated or sampled charge distribution retains its intended weight.
        ``save`` overrides the solver's ``save`` setting when supplied.
        """
        if self.s is None and self.WP is None:
            self.calc_long_WP()

        s, profile = self._factor_profile()
        wake = self._factor_wake(self.WP, s, "WP")
        self.k_loss = float(trapezoid(wake * profile, s))

        save_result = self.save if save is None else save
        if save_result:
            os.makedirs(self.folder, exist_ok=True)
            with open(self.folder + "loss_factor.txt", "w") as output:
                output.write(f"Loss factor [V/pC] = {self.k_loss:.16e}\n")

        return self.k_loss

    def calc_kick_factors(self, x_offset=None, y_offset=None, save=None):
        """Calculate signed horizontal and vertical kick factors [V/pC/m].

        Offsets are source displacement from the structure axis [m], defaulting
        to ``xsource`` and ``ysource``. A zero offset gives ``None`` for that
        plane because the dipole kick factor is undefined there. A wake array
        is required only for a plane with a nonzero offset.
        """
        s, profile = self._factor_profile()
        x_offset = self.xsource if x_offset is None else x_offset
        y_offset = self.ysource if y_offset is None else y_offset

        for name, offset in (("x_offset", x_offset), ("y_offset", y_offset)):
            if not np.isscalar(offset) or not np.isfinite(offset):
                raise ValueError(f"{name} must be a finite scalar")

        self.kx = self.ky = None
        if x_offset != 0:
            wake = self._factor_wake(self.WPx, s, "WPx")
            self.kx = float(trapezoid(wake * profile, s) / x_offset)

        if y_offset != 0:
            wake = self._factor_wake(self.WPy, s, "WPy")
            self.ky = float(trapezoid(wake * profile, s) / y_offset)

        save_result = self.save if save is None else save
        if save_result:
            os.makedirs(self.folder, exist_ok=True)
            with open(self.folder + "kick_factors.txt", "w") as output:
                output.write(f"Kick factor x [V/pC/m] = {self.kx}\n")
                output.write(f"Kick factor y [V/pC/m] = {self.ky}\n")
                output.write(f"x_offset [m] = {x_offset}\n")
                output.write(f"y_offset [m] = {y_offset}\n")

        return self.kx, self.ky

    def reset(self):
        # Reset all calculated wake and factor attributes
        self.s = None
        self.WP = None
        self.WPx = None
        self.WPy = None
        self.k_loss = None
        self.kx = None
        self.ky = None
        self.Z = None
        self.Zx = None
        self.Zy = None
        self.lambdas = None
        self.f = None
        self.fx = None
        self.fy = None

    def get_SmartBounds(
        self,
        freq_data=None,
        impedance_data=None,
        minimum_peak_height=1.0,
        distance=3,
        inspect_bounds=True,
        Rs_bounds=[0.8, 10],
        Q_bounds=[0.5, 5],
        fres_bounds=[-0.01e9, +0.01e9],
    ):
        """
        Use Smart Bound Determination to estimate bounds for resonator fitting.

        Parameters
        ----------
        freq_data : ndarray
            Frequency data.
        impedance_data : ndarray
            Impedance data.
        minimum_peak_height : float, optional
            Minimum peak height for peak finding.
        distance : int, optional
            Minimum distance between peaks.
        inspect_bounds : bool, optional
            If True, inspect and display bounds.
        Rs_bounds, Q_bounds, fres_bounds : list, optional
            Bounds for Rs, Q, and fres.

        Returns
        -------
        bounds : object
            SmartBoundDetermination result.
        """
        import iddefix

        self.log("\nCalculating bounds using the Smart Bound Determination...")
        # Smart bounds
        # Find the main resonators and estimate the bounds -courtesy of Malthe Raschke!
        bounds = iddefix.SmartBoundDetermination(
            freq_data,
            np.real(impedance_data),
            minimum_peak_height=minimum_peak_height,
            Rs_bounds=Rs_bounds,
            Q_bounds=Q_bounds,
            fres_bounds=fres_bounds,
        )

        bounds.find(minimum_peak_height=minimum_peak_height, distance=distance)

        if inspect_bounds:
            bounds.inspect()
            bounds.to_table()
            return bounds

        bounds.to_table()
        return bounds

    def get_DEmodel_fitting(
        self,
        freq_data=None,
        impedance_data=None,
        plane="longitudinal",  # TODO: make non-optional
        dim="z",
        parameterBounds=None,
        N_resonators=None,
        DE_kernel="DE",
        maxiter=1e5,
        cmaes_sigma=0.01,
        popsize=150,
        tol=1e-3,
        use_minimization=True,
        minimization_margin=[0.3, 0.2, 0.01],
        minimum_peak_height=1.0,
        distance=3,
        inspect_bounds=False,
        Rs_bounds=[0.8, 10],
        Q_bounds=[0.5, 5],
        fres_bounds=[-0.01e9, +0.01e9],
        verbose=False,
    ):
        """
        Fit the impedance using Differential Evolution or CMA-ES.

        Parameters
        ----------
        freq_data : ndarray, optional
            Frequency data.
        impedance_data : ndarray, optional
            Impedance data.
        plane : str
            'longitudinal' or 'transverse'.
        dim : str, optional
            'z', 'x', or 'y'.
        parameterBounds : object, optional
            Parameter bounds for fitting.
        N_resonators : int, optional
            Number of resonators.
        DE_kernel : str, optional
            'DE' or 'CMAES'.
        maxiter : int, optional
            Maximum number of iterations.
        cmaes_sigma : float, optional
            Sigma for CMA-ES.
        popsize : int, optional
            Population size.
        tol : float, optional
            Tolerance for convergence.
        use_minimization : bool, optional
            Whether to run minimization after fitting.
        minimization_margin : list, optional
            Margin for minimization.
        minimum_peak_height : float, optional
            Minimum peak height for SmartBounds.
        distance : int, optional
            Minimum distance between peaks for SmartBounds.
        inspect_bounds : bool, optional
            If True, inspect and display bounds.
        Rs_bounds, Q_bounds, fres_bounds : list, optional
            Bounds for Rs, Q, and fres.

        Returns
        -------
        DE_model : object
            Fitted DE model.
        """
        import iddefix

        if plane is None:
            raise ValueError("Specify `plane=` 'longitudinal' or 'transverse'")

        if freq_data is None or impedance_data is None:
            if plane == "longitudinal" and dim == "z":
                freq_data = self.f
                impedance_data = self.Z
            elif plane == "transverse":
                if dim == "x":
                    freq_data = self.fx
                    impedance_data = self.Zx
                elif dim == "y":
                    freq_data = self.fy
                    impedance_data = self.Zy
                else:
                    raise ValueError('Invalid dimension. Use dim = "x" or "y".')
            else:
                raise ValueError(
                    "Invalid plane or dimension."
                    ' Use plane = "longitudinal" with dim="z" or '
                    '"transverse" and choose the dimension dim = "x" or "y".'
                )

        if parameterBounds is None or N_resonators is None:
            bounds = self.get_SmartBounds(
                freq_data=None,
                impedance_data=None,
                minimum_peak_height=minimum_peak_height,
                distance=distance,
                inspect_bounds=inspect_bounds,
                Rs_bounds=Rs_bounds,
                Q_bounds=Q_bounds,
                fres_bounds=fres_bounds,
            )
            N_resonators = bounds.N_resonators
            parameterBounds = bounds.parameterBounds

        # Build the differential evolution model
        print("\nExtrapolating wake potential using Differential Evolution...")

        objectiveFunction = iddefix.ObjectiveFunctions.sumOfSquaredErrorReal
        DE_model = iddefix.EvolutionaryAlgorithm(
            freq_data,
            np.real(impedance_data),
            N_resonators=N_resonators,
            parameterBounds=parameterBounds,
            plane=plane,
            fitFunction="impedance",
            wake_length=self.wakelength,  # in [m]
            objectiveFunction=objectiveFunction,
        )

        if DE_kernel == "DE":
            DE_model.run_differential_evolution(
                maxiter=int(maxiter),
                popsize=popsize,
                tol=tol,
                mutation=(0.3, 0.8),
                crossover_rate=0.5,
            )

        elif DE_kernel == "CMAES":
            DE_model.run_cmaes(
                maxiter=int(maxiter),
                popsize=popsize,
                sigma=cmaes_sigma,
                verbose=verbose,
            )

        if use_minimization:
            self.log("Running minimization algorithm...")
            DE_model.run_minimization_algorithm(minimization_margin)

        self.DE_model = DE_model
        self.log(DE_model.warning)
        return DE_model

    def get_extrapolated_wake(self, wakelength, sigma=None, use_minimization=True):
        """
        Get the extrapolated wake potential [V/pC] from the DE model.

        Parameters
        ----------
        wakelength : float
            Wakelength to extrapolate to.
        sigma : float, optional
            Sigma for the Gaussian. Default is self.sigmaz / c_light.
        use_minimization : bool, optional
            Whether to use minimization in the DE model.

        Returns
        -------
        s : ndarray
            Distance array [m].
        wake_potential : ndarray
            Extrapolated wake potential [V/pC].
        """
        if self.DE_model is None:
            raise AttributeError("Run get_DEmodel() first to obtain the DE model")

        if sigma is None:
            sigma = self.sigmaz / c_light

        # Get the extrapolated wake potential
        # TODO: add beta
        t = np.arange(
            self.s[0] / c_light,
            wakelength / c_light,
            (self.s[2] - self.s[1]) / c_light,
        )
        wake_potential = self.DE_model.get_wake_potential(
            t, sigma=sigma, use_minimization=use_minimization
        )

        s = t * c_light  # Convert time to distance [m]
        return s, -wake_potential * 1e-12  # in [V/pC] + CST convention

    def get_extrapolated_wake_function(self, wakelength, use_minimization=True):
        """
        Get the extrapolated wake function (Green function) from the DE model.

        Parameters
        ----------
        wakelength : float
            Wakelength to extrapolate to.
        use_minimization : bool, optional
            Whether to use minimization in the DE model.

        Returns
        -------
        t : ndarray
            Time array [s].
        wake_function : ndarray
            Extrapolated wake function.
        """
        if self.DE_model is None:
            raise AttributeError("Run get_DEmodel() first to obtain the DE model")

        t = np.arange(
            self.s[0] / c_light,
            wakelength / c_light,
            (self.s[2] - self.s[1]) / c_light,
        )
        wake_function = self.DE_model.get_wake(t, use_minimization=use_minimization)
        return t, wake_function

    def get_extrapolated_impedance(
        self, f=None, use_minimization=True, wakelength=None
    ):
        """
        Get the extrapolated impedance [Ohm] from the DE model.

        Parameters
        ----------
        f : ndarray, optional
            Frequency array.
        use_minimization : bool, optional
            Whether to use minimization in the DE model.
        wakelength : float, optional
            Wakelength for the DE model.

        Returns
        -------
        f : ndarray
            Frequency array.
        impedance : ndarray
            Extrapolated impedance [Ohm].
        """
        if self.DE_model is None:
            raise AttributeError("Run get_DEmodel() first to obtain the DE model")

        if f is None:
            f = self.DE_model.frequency_data

        impedance = self.DE_model.get_impedance(
            frequency_data=f,
            use_minimization=use_minimization,
            wake_length=wakelength,
        )
        return f, impedance

    @staticmethod
    def calc_impedance_from_wake(
        wake,
        s=None,
        t=None,
        fmax=None,
        samples=None,
        verbose=True,
        *,
        gamma=None,
        plane="longitudinal",
    ):
        """
        Calculate impedance from point-charge wake function using FFT.

        Parameters
        ----------
        wake : array_like or list
            Wake function or [t, wake] list.
        s : ndarray, optional
            Distance array [m].
        t : ndarray, optional
            Time array [s].
        fmax : float, optional
            Maximum frequency [Hz].
        samples : integer, optional
            Number of samples
        verbose : bool, optional
            If True, print information.
        gamma : float, optional
            Relativistic gamma (Lorentz factor). If not provided, relativistic
            beta = 1 will be used when converting ``s`` to ``t``.
        plane : {"longitudinal", "transverse"}, optional
            Selects the transform convention and impedance units.

        Returns
        -------
        f : ndarray
            Frequency array [Hz].
        Z : ndarray
            Longitudinal impedance array [Ohm] or transverse impedance array
            [Ohm/m].
        """

        # Parse inputs
        if isinstance(wake, list):
            t = np.asarray(wake[0])
            wake = np.asarray(wake[1])

        # Relativistic factor
        if gamma is None:
            return 1.0
        if gamma <= 1.0:
            raise ValueError("gamma must be > 1")
        return np.sqrt(1.0 - 1.0 / gamma**2)

    @staticmethod
    def _conversion_component(component, x, name):
        """Return a component sampled on x."""
        if component is None:
            return None
        if isinstance(component, list) and len(component) == 2:
            xc = np.asarray(component[0], dtype=float)
            yc = np.asarray(component[1])
            if len(xc) != len(yc):
                raise ValueError(f"{name} grid and data must have the same length")
            order = np.argsort(xc)
            xc, yc = xc[order], yc[order]
            if np.iscomplexobj(yc):
                return np.interp(x, xc, yc.real) + 1j * np.interp(x, xc, yc.imag)
            return np.interp(x, xc, yc)

        component = np.asarray(component)
        if component.shape != x.shape:
            raise ValueError(f"{name} must match the input data shape")
        return component

    @staticmethod
    def _causal_conversion_grid(t, values, fmax=None, samples=None):
        """Prepare a causal, uniform DCT/DST-I time grid."""
        t = np.asarray(t, dtype=float)
        values = np.asarray(values)
        if t.ndim != 1 or values.ndim != 1 or len(t) != len(values):
            raise ValueError("time and data must be one-dimensional arrays of equal length")
        if len(t) < 3:
            raise ValueError("at least three samples are required")
        if not np.all(np.isfinite(t)) or not np.all(np.isfinite(values)):
            raise ValueError("time and data must contain finite values")

        order = np.argsort(t)
        t, values = t[order], values[order]
        if np.any(np.diff(t) <= 0):
            raise ValueError("time data must be strictly increasing")
        if t[-1] <= 0:
            raise ValueError("the point-charge wake must include t >= 0")

        # DCT/DST-I acts on the causal half line. Interpolate the head if needed.
        tmax_source = t[-1]
        dt_source = np.mean(np.diff(t))
        source_nyquist = 1.0 / (2.0 * dt_source)

        if fmax is None:
            if samples is None:
                fmax = source_nyquist
                n = max(3, int(np.ceil(tmax_source / dt_source)) + 1)
                dt = dt_source
            else:
                n = int(samples)
                if n < 3:
                    raise ValueError("samples must be >= 3")
                dt = tmax_source / (n - 1)
                fmax = 1.0 / (2.0 * dt)
        else:
            fmax = float(fmax)
            if fmax <= 0:
                raise ValueError("fmax must be positive")
            dt = 1.0 / (2.0 * fmax)
            if samples is None:
                intervals = tmax_source / dt
                nearest = np.rint(intervals)
                if np.isclose(intervals, nearest, rtol=1e-12, atol=1e-12):
                    intervals = nearest
                n = max(3, int(np.ceil(intervals)) + 1)
            else:
                n = int(samples)
                if n < 3:
                    raise ValueError("samples must be >= 3")

        t_grid = np.arange(n, dtype=float) * dt

        if np.iscomplexobj(values):
            work = (
                np.interp(t_grid, t, values.real, right=0.0)
                + 1j * np.interp(t_grid, t, values.imag, right=0.0)
            )
        else:
            work = np.interp(t_grid, t, values, right=0.0)

        return t_grid, work, fmax, source_nyquist

    @staticmethod
    def _uniform_frequency_grid(f, values, tmax=None):
        """Prepare a non-negative, uniform DCT/DST-I frequency grid."""
        f = np.asarray(f, dtype=float)
        values = np.asarray(values)
        if f.ndim != 1 or values.ndim != 1 or len(f) != len(values):
            raise ValueError("frequency and impedance must be one-dimensional arrays of equal length")
        if len(f) < 3:
            raise ValueError("at least three frequency samples are required")
        if not np.all(np.isfinite(f)) or not np.all(np.isfinite(values)):
            raise ValueError("frequency and impedance must contain finite values")

        order = np.argsort(f)
        f, values = f[order], values[order]
        keep = f >= 0.0
        f, values = f[keep], values[keep]
        if len(f) < 3 or np.any(np.diff(f) <= 0):
            raise ValueError("non-negative frequency data must be strictly increasing")

        fmax = f[-1]
        if fmax <= 0:
            raise ValueError("maximum frequency must be positive")

        if tmax is None:
            n = len(f) if np.isclose(f[0], 0.0) else len(f) + 1
        else:
            if tmax <= 0:
                raise ValueError("tmax must be positive")
            # Make the intrinsic DCT-I time window at least as long as requested.
            intervals = 2.0 * fmax * tmax
            nearest = np.rint(intervals)
            if np.isclose(intervals, nearest, rtol=1e-12, atol=1e-12):
                intervals = nearest
            n = max(3, int(np.ceil(intervals)) + 1)

        f_grid = np.linspace(0.0, fmax, n)
        if np.iscomplexobj(values):
            work = np.interp(f_grid, f, values.real) + 1j * np.interp(f_grid, f, values.imag)
        else:
            work = np.interp(f_grid, f, values)

        return f_grid, work

    @staticmethod
    def _dct_impedance(wake, dt, plane, beam_loading=True):
        """DCT/DST-I wake -> impedance on the matched frequency grid."""
        wake = np.asarray(wake, dtype=float)
        work = wake.copy()
        if plane == "longitudinal" and beam_loading:
            # Stored longitudinal convention: W(0) = W(0+)/2.
            work[0] *= 2.0

        cosine = 0.5 * dt * dct(work, type=1)
        sine = np.zeros_like(cosine)
        sine[1:-1] = 0.5 * dt * dst(work[1:-1], type=1)

        if plane == "longitudinal":
            return cosine - 1j * sine
        if plane == "transverse":
            return sine + 1j * cosine
        raise ValueError("plane must be 'longitudinal' or 'transverse'")

    @staticmethod
    def _dct_wake(Z, df, plane, beam_loading=True):
        """DCT/DST-I impedance -> wake on the matched time grid."""
        real_Z = np.asarray(Z).real
        if plane == "longitudinal":
            wake = 2.0 * df * dct(real_Z, type=1)
            if beam_loading:
                wake[0] *= 0.5
            return wake
        if plane == "transverse":
            wake = np.zeros_like(real_Z)
            wake[1:-1] = 2.0 * df * dst(real_Z[1:-1], type=1)
            return wake
        raise ValueError("plane must be 'longitudinal' or 'transverse'")

    @staticmethod
    def calc_impedance_from_wake(
        wake,
        s=None,
        t=None,
        fmax=None,
        samples=None,
        verbose=True,
        *,
        gamma=None,
        plane="longitudinal",
        separate=False,
        main=None,
        residual=None,
        return_components=False,
        beam_loading=True,
    ):
        """Calculate point-charge impedance with DCT-I/DST-I.

        ``samples`` is the number of returned points from 0 to ``fmax``.
        ``gamma`` is used only when converting ``s`` to time.

        Set ``separate=True`` to transform ``main`` and ``residual`` separately.
        If ``residual`` is omitted it is calculated as ``wake - main``.
	This is useful for simulated data when a weak residual coexists
	with a much larger dominant component, since the two can otherwise have very
	different numerical scales.
        """

        if isinstance(wake, list):
            t = np.asarray(wake[0], dtype=float)
            wake = np.asarray(wake[1])
        else:
            wake = np.asarray(wake)

        beta = WakeSolver._conversion_beta(gamma)
        if s is not None:
            t = np.asarray(s, dtype=float) / (beta * c_light)
        elif t is None:
            raise AttributeError(
                'Provide time or distance data through parameter "t" [s] or "s" [m]'
            )
        else:
            fmax = 1 / dt

        # Obtain DFTs
        if samples is not None:
            Nf = 2 * samples
            Wfft = np.fft.fft(wake, n=Nf) * dt
        else:
            Nt = len(t)
            Nf = 4 * ((Nt + 1) // 2 - 1)
            Wfft = np.fft.fft(wake, n=Nf) * dt

        # Plane handling
        if plane.lower() == "longitudinal":
            pass
        elif plane.lower() == "transverse":
            Wfft = 1j * Wfft
        else:
            raise ValueError("plane must be 'longitudinal' or 'transverse'")

        if np.iscomplexobj(wake):
            if not np.allclose(wake.imag, 0.0):
                raise ValueError("wake must be real")
            wake = wake.real

        # Mask invalid frequencies
        mask = np.logical_and(ffft >= 0, ffft < fmax)
        Z = Wfft[mask]
        f = ffft[mask]

        if verbose:
            print(f"* Number of samples = {len(f_grid)}")
            print(f"* Maximum frequency = {f_grid[-1]} Hz")
            print(f"* Frequency resolution = {np.mean(np.diff(f_grid))} Hz")
            print(f"* Relativistic beta = {beta}")
            if fmax is not None and fmax_used > source_nyquist:
                print("[!] fmax exceeds the source Nyquist frequency; interpolation adds no new bandwidth")
            if separate:
                print("* Main/residual separation = enabled")

        if separate and return_components:
            return [f_grid, Z, Z_main, Z_residual]
        return [f_grid, Z]

    @staticmethod
    def calc_wake_from_impedance(
        impedance,
        f=None,
        tmax=None,
        samples=None,
        pad=0,
        verbose=True,
        *,
        gamma=None,
        plane="longitudinal",
    ):
        """Calculate point-charge wake with DCT-I/DST-I.

        Parameters
        ----------
        impedance : array_like or list
            Impedance or [f, Z] list.
        f : ndarray, optional
            Frequency array.
        tmax : float, optional
            Maximum time [s]. If provided, resample the impedance to the
            corresponding frequency resolution before transforming.
        samples : int, optional
            Number of returned time samples.
        pad : int, optional
            Retained for backward compatibility. Currently unused.
        verbose : bool, optional
            If True, print information.
        gamma : float, optional
            Relativistic gamma (Lorentz factor). The value is validated for
            consistency with :meth:`calc_impedance_from_wake`; it does not
            rescale the returned time axis.
        plane : {"longitudinal", "transverse"}, optional
            Selects the transform convention and wake units.

        Returns
        -------
        t : ndarray
            Time array [s].
        wake : ndarray
            Longitudinal wake [V/C] or transverse wake [V/C/m].
        """

        if isinstance(impedance, list) and len(impedance) == 2:
            f = np.asarray(impedance[0], dtype=float)
            Z = np.asarray(impedance[1])
        elif f is None:
            raise AttributeError('Provide frequency data through parameter "f"')
        else:
            f = np.asarray(f, dtype=float)
            Z = np.asarray(impedance)

        # gamma is retained for API consistency. The frequency/time transform
        # grid is independent of beta; beta is used only for s <-> t conversion.
        beta = WakeSolver._conversion_beta(gamma)
        f_grid, Z_grid = WakeSolver._uniform_frequency_grid(f, Z, tmax=tmax)

        if separate:
            if main is None:
                raise ValueError("main must be provided when separate=True")
            main_src = WakeSolver._conversion_component(main, f, "main")
            f_main, Z_main_grid = WakeSolver._uniform_frequency_grid(f, main_src, tmax=tmax)
            if len(f_main) != len(f_grid) or not np.allclose(f_main, f_grid):
                raise RuntimeError("main and total frequency grids are inconsistent")

            if residual is None:
                residual_src = Z - main_src
            else:
                residual_src = WakeSolver._conversion_component(residual, f, "residual")
            f_res, Z_residual_grid = WakeSolver._uniform_frequency_grid(
                f, residual_src, tmax=tmax
            )
            if len(f_res) != len(f_grid) or not np.allclose(f_res, f_grid):
                raise RuntimeError("residual and total frequency grids are inconsistent")

        pad = int(pad)
        if pad < 0:
            raise ValueError("pad must be >= 0")
        if pad:
            df0 = f_grid[1] - f_grid[0]
            f_grid = np.arange(len(f_grid) + pad, dtype=float) * df0

            # The old upper-frequency endpoint becomes an interior DCT/DST point
            # after padding. Halve it before zero-extension so its trapezoidal
            # quadrature weight is preserved on the enlarged grid.
            Z_grid = Z_grid.copy()
            Z_grid[-1] *= 0.5
            Z_grid = np.pad(Z_grid, (0, pad), mode="constant")
            if separate:
                Z_main_grid = Z_main_grid.copy()
                Z_residual_grid = Z_residual_grid.copy()
                Z_main_grid[-1] *= 0.5
                Z_residual_grid[-1] *= 0.5
                Z_main_grid = np.pad(Z_main_grid, (0, pad), mode="constant")
                Z_residual_grid = np.pad(Z_residual_grid, (0, pad), mode="constant")

        df = f_grid[1] - f_grid[0]
        fmax_used = f_grid[-1]
        n = len(f_grid)
        t_intrinsic = np.arange(n, dtype=float) / (2.0 * (n - 1) * df)

        if separate:
            wake_main = WakeSolver._dct_wake(
                Z_main_grid, df, plane.lower(), beam_loading=beam_loading
            )
            wake_residual = WakeSolver._dct_wake(
                Z_residual_grid, df, plane.lower(), beam_loading=beam_loading
            )
            wake_intrinsic = wake_main + wake_residual
        else:
            wake_intrinsic = WakeSolver._dct_wake(
                Z_grid, df, plane.lower(), beam_loading=beam_loading
            )

        if tmax is not None:
            resampled_f = np.arange(f.min(), f.max(), 1 / (2 * tmax))
            Z = np.interp(resampled_f, f, Z)
            f = resampled_f

        # Frequency grid
        df = np.mean(np.diff(f))

        # Time grid
        if samples is None:
            transform_length = len(f)
        else:
            transform_length = 2 * (samples - 1)
        Nt = transform_length // 2 + 1
        dt = 1.0 / (transform_length * df)
        t = np.arange(Nt) * dt

        # Plane handling
        if plane.lower() == "longitudinal":
            # Since the wake function is real, the longitudinal impedance satisfies
            # Hermitian symmetry, Z*(f) = Z(-f).
            # As a consequence, the inverse Fourier transform can be reduced
            # to a cosine transform involving only the real part of the impedance.
            # This Hermitian (cosine) reduction introduces an additional factor of four
            # compared to the full complex IFFT.
            # See Eqs. (2.72) and (2.92) in A. W. Chao,
            # "Physics of Collective Beam Instabilities in High Energy Accelerators".
            wake = (
                np.real(ihfft(Z.real, n=transform_length, norm="forward"))
                * 4
                * df
            )
        elif plane.lower() == "transverse":
            # Z*(f) = -Z(-f)
            # sine transform
            wake = (
                np.imag(ihfft(Z.real, n=transform_length, norm="forward"))
                * 4
                * df
            )
        else:
            t_out = t_intrinsic
            wake = wake_intrinsic
            if separate:
                wake_main_out = wake_main
                wake_residual_out = wake_residual

        if verbose:
            print(f"* Number of samples = {len(t_out)}")
            print(f"* Maximum time = {t_out[-1]} s")
            print(f"* Time resolution = {np.mean(np.diff(t_out))} s")
            print(f"* Transform bandwidth = {fmax_used} Hz")
            print(f"* Relativistic beta = {beta}")
            if separate:
                print("* Main/residual separation = enabled")

        if separate and return_components:
            return [t_out, wake, wake_main_out, wake_residual_out]
        return [t_out, wake]

    def read_Ez(self, filename=None, return_value=False):
        """
        Read the Ez.h5 file containing the Ez field information.

        For wakesolve output, z contains the physical Ez edge midpoints and dz
        contains their lengths. These restore zf and dz; the integration recovers
        the domain boundaries from the end midpoints and their half-lengths.
        An explicitly supplied full-domain z axis overrides these boundaries.

        Parameters
        ----------
        filename : str, optional
            Path to the Ez.h5 file. If None, uses self.Ez_file.
        return_value : bool, optional
            If True, return the h5py.File object.

        Returns
        -------
        hf : h5py.File, optional
            Returned if return_value is True.
        """

        if filename is None:
            filename = self.Ez_file

        hf = h5py.File(filename, "r")
        self.log(f"Reading h5 file {filename}")
        self.log(
            "Size of the h5 file: "
            + str(round((os.path.getsize(filename) / 10**9), 2))
            + " Gb"
        )

        # Set attributes
        self.Ez_hf = hf
        self.Ez_file = filename
        if "x" in hf.keys():
            self.xf = hf["x"][()]
        if "y" in hf.keys():
            self.yf = hf["y"][()]
        if "z" in hf.keys():
            self.zf = hf["z"][()]
        if "dx" in hf.keys():
            self.dx = hf["dx"][()]
        if "dy" in hf.keys():
            self.dy = hf["dy"][()]
        if "dz" in hf.keys():
            self.dz = hf["dz"][()]
        if "t" in hf.keys():
            self.t = np.asarray(hf["t"][()], dtype=np.float64)

        if return_value:
            return hf

    def read_txt(self, txt, skiprows=2, delimiter=None, usecols=None):
        """
        Read variables from ASCII .txt files and return data in a dictionary.

        Parameters
        ----------
        txt : str
            Path to the .txt file.
        skiprows : int, optional
            Number of rows to skip. Default is 2.
        delimiter : str, optional
            Delimiter for columns.
        usecols : list, optional
            Columns to read.

        Returns
        -------
        d : dict
            Dictionary with keys as header names or integer indices.
        """

        try:
            load = np.loadtxt(
                txt, skiprows=skiprows, delimiter=delimiter, usecols=usecols
            )
        except Exception:
            self.log(f"[!] Using dtype=np.complex128 to read {txt}", level=2)
            load = np.loadtxt(
                txt,
                skiprows=skiprows,
                delimiter=delimiter,
                usecols=usecols,
                dtype=np.complex128,
            )

        try:  # keys == header names
            with open(txt) as f:
                header = f.readline()

            header = header.replace(" ", "")
            header = header.replace("#", "")
            header = header.replace("\n", "")
            header = header.split("]")

            d = {}
            for i in range(len(load[0, :])):
                d[header[i] + "]"] = load[:, i]

        except Exception:  # keys == int 0, 1, ...
            self.log("[!] Using integer keys since no header was found", level=2)
            d = {}
            for i in range(len(load[0, :])):
                d[i] = load[:, i]

        return d

    def save_txt(
        self, f_name, x_data=None, y_data=None, x_name="X [-]", y_name="Y [-]"
    ):
        """
        Save x and y data to a text file in a two-column format.

        Parameters
        ----------
        f_name : str
            Name of the output file (without the `.txt` extension).
        x_data : ndarray, optional
            Array containing x-axis data.
        y_data : ndarray, optional
            Array containing y-axis data.
        x_name : str, optional
            Label for the x-axis column in the output file.
        y_name : str, optional
            Label for the y-axis column in the output file.

        Notes
        -----
        - The data is saved in a two-column format where `x_data` and `y_data`
          are combined column-wise.
        - If `x_data` or `y_data` is missing, the function prints a warning and does not save a file.

        Examples
        --------
        Save two NumPy arrays to `data.txt`:

        >>> x = np.linspace(0, 10, 5)
        >>> y = np.sin(x)
        >>> save_txt("data", x, y, x_name="Time [s]", y_name="Amplitude")

        The saved file will look like::

            Time [s]               Amplitude
            --------------------------------
            0.00                   0.00
            2.50                   0.59
            5.00                   -0.99
            7.50                   0.94
            10.00                  -0.54
        """
        if f_name.endswith(".txt"):
            f_name = f_name[:-4]

        if x_data is not None and y_data is not None:
            np.savetxt(
                f_name + ".txt",
                np.c_[x_data, y_data],
                header="   " + x_name + " " * 20 + y_name + "\n" + "-" * 48,
            )
        else:
            self.log("[!] txt not saved, please provide x_data and y_data")

    def load_results(self, folder=None):
        """
        Load all txt results from a given folder.

        Parameters
        ----------
        folder : str, optional
            Folder path containing result txt files. If None, uses self.folder.

        Notes
        -----
        The txt files are generated when the attribute `save = True` is used.
        """
        if folder is None and self.folder is None:
            raise Exception("[!] Please provide a folder path")
        elif folder is None:
            folder = self.folder

        if not folder.endswith("/"):
            folder = folder + "/"

        _, self.lambdas = self.read_txt(folder + "lambda.txt").values()
        _, self.WPx = self.read_txt(folder + "WPx.txt").values()
        _, self.WPy = self.read_txt(folder + "WPy.txt").values()
        self.s, self.WP = self.read_txt(folder + "WP.txt").values()

        _, self.lambdaf = self.read_txt(folder + "spectrum.txt").values()
        _, self.Zx = self.read_txt(folder + "Zx.txt").values()
        _, self.Zy = self.read_txt(folder + "Zy.txt").values()
        self.f, self.Z = self.read_txt(folder + "Z.txt").values()

        self.f = np.abs(self.f)
        self.wakelength = self.s[-1]
        self.folder = folder
        self.Ez_file = folder + "Ez.h5"

    def copy(self):
        """
        Return a shallow copy of the WakeSolver object.

        Returns
        -------
        obj : WakeSolver
            Shallow copy of the WakeSolver.
        """
        obj = type(self).__new__(self.__class__)
        obj.__dict__.update(self.__dict__)
        return obj

    def log(self, txt, level=1):
        """
        Print a log message if verbose is enabled.

        Parameters
        ----------
        txt : str
            Message to print.
        level : int, optional
            Verbosity level (1 for main messages, 2 for debug). Default is 1
        """
        if level <= self.verbose:
            print(txt) if level == 1 else print("\x1b[2;37m" + txt + "\x1b[0m")

    def read_cst_3d(self, path=None, folder="3d", filename="Ez.h5", units=1e-3):
        """
        Read CST 3D exports folder and store the Ez field information into a matrix
        Ez(x,y,z) for every timestep into a single `.h5` file compatible with wakis.

        Parameters
        ----------
        path : str, optional
            Path to the field data. Default is None.
        folder : str, optional
            Folder containing the CST field data .txt files. Default is '3d'.
        filename : str, optional
            Name of the h5 file that will be generated. Default is 'Ez.h5'.
        units : float, optional
            Unit conversion factor for coordinates. Default is 1e-3.
        """

        self.log("Reading 3d CST field exports")
        self.log("-" * 24)

        if path is None:
            path = folder + "/"

        # Rename files with E-02, E-03
        for file in glob.glob(path + "*E-02.txt"):
            file = file.split(path)
            title = file[1].split("_")
            num = title[1].split("E")
            num[0] = float(num[0]) / 100

            ntitle = title[0] + "_" + str(num[0]) + ".txt"
            shutil.copy(path + file[1], path + file[1] + ".old")
            os.rename(path + file[1], path + ntitle)

        for file in glob.glob(path + "*E-03.txt"):
            file = file.split(path)
            title = file[1].split("_")
            num = title[1].split("E")
            num[0] = float(num[0]) / 1000

            ntitle = title[0] + "_" + str(num[0]) + ".txt"
            shutil.copy(path + file[1], path + file[1] + ".old")
            os.rename(path + file[1], path + ntitle)

        for file in glob.glob(path + "*_0.txt"):
            file = file.split(path)
            title = file[1].split("_")
            num = title[1].split(".")
            num[0] = float(num[0])

            ntitle = title[0] + "_" + str(num[0]) + ".txt"
            shutil.copy(path + file[1], path + file[1] + ".old")
            os.rename(path + file[1], path + ntitle)

        # sort
        try:

            def sorter(item):
                num = item.split(path)[1].split("_")[1].split(".txt")[0]
                return float(num)

            fnames = sorted(glob.glob(path + "*.txt"), key=sorter)
        except Exception:
            print("[!] Using default sorting for the files")
            fnames = sorted(glob.glob(path + "*.txt"))

        # Get the number of longitudinal and transverse cells used for Ez
        i = 0
        with open(fnames[0]) as f:
            lines = f.readlines()
            n_rows = len(lines) - 3  # n of rows minus the header
            x1 = lines[3].split()[0]

            while True:
                i += 1
                x2 = lines[i + 3].split()[0]
                if x1 == x2:
                    break

        n_transverse_cells = i
        n_longitudinal_cells = int(n_rows / (n_transverse_cells**2))

        # Create h5 file
        if os.path.exists(path + filename):
            os.remove(path + filename)

        hf = h5py.File(path + filename, "w")

        # Initialize variables
        Ez = np.zeros((n_transverse_cells, n_transverse_cells, n_longitudinal_cells))
        x = np.zeros((n_transverse_cells))
        y = np.zeros((n_transverse_cells))
        z = np.zeros((n_longitudinal_cells))
        t = []

        nsteps, i, j, k = 0, 0, 0, 0
        skip = -4  # number of rows to skip
        rows = skip

        # Start scan
        self.log(f"Scanning files in {path}:")
        for file in tqdm(fnames):
            # self.log.debug('Scanning file '+ file + '...')
            title = file.split(path)
            title2 = title[1].split("_")

            try:
                num = title2[1].split(".txt")
                t.append(float(num[0]) * 1e-9)
            except Exception:
                print("[!] timestep not found, using step number instead")
                t.append(nsteps)

            with open(file) as f:
                for line in f:
                    rows += 1
                    columns = line.split()

                    if rows >= 0 and len(columns) > 1:
                        k = int(rows / n_transverse_cells**2)
                        j = int(rows / n_transverse_cells - n_transverse_cells * k)
                        i = int(
                            rows - j * n_transverse_cells - k * n_transverse_cells**2
                        )

                        if k >= n_longitudinal_cells:
                            k = int(n_longitudinal_cells - 1)

                        Ez[i, j, k] = float(columns[5])

                        x[i] = float(columns[0]) * units
                        y[j] = float(columns[1]) * units
                        z[k] = float(columns[2]) * units

            if nsteps == 0:
                prefix = "0" * 5
                hf.create_dataset("Ez_" + prefix + str(nsteps), data=Ez)
            else:
                prefix = "0" * (5 - int(np.log10(nsteps)))
                hf.create_dataset("Ez_" + prefix + str(nsteps), data=Ez)

            i, j, k = 0, 0, 0
            rows = skip
            nsteps += 1

            # close file
            f.close()

        hf["x"] = x
        hf["y"] = y
        hf["z"] = z
        hf["t"] = t

        hf.close()

        # set field info
        self.log(
            "Ez field is stored in a matrix with shape "
            + str(Ez.shape)
            + " in "
            + str(int(nsteps))
            + " datasets"
        )
        self.log(
            f"Finished scanning files - hdf5 file {filename} succesfully generated"
        )

        # Update self
        self.xf = x
        self.yf = y
        self.zf = z
        self.t = np.array(t)

    def assign_logs(self):
        """
        Assign the parameters of the wake to the logger.
        """
        self.logger.wakeSolver["ti"] = self.ti
        self.logger.wakeSolver["q"] = self.q
        self.logger.wakeSolver["sigmaz"] = self.sigmaz
        self.logger.wakeSolver["beta"] = self.beta
        self.logger.wakeSolver["xsource"] = self.xsource
        self.logger.wakeSolver["ysource"] = self.ysource
        self.logger.wakeSolver["xtest"] = self.xtest
        self.logger.wakeSolver["ytest"] = self.ytest
        self.logger.wakeSolver["chargedist"] = self.chargedist
        self.logger.wakeSolver["skip_cells"] = self.skip_cells
        self.logger.wakeSolver["results_folder"] = self.folder
