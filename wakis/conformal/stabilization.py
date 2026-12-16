# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Small cut-cell treatment and time step of the conformal geometry.

Faces cut by a PEC wall with a small area fraction lower the stable
time step. The area floor (``GridFIT3D(conformal_options={"stabilization":
"area_floor"})``) raises their fraction to a minimum value, a constant-floor
form of the area limitation of Benkler et al. (2006), and removes nearly
covered conductor-cut edges that would otherwise form spurious
low-frequency modes. ``timestep_factor`` gives the solver's conservative
time step, ``stable_timestep`` the exact limit as a diagnostic.
"""

import numpy as np
from scipy.constants import c as c_light
from scipy.sparse import diags


def stabilization_settings(method, fraction, min_edge_fraction):
    """
    Validate the small-cut-cell treatment of ``GridFIT3D``.

    Parameters
    ----------
    method : {None, "area_floor"}
        ``conformal_options["stabilization"]``.
    fraction : float or None
        Area floor, 0 < value <= 1; None gives 0.1.
    min_edge_fraction : float or None
        Conductor-cut edges with a smaller active fraction are eliminated,
        0 <= value < 0.5; None gives the area floor (at most 0.49).

    Returns
    -------
    method, area_floor, min_edge_fraction
        ``method`` as "none" or "area_floor"; the two values are 0 without
        the area floor.
    """
    method = "none" if method is None else str(method).lower()
    if method not in ("none", "area_floor"):
        raise ValueError(
            "conformal_options['stabilization'] must be None or 'area_floor'."
        )
    if method == "none":
        return method, 0.0, 0.0

    fraction = 0.1 if fraction is None else float(fraction)
    min_edge_fraction = (
        min(fraction, 0.49) if min_edge_fraction is None else float(min_edge_fraction)
    )
    if not (0.0 < fraction <= 1.0):
        raise ValueError("conformal_options['area_floor'] must satisfy 0 < value <= 1.")
    if not (0.0 <= min_edge_fraction < 0.5):
        raise ValueError("conformal_min_edge_fraction must satisfy 0 <= value < 0.5.")
    return method, fraction, min_edge_fraction


def area_floor(face_fraction, floor):
    """
    Raise the area fractions of conductor-cut faces to ``floor``.

    Parameters
    ----------
    face_fraction : ndarray
        Area fractions of the conductor-cut faces in the normal material.
    floor : float
        Minimum area fraction, 0 for none.

    Returns
    -------
    fraction : ndarray
        The raised area fractions.
    floored : ndarray of bool
        Faces raised to the floor.
    """
    floored = face_fraction < floor
    return np.where(floored, floor, face_fraction), floored


def select_small_edges(edge, edge_fraction, min_edge_fraction):
    """
    Conductor-cut edges whose fraction in the normal material is below
    ``min_edge_fraction`` (flat indices), for ``eliminate_small_edges``.
    """
    return edge[edge_fraction < min_edge_fraction]


def eliminate_small_edges(ieps, small_edges):
    """
    Area-floor treatment: remove nearly covered conductor-cut edges.

    Primal edges cut by a PEC wall whose active fraction is below the
    minimum edge fraction are treated as inside the conductor (ieps = 0).
    With raised face areas, such edges would otherwise couple only weakly
    to the field and form spurious low-frequency modes. Modifies ``ieps``
    in place and returns the flat indices of the eliminated edges.
    """
    edge = small_edges[ieps.array[small_edges] != 0.0]
    ieps.array[edge] = 0.0
    return edge


def timestep_factor(face_fraction, comm=None):
    """
    Stable fraction sqrt(a_min) of the CFL time step for PEC cut cells.

    The cuts scale the primal metrics only, L -> l L with l <= 1 and
    A -> a A with a >= a_min, while the dual metrics keep their grid values.
    The largest eigenvalue of the curl-curl operator then grows at most by
    1 / a_min, so sqrt(a_min) times a stable time step of the uncut grid
    is stable. With the area floor, a_min is at least the floor.

    Parameters
    ----------
    face_fraction : ndarray
        Area fractions of the conductor-cut faces in the normal material,
        after the area floor; empty without PEC cuts.
    comm : mpi4py communicator, optional
        Takes a_min over all ranks, so that they share one time step.

    Returns
    -------
    float
        sqrt(a_min), 1 without cut faces.
    """
    a_min = float(np.min(face_fraction, initial=1.0))
    if comm is not None:
        a_min = min(comm.allgather(a_min))
    return float(np.sqrt(a_min))


def stable_timestep(solver, n_report=10, tol=1e-6, verbose=True):
    """
    Compute the exact maximal stable time step of the leapfrog update.

    A diagnostic of how conservative the default time step
    (``timestep_factor``) is; a larger stable step can be passed to
    ``SolverTD(dt=...)``. The explicit FIT update

        H^{n+1/2} = H^{n-1/2} - dt * iDa iDmu C Ds e^n
        e^{n+1}   = e^n + dt * iDeps itDa C^T tDs H^{n+1/2}

    is stable if dt < 2 / omega_max, where omega_max^2 is the largest
    eigenvalue of Meps^-1 C^T Mnu C with the diagonal matrices

        Meps^-1 = Ds iDeps itDa,     Mnu = tDs iDmu iDa.

    The eigenvalue is computed from the symmetric form
    S = Meps^-1/2 C^T Mnu C Meps^-1/2, using the operators of the
    solver (including boundary conditions, conformal metrics and
    materials). Losses (sigma) and CPML terms are not included.

    Parameters
    ----------
    solver : SolverTD
        Serial solver before time stepping.
    n_report : int, optional
        Number of electric and magnetic DOFs reported in which the
        limiting (fastest) mode is concentrated.
    tol : float, optional
        Relative tolerance of the eigenvalue solver.
    verbose : bool, optional
        Print a short summary.

    Returns
    -------
    dict
        ``dt_max``, ``omega_max``, ``dt`` (solver time step),
        ``dt_ratio`` (dt / dt_max, must be < 1), ``dt_cfl`` (standard
        CFL limit of the uncut grid), ``stable`` and the lists
        ``top_E`` / ``top_H`` with (component, (i, j, k), energy share).

    Raises
    ------
    NotImplementedError
        With MPI: each rank holds only its slab of the operators. The
        limit is a property of the mesh, not of the domain decomposition,
        so compute it with a serial solver on the same grid.
    RuntimeError
        After time stepping, which releases the operators to save memory.
    """
    from scipy.sparse.linalg import eigsh

    if solver.use_mpi:
        raise NotImplementedError(
            "stable_timestep needs the operators of the whole domain; "
            "compute it with a serial solver (use_mpi=False) on the same grid."
        )
    if not hasattr(solver, "C"):
        raise RuntimeError(
            "stable_timestep must be called before time stepping: the "
            "operators are released after the first step to save memory."
        )

    def _diag(matrix):
        values = matrix.diagonal()
        if hasattr(values, "get"):  # cupy array
            values = values.get()
        return np.asarray(values, dtype=float)

    inv_meps = _diag(solver.Ds) * _diag(solver.iDeps) * _diag(solver.itDa)
    m_nu = _diag(solver.tDs) * _diag(solver.iDmu) * _diag(solver.iDa)

    if np.any(~np.isfinite(inv_meps)) or np.any(~np.isfinite(m_nu)):
        raise RuntimeError("Non-finite metric/material entries.")

    C = solver.C.tocsr().astype(float)
    sqrt_inv_meps = np.sqrt(np.clip(inv_meps, 0.0, None))

    D = diags(sqrt_inv_meps)
    S = (D @ C.transpose() @ diags(m_nu) @ C @ D).tocsr()

    eigenvalues, vectors = eigsh(S, k=1, which="LA", tol=tol)
    lambda_max = float(eigenvalues[0])
    u = vectors[:, 0]

    omega_max = np.sqrt(lambda_max)
    dt_max = 2.0 / omega_max

    grid = solver.grid
    dt_cfl = 1.0 / (
        c_light
        * np.sqrt(
            1 / np.min(grid.dx) ** 2
            + 1 / np.min(grid.dy) ** 2
            + 1 / np.min(grid.dz) ** 2
        )
    )

    # Energy shares of the limiting mode on electric and magnetic DOFs.
    share_E = u**2
    h = np.sqrt(m_nu) * (C @ (sqrt_inv_meps * u))
    share_H = h**2 / max(lambda_max, np.finfo(float).tiny)

    def _locate(flat):
        component, rest = divmod(int(flat), solver.N)
        i = rest % solver.Nx
        j = (rest // solver.Nx) % solver.Ny
        k = rest // (solver.Nx * solver.Ny)
        return "xyz"[component], (i, j, k)

    def _top(shares):
        order = np.argsort(shares)[::-1][:n_report]
        return [(*_locate(r), float(shares[r])) for r in order]

    dt = float(solver.dt)

    result = {
        "dt_max": dt_max,
        "omega_max": omega_max,
        "dt": dt,
        "dt_ratio": dt / dt_max,
        "dt_cfl": dt_cfl,
        "stable": dt < dt_max,
        "top_E": _top(share_E),
        "top_H": _top(share_H),
    }

    if verbose:
        print(
            f"Stable time step: dt_max = {dt_max:.4e} s "
            f"({dt_max / dt_cfl:.3f} x uncut CFL limit), "
            f"solver dt = {dt:.4e} s, dt/dt_max = {dt / dt_max:.3f} "
            f"-> {'stable' if dt < dt_max else 'UNSTABLE'}"
        )

    return result
