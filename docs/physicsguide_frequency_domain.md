# 🔁 Frequency domain: physics

This page extends the [Physics guide](physicsguide.md) with the
frequency-domain solver `SolverFrequencyDomain`. How to use it is
described in the [frequency-domain user's guide](usersguide_frequency_domain.md).

The time-domain solver advances the Maxwell Grid Equations (2a)–(2b) of the
[Physics guide](physicsguide.md) (section *Maxwell Grid Equations*) step by
step. The frequency-domain solver solves the same discrete equations for a
time-harmonic excitation, one linear system per frequency. It uses the curl
matrix, the metric and the material matrices assembled by `Solver`, the
base shared with the time-domain solver `SolverTD`, so
it works with any geometry mode of the grid: a different geometry mode only
changes the values of these matrices.

**System of equations.** With the phasor convention $e^{+j\omega t}$, the time
derivative becomes $j\omega$. Eliminating the magnetic grid voltages from
(2a)–(2b) gives, for the electric grid voltages $\mathbf{e} = \mathbf{D}_s\mathbf{E}$
and the electric currents $\mathbf{j}$ through the dual faces,

$$
\mathbf{A}(\omega)\,\mathbf{e} = -\mathbf{j},
\qquad
\mathbf{A}(\omega) = \mathbf{M}_\sigma + j\omega\,\mathbf{M}_\varepsilon
+ \frac{1}{j\omega}\,\mathbf{C}^T\mathbf{M}_\nu\mathbf{C},
$$

with the diagonal matrices

$$
\mathbf{M}_\nu = \widetilde{\mathbf{D}}_s\mathbf{M}_\mu^{-1}\mathbf{D}_A^{-1},
\qquad
\mathbf{M}_\varepsilon = \widetilde{\mathbf{D}}_A\mathbf{M}_\varepsilon\mathbf{D}_s^{-1},
\qquad
\mathbf{M}_\sigma = \widetilde{\mathbf{D}}_A\mathbf{M}_\sigma\mathbf{D}_s^{-1}
$$

(in the code `Mnu`, `Meps`, `Msigma`, and the curl–curl matrix `tCMnuC` $=\mathbf{C}^T\mathbf{M}_\nu\mathbf{C}$). The symmetric stencil makes the dual curl the transpose of $\mathbf{C}$, so $\mathbf{A}$ is complex symmetric, $\mathbf{A}^T = \mathbf{A}$. Conductive materials enter through $\mathbf{M}_\sigma$ without any time-step condition. The Finite Integration Technique, including its frequency-domain form, goes back to T. Weiland, "A discretization method for the solution of Maxwell's equations for six-component fields", *Archiv für Elektronik und Übertragungstechnik (AEÜ)* 31, 116–120 (1977), and is summarized in [Clemens and Weiland (2001)](https://doi.org/10.2528/PIER00080103).

**Reduced unknowns.** Only the electric DOFs are reduced; the magnetic DOFs stay in the full space, where PMC walls are zero rows of $\mathbf{C}$. An electric DOF is removed if

- it lies in a perfect conductor ($\varepsilon^{-1} = 0$),
- it lies on a PEC wall or is the high-side copy of a periodic boundary. `Solver` imposes both on the curl, so their columns of $\mathbf{C}$ are zero,
- it is a zero-length ghost edge of the symmetric stencil ($L = 0$).

**Beam and impedance.** A beam with velocity $v = \beta c$ and current $I$ along $+z$ is the current $j_z = I\,e^{-jkz}$, $k = \omega/v$, on the $E_z$ edges of the grid line nearest to $(x_\text{source}, y_\text{source})$, at the edge midpoints, as for the time-domain beam source. The longitudinal impedance is the voltage seen by a test particle on the $E_z$ line nearest to $(x_\text{test}, y_\text{test})$:

$$
Z_\parallel(\omega) = -\frac{1}{I}\sum_{k} e_{z,k}\, e^{+jkz_k},
$$

summed over all physical $E_z$ edges. This has the sign convention of the time-domain impedance (section *From Wake to Impedance* of the [Physics guide](physicsguide.md)); notebook `005_Frequency-domain-solver.ipynb` compares both. The beam line must not cross a perfect conductor.

The transverse impedance follows from the Panofsky–Wenzel theorem [Panofsky and Wenzel (1956)](https://doi.org/10.1063/1.1715427), as in time domain (`WakeSolver.calc_trans_WP`). There, $\mathbf W_\perp(s) = -\nabla_\perp\int_{-\infty}^{s} W_\parallel\,ds'$ and $Z_\perp = j\,\widetilde W_\perp/(v\widetilde\lambda)$, $Z_\parallel = -\widetilde W_\parallel/(v\widetilde\lambda)$; the integral over $s$ is a division by $jk$ in the frequency domain, so

$$
Z_{x,y}(\omega) = \frac{v}{\omega}\,\frac{\partial Z_\parallel}{\partial x_\text{test},\,\partial y_\text{test}},
$$

with the derivative taken by the same 3-point weights as in time domain, over $Z_\parallel$ on the $E_z$ lines next to the test position. These come from the same solve, so the transverse impedance needs no extra solves. As in time domain, $Z_{x,y}$ [Ω] are not divided by the beam offset.

**Eigenmodes.** Without losses, the source-free system is the generalized eigenvalue problem

$$
\mathbf{C}^T\mathbf{M}_\nu\mathbf{C}\;\mathbf{e}_n = \omega_n^2\,\mathbf{M}_\varepsilon\,\mathbf{e}_n,
$$

solved by shift-invert Lanczos iteration about a target frequency. The curl–curl operator has a large nullspace of discrete gradient fields (static fields, $\omega_n = 0$), which can appear among the results near a small target and are not resonant modes. Expanding the beam-driven solution in these modes gives the modal impedance

$$
Z_n(\omega) = \frac{j\omega\, T_n S_n}{C_n\,(\omega_n^2 - \omega^2)},
\qquad
S_n = \sum_k e^*_{n,z,k}\, e^{-jkz_k},\quad
T_n = \sum_k e_{n,z,k}\, e^{+jkz_k},\quad
C_n = \mathbf{e}_n^H\mathbf{M}_\varepsilon\mathbf{e}_n,
$$

with $S_n$ on the source line and $T_n$ on the test line; it is independent of the eigenvector normalization. Near a resonance, the impedance of the direct solve approaches the modal term of that mode. The transverse impedance of the modes follows from $T_n$ on the neighbouring $E_z$ lines, as for the direct solve.

**Linear solver and memory.** Each frequency needs one factorization of the sparse matrix $\mathbf{A}(\omega)$. Unlike time stepping, whose memory grows linearly with the number of cells, a sparse direct factorization of a 3D problem with $N$ unknowns needs memory growing as $N^{4/3}$ with a nested-dissection ordering: separators of $N^{2/3}$ unknowns leave dense blocks of $N^{4/3}$ entries. Nested dissection was introduced for 2D grids by [George (1973)](https://doi.org/10.1137/0710032); the $N^{4/3}$ bound in 3D follows from [Lipton, Rose and Tarjan (1979)](https://doi.org/10.1137/0716027). Wakis estimates the size of the factors as about $1\,\text{kB}\cdot N^{4/3}$ (`memory_estimate`, calibrated on cavities up to $7\times10^4$ unknowns), e.g. 4.6 GB for $10^5$ and 100 GB for $10^6$ unknowns. It is accurate to about a factor of two: on the cavity of notebook `005` ($3.3\times10^4$ unknowns, estimate 1.06 GB), PARDISO needed 0.65 GB at its peak; SciPy's SuperLU stored 0.95 GB of factors but needed about 1.8 GB at its peak, and its ordering is not a nested dissection, so its memory grows faster with $N$. By default, SciPy's SuperLU [Li (2005)](https://doi.org/10.1145/1089014.1089017) is used. If the package `pypardiso` is installed, Intel MKL PARDISO [Schenk and Gärtner (2004)](https://doi.org/10.1016/j.future.2003.07.011), a multithreaded solver with nested-dissection ordering, is used instead; on a 27 000-unknown cavity it was more than ten times faster. Since `pypardiso` takes real matrices, the complex system is solved in its equivalent real form of twice the size.

**Numerical longitudinal space charge.** On the FIT grid, a free wave propagates with the discrete wavenumber $(2/\Delta z)\sin(k_z\Delta z/2)$, which is smaller than $k_z$, so grid waves are slower than $c$. A beam at exactly $v = c$ is therefore not synchronous with the fields it drives, and its field acquires a small $E_z$. In a uniform pipe this gives a purely reactive, inductive impedance per unit length, proportional to $k^3\Delta z^2$, like a space-charge impedance with a negative effective $1/\gamma^2 \approx -(k\Delta z)^2/12$ (about $+57\;\Omega/\text{m}$ at 3 GHz in a $2\times2$ cm pipe with $\Delta z = 3.75$ mm). It is contained in the impedance of every $v = c$ sweep and decreases as $\Delta z^2$; the time-domain scheme is expected to show an analogous error, modified by the time step (not quantified here).

**Limits.**
- Boundary conditions: PEC, PMC and periodic. Absorbing boundaries (ABC, PML, CPML) are not supported yet, so open structures are closed by these walls.
- The eigenmode solver is lossless ($\mathbf{M}_\sigma = 0$).
- Setups with two single-cell axes (1D) are rejected: there $E_z$ has no curl coupling at all.
- The direct solver limits the problem size (see the memory estimate); an iterative solver for the curl–curl system would need a dedicated preconditioner.
