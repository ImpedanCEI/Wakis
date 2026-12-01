# 📚 Physics guide

This section provides the theoretical foundations behind Wakis, offering a clear and concise explanation of the physics principles and numerical methods that power the simulation engine.

We begin by revisiting Maxwell’s equations in their integral form and explaining how they are discretized using the Finite Integration Technique (FIT) on a structured Cartesian grid. The formulation naturally leads to Maxwell Grid Equations (MGEs), which are solved in time using a leapfrog scheme. The fields and material properties are represented on a Yee-type staggered lattice, and anisotropic or spatially varying materials are handled via sparse metric tensors.

Boundary conditions (PEC, PMC, periodic, Mur ABC, PML, and CPML) are discussed along with the treatment of sources and initial conditions. We also describe geometry import and staggered material sampling for embedded CAD models.

Finally, we cover the implementation aspects, including GPU acceleration with CuPy and parallelization with mpi4py, enabling high-resolution 3D simulations across multiple devices.

```{contents}
:depth: 3
```

## 1. Introduction

### 🎯 Motivation

In modern accelerators, precise knowledge of beam-coupling impedance and wakefields is essential to ensure beam quality, mitigate heating, and optimize component design. Analytical methods, while powerful, often fall short for realistic 3D geometries — this is where full electromagnetic solvers like Wakis become indispensable.

### 📖 Background

The evaluation of **beam-coupling impedance** and **wakefields** is fundamental to the design and operation of particle accelerators. As charged particle bunches traverse beamline components, they interact with material boundaries and geometric discontinuities, generating electromagnetic fields collectively known as **wakefields**.

These wakefields can:
- Degrade beam quality and cause **coherent instabilities**
- Induce **energy spread** and **emittance growth**
- Lead to **beam-induced heating** and **power loss** in accelerator components

In the **frequency domain**, the response of a structure to the passing beam is quantified by its **beam-coupling impedance** — a complex-valued function that encapsulates how each device stores and dissipates electromagnetic energy. The inverse Fourier transform of this impedance yields the **wake function**, describing the time-domain interaction between successive charged particles.

Accurate computation of the impedance and wake function is essential for:
- Predicting **collective beam dynamics**, such as instabilities and bunch deformation
- Estimating **power deposition** and guiding the **mechanical design** of beamline components

```{seealso}
* **🎯 Beam dynamic simulations**

To simulate collective beam dynamics and stability using impedance models, you can use the CERN-developed Python package [**Xsuite**](https://github.com/xsuite/xsuite), an open-source macroparticle tracking simulation code suite.
```

```{seealso}
* **💡 Beam Induced Heating**

The **dissipated power** due to beam-induced heating can be estimated using [BIHC](https://github.com/ImpedanCEI/BIHC), a tool within the Wakis ecosystem. It takes as input the impedance profile of a device and the beam spectrum, returning power loss predictions that are critical for **vacuum design**, **cooling**, and **material compliance**.
```



#### Analytical vs Numerical Approaches


Analytical methods offer elegant and accurate solutions for the beam-coupling impedance of **simplified geometries**. These are invaluable for physical insight and quick estimates in idealized cases such as:

- **Resistive wall pipes**
  Analytical expressions exist for round and elliptical beam pipes, characterizing impedance due to finite wall conductivity [Yokoya, 1993](https://cds.cern.ch/record/248630), [Migliorati et al., 2019](https://cds.cern.ch/record/2705426).

- **RF cavities**
  Resonant mode impedance and wake contributions can be calculated using modal expansion or equivalent circuits [Hofmann & Zotter, 1990](https://cds.cern.ch/record/196446), [Jensen, 2014](https://cds.cern.ch/record/1982429).

- **Tapers and step transitions**
  Important for matching sections and bellows, these can be described with slowly varying cross-section approximations [Yokoya, 1990](https://cds.cern.ch/record/210347), [Stupakov, 2007](https://link.aps.org/doi/10.1103/PhysRevSTAB.10.094401), [Palumbo et al., 1994](https://arxiv.org/abs/physics/0309023).


However, real-world accelerator components like:
- Beam Position Monitors (BPMs)
- Injection kickers
- RF-shielded bellows
- Complex collimators or cavities

...often have **no analytical solution**. These must be addressed through **full 3D numerical simulations** of Maxwell’s equations [Maxwell, 1865](https://royalsocietypublishing.org/doi/10.1098/rstl.1865.0008), using finite differences, finite elements, or finite integration.

```{tip}
* **🧑‍🏫 Why Use Time-Domain Solvers?**

Wakis employs a **time-domain approach** using the Finite Integration Technique (FIT), which offers key benefits:
- **Broadband response** in a single simulation
- Natural support for transient excitation (e.g., Gaussian bunch)
- Efficient use of explicit solvers with GPU and MPI support

This makes Wakis well-suited for impedance characterization across a **wide frequency range**, complementing frequency-domain solvers.

For a broader overview of impedance modeling, see [Metral et al., 2020](https://cds.cern.ch/record/2743945).
```


## 3. Electromagnetic Formulation

### ⚡🧲 Maxwell's Equations (Integral Form)

Wakis numerically solves Maxwell's equations in their **integral form**, which is fundamental to the Finite Integration Technique (FIT). This approach preserves the physical laws in their conservative form and naturally fits the discretization on structured grids.

The time-domain integral form of Maxwell's equations is:

$$
\begin{align}
\oint_{\partial A} \mathbf{E}\cdot \mathrm{d}\mathbf{s} &= -\iint_{A}\frac{\partial \mathbf{B}}{\partial t}\cdot \mathrm{d}\mathbf{A} \tag{1a}\\[6pt]
\oint_{\partial A} \mathbf{H}\cdot \mathrm{d}\mathbf{s} &= \iint_{A}\left(\frac{\partial \mathbf{D}}{\partial t} + \mathbf{J}\right)\cdot \mathrm{d}\mathbf{A} \tag{1b}\\[6pt]
\iint_{\partial V} \mathbf{B}\cdot \mathrm{d}\mathbf{A} &= 0 \tag{1c}\\[6pt]
\iint_{\partial V} \mathbf{D}\cdot \mathrm{d}\mathbf{A} &= \iiint_{V}\rho\, \mathrm{d}V \tag{1d}\\[6pt]
\mathbf{D} = \varepsilon \mathbf{E},\quad
\mathbf{B} &= \mu \mathbf{H},\quad
\mathbf{J} = \sigma \mathbf{E} + \rho\mathbf{v} \tag{1e}
\end{align}
$$

These laws describe:

- The evolution of electric $\mathbf{E}$ and magnetic $\mathbf{H}$ fields over time via their circulation around surfaces (Eqs. 1a–1b) and fluxes (magnetic flux density $\mathbf{B}$, electric displacement field $\mathbf{D}$)
- The coupling to sources through current density $\mathbf{J}$ and charge density $\rho$ (Eqs. 1b, 1d),
- The absence of magnetic monopoles (Eq. 1c),
- And the constitutive relations of the materials (Eq. 1e), which relate the physical fields to the medium’s electromagnetic properties: permittivity $\varepsilon$, permeability $\mu$, and conductivity $\sigma$, with $\mathbf{v}$ denoting the velocity of moving charges.

In these equations, $\varepsilon$, $\mu$, $\sigma$ can be considered tensors and frequency independent. To account for frequency or time dependency, the multiplication should be exchanged for a convolution $\ast$.

### 🧱 Discretization with the Finite Integration Technique (FIT)

Wakis discretizes the integral form of Maxwell's equations using the **Finite Integration Technique (FIT)** on a structured three-dimensional Cartesian grid.

$$
N_\text{comp} = N_xN_yN_z, \qquad
N_\text{phys} = (N_x-1)(N_y-1)(N_z-1)
$$

Here $N_x$, $N_y$, and $N_z$ count stored primal nodes and computational
cells; the final computational cell on each axis has zero primal extent. Mesh
refinement and HDF5 loading preserve this convention: an axis array of length
$N_x$ defines $N_x$ computational cells and $N_x-1$ physical intervals.
MPI partitions the global primal nodes along $z$ and adds neighboring nodes
for ghost exchange at internal interfaces. The beam origin remains the global
low boundary, as in a serial simulation.

This approach maps:
- Line integrals → to grid **edges**
- Surface integrals → to grid **faces**
- Volume integrals → to grid **cells**


The resulting discretization yields the **Maxwell Grid Equations (MGE)**, which evolve the fields on a **staggered Yee-like lattice**. Specifically:
- $\vec{E}$ and $\vec{H}$ components are stored on **edges**
- $\vec{D}$ and $\vec{B}$ components are defined on **faces**
- Scalar quantities such as charge density reside at **cell centers**

This structure ensures that discrete curl, divergence, and gradient operators obey their continuous counterparts' conservation properties, which is critical for numerical stability and accuracy. By adopting the **Yee staggered grid** formulation and initially charge-free conditions, the divergence equations (1c–1d) are **satisfied implicitly** by construction.


#### Maxwell Grid Equations (MGE)

Following the FIT numerical method, the continuous Maxwell equations are converted into discrete update rules for the electric and magnetic fields:

$$
\begin{align}
\mathbf{C}\mathbf{D}_s \, \mathbf{e} &= -\mathbf{D}_A \, \frac{\partial (\mathbf{M}_{\mu} \mathbf{h})}{\partial t}  \tag{2a} \\[6pt]
\widetilde{\mathbf{C}}\widetilde{\mathbf{D}}_s \, \mathbf{h} &= \widetilde{\mathbf{D}}_A \left( \frac{\partial (\mathbf{M}_{\varepsilon} \mathbf{e})}{\partial t} + \mathbf{M}_{\sigma} \mathbf{e} + \mathbf{j}_{\text{src}} \right)  \tag{2b} \\[6pt]
\end{align}
$$

Where:
- $\mathbf{C}$ is the discrete **curl matrix**
- $\mathbf{C}^T$ is its transpose (used for magnetic curl)
- $\mathbf{D}_s$, $\widetilde{\mathbf{D}}_s$, $\mathbf{D}_A$, and $\widetilde{\mathbf{D}}_A$ are diagonal matrices representing cell edge lengths and face areas in the primal and dual~($\sim$) grids.
- The electromagnetic fields $\mathbf{e}, \mathbf{h}, \mathbf{j}$ are stored in memory as **1D vectors** of length $\{3N_\text{cells}\}$ stored in **lexicographic order**, encapsulated in the `Field` class.


The numerical method is implemented in `SolverFIT3D` class. The curl matrices are $\{3N_{cells}\times3N_{cells}\}$  sparse matrices with bands of +1 and -1. They are implemented efficiently in Wakis using `scipy.sparse` CSR format. The diagonal matrices also benefit from the `scipy.sparse.diags` object for optimized storage.

The electromagnetic fields are stored in a `numpy`-based `Field` object in Wakis:
- Supports `.toarray()` and `.fromarray()` for optimized modification during the time-stepping
- `.from_matrix()`, `.to_matrix()` to go from 1d to 3d matrix,automatically reshaped to the simulation grid dimensions.
- Interoperates with CuPy and MPI through magic methods and flags.
- `.inspect()` and other handy plotting methods
- Custom magic methods for multiplication, addition, division: `__div__`, `__add__`, `__mul__`
- `__getitem__`, `__setitem__` Getters and setters to access the 3D coordinates on-the-fly: apply intial conditions, sources, save states...

```{tip}
Thank's to the `Field` class, fields are stored in memory-continuous arrays for optimized performance, but can be accessed as a 3D matrix.
```

Some examples on how to access and operate `Field`s:
```python
# modify field slice in z-direction
solver.E[100, 20:30, :, 'z'] = 0.

# access cell value of the 123456th cell in lexico-graphic order
solver.H[123456]

# sum or multiply two field objects, keeping the Field
E_tot = solver_1.E + solver_2.E

# Calculate the energy (T_00)
T_00 = 0.5*(solver.E.get_abs()**2 + solver.H.get_abs()**2)

# Inspect the 3 components of the field in one line
solver.J.inspect()
```

`get_abs()` averages each component to the cell centres $(x_{i+1/2}, y_{j+1/2}, z_{k+1/2})$ before taking the norm, so `E` and `H` in `T_00` refer to the same points. The centres are midpoints of the primal nodes, so the average of the two neighbouring samples is exact for linear fields and second order for smooth fields, also on non-uniform grids. An index-wise norm would combine components from different edges (E, J) or faces (H), an $O(h)$ error.


This formulation enables stable, explicit time stepping and modular extensions to lossy media, materials, and sources.

#### Material tensors and grid information

Wakis distinguishes between **primal** and **dual** grid geometries as part of its Finite Integration Technique (FIT) formulation. The grid operations are implemented in Wakis' `GridFIT3D` class. Each quantity is mapped to a geometric entity and stored as a sparse diagonal matrix to enable fast, memory-efficient computations:

| Quantity                  | Description                                    |
|--------------------------|------------------------------------------------|
| $\mathbf{M}_\varepsilon^{-1}$ | Diagonal matrix of inverse permittivities              |
| $\mathbf{M}_\mu^{-1}$    | Diagonal matrix of inverse permeabilities      |
| $\mathbf{M}_\sigma$      | Diagonal matrix of electrical conductivities   |
| $\mathbf{D}_s$, $\widetilde{\mathbf{D}}_s$, $\mathbf{D}_A$, and $\widetilde{\mathbf{D}}_A$ | Edge lengths and face areas (primal/dual) |

To support **anisotropic materials** and **imported geometries**, Wakis stores the raw material data in structured `Field` objects — similar to 3D tensors — where values can be specified independently along the **x, y, and z directions** for each cell.

Before time-stepping, these directional fields are assembled into the corresponding **sparse diagonal matrices** using `scipy.sparse.diags`. This preserves the **locality of FIT updates** while enabling efficient CPU and GPU execution.

Wakis also supports spatially varying media and embedded materials from CAD imports through binary sampling at staggered field locations. Subpixel interface averaging is not supported.

### 🕒 Time-Stepping Routine

Wakis uses the **Leapfrog scheme**, a second-order accurate and explicit time integrator. This method updates the magnetic and electric fields in a staggered fashion:

$$
\begin{align}
\mathbf{h}^{n+1} &= \mathbf{h}^n - \Delta t \, \widetilde{\mathbf{D}}_s \, \mathbf{M}_\mu^{-1} \, \mathbf{D}_A^{-1} \, \mathbf{C} \, \mathbf{e}^{n+0.5} \tag{3a} \\[6pt]
\mathbf{e}^{n+1.5} &= \mathbf{e}^{n+0.5} + \Delta t \, \mathbf{D}_s \, \widetilde{\mathbf{M}}_\varepsilon^{-1} \, \widetilde{\mathbf{D}}_A^{-1} \, \widetilde{\mathbf{C}} \, \mathbf{h}^n
- \widetilde{\mathbf{M}}_\varepsilon^{-1} \, \mathbf{j}_{\text{src}}^n
- \widetilde{\mathbf{M}}_\varepsilon^{-1} \, \widetilde{\mathbf{M}}_\sigma \, \mathbf{e}^{n+0.5} \tag{3b}
\end{align}
$$

Where:
- $\mathbf{C}$ and $\widetilde{\mathbf{C}}$ are discrete curl matrices on the primal and dual grids
- $\mathbf{D}_s$, $\mathbf{D}_A$ are diagonal matrices containing metric coefficients (edge lengths and face areas)
- Material properties enter through $\mathbf{M}_\mu$, $\mathbf{M}_\varepsilon$, and $\mathbf{M}_\sigma$

The timestep $\Delta t$ is constrained by:
- The **Courant–Friedrichs–Lewy (CFL)** condition
- Material relaxation times (for dispersive or lossy media)

Most matrix operations are precomputed and cached, enabling large-scale simulations with modest memory usage (~20M cells in <8 GB RAM/GPU).

### 🔌 Sources and Initial Conditions

Wakis allows arbitrary initial conditions on $\vec{E}$, $\vec{H}$, and $\vec{J}$. Sources can be defined in multiple ways:
- **User-defined time-dependent callbacks** placed after each step
- **Predefined source types**: particle beams, dipoles, plane waves, and pulses, available in `wakis.sources`

#### Prescribed waveform sources

These sources impose a waveform on selected field or current components at fixed grid indices. Their profiles can be separated into three factors:

$$
S(u,v,w,t) = A\,P(u,v)\,G(w,t)\,C(w,t),
$$

where $P(u,v)$ is the transverse profile, $G(w,t)$ is the temporal envelope, and $C(w,t)$ is the carrier. The envelope determines the pulse duration and spectral width, while the carrier sets its central frequency. A source with $C(w,t)=1$ is a carrier-free broadband pulse.

The predefined plane sources use these factors as follows:

| Source | Temporal envelope $G(w,t)$ | Transverse profile $P(u,v)$ | Carrier $C(w,t)$ | Injected fields |
|---|---|---|---|---|
| `PlaneWave` | Constant, optionally time limited | Uniform on the selected plane | $\cos(\omega t-kw+\phi)$ | Matched TM fields |
| `GaussianPacket` | Gaussian | Gaussian | None, $C(t)=1$ | Either $E_x$ or $H_y$ |
| `WavePacket` | Gaussian | Gaussian | $\cos(\omega t-kw+\phi)$ | Matched TM fields, normal or oblique |
| `Pulse` | Harris, Gaussian, or rectangular | Defined by the selected indices | None | One selected component of $\mathbf{E}$, $\mathbf{H}$, or $\mathbf{J}$ |

For `GaussianPacket`, the value imposed at the plane $z=z_s$ is

$$
S(x,y,t) = A
\exp\left[-\frac{x^2+y^2}{2\sigma_{xy}^2}\right]
\exp\left[-\frac{(\beta c t-t_{\mathrm{inj}})^2}{2\sigma_z^2}\right].
$$

The pulse peaks at $t=t_{\mathrm{inj}}/(\beta c)$. Selecting `field="E"` imposes $E_x=S$ with amplitude in V/m; selecting `field="H"` preserves the existing convention $H_y=-S$ with amplitude in A/m. Only the selected field is prescribed, and Maxwell's equations evolve the companion field. This differs from `WavePacket`, which explicitly imposes an impedance-matched electric and magnetic pair with an oscillating carrier.

The source arrays are sampled at their staggered field positions: $E_x$ at an $x$-edge midpoint and primal $y,z$ nodes; $H_y$ at $x,z$ edge midpoints and a primal $y$ node. A tilted `WavePacket` also samples $E_z$ at a primal $x,y$ node and a $z$-edge midpoint. Its electric and magnetic amplitudes therefore obey the impedance relation for the underlying continuous packet, rather than at identical array indices.

`PlaneWave` uses the same component positions for its carrier phase and finite-duration window; the half-cell offset delays the magnetic sample at normal incidence.

`PlaneWave` and `WavePacket` use the same TM polarization and propagation angle $\theta$, measured from $+z$ towards $+x$. The propagation direction is

$$
\hat{\mathbf{k}}=(\sin\theta,0,\cos\theta), \qquad
\mathbf{H}=H_y(0,1,0), \qquad
\mathbf{E}=\mu_0\beta c H_y(\cos\theta,0,-\sin\theta).
$$

The source frame uses coordinates $(u,v,w)$: $w$ follows the propagation direction and $(u,v)$ span the transverse plane. Global Cartesian coordinates remain $(x,y,z)$, while $s$ is reserved for the distance between a source particle and an observation or integration point. On the injection plane, $w=x\sin\theta$, $u=x\cos\theta$, and $v=y$. Consequently, $\mathbf{k}\cdot\mathbf{E}=0$ and $\mathbf{E}\times\mathbf{H}$ points along $\hat{\mathbf{k}}$. The default $\theta=0$ gives the normal-incidence $E_x/H_y$ packet.

The `Beam` source does not belong to this table because it prescribes a moving physical current distribution rather than a fixed-location waveform. The resulting fields are generated self-consistently by Maxwell's equations and the surrounding structure.

#### Common waveform-source lifecycle

The predefined waveform sources inherit from `WaveformSource` (`Source` remains an alias for compatibility). Their common update sequence is:

1. Resolve mesh-dependent defaults once through `_initialize()`.
2. Evaluate the shared spatial profile, temporal envelope, and carrier helpers.
3. Compute and inject the physical field components explicitly in each concrete
   source's `update()` method.

With `injection="hard"`, which preserves the previous default behavior, the source replaces the selected field components. With `injection="soft"`, it adds to the existing field values. Plotting methods use the same shared profile and carrier helpers as the simulation updates.

`WaveformSource` provides the reusable transformation from global Cartesian coordinates $(x,y,z)$ to source-frame coordinates $(u,v,w)$. `PlaneWave` and `WavePacket` use this transformation while keeping their polarization equations explicit in their own `update()` methods.

#### Beam source for wakefield simulations

`Beam` is the main excitation used for wakefield and beam-coupling impedance simulations. Calling `SolverFIT3D.wakesolve()` constructs it automatically from the bunch parameters stored in `WakeSolver`. It can also be passed directly to `emsolve()` when only the time-domain fields are needed.

A rigid Gaussian bunch moving in the positive $z$ direction is represented in the continuum by

$$
J_z(x,y,z,t) =
\frac{qv}{\sqrt{2\pi}\sigma_z}
\delta(x-x_{\mathrm{src}})\delta(y-y_{\mathrm{src}})
\exp\left[-\frac{(z-vt-s_0)^2}{2\sigma_z^2}\right],
$$

with:
- $v=\beta c$: beam velocity
- $s_0=z_{\min}-vt_{\mathrm{inj}}$: initial bunch-center offset
- $q$: total bunch charge in C
- $\sigma_z$: rms bunch length in m
- $(x_{\mathrm{src}},y_{\mathrm{src}})$: transverse source position

On the discrete grid, the transverse delta functions are deposited in the source cell by dividing the line current by its transverse cell area. The bunch current drives the solver fields, and those fields contain both the direct beam field and the wake scattered by the geometry. Wake potentials and impedances are then obtained from the fields sampled along the test trajectory, as described in Section 4.

This source supports both **ultra-relativistic** ($\beta \approx 1$) and **low-beta** scenarios.

```{warning}
First-order Mur ABCs are not sufficient for open-boundary wakefield simulations driven by `Beam`. Mur assumes an outgoing plane wave close to normal incidence with a single propagation speed. A moving bunch also produces broadband, co-propagating space-charge and transverse/TEM-like field components that do not satisfy this approximation, so appreciable fields can be reflected from the longitudinal boundary and contaminate the computed wake.

CPML is the recommended longitudinal absorber for beam-driven simulations because it handles broadband, low-frequency, evanescent, and non-normal field content more effectively. The simpler PML remains available, but its absorption is less robust.
```

With PML or CPML boundaries, the bunch current is injected only into the physical domain and excluded from the absorbing layer. Abruptly truncating the current would otherwise violate the discrete continuity relation and generate parasitic fields. Wakis therefore uses a Total-Field/Scattered-Field (TF/SF) formulation [M.C. Balk et al., 2006].

The computational domain is divided into total-field and scattered-field regions, with the TF/SF boundary offset by one cell from the CPML interface. The beam is injected strictly within the total-field region, where the total field is defined as:

$$E^t = E^s + E^i$$

At each TF/SF boundary, curl corrections add or subtract the incident fields. A **2D Poisson solve** supplies transverse electric-field templates, scaled by the instantaneous bunch current.

- **Assumptions:** $\beta=1$, vacuum wave impedance, and straight vacuum pipe cross-sections at both injection planes.
- **Potential boundary:** zero potential on the outer transverse boundary and at nodes incident to PEC electric edges, including longitudinal edges.
- **Staggering:** E and H profiles use their respective sample positions and times.
- **Cutoff:** injection ends when the bunch centre passes the exit plane by **8σ**. The omitted charge is approximately $6.2\times10^{-16}$ of the bunch, compared with $2.9\times10^{-7}$ at 5σ. The later cutoff reduces the residual amplified by transverse wake integration.

```{tip}
#### ⚙️ Source callbacks

A source callback can be easily created as:
- A function like `def update(solver, time)` placed in a `for` loop after each step `solver.one_step()`.
- A class with the method `Source.update(solver, time)`, passed to the `solver.emsolve()` routine.
```

### 🧊🔚 Boundary Conditions

Wakis supports several boundary condition (BC) types:
- **PEC (Perfect Electric Conductor)**: masks tangential electric-field degrees of freedom, enforcing $\vec{E}_{\parallel} = 0$ at the selected face.
- **PMC (Perfect Magnetic Conductor)**: uses the natural boundary of the staggered FIT grid. Tangential magnetic-field samples lie inside the first and last physical half-cells, rather than on the wall, so no interior H sample is masked. The high-side ghost samples have zero primal area. Tangential electric-field samples on a PMC face remain free.
- **Periodic**: connects opposite faces so fields repeat across the boundary. The last physical cell wraps to the first node, and the boundary half-cells form one dual cell. Both faces of an axis must be periodic. All three directions work in serial runs but periodic $z$ is not supported with MPI.
- **ABC**: a first-order Mur radiation condition for selected domain faces.
- **PML**: a finite, graded, electrically lossy layer terminated by the usual electric boundary mask.
- **CPML**: a convolutional absorbing layer that adds auxiliary curl-correction fields.

#### Periodic stencil

For an axis with $N_x$ stored primal nodes, the $N_x-1$ physical cells span
$x_0$ to $x_{N_x-1}$. On a periodic axis, the two endpoint nodes represent
the same location. The final physical forward difference and the terminal
computational row are therefore

$$
(P_x u)_{N_x-2} = u_0-u_{N_x-2}, \qquad
(P_x u)_{N_x-1} = 0.
$$

The dual width of the identified seam node combines the half-cells on either
side:

$$
\widetilde L_{x,0} = \frac{\Delta x_0+\Delta x_{N_x-2}}{2}.
$$

The high stored plane is a copy for node-centred field components and an
inactive ghost plane for components centred in primal cells. Wakis assembles
the periodic metric corrections in solver-owned copies of the dual metrics
when the solver is initialized, so the input grid can be reused with different
boundary conditions. The solver aliases the primal metrics as `solver.L` and
`solver.iA`, and owns the corrected dual metrics as `solver.tL` and `solver.itA`.
This endpoint representation is a Wakis adaptation
of the staggered-grid placement introduced by [Yee (1966)](https://doi.org/10.1109/TAP.1966.1138693).

#### Mur ABC implementation

The `abc` boundary applies the first-order Mur radiation condition to the
tangential electric field on any selected low or high face. It approximates the
one-way wave equation normal to that face,

$$
\frac{\partial E_t}{\partial t} + v\frac{\partial E_t}{\partial n} = 0,
$$

where $E_t$ is a tangential electric-field component, $n$ is the outward face
normal, and the wave speed is taken from the homogeneous background material,

$$
v = \frac{1}{\sqrt{\varepsilon_{\mathrm{bg}}\mu_{\mathrm{bg}}}}.
$$

For a low face, Wakis updates the boundary plane after the usual electric and
magnetic field step as

$$
E_t^{n+1}(0) = E_t^n(1) + r_{\mathrm{lo}}
\left[E_t^{n+1}(1) - E_t^n(0)\right],
$$

and, for the corresponding high face,

$$
E_t^{n+1}(N_z-1) = E_t^n(N_z-2) + r_{\mathrm{hi}}
\left[E_t^{n+1}(N_z-2) - E_t^n(N_z-1)\right].
$$

The face-local coefficient uses the adjacent normal cell spacing, $\Delta x$,
$\Delta y$, or $\Delta z$ as appropriate,

$$
r = \frac{v\Delta t - \Delta z}{v\Delta t + \Delta z}.
$$

Only the previous boundary and adjacent-interior tangential-electric-field
planes are stored, so the additional memory scales with the active boundary
area rather than the domain volume. This implementation leaves the FIT curl
topology and metric operators unchanged. It assumes a homogeneous background
material at the absorbing boundary and cannot be combined with PML or CPML
faces. When ABC faces are selected on more than one axis, they share edges;
Wakis emits a warning because those edge values currently follow the explicit
`x`, `y`, then `z` face-update order. It is most appropriate for waves close to
normal incidence. CPML remains the preferred absorber for oblique, broadband,
low-frequency, or evanescent fields.

#### PML implementation

An ideal PML is impedance matched to the adjacent medium while attenuating outgoing waves. For an interface between media A and B, the reflection coefficient is

$$
\Gamma = \frac{\eta_B - \eta_A}{\eta_B + \eta_A},
$$

where $\eta = \sqrt{\mu/\varepsilon}$ is the wave impedance. In a matched electric-and-magnetic lossy medium, the damping rates satisfy

$$
\frac{\sigma_{\mathrm{el}}}{\varepsilon}
= \frac{\sigma_{\mathrm{mag}}}{\mu}.
$$

This preserves the impedance while introducing attenuation. Equivalently, a PML can be formulated through complex coordinate stretching [Gedney et al., 2000]:

$$
S_{\mathrm{PML}} = 1 + \frac{\sigma}{j\omega\varepsilon_0}.
$$

The current Wakis `pml` boundary is a deliberately simple adiabatic absorber rather than a complete matched, stretched-coordinate PML. It adds a geometrically graded artificial electric conductivity to the PML cells and uses the regular electric-current update. The inverse permittivity in those cells is set to the vacuum value, and no corresponding artificial magnetic conductivity is applied. Consequently, its effectiveness depends on layer thickness and the low-conductivity ramp; it is not expected to be reflectionless, especially for oblique incidence, broadband pulses, or non-vacuum material at the interface.

#### CPML implementation

Convolutional PML (CPML) improves absorption of grazing-incidence, low-frequency, and evanescent fields by using a complex-frequency-shifted coordinate stretch [Gedney et al., 2000]:

$$
S_{\mathrm{PML}} = \kappa + \frac{\sigma}{\alpha + j\omega\varepsilon_0}.
$$

Here $\kappa \geq 1$ scales the coordinate stretch, $\sigma$ is the graded conductivity, and $\alpha$ is a non-negative frequency-shift parameter. Wakis constructs $\sigma$, $\kappa$, and $\alpha$ on both primal and dual field locations with a polynomial distance profile. It converts them into recursion coefficients and stores only the CPML auxiliary fields needed to correct curl terms inside each boundary layer.

The layer thickness `n_pml` counts physical cells. Along an axis with $N$
stored nodes and $m$ high-side CPML cells, the interface is at $x_{N-m-1}$.
Electric profiles use nodes $N-m,\ldots,N-1$, while magnetic profiles use
physical edges $N-m-1,\ldots,N-2$, evaluated at
$(x_i+x_{i+1})/2$. Their high-side auxiliary corrections therefore use separate
node and edge index ranges. The terminal plane has no forward physical edge
and receives no magnetic CPML correction. Using the actual endpoint midpoint
also preserves this placement on nonuniform meshes.

CPML is therefore distinct from the scalar `pml` path: it does not modify the bulk material conductivity tensor to absorb waves, and its auxiliary convolution fields make it the preferred absorbing boundary for the beam and TF/SF workflows. As with all finite layers, its practical reflection level still depends on the number of cells and the selected profile parameters.


### 📥🗿 Geometry Importing & Embedded Boundaries

Wakis uses [PyVista](https://docs.pyvista.org/) to classify imported solids at the staggered electric and magnetic sample locations.

```{note}
**Added in v0.9.0:** primal and dual material masks, physical Field coordinates, and TF/SF PEC boundary completion.
```

**Sampling methods:**

- `"voxelize_rectilinear"` requires uniform spacing.
- `"legacy"` supports nonuniform axes by inserting each interval's actual midpoint and querying `select_interior_points`.

Both use one shared **2× reference lattice**: even indices are primal nodes; odd indices are interior dual nodes.

- **Primal grid:** `x`, `y`, `z`.
- **Dual (tilde) grid:** `tx`, `ty`, `tz`, corresponding to $\tilde{x}$, $\tilde{y}$, $\tilde{z}$.

The dual arrays include the domain endpoints. Field samples use their interior entries, `tx[1:-1]`, `ty[1:-1]`, and `tz[1:-1]`:

| Component | Primal: E/J, ε, σ | Dual: H, μ |
| --- | --- | --- |
| x | `(tx[1:-1], y, z)` | `(x, ty[1:-1], tz[1:-1])` |
| y | `(x, ty[1:-1], z)` | `(tx[1:-1], y, tz[1:-1])` |
| z | `(x, y, tz[1:-1])` | `(tx[1:-1], ty[1:-1], z)` |

Primal and dual refer to the edges carrying E and H; their component coordinates mix the two grids as shown above.

**Storage and allocation:**

- Each solid has boolean Fields in `grid.primal_masks` and `grid.dual_masks`, bound to the matching coordinate dictionaries.
- Each Field contains three Fortran-ordered component blocks. Together they store **6N booleans per solid**, where $N=N_xN_yN_z$.
- Inactive terminal planes are false; other boundary samples are classified directly.
- The solver assigns inverse permittivity/conductivity from primal masks and inverse permeability from dual masks. Later solids overwrite earlier assignments; other samples retain background coefficients.

This is a **staircase point classification**, without interface averaging or conformal boundaries. Subpixel smoothing and SIBC are not supported. Scalar cell labels are no longer generated. Mask plots use the selected primal/dual Field component: the 3D plot shows occupied display voxels, while the slice plot builds only the selected 2D plane. Display voxels span halfway between neighboring samples and are truncated at domain boundaries; they do not change the material sampling.

**PEC consistency for TF/SF:**

The scalar incident model sets $E_z=0$, but the sampled staircase wall can
leave longitudinal vacuum edges at nodes where the potential has a conductor
boundary reaction. The discrete magnetic curl then drives $E_z$ on those
edges. Longitudinal completion aligns the time-domain wall with this model.

During TF/SF initialization, before material matrices and conductivity timestep
limits are built, Wakis completes **only z-directed edges throughout the domain**.
A candidate edge needs a sampled three-edge PEC path around an adjacent $xz$
or $yz$ face: the two transverse sides and the opposite longitudinal side.
For example, the positive-$x$ detour requires

$$
\varepsilon^{-1}_{x,i,j,k}=0,\qquad
\varepsilon^{-1}_{z,i+1,j,k}=0,\qquad
\varepsilon^{-1}_{x,i,j,k+1}=0.
$$

The three other transverse neighbours supply equivalent alternatives. All
conditions use the original sampled edges; newly completed edges do not
propagate completion to further neighbours.

This rule never joins separate sampled conductors because an existing PEC path
already connects the candidate's endpoints. It is more conservative than global
connectivity: longer or remote paths do not authorize completion.
Only Boolean masks for one adjacent pair of transverse planes are needed,
using auxiliary storage proportional to $N_xN_y$. No connectivity graph or
component labels are constructed for completion. Transverse inverse-permittivity
coefficients, material masks, permeability, conductivity, and inactive terminal
storage remain unchanged. **Direct-source simulations do not apply completion.**

Completion still changes the effective longitudinal PEC wall. It can close a
sampled vacuum or dielectric edge with an existing three-edge PEC detour,
including a slot in a connected conductor. It cannot reconstruct
unresolved geometry or guarantee preservation of every physical gap. Refine
narrow features and do not assume identical TF/SF and direct-source materials.

This completion rule is a **Wakis adaptation**. The underlying edge/node
representation and discrete gradient/curl identities follow
[Clemens and Weiland (2001)](https://doi.org/10.2528/PIER00080103).

| STL geometry | Imported material mask |
| ----- | ---- |
|  ![](img/STL_solid.png)     |  ![](img/STL_mask.png)    |

This staircase mapping is the default (`geometry_mode="staircase"`). A
conformal (cut-cell) treatment of curved and slanted surfaces is described in
the next section.

### 📐 Conformal geometry (cut cells)

With `geometry_mode="conformal"`, the STL surfaces are intersected exactly with the grid edges and faces instead of assigning each cell entirely to one material. This replaces the first-order staircase error at curved and slanted walls by a second-order accurate boundary.

**Conductor walls.** At a PEC wall, only the part of a primal edge or face outside the conductor is kept: edge $e$ keeps the length fraction $\lambda_e$ and face $f$ the area fraction $a_f$. Faraday's law on the cut face becomes

$$
\mu\, a_f A_f \,\frac{\mathrm{d} h_f}{\mathrm{d}t}
= -\sum_{e \in \partial f} \pm\, \lambda_e L_e\, e_e ,
$$

i.e. $\mathbf{D}_s$ and $\mathbf{D}_A$ in Eq. (3a)–(3b) are replaced by their cut values, while the dual metric keeps its grid values [Dey and Mittra, 1997](https://doi.org/10.1109/75.622536). A cut edge takes the series value $\left(\sum_r f_r/\varepsilon_r\right)^{-1} \lambda_e$ over its parts $r$ in normal materials, with length fractions $f_r$ summing to $\lambda_e$ (Wakis adaptation; for a single normal part, its material). Electric DOFs on edges without a part outside the conductor are removed ($\varepsilon^{-1} = 0$). This follows the measured parts, not the end nodes: an edge between two conductor nodes stays open across a gap thinner than a cell.

**Small cut cells.** A face with a small free area limits the stable time step. Its local limit is approximately $\Delta t_f = \sqrt{a_f / \max_{e \in \partial f} \lambda_e}\;\Delta t_f^\text{Yee}$, which has no lower bound as $a_f \rightarrow 0$ [Benkler et al., 2006](https://doi.org/10.1109/TAP.2006.875909). Benkler et al. fix the time step beforehand and raise $a_f$ on every face that would violate it. Wakis offers a simplified form of this with `conformal_stabilization="area_floor"`:

- **Area floor:** faces cut by a conductor use at least the area fraction $a_\text{min}$ (`conformal_stabilization_fraction`, default 0.1). Unlike in Benkler et al., the floor is a constant and is not derived from the time step.
- **Short-edge elimination (Wakis addition):** cut edges with $\lambda_e < \lambda_\text{min}$ (`conformal_min_edge_fraction`) are treated as inside the conductor. Without this rule, a raised face bounded by nearly covered edges forms spurious low-frequency modes. This also closes gaps narrower than $\lambda_\text{min}$ of a cell.

The floor does not guarantee the per-face criterion above for every face at the default `cfln=0.5`. `solver.compute_stable_timestep()` computes the exact stability limit of the assembled operators and reports whether the chosen time step is stable.

**Interfaces between normal materials.** Each DOF receives a diagonal effective material. For the electric DOF along $x_i$ with interface normal $\hat{n}$,

$$
\varepsilon_{ii} = n_i^2\, \varepsilon_\perp + (1-n_i^2)\, \varepsilon_\parallel ,
$$

with the harmonic average $\varepsilon_\perp$ along the primal edge and the area-weighted arithmetic average $\varepsilon_\parallel$ over its dual face ($\sigma$ likewise, $\mu$ with primal and dual exchanged). It is the diagonal of the inverse of the smoothing tensor of [Farjadpour et al., 2006](https://doi.org/10.1364/OL.31.002972), $\tilde\varepsilon^{-1} = \mathbf{P}\langle\varepsilon^{-1}\rangle + (\mathbf{1}-\mathbf{P})\langle\varepsilon\rangle^{-1}$, with the averages taken along the edge and over the dual face instead of a voxel. Farjadpour et al. show that neglecting the off-diagonal terms loses the quadratic convergence at interfaces oblique to the grid.

**Geometry data.** The geometry engine (`conformal_method`) describes every cut edge and face by its parts in each region, with their length or area fractions and the interface normal; the metrics and materials above are computed from these fractions alone. An edge can therefore hold several interfaces: a layer thinner than a cell, even one between two node planes, enters $\lambda_e$ and the harmonic average $\varepsilon_\perp = \left(\sum_r f_r/\varepsilon_r\right)^{-1}$ along the edge with its length fraction $f_r$. Only pieces shorter than 10 % of an edge between the surfaces of two different solids are removed, since they arise from coincident walls (the same wall triangulated twice). A region holding more than half of an edge holds its midpoint, which gives the material of an uncut dual face crossed by a cut edge.

**Limits.** The face areas use the straight line between the cut points of the face edges, i.e. at most one interface per edge; a face pierced by an edge or tip of a solid, or crossed by two separate pieces of a surface, gets an approximate area. Faces around a gap between two conductor nodes would therefore keep their full area, so a normal layer inside such an edge is not listed and the gap stays closed. Edges with thinner structures are reported as `thin feature` in a warning, and edges where the STL crossings disagree with the point classification (e.g. open surfaces) as `inconsistent`. `solver.plot_mesh_materials()` marks both. Dual edges are only traced between normal materials whose end nodes differ, so a layer inside a dual edge, or a dual edge passing through a solid with both end nodes outside it, is not seen and not reported. Off-diagonal material terms are neglected, and SIBC is not yet supported in conformal mode.

### Surface impedance boundary condition (SIBC)

```{note}
**Unavailable in v0.9.0:** the previous SIBC implementation and its scalar surface-mask helper have been removed. `use_sibc=True` raises `NotImplementedError`.
```

Use **resolved bulk conductivity** for lossy conductors, or **PEC** when the perfect-conductor approximation is appropriate. Bulk simulations must resolve the field penetration into the wall; no surface-impedance model is currently provided.

### 🚀 GPU and MPI Parallelization

Wakis supports heterogeneous architecture computing thanks to open-source packages like:
- **GPU acceleration** using [**CuPy**](https://cupy.dev/) and `cupyx.scipy.sparse`
- Drop-in replacement of NumPy/SciPy operations when `use_gpu=True`
- **MPI parallelization** using [**mpi4py**](https://mpi4py.readthedocs.io/)
- Efficient longitudinal domain decomposition with ghost-cell synchronization
- Seamless integration with **multi-GPU** setups using both `cupy` and `mpi4py` memory passing protocols

```{note}
#### 👩‍💻 Developer Notes about Wakis
- Fully open-source and available on [GitHub](https://github.com/ImpedanCEI/wakis)
- Packaged on [PyPI](https://pypi.org/project/wakis/)
- Documented with `Sphinx` and hosted on `ReadTheDocs`: [https://wakis.readthedocs.io/](https://wakis.readthedocs.io/)
- Includes **CI/CD**, with end-to-end tests running nightly on GitHub actions, tagged **versioned releases**, and numerous **ready-to-run examples** in both Python scripts and notebooks, inluding a dedicated [playground](https://github.com/ImpedanCEI/CEI-logo) repository.
```

## 4. Wake potential, impedance, and wake factors

Wakis computes beam coupling impedance from time-domain electromagnetic field simulations by evaluating the wakefields generated by a moving charged particle (or bunch) as it traverses an accelerator structure.

### 📚 Wake function and wake potential

Wakis uses $s>0$ for a test particle behind the source and $v=\beta c$ for
the beam velocity. The transverse source and test positions are
$\mathbf r_s=(x_s,y_s)$ and $\mathbf r_t=(x_t,y_t)$.

The **wake function** $\mathbf w(\mathbf r_s,\mathbf r_t,s)$ is the response
of the structure to a point source. It is a Green function normalized by the
source charge $q_s$:

$$
\mathbf w(\mathbf r_s,\mathbf r_t,s)
=\frac{1}{q_s}\int_{-\infty}^{\infty}
\left[\mathbf E(\mathbf r_t,z,t)
+v\,\mathbf e_z\times\mathbf B(\mathbf r_t,z,t)\right]
_{t=(z+s)/v}\,dz .
$$

Its longitudinal component contains only $E_z$,

$$
w_\parallel(\mathbf r_s,\mathbf r_t,s)
=\frac{1}{q_s}\int_{-\infty}^{\infty}
E_z(\mathbf r_t,z,t=(z+s)/v)\,dz ,
$$

while the transverse component is given by the transverse Lorentz force,

$$
\mathbf w_\perp(\mathbf r_s,\mathbf r_t,s)
=\frac{1}{q_s}\int_{-\infty}^{\infty}
\left[\mathbf E_\perp(\mathbf r_t,z,t)
+v\,\mathbf e_z\times\mathbf B(\mathbf r_t,z,t)\right]
_{t=(z+s)/v}\,dz .
$$

Wakis does not integrate the transverse Lorentz force directly; it obtains
$\mathbf W_\perp$ from $W_\parallel$ with the Panofsky–Wenzel theorem,
$\mathbf W_\perp(s)=-\nabla_\perp\int_{-\infty}^{s}W_\parallel(s')\,ds'$
($\partial_s\mathbf W_\perp=-\nabla_\perp W_\parallel$), in
`WakeSolver.calc_trans_WP`.
Both are quoted in $\mathrm{V/C}$, or more commonly $\mathrm{V/pC}$. A test charge
$q_t$ receives an integrated voltage $q_s w$ and an energy change proportional
to $q_tq_s w$; the sign depends on the charge and wake conventions.

A simulation uses a finite bunch rather than a point source. Let
$\lambda(s)$ be its **charge-normalized longitudinal profile** (by default a
Gaussian $\lambda(s)=\frac{1}{\sqrt{2\pi}\sigma_z}\exp[-s^2/(2\sigma_z^2)]$ in
`WakeSolver`),

$$
\int_{-\infty}^{\infty}\lambda(s)\,ds=1,
\qquad [\lambda]=\mathrm{m}^{-1}.
$$

The resulting **wake potential** is the convolution of the wake function with
the normalized bunch distribution,

$$
W_{\parallel,\perp}(\mathbf r_s,\mathbf r_t,s)
=\int_{-\infty}^{\infty}
w_{\parallel,\perp}(\mathbf r_s,\mathbf r_t,s')\,\lambda(s-s')\,ds'
=\int_{-\infty}^{\infty}
w_{\parallel,\perp}(\mathbf r_s,\mathbf r_t,s-s')\,\lambda(s')\,ds'.
$$

By linearity of Maxwell's equations, integrating the longitudinal electric
field $E_z$ generated by the distributed bunch of total charge $q$ along the
test trajectory directly yields the longitudinal wake potential:

$$
W_\parallel(\mathbf r_s,\mathbf r_t,s)
=\frac{1}{q}\int_{-\infty}^{\infty}
E_z(\mathbf r_t,z,t=(z+s)/v)\,dz .
$$

Thus $w$ denotes the point-charge Green's function and $W$ the response to the
bunch profile. `WakeSolver.WP`, `WPx`, and `WPy` store the latter in
$\mathrm{V/pC}$. This distinction follows the definitions in
M. Dohlus and R. Wanzenberg, "An Introduction to Wake Fields and Impedances", in *Proceedings of the CAS-CERN Accelerator School: Intensity Limitations in Particle Beams*, Geneva, 2–11 November 2015, ed. W. Herr, CERN Yellow Reports: School Proceedings, Vol. 3/2017, CERN-2017-006-SP, pp. 15–41, https://doi.org/10.23730/CYRSP-2017-003.15 and
L. Teofili, P. Arpaia, F. Giordano, I. Lamas, G. Rumolo, B. Salvant, C. Zannini, and M. Migliorati, "Wake-function, impedance, and energy loss determination for two countermoving particle beams," Phys. Rev. Accel. Beams 24, 041001 (2021), https://doi.org/10.1103/PhysRevAccelBeams.24.041001.

On the symmetric Wakis grid, the longitudinal electric field and beam current are
located at $(x_i,y_j,z_{k+1/2})$, where
$z_{k+1/2}=(z_k+z_{k+1})/2$. Electric fields are stored at $t_n=n\Delta t$,
while the beam deposits $J_z$ at $t_n+\Delta t/2$. Its transverse location
snaps to the nearest primal x/y nodes. The current density is normalized by
the transverse dual-cell area at those nodes.

`wakesolve` saves physical $E_z$ edges only: HDF5 `z` contains their midpoints,
and `dz` their lengths. Domain boundaries follow from the end midpoints:
$z_\min=z_{1/2}-\Delta z_0/2$ and
$z_\max=z_{N-3/2}+\Delta z_{N-2}/2$ for $N$ primal nodes.
The zero-length high-side edge contributes no physical integral.
For a bunch entering the low boundary $z_\min$ at time $t_i$, the discrete
longitudinal integration samples the trajectory

$$
t_k(s)=t_i+\frac{z_{k+1/2}-z_\min+s}{v}, \qquad
W_\parallel(s)=\frac{1}{q}\sum_k E_z(x_t,y_t,z_{k+1/2},t_k(s))\,\Delta z_k.
$$

Because $E_z$ is stored at discrete steps $t_n=n\Delta t$ while the test
charge arrives at $z_{k+1/2}$ at $t_k(s)=t_0+(i_0+w)\Delta t$ with
$i_0=\lfloor(t_k(s)-t_0)/\Delta t\rfloor$ and $w\in[0,1)$, `WakeSolver`
interpolates $E_z$ linearly between the two bracketing stored steps
$t_{i_0}$ and $t_{i_0+1}$ (and uses the last stored step when
$i_0=N_t-1$). This makes the time sampling second order in $\Delta t$,
matching the leapfrog scheme; taking the nearest earlier step
$E_z(t_{i_0})$ alone would be first order in $\Delta t$. `skip_cells` removes
the same physical edges and lengths at both ends; it does not move the
bunch's reference origin. The 1D integration and the central point of the
transverse stencil follow the same trajectory.

Wakis obtains the transverse wake potential from the 3D longitudinal wake
potential using the Panofsky--Wenzel relation. With the $s$ and force signs
used in Wakis,

$$
\frac{\partial\mathbf W_\perp}{\partial s}
=-\nabla_\perp W_\parallel,
$$

and therefore

$$
W_{\perp,\alpha}(s)
=-\frac{\partial}{\partial\alpha}
\int_{-\infty}^{s}W_\parallel(s')\,ds',
\qquad \alpha=x,y.
$$

The transverse gradient is evaluated with second-order finite differences.

#### Transverse decomposition

Wakis supports transverse wake analysis:

$$
W_{\perp,\alpha}(\mathbf r_s,\mathbf r_t,s)
=W_{C,\alpha}(s)
+W_{D,\alpha}(s)\Delta\alpha_s
+W_{Q,\alpha}(s)\Delta\alpha_t
+\mathcal O(\lVert\mathbf r\rVert^2),
\qquad \alpha=x,y.
$$

- $W_D$: **dipolar wake**, linear in source offset
- $W_Q$: **quadrupolar wake**, linear in test offset
- $W_C$: **coherent term**, for asymmetric geometries

They can be separated by sampling field responses at multiple
$(x_s,y_s,x_t,y_t)$ combinations, either by displacing the beam source or the
integration path.


### 🔁 From Wake to Impedance

The beam-coupling impedance is the Fourier transform of the point-charge wake
function. Because $W_{\parallel,\perp}=w_{\parallel,\perp}*\lambda$, the
convolution theorem gives
$\widetilde W_{\parallel,\perp}(f)=\widetilde w_{\parallel,\perp}(f)\,\widetilde\lambda(f)$,
so Wakis recovers the point-charge impedance from the bunch wake potential
$W(s)$ and normalized bunch profile $\lambda(s)$ by deconvolution. Define the
spatial Fourier transform

$$
\widetilde g(f)=\int_{-\infty}^{\infty}
g(s)e^{-i2\pi f s/v}\,ds .
$$

The charge-normalized bunch spectrum $\widetilde\lambda(f)$ is dimensionless.
With the Wakis sign convention, the impedances are

- **Longitudinal impedance** in $\Omega$:

$$
Z_\parallel(f)
=-\frac{1}{v}\int_{-\infty}^{\infty}w_\parallel(s)e^{-i2\pi f s/v}\,ds
=-\frac{\widetilde w_\parallel(f)}{v}
=-\frac{\widetilde W_\parallel(f)}
{v\,\widetilde\lambda(f)}
$$

- **Transverse impedance of the simulated offset** in $\Omega$:

$$
Z_{\perp,\alpha}(f)
=\frac{i}{v}\int_{-\infty}^{\infty}w_{\perp,\alpha}(s)e^{-i2\pi f s/v}\,ds
=i\frac{\widetilde w_{\perp,\alpha}(f)}{v}
=i\frac{\widetilde W_{\perp,\alpha}(f)}
{v\,\widetilde\lambda(f)},
\qquad \alpha=x,y.
$$

`WakeSolver.Zx` and `Zy` contain this offset-dependent transverse impedance.
For a purely dipolar wake, division by the corresponding nonzero source
offset gives the commonly quoted dipolar impedance,

$$
Z_{\perp,\alpha}^{\mathrm{dip}}(f)
=\frac{Z_{\perp,\alpha}(f)}{\Delta\alpha_s},
\qquad [Z_{\perp}^{\mathrm{dip}}]=\Omega/\mathrm m.
$$

Wakis uses `numpy.fft` and zero-padding. No window is applied automatically.

### ⚖️ Loss and kick factors

The bunch **loss factor** is the bunch-profile-weighted longitudinal wake
potential:

$$
k_\parallel
=\frac{\displaystyle\int W_\parallel(s)\lambda(s)\,ds}
{\displaystyle\int\lambda(s)\,ds}.
$$

Because `WakeSolver.lambdas` is normalized, the denominator is ideally one;
it is retained in the numerical implementation to account for sampling or a
truncated profile. `calc_loss_factor()` returns the signed value in
$\mathrm{V/pC}$.

For a source offset $\Delta\alpha_s\ne0$, the dipolar **kick factor** is

$$
k_{\perp,\alpha}
=\frac{1}{\Delta\alpha_s}
\frac{\displaystyle\int W_{\perp,\alpha}(s)\lambda(s)\,ds}
{\displaystyle\int\lambda(s)\,ds},
\qquad \alpha=x,y.
$$

`calc_kick_factors()` returns signed $k_x$ and $k_y$ in
$\mathrm{V/(pC\,m)}$. A kick factor is undefined for a zero source offset, so
the corresponding result is `None`. In asymmetric structures, a coherent or
quadrupolar contribution may also be present; a single-offset division should
then not be interpreted as a pure dipolar coefficient.


```{admonition} Modularity

#### 🧪 Open-Source Compatibility

The wake and impedance analysis is performed within the `WakeSolver` class in `Wakesolver.py`. Even if this module is tailored for Wakis, it is completely modular and can be used with other EM solvers besides Wakis' `SolverFIT3D` output:
- It has been tested with **WarpX** EM fields. WarpX is a powerful open-source PIC solver for full 3D EM fields
- **Interoperability**: Wakis can read field maps in HDF5, CSV, or NumPy format
- **Subvolume extraction** and interpolation are supported for field-based post-processing
```
