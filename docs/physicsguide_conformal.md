# 📐 Conformal geometry: physics

This page extends the [Physics guide](physicsguide.md), whose staircase
mapping of the geometry (section *Geometry Importing & Embedded Boundaries*)
is the default. How to set up a conformal grid is described in the
[conformal user's guide](usersguide_conformal.md).

With `geometry_mode="conformal"`, the STL surfaces are intersected exactly with the grid edges and faces instead of assigning each cell entirely to one material. This replaces the first-order staircase error at curved and slanted walls by a second-order accurate boundary.

**Conductor walls.** At a PEC wall, only the part of a primal edge or face outside the conductor is kept: edge $e$ keeps the length fraction $\lambda_e$ and face $f$ the area fraction $a_f$. Faraday's law on the cut face becomes

$$
\mu\, a_f A_f \,\frac{\mathrm{d} h_f}{\mathrm{d}t}
= -\sum_{e \in \partial f} \pm\, \lambda_e L_e\, e_e ,
$$

i.e. $\mathbf{D}_s$ and $\mathbf{D}_A$ in Eq. (3a)–(3b) of the [Physics guide](physicsguide.md) (section *Time-Stepping Routine*) are replaced by their cut values, while the dual metric keeps its grid values [Dey and Mittra, 1997](https://doi.org/10.1109/75.622536). A cut edge takes the series value $\left(\sum_r f_r/\varepsilon_r\right)^{-1} \lambda_e$ over its parts $r$ in normal materials, with length fractions $f_r$ summing to $\lambda_e$ (Wakis adaptation; for a single normal part, its material). Electric DOFs on edges without a part outside the conductor are removed ($\varepsilon^{-1} = 0$). This follows the measured parts, not the end nodes: an edge between two conductor nodes stays open across a gap thinner than a cell.

**Small cut cells.** A face with a small free area limits the stable time step. Its local limit is approximately $\Delta t_f = \sqrt{a_f / \max_{e \in \partial f} \lambda_e}\;\Delta t_f^\text{Yee}$, which has no lower bound as $a_f \rightarrow 0$ [Benkler et al., 2006](https://doi.org/10.1109/TAP.2006.875909). Benkler et al. fix the time step beforehand and raise $a_f$ on every face that would violate it. Wakis offers a simplified form of this with `conformal_stabilization="area_floor"`:

- **Area floor:** faces cut by a conductor use at least the area fraction $a_\text{min}$ (`conformal_stabilization_fraction`, default 0.1). Unlike in Benkler et al., the floor is a constant and is not derived from the time step.
- **Short-edge elimination (Wakis addition):** cut edges with $\lambda_e < \lambda_\text{min}$ (`conformal_min_edge_fraction`) are treated as inside the conductor. Without this rule, a raised face bounded by nearly covered edges forms spurious low-frequency modes. This also closes gaps narrower than $\lambda_\text{min}$ of a cell.

The floor does not guarantee the per-face criterion above for every face at the default `cfln=0.5`. `solver.compute_stable_timestep()` computes the exact stability limit of the assembled operators and reports whether the chosen time step is stable.

**Conductor sheets thinner than a cell (Wakis addition).** A primal edge whose two end nodes lie outside the conductors but which has a conductor part pierces a PEC sheet thinner than a cell. With one electric DOF per edge, the cut metric keeps $\lambda_e = 1 - f_\text{PEC}$ and the tangential fields on the two sides of the sheet stay coupled, so the sheet would be electrically transparent. Instead, the four cells sharing such an edge are filled with conductor: all their edges are removed ($\varepsilon^{-1} = 0$) and their faces are no longer cut. The tangential $\mathbf{E}$ then vanishes on both node planes around the sheet, which closes it like a staircase wall one cell thick. The fill may extend the sheet by up to one cell at its border and does not resolve its position inside the cell; it applies to PEC only (thin dielectric layers enter the averaged materials above).

**Interfaces between normal materials.** Each DOF receives a diagonal effective material. For the electric DOF along $x_i$ with interface normal $\hat{n}$,

$$
\varepsilon_{ii} = n_i^2\, \varepsilon_\perp + (1-n_i^2)\, \varepsilon_\parallel ,
$$

with the harmonic average $\varepsilon_\perp$ along the primal edge and the area-weighted arithmetic average $\varepsilon_\parallel$ over its dual face ($\sigma$ likewise, $\mu$ with primal and dual exchanged). It is the diagonal of the inverse of the smoothing tensor of [Farjadpour et al., 2006](https://doi.org/10.1364/OL.31.002972), $\tilde\varepsilon^{-1} = \mathbf{P}\langle\varepsilon^{-1}\rangle + (\mathbf{1}-\mathbf{P})\langle\varepsilon\rangle^{-1}$, with the averages taken along the edge and over the dual face instead of a voxel. Farjadpour et al. show that neglecting the off-diagonal terms loses the quadratic convergence at interfaces oblique to the grid.

**Geometry data.** The geometry engine (`conformal_method`) describes every cut edge and face by its parts in each region, with their length or area fractions and the interface normal; the metrics and materials above are computed from these fractions alone. An edge can therefore hold several interfaces: a layer thinner than a cell, even one between two node planes, enters $\lambda_e$ and the harmonic average $\varepsilon_\perp = \left(\sum_r f_r/\varepsilon_r\right)^{-1}$ along the edge with its length fraction $f_r$. Only pieces shorter than 10 % of an edge between the surfaces of two different solids are removed, since they arise from coincident walls (the same wall triangulated twice). A region holding more than half of an edge holds its midpoint, which gives the material of an uncut dual face crossed by a cut edge.

**Limits.** The face areas use the straight line between the cut points of the face edges, i.e. at most one interface per edge; a face pierced by an edge or tip of a solid, or crossed by two separate pieces of a surface, gets an approximate area. Faces around a gap between two conductor nodes would therefore keep their full area, so a normal layer inside such an edge is not listed and the gap stays closed. Edges with thinner structures are reported as `thin feature` in a warning, and edges where the STL crossings disagree with the point classification (e.g. open surfaces) as `inconsistent`. `solver.plot_mesh_materials()` marks both. Dual edges are only traced between normal materials whose end nodes differ, so a layer inside a dual edge, or a dual edge passing through a solid with both end nodes outside it, is not seen and not reported. Likewise, an object that no primal edge passes through (a wire or particle thinner than a cell in at least two directions, lying between the grid lines) is not seen by the ray tracing, neither filled nor reported. Off-diagonal material terms are neglected, and SIBC is not yet supported in conformal mode.
