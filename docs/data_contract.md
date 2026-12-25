> English translation of [data_contract_ru.md](data_contract_ru.md) (the Russian original is the master; translated 2026-12-25).

# Formats and the reference problem, version 3

This document describes the formats of the current scheme: local contact of
the tail ends with the mid surface `M` and a free lipid number. The structural
file types are defined in the [JSON Schema](../src/membrane/schema.json), and
the configuration of the reference problem is in
[reference_pore.json](../examples/reference_pore.json).
The rules below complement the JSON Schema with checks of connectivity,
geometry and compatibility of conditions. The mathematics of the scheme is in
the [numerical scheme](bilayer_numerical_scheme.tex); the discarded earlier
approaches (wedge Jacobian, soft closure, SQP, pressure) are described in the
[model history](../development/model_history.md).

## Units and signs

All numerical data are stored as finite JSON numbers, with no strings carrying
unit suffixes. The `units` field in the configuration must be exactly
`{"energy":"kT","length":"nm","temperature_K":293}`. Here `kT`
means `k_B × 293 K = 4.04530157 × 10⁻²¹ J`; `k_B` is the exact value
`1.380649 × 10⁻²³ J/K`. Derived units follow from these two base ones:
force `kT/nm` (4.04530157 pN), contact multiplier (pressure) `kT/nm³`,
tension `kT/nm²`.
Angles are in radians; normals and directors are dimensionless.

| Field | Unit | Admissible value and meaning |
| --- | --- | --- |
| `material.B` | kT | Strictly positive splay stiffness; corresponds to `κ` in the numerical scheme. |
| `material.k_t` | kT/nm² | Strictly positive, tilt stiffness. |
| `material.K_a` | kT/nm² | Strictly positive stretching modulus of **one** monolayer; `30 kT/nm²` in the reference. |
| `material.J0` | nm⁻¹ | Any finite number, in the conventional sign of the spontaneous curvature: `J0 > 0` for lysolipids, `J0 < 0` for DOPC/DOPE. The director points from the head to the tail; the curvature `J_n = −∇ₛ·n` is positive for a micelle-like bend (heads on the convex side), so a positive `J0` favors `J_n > 0`. |
| `material.h0` | nm | Strictly positive nominal monolayer thickness. |
| `material.sigma_m` | kT/nm² | Non-negative tension of **one** monolayer; `σ_m a0` is the chemical potential per lipid acting on the lipid number. It is nonzero in the reference. |
| `numerics.delta` | nm | Strictly positive tolerance for the growth of the depth of transverse self-intersection of the neutral surface beyond its starting value (see "Pre-run checks and stopping criteria"). |
| `numerics.h_min` | nm | `0 < h_min < h0`; checked separately from the parameter `h0`. |
| `numerics.ell_excl` | nm | Strictly positive geodesic exclusion length for local neighbors in the self-intersection check. |
| `numerics.mesh_regularization_scale` | 1 | Optional non-negative multiplier of the mesh regularization; 1 by default, the value 0 switches it off. Needed to test the sensitivity of the solution to the numerical mesh calibration. |
| `numerics.midplane_spacing` | nm | Spacing of the generated mid surface `M` (≈ `h0`); `M` must not be finer than the tail-end mesh. |
| `numerics.midplane_bending` | kT | Virtual regularizing bending stiffness `κ_M` of the mid surface (not a physical modulus, not included in the physical energy); reference value `3`, influence on the physical energy < 0.1 kT. |
| `numerics.contact_rho0` | kT/nm⁴ | Penalty `ρ` of the augmented Lagrangian of the contact at the `contact` stage. |
| `numerics.contact_rho` | kT/nm⁴ | Penalty `ρ` at the `tighten` and `mesh_relax` stages. |
| `numerics.contact_max_outer` | 1 (integer) | Maximum number of outer contact iterations in one stage. |

The coordinates `X`, `Y`, the `M` nodes, the displacements `w`, radii and gaps
are measured in nm; areas in nm², energies in kT. The nodal gradient with
respect to `X` has the unit `kT/nm`, and the tangential gradient with respect
to the dimensionless `n` has the unit `kT`. The area strain `α` is not a
separate unknown (see below), so its stationarity gives no separate tolerance:
equilibrium is checked with **two** tolerances, on the gradient with respect
to `X` and to `n` (the gradients with respect to `w` and `s` are part of the
full vector driven by L-BFGS but have no separate tolerance).

The solver unknowns are: the nodes of the neutral surface `X`, the unit
directors `n`, the heights `w` of the mid-surface nodes `M`, and the
lipid-number scales `s` (`lipid_scale`), one for each connected mesh component
(monolayer sheet) or for each `lipid_region_*` group, if such groups are
specified in the mesh. All components exchange lipids with one reservoir at
the same `σ_m`. A pore has one component, and `lipid_scale` is stored as a
number; a tube has two (the outer and the inner monolayer), and `lipid_scale`
is a list in the order of first appearance of the component in
`mesh.triangles`.

The normal `N` points into the hydrophobic region: on the upper far field it
equals `(0,0,-1)`, on the lower one `(0,0,1)`. The order of the three vertices
of each triangle sets this orientation. In the state without tilt the unit
director coincides with `N`. The working monolayer energy is:

`∫Σ [B/2 (J_n − J0)² + k_t/2 |n − N|² − BJ0²/2] dA`, `J_n = −∇ₛ·n`.

Examples of the sign of `J_n`: the outer monolayer of a vesicle of radius `R`
has `+2/R`, the inner one `−2/R`; the outer/inner monolayer of a tube has
`±1/r`; the semi-toroidal rim of a pore of radius `ρ` contributes `+1/ρ`
across the rim.

The mesh is physical (material): the area of each triangle is tied to its
lipid content. The area strain per lipid
`α_T = A_T/(s A_{0,T}) − 1` is not a separate unknown but is computed for
each triangle from its current area `A_T`;
`A_{0,T}` is a fixed reference computed once from the initial mesh:
`A_{0,T} = A_T(X^0)/(1+α_∞)` (the division by `1+α_∞` is needed because the
generator already places the initial mesh at the equilibrium far-field strain,
see below). The global multiplier `s > 0` (equal to 1 in the initial state)
makes the lipid number free: the frame is fixed, while the lipids are
exchanged with a reservoir whose chemical potential is set by `σ_m`. The
stretching energy is a direct sum over faces, weighted by the **reference**
(lipid) area `s A_{0,T} = A_T/(1+α_T)` (splay and tilt are computed with the
same weight; the subtracted term `−B J0²/2` sits inside the splay density, so
a flat monolayer has zero energy for any `α`, and `α_∞` is set only by
`σ_m`):
`Σ_T s A_{0,T} K_a α_T²/2 − A_flat K_a α_∞²/(2(1+α_∞))`; per lipid this is
`a0 K_a α²/2`, monotone and convex on `α > −1`. Only `α_T > −1` is admissible;
this threshold holds automatically, since `A_{0,T} > 0` is fixed and
`α_T → −1` only as `A_T → 0`, which is rejected by the degenerate-triangle
check and prevented by the mesh-shape barrier (the stretching energy is
bounded as `α → −1` and is itself not a hard brake).

The thickness is computed, not read as an independent unknown.
`α_T` is lumped into nodes with the same area measure as `J_n`:
`α_i^lump = Σ(T∋i) A_T α_T / Σ(T∋i) A_T`,
`J_i^lump = Σ(T∋i) A_T J_T / Σ(T∋i) A_T`,
`h_i = h0 − h0 α_i^lump + h0² J_i^lump/2`, `Y_i = X_i + h_i n_i`.
In the whole 3D problem the tilt equals `n − N`. Discretely, the director is
compared with the edge normals `N_e` (the normalized area-weighted sum of the
normals of one or two faces of the edge) at the edge midpoints:
`∫_T |n − N|² ≈ A_T/3 Σ_(e=ij⊂T) |(n_i + n_j)/2 − N_e|²`, and not with a
constant face normal (error `O(ℓ²|∇n|²)`) nor with nodal normals (they
allow a free kink of the surface). The `tilt_norm` diagnostic is
`|n_i − N_i|` with the nodal normal `N_i`. The planar formula with
`∇(∇·n)` serves only as a check of the limiting case; replacing it by `∇²n`
without a vanishing in-plane curl is not allowed.

The tension acts on the lipid number, not on the area:
`σ_m a0 (N − N_flat) = σ_m [Σ_T A_T/(1+α_T) − A_flat/(1+α_∞)]`;
the factor `1/(1+α)` is not linearized. The area `A_Σ` is free. The uniform
far-field strain `α_∞` is the solution of `K_a α_∞ (1+α_∞/2) = σ_m`, i.e. `α_∞ = √(1+2σ_m/K_a) − 1`;
in the reference `α_∞ ≈ 3.3·10⁻³`. At `α ≡ α_∞` the sum of the stretching and
tension contributions equals `ω_∞(A_Σ − A_flat)` with
`ω_∞ = (K_a α_∞²/2 + σ_m)/(1+α_∞)`,
so the flat reference has zero excess energy. For a
symmetric flat reference `σ_bilayer = 2ω_∞`; a separate term
`−σ_bilayer πR²` is **not added**. `A_flat` is constant throughout the
calculation.

## Reference 3D pore

In the [configuration](../examples/reference_pore.json) the parameters are
separated by meaning: `geometry` sets the target geometric sizes and
constraints, `geometry_init` sets the analytic shape of the initial guess,
`mesh_resolution` sets only the mesh resolution, and `initialization.mode`
selects generation or import of the initial state. Thus the throat radius of
2 nm and the distance between the far planes belong to the target geometry,
while the width of the initial rim is set separately. In the reference the
half-distance between the neutral surfaces is `h0 = 1.5 nm`; since the
directors point into the bilayer, the terminal surfaces in the far field meet
on the mid plane `z = 0`.

The material values and the throat radius are specified by the user. The
geometric size of the outer frame, the shape of the initial state and the mesh
resolution are settings of the reference calculation that can be changed in
the config.

The generator creates **one** connected surface without a seam. In
cylindrical coordinates `r, θ, z` two flat parts lie at
`z = ±geometry.far_field_half_spacing`, from
`r = geometry.pore_radius + geometry_init.rim_radial_extent` to
`r = geometry.outer_radius`. The rim is parametrized by `0 ≤ φ ≤ π`:

`r(φ) = geometry.pore_radius + geometry_init.rim_radial_extent × (1 − sin φ)`,
`z(φ) = geometry.far_field_half_spacing × cos φ`.

Thus the throat at `φ = π/2` has `r = geometry.pore_radius`, `z = 0`
on the **neutral** surface. For equal `rim_radial_extent` and
`far_field_half_spacing` the initial meridional profile is a semicircle;
for different values it is a semi-ellipse. The outer rings have radius `24 nm`
and heights `±1.5 nm` in the reference. The nodes at the junctions of the rim
with the planes are shared; the period in `θ` is closed by the same nodes. The
initial director field on the rim is a smooth tilted field
`(1.3 sin φ, −cos φ)` (normalized, in the radial plane), and not the exact
normal of the semi-ellipse. The generator must check
`geometry.outer_radius > geometry.pore_radius + geometry_init.rim_radial_extent`,
positivity of the thickness (`h_i > h_min`) and the quality of the triangles;
inequalities between parameters alone are not sufficient for an admissible
state.
The initial area strain in all faces equals `α_∞` by the construction of
`A_{0,T}` (see above): without closure this is the stationary value, so
`α_T` changes only where the geometry is displaced.

Both meridional numbers divide one path from the upper outer ring through the
rim to the lower outer ring. They set the mesh density on the flat and curved
parts of this path; `azimuthal_intervals` sets the traversal around the pore.
The flat parts are refined toward the rim: the first radial segment at the
junction equals `rim_radial_extent·π/rim_meridional_intervals` (≈ the
meridional step of the rim), the following ones grow in a geometric
progression up to the outer ring; if the uniform step is already finer, the
uniform one is used. After generation the coordinates of all nodes are stored in 3D as `X=(x,y,z)`.

| Parameter | What it sets | Reference value |
| --- | --- | --- |
| `geometry.pore_radius` | Radius of the target **neutral surface** in the throat plane `z = 0`; not the radius of the terminal surface. Fixed by the boundary condition at the throat. | `2 nm` |
| `geometry.outer_radius` | Radius of each of the two fixed outer rings. | `24 nm` |
| `geometry.far_field_half_spacing` | Half the distance between the outer rings: their target planes `z = ±far_field_half_spacing`. For a closed far field it is set to `h0`, so that the terminal surfaces meet at `z = 0`. | `1.5 nm`, distance between the neutral surfaces `3 nm`; the terminal planes coincide at `z = 0`. |
| `geometry_init.rim_radial_extent` | Radial semi-axis of the ellipse that defines the rim of the **initial** state. It sets the radial reach from the throat to the junction with the flat part, but does not change the target heights of the outer rings. | `3 nm`; with the current half-spacing `1.5 nm` the initial profile is a semi-ellipse. |
| `mesh_resolution.flat_meridional_intervals` | Number of radial segments **on each** flat part of the meridian from `r = geometry.pore_radius + geometry_init.rim_radial_extent` to `r = geometry.outer_radius`, refined toward the rim (see above). | `20` on the upper and lower part: from `≈0.29 nm` at the junction to `≈2.2 nm` at the frame. |
| `mesh_resolution.rim_meridional_intervals` | Number of equal segments in the angle `φ ∈ [0,π]` along the curved part of the same meridian. Must be even so that the throat loop at `φ = π/2` consists of nodes. | `32`: step `π/32`. |
| `mesh_resolution.azimuthal_intervals` | Number of segments in the full turn `θ ∈ [0,2π)` on each ring. The node at `2π` is not duplicated: it coincides with the node at `0`. | `96`: step `2π/96 = 3.75°`. |

The numbers in `mesh_resolution` change the mesh resolution, not the given
continuous initial shape. With these values one obtains 73 rings of 96
vertices, i.e. 7008 vertices and 13 824 triangles when each quadrilateral is
split into two triangles. `geometry_init.rim_radial_extent`
affects only the initial shape; the target radius and height of the outer
rings are set separately in `geometry`.

The groups `outer_top` and `outer_bottom` are two true boundary loops.
`throat` is an interior loop of vertices and edges, **not** a boundary of the
surface. The coordinates of both outer rings are fixed at the starting state.
The directors of the upper ring are fixed at `(0,0,-1)`, of the lower at
`(0,0,1)`. At each throat node the cylindrical radius `2 nm` and the axial
coordinate `0 nm` are held exactly; the azimuthal coordinate remains free.
The fixed outer rings remove the three global translational and three
rotational zero modes. If in another calculation one of the two outer loops is
left free, natural boundary conditions act on it; the other constraints must
still remove the six rigid modes. There is no pressure (volume work
`P·V`) in the current model.

## Tube (`generate_tube`)

A cylindrical bilayer along the `z` axis: two coaxial monolayer sheets without
a pore, the outer one with director `−e_r` and the inner one with `+e_r`.
These are two disconnected mesh components, each with two boundary rings at
`z = ±tube_length/2`: the groups `outer_leaflet_bottom`, `outer_leaflet_top`,
`inner_leaflet_bottom`, `inner_leaflet_top`. There is no `throat` group.

| Parameter | What it sets | Reference (`examples/reference_tube.json`) |
| --- | --- | --- |
| `geometry.tube_radius` | Radius `R` of the initial mid surface `M0` (a cylinder). The radii of the neutral surfaces `r_out`, `r_in` are chosen so that the initial tail ends of both sheets lie at `r = R`: `r ∓ h = R`, `h = h0(1−α_∞) ± h0²/(2r)`. Must exceed `2 h0`. | `10 nm` |
| `geometry.tube_length` | Length `L` of the tube. | `30 nm` |
| `mesh_resolution.axial_intervals` | Number of equal segments in `z`; the diagonals of the quadrilaterals alternate by rows (no helical asymmetry). | `30` |
| `mesh_resolution.azimuthal_intervals` | Number of segments in a turn, the same for both sheets. The tail-end step `2πR/azimuthal_intervals` must not be finer than `midplane_spacing`. | `48` |

`M0` is a cylinder of radius `R` with outward normals, longer than the tube by
`midplane_spacing` at each end, with a triangular lattice of step
`midplane_spacing`. Its nodes move radially, so `M` remains a graph over `M0`
for any change of radius smaller than `R`. The command
`membrane midplane` (plane fitting) does not apply to the tube.

At the ends, in the reference each ring slides along its radial rays
(`radial_slide`: `z` and the angle are fixed, the radius is free), and the
directors are strictly radial (`fix_director_radial`: outward for the inner
sheet, inward for the outer one). The fixed angle removes the rotation about
`z`; shifts along `z` and across the axis are removed by the fixed `z` and
angles.

The tube has no flat analogue with the same frame, so `A_flat = 0`: the
stretching and tension energies are absolute (`F_σ = σ_m a0 N`). Then
`F_phys` is comparable between tubes of different radii and with a tube with a
pore of the same length. The splay energy of the initial cylinder equals
`2πBL/R` up to the mesh accuracy: the bending stiffness of the bilayer is
`2B`, and the `J0` contributions of the two sheets cancel.

### Tube with a pore

The optional block `geometry.pore: {radius, rim_extent}` cuts a pore in the
tube wall, centered on the `+x` axis at `z = 0`. Both sheets are then joined
by the rim, and the mesh consists of one component.

The pore radius is defined by projection. The throat is the loop on which the
neutral surface crosses the mid cylindrical surface of radius `R_t`, and
`pore.radius` is the distance of the throat points from the pore axis. The
throat lies on the intersection of two cylinders:
`(x, y, z) = (√(R_t² − r_p² cos²ψ), r_p cos ψ, r_p sin ψ)`.
The boundary condition `fix_cylinder_intersection` (`center`, `tube_axis`,
`pore_axis`) holds it there exactly; the radii are taken from the initial
position of the throat, and for each node only the angle `ψ` is free. Other
definitions of the radius (geodesic, by perimeter) differ by `O((r_p/R_t)²)`:
for `r_p = 1.5`, `R_t ≈ 7.5 nm` this is less than 1%. `R_t` is not optimized:
if the throat can slide along the pore axis, it moves toward one of the sheets
and the neck behind it narrows (an instability); the mid surface `M` in the
pore opening carries no tails and cannot hold the throat.

The initial geometry is taken from a converged tube without a pore:
`initialization.base_run` is the directory of its run (relative to the
configuration, with the same `tube_length`). From the last state one takes the
radii `r_out`, `r_in` of the sheets and `R_t` of the tail ends, averaged over
the central half of the tube; if the mean radius of a sheet varies along the
length by more than `0.15 nm`, `init` refuses. Without `base_run`,
`geometry.tube_radius` is required (radii as for a tube without a pore). The
tube ends in the reference are fully fixed (`fix_position` +
`fix_director_radial`), like the frame of the flat pore. The pore energy is
`F_phys` minus `F_phys` of the tube without a pore built by the same
generator with the same ends (`examples/reference_tube_fixed.json`).

The mesh is built on the unrolled cylinder `(p = R_t θ, z)` for each sheet:
the rectangular tube mesh without a square of `pore_patch_intervals` (even
`m`) cells around the pore, and a patch of rings: the circle of the junction
with the rim `ρ = pore.radius + pore.rim_extent` and polar rings of `8m`
nodes, one 2:1 refinement ring, and rings that transition linearly from the
circle to the square (only the last ring, lying on the mesh lines, becomes
square). The rim is a semi-ellipse of `rim_meridional_intervals` (even) rings
of `8m` nodes, as in `generate_pore`. Lipid number: the groups
`lipid_region_outer` and `lipid_region_inner` (`face_region`) are a sheet
together with its half of the rim up to the throat; each has its own `s` at a
common `σ_m`.

## Version 3 files

All paths in the configuration and the manifest are relative to the directory
of the file that contains them. Absolute paths and leaving this directory via
`..` are forbidden. The writer module creates files atomically, so that an
incomplete checkpoint does not appear in the manifest. Identifiers are strings
of Latin letters, digits, `_`, `.` and `-`, starting with a letter. They do
not depend on the order of arrays and do not change between states. A repeat
of any ID in its namespace is an error.

| File | `format` | Contents |
| --- | --- | --- |
| Source configuration | `membrane.config` | `version: 3`, units, material, target `geometry`, initial `geometry_init`, `mesh_resolution`, initialization mode, numerical parameters, boundary conditions, tolerances, result directory. |
| `mesh.json` | `membrane.mesh` | `mesh_id`, vertex IDs, oriented triangles with IDs and groups with IDs. Coordinates are not stored in this file. |
| `states/<state_id>.json` | `membrane.state` | `mesh_id`, `state_id`, for **each** vertex `id`, `X`, unit `n` and (for a checkpoint) the contact multiplier `contact_lambda` (kT/nm³); at the state level (for a checkpoint) `lipid_scale` `s` and the mid-surface displacements `midplane_w` (nm, one per `M` node); computed nodal and triangle fields, including the derived area strain `alpha` (`> −1`, lumped into nodes and by faces). The same format is used for an imported initial state and a checkpoint; if `lipid_scale`/`midplane_w` are absent, `s = 1`, `w = 0` are taken. |
| `reference.json` | `membrane.reference` | The immutable `A_flat` and the ID of the source state. |
| `trajectory.json` | `membrane.trajectory` | Ordered references to states, stages, iterations, energies, diagnostics (including `contact_rho`, `contact_gap_max`, `lipid_scale`), final status and stop reason; the `midplane_file` reference. |
| `midplane.json` | `membrane.midplane` | `mesh_id` and the reference mid surface `M0`: `vertices` (list of `[x,y,z]`) and consistently oriented non-degenerate `triangles` (index triples). For `generate_pore` a ring in the plane `z = 0` with step `numerics.midplane_spacing` is built; on import `initialization.midplane_file` is given (for example, built by the `membrane midplane` command, see below). |

The result directory contains a normalized copy of the input `config.json`,
`mesh.json`, `reference.json`, `midplane.json`, `trajectory.json` and
`states/initial.json`; subsequent states are written to `states/`. The
manifest field `config_file` points to the copy of the configuration, so that
viewing and resume use the same parameters. In this copy `output_directory`
equals `"."`, and in import mode the paths `mesh_file`, `state_file`,
`midplane_file` are replaced by copies inside the directory (`mesh.json`,
`states/initial.json`, `midplane.json`).

The mid surface `M` is stored as the reference `M0` (`midplane.json`) and the
heights `w` in each state: `M_k = P0_k + w_k ν0_k`, where `ν0_k` is the fixed
normal of `M0` at the node. The nodes move only along these normals, so the
triangles of `M` do not degenerate in the plane and `M` remains a graph over
`M0`. `M` need not be flat. The mesh of `M` must not be finer than the
tail-end mesh (step ≈ `h0`).

The command `membrane midplane CONFIG --out FILE [--state STATE]` builds `M0`
from the tail ends `Y` of the state from the configuration (or of an
explicitly given `STATE`): a triangular lattice with step
`numerics.midplane_spacing` on the best-fit plane of `Y` (PCA), the node
heights being the local weighted average of the heights of `Y`, with harmonic
filling where there are no tail ends. The command refuses if any tail end
projects outside the constructed surface. Geometries that are not a graph over
a single plane (strongly curved bilayers, vesicles) require their own `M0`.

For a generated pore `A_flat` is the sum of the vector areas of the two outer
boundary contours, i.e. the area of the flat sheets with the **same
polygonal** frame (not `2π R²`: the area deficit of the inscribed polygon
would give a spurious contribution `σ_m ΔA`). For imported geometry
`initialization.A_flat` is given explicitly and is not derived from the area
of the current mesh surface. For a tube `A_flat = 0` (see "Tube").

An imported state may contain only `X` and `n`: `alpha` is a computed field,
like the others; all computed fields are recomputed at `init`. States created by the program store
for each node `J_n_lump`, `alpha`, `h`, `Y`, `tilt_norm`, and for each
triangle `area`, `N`, `J_n`, `alpha`, `quality`. If a computed field is present in an import, it is
checked against the result of the recomputation; the program does not accept
it as a source of truth. The visualizer marks an absent field as absent,
without replacing it by zero. `mesh_id` must be the same in all files of one
calculation.

The manifest may exist right after `init`: the first record has
`stage: "initial"`, `iteration: 0`, `energy: null`, `status:
"initialized"`. In the diagnostics `null` means "not computed", and zero is a
measured zero. After the solver is run each `energy` value contains
`membrane_excess`, `stretch`, `tension`, `contact`, `midplane`, `mesh` and
their sum `total` in kT. The physical energy is
`F_phys = membrane_excess + stretch + tension + tail_bend`
(`tail_bend` is the tail bending energy of the curved law, 0 for linear);
`contact` (the contact multiplier and penalty), `midplane` (`E_M`) and `mesh`
(`E_mesh`) are numerical contributions not included in it. The statuses are: `initialized`, `running`, `converged`,
`failed`, `interrupted`. Terminal statuses require a non-empty
`stop_reason`; `converged` is admissible only when all the criteria below are
met. For `running`/`initialized` the reason is `null`.

## Boundary rules

Conditions are applied to the vertices of a group; for `boundary` and
`interior_loop` the group additionally lists edges. Groups may overlap if
their conditions are compatible. The axis of a cylindrical condition is the
unit vector `a`, the center is `c`; `r = |(X−c) − a(a·(X−c))|`, the axial
coordinate is `a·(X−c)`.

| `type` | Condition or energy |
| --- | --- |
| `fix_position` | Rigidly fixes the listed Cartesian components of each `X_i`; `value: "initial"` takes them from the source state. |
| `fix_director` | Rigidly sets the unit vector `n_i`. |
| `fix_cylindrical` | Rigidly sets `r_i = radius` and the axial coordinate `axial_coordinate` on the loop. |
| `radial_slide` | The node moves only along its initial radial ray from the axis: the axial coordinate and the angle are fixed, `r_i` is free (one degree of freedom per node). Incompatible with `fix_position` and `fix_cylindrical` on the same node. |
| `fix_cylinder_intersection` | The throat of a pore in the tube wall: the node lies on the intersection of the tube cylinder (axis `tube_axis`) and the pore cylinder (axis `pore_axis` ⟂ `tube_axis`, through `center`), on the `+pore_axis` side. Both radii are taken from the initial position of the group nodes and must coincide for all nodes; only the angle about the pore axis is free. |
| `fix_director_radial` | Rigidly sets `n_i = ±e_r` (`orientation`: `outward` or `inward`), without axial and angular components. The node must have `radial_slide` or a fully fixed position, otherwise `e_r` would change together with `X_i`. |

## Local contact and regularizations

Pore closure is a local contact of the tail ends `Y_i = X_i + h_i n_i` with a
common mid surface `M` (the section "Middle surface and local
contact of the tail ends" in the [numerical scheme](bilayer_numerical_scheme.tex)): each point
`Y_i` of both monolayers must lie on `M` (no voids and no overlap of the
tails). The signed gap `g_i` is measured to the plane of the face of `M`
that contains the projection of `Y_i` onto `M0`, and the condition `g_i = 0`
is imposed by the nodal augmented Lagrangian `Σ_i W_i (λ_i g_i + ρ/2 g_i²)`,
`W_i` being the lumped reference area of the node. No correspondence between
the nodes of the two monolayers is introduced. After the inner solve,
`λ_i ← λ_i + ρ g_i`, but only if the solve accepted at least one step, the
`contact_gap` tolerance is not yet met and this is not the last inner solve of
the stage; therefore the saved state is stationary for the multipliers
recorded with it. Physically `λ_i` is the pressure between the monolayers.

Two numerical regularizations are not part of `F_phys`:

- `E_mesh` is the conformal (MIPS) distortion of the shape of each triangle
  relative to the starting one, `γ Σ_T A_T(X⁰)(tr C/(2 det F) − 1)` (the weight is the starting area of the face) with
  `γ = 0.1 k_t w_mesh numerics.mesh_regularization_scale`. It is zero
  for any similarity of the triangle (independent of area and position) and
  grows as `~1/quality` upon degeneration, i.e. it serves as a smooth barrier.
- `E_M` is the bending of the mid surface `κ_M/2 Σ_k A_k (Δw)_k²` with the
  cotangent Laplacian, applied **only** to the `M` nodes that carry less than
  one monolayer of tail ends (beyond the hydrophobic edge of the pore and
  beyond the frame). The set of nodes is recomputed at the beginning of each
  outer iteration and is unchanged within the inner solve. On these nodes the
  natural (Neumann) Laplacian is used, so the load-bearing part of `M` receives
  no bias. `κ_M = numerics.midplane_bending` is a virtual regularization
  parameter, not a physical modulus.

## Pre-run checks and stopping criteria

Before generation/import the JSON Schema check is performed; an unknown
version, a missing field, an extra field, a string instead of a number, an
unknown unit, `NaN`/`Infinity` and an incompatible range are rejected. Then
the consistency checks are performed:

1. All paths and `mesh_id` are consistent; IDs are unique and references
   resolve. Triangles contain three distinct nodes and form one connected
   oriented surface with two outer loops. Neighboring triangles use the
   common edge in opposite directions. `boundary` marks only true free edges,
   `interior_loop` only interior ones; in the reference the names and
   composition of the three loops are mandatory.
2. The initial directors are unit to within the reading error and are
   consistent with the constraints. The triangle normals point into the
   hydrophobic region. Areas are positive; `h_i > h_min`, and not `h_i ≥ 0`.
3. The mid surface `midplane.json` has the same `mesh_id`, the triangle
   indices refer to existing nodes, the triangles are non-degenerate,
   consistently oriented and not repeated.
4. The following are checked: incompatible hard conditions at a shared vertex,
   double holding of the radius, incorrect unit axes/directors, conditions on
   missing groups, `h_min ≥ h0`, and the absence of
   constraints on the six rigid modes.
   In both modes the outer rings must correspond to
   `geometry.outer_radius` and `geometry.far_field_half_spacing`; the throat must
   correspond to `geometry.pore_radius`. For `generate_pore` the initial
   profile is built from `geometry_init.rim_radial_extent`; also checked is
   `geometry.outer_radius > geometry.pore_radius + geometry_init.rim_radial_extent`.
   For `import` the required boundary groups and values are checked against
   the imported mesh and state.

`quality = 4√3 A/(l₁²+l₂²+l₃²)` for each neutral triangle:
it equals 1 for an equilateral one and tends to 0 upon degeneration. The
conditions of an acceptable result are set by the independent `tolerances`
fields:

| Tolerance field | Diagnostic and criterion |
| --- | --- |
| `force` (kT/nm) | Maximum norm of the reduced gradient over the free coordinates ≤ tolerance. |
| `director_torque` (kT) | Maximum norm of the gradient tangent to the sphere of the unit director ≤ tolerance. |
| `director_unit` (1) | `max_i ||n_i|−1| ≤` tolerance. |
| `boundary_position` (nm) | Maximum residual of the fixed coordinates ≤ tolerance. |
| `boundary_director_angle` (rad) | Maximum angle with the prescribed director ≤ tolerance. |
| `boundary_radius` (nm) | Maximum residual of the radius and of the axial coordinate of `fix_cylindrical` ≤ tolerance. |
| `thickness_margin` (nm) | `min_i(h_i−h_min) ≥` positive margin. |
| `min_triangle_quality` (1) | `min_T quality_T ≥` threshold. |
| `contact_gap` (nm) | `max_i |g_i| ≤` tolerance of the contact of the tail ends with the mid surface. |

Diagnostics without a tolerance (recorded only, in each checkpoint):
`tail_fold_count`, `tail_fold_area` are folds of the tail ends of one
monolayer: the number of triangles for which the oriented area of the
terminal triangle `Y`, projected onto the normal of the mid surface `M`
(directed like the neutral face, `Midplane.leaflet_normals`), is
less than `−0.1 A_T`, and the total negative area in nm²; `lipid_scale` and
`contact_rho`.

In the reference configuration the tolerances are: `force` `0.03 kT/nm`,
`director_torque` `0.03 kT`, `contact_gap` `0.01 nm`,
`thickness_margin` `10⁻⁴ nm`, `min_triangle_quality` `0.05`.

At **each trial step** `h_i > h_min`, `quality_T ≥ min_triangle_quality` and a
nonzero director length are checked;
moreover, the displacement of each node is limited to a fraction `0.1` of the
length of its shortest starting edge (a CFL limit on the step), so that the
surface cannot "jump" through itself in one step. An inadmissible trial step
is reduced by the line search. After each inner solve the self-intersection of
the **neutral** surface `X` is checked: `self_intersections` is the
number of transverse intersections of pairs of triangles whose geodesic
distance on the starting mesh is larger than `ell_excl` (coplanar
coincidences and touchings are not counted); `intersection_depth_max` is the maximum
local transverse depth of such an intersection in nm. If the depth has grown
beyond the starting one by more than `numerics.delta`, the calculation stops
with the reason `self_intersection_detected` and status `failed`. The check is
made on `X`, not on the tail ends: in a closed pore the tail ends of the two
monolayers by construction meet on `M`. A stop with unmet
tolerances has status `failed`.

## Solver

The commands `membrane solve <directory>` and `membrane resume <directory>`
work with an already created `init` directory. The parameter
`--max-iterations-per-stage` limits the number of L-BFGS steps of one inner
solve (100 by default). The sequence of stages is `STAGES` in
`src/membrane/optimizer.py`:
`contact` (`w_mesh=1`, `ρ=contact_rho0`), `tighten` (`w_mesh=1`,
`ρ=contact_rho`), `mesh_relax` (`w_mesh=1`, `ρ=contact_rho`); each
stage is an outer contact loop of up to `contact_max_outer` iterations; in the
reference `contact_rho0 = 10`, `contact_rho = 100 kT/nm⁴`,
`contact_max_outer = 6`.
The outer loop of a stage ends earlier if all tolerances are met or the inner
solve has accepted no step. The inner solve is L-BFGS
(history of 10 pairs) with an Armijo line search over all variables `X`, `n`,
`w`, `s`; it stops when the `force` and `director_torque` tolerances are met
or at the iteration limit. A stop of the inner solve does not interrupt the
calculation: the state and the multipliers are passed to the next stage, and
the final status is determined from the last checkpoint. After each stage the
state (with `contact_lambda`, `midplane_w`, `lipid_scale`) and a trajectory
record are saved.
The actual regularization weight at a stage equals
`γ = 0.1 k_t w_mesh numerics.mesh_regularization_scale` (the conformal energy of the triangle shape, see the numerical scheme); the multiplier changes
neither the thickness nor the physical energy terms. Changing this weight
makes it possible to check whether the obtained shape is determined by the
numerical calibration of the mesh.

`resume` reads and rechecks the last saved state together with
`reference.json`; a corrupted computed field is rejected. A normal calculation
does not rewrite the reference file, but the version 3 format does not contain
its checksum and does not prove the absence of an external modification.
After `running` or `interrupted` the continuation starts with the stage
following the last recorded checkpoint: unrecorded iterations of the
interrupted stage are not considered performed. After `failed` the last
recorded stage is repeated to give it a larger iteration budget.
The final stage is repeated if necessary. The L-BFGS history is reset at the
beginning of each stage, and the directors are renormalized, so a continuation
from a checkpoint repeats the continuous path (up to rounding).

The optional flag `--trace-iterations` adds the file
`optimizer_trace.jsonl`. Each line is a separate JSON object with the field
`event`: `run_start`, `stage_start`, `iteration` (after each accepted
step), `line_search_failed`, `contact_outer` (after each outer
iteration: `outer_iteration`, `contact_rho`, `contact_gap_max`,
`energy_physical`), `stage_end`, `run_end`. The `iteration` record contains
the iteration number within the stage, the line-search step length `alpha`,
the direction type (`lbfgs` or `steepest`), the number of line-search
evaluations, the step norm, the maximum node displacement, the maximum
director rotation, the energy change, the objective energy `energy_total`, the
physical energy `energy_physical`, `force_max`, `director_torque_max`,
`contact_rho`, `contact_gap_max`, `lipid_scale` and the KKT residuals. Records
are appended on resume, so the iteration numbers within a stage are counted
anew after each `run_start` marker. In the reference with the linear
thickness law `energy_physical` equals `membrane_excess + stretch + tension`.

`trajectory.status` is a strict criterion: all `tolerances` on the
last checkpoint of the `mesh_relax` stage. `trajectory.kkt` is written
at the end of a run: the residuals `force_max` and `director_torque_max`,
recomputed from the gradient in the final state, and the status
`converged`/`failed` by the same tolerances; `not_evaluated` means that the
`mesh_relax` stage has not yet been reached. For `failed` the list of unmet
tolerances (`unmet: ...`) is appended to `stop_reason`.

The reference pore `r_p = 2 nm` with the configuration
[reference_pore.json](../examples/reference_pore.json) on the 20/32/96 mesh
converges (`converged`) in about 50 s; `F_phys ≈ 73 kT`, the limit under mesh
refinement `≈ 72.6 kT`, the edge line tension `≈ 39 pN` (before the
`J0` sign fix of 2026-10-28 it was 15.6 kT and 14 pN). The methodology,
mesh convergence and sensitivity checks with respect to the regularizations
are in the [optimization log](../development/optimization_log.md).
