# Membrane model: 3D solver

**English** | [Русский](README.ru.md)

> **Note.** The main reports in `docs/` and the experiment reports
> (`report_inclusion_DOPC`, `report_prism`) have English versions; the
> Russian originals (the master copies) are kept next to them as `*_ru.*`.
> Development notes (`development/*.md`, the optimization log, archive,
> MD-analysis notes) are currently in Russian only.

The package computes the equilibrium shape of a three-dimensional lipid
bilayer membrane with a pore. It builds or imports a mesh of the neutral
surface and a director field, computes the thickness and the tail ends,
checks the geometry, minimizes the energy (splay, tilt, stretching and
tension) and shows the progress of the run in a browser. The pore is closed
by local contact: the tail ends of both monolayers lie on a common
optimized mid surface `M`. There is no pressure (`P·V` work) in the model.

The input and output JSON files are defined in detail in the
[data contract](docs/data_contract.md), format constraints are in the
[JSON Schema](src/membrane/schema.json) (format version 3), and the
mathematics is in the [numerical scheme](docs/bilayer_numerical_scheme.tex).

## Input

For a first run, use the ready-made configuration
[examples/reference_pore.json](examples/reference_pore.json). It specifies:

- material parameters and units, including the monolayer stretching modulus
  `K_a = 30 kT/nm²`;
- the throat radius `2 nm`, the outer radius `24 nm` and the half-distance
  between the far planes `1.5 nm`;
- the size of the initial rim and the mesh resolution;
- the constraints on the outer rings and the throat condition;
- numerical parameters: the minimum thickness `h_min`, the spacing and the
  virtual bending stiffness of the mid surface, the per-stage contact
  penalties, the self-intersection check parameters;
- convergence tolerances;
- the mesh generation mode and the output directory.

To change a run, copy the configuration and edit the copy. For example:

```bash
cp examples/reference_pore.json examples/my_pore.json
```

`output_directory` is relative to the configuration's directory. By default
it is `reference_pore_run`, so for `examples/my_pore.json` the result will
appear in `examples/reference_pore_run`. Choose another name, e.g.
`my_pore_run`, if you need to keep a separate result.

Instead of generating a mesh you can import one, see
[Importing a ready-made mesh](#importing-a-ready-made-mesh-optional).

### Tube

[examples/reference_tube.json](examples/reference_tube.json) defines a
cylindrical bilayer without a pore (`initialization.mode: "generate_tube"`):
mid-surface radius `10 nm`, length `30 nm`, a 30 × 48 mesh for each of the
two leaflets (2976 nodes). The end rings slide radially (`radial_slide`:
`z` and the angle are fixed), and their directors are strictly radial
(`fix_director_radial`). Each leaflet has its own lipid-number scale `s` at
a common `σ_m`, and `A_flat = 0`, so `F_phys` is absolute and comparable
between radii. Definitions are in the "Tube" section of the
[data contract](docs/data_contract.md). The commands are the same:

```bash
uv run membrane init examples/reference_tube.json
uv run membrane solve examples/reference_tube_run
```

The radius is a soft collective mode: its force is spread over all nodes,
and the per-node tolerance `force = 0.03` is met before the radius has
relaxed. Relaxing the radius requires a tolerance of about `0.001`. The
triangle-shape regularization penalizes anisotropic stretching of the mesh
and slows down large changes of the radius; check for this
(`numerics.mesh_regularization_scale`).

### Tube with a pore

[examples/reference_tube_pore.json](examples/reference_tube_pore.json) is
the same tube with a pore of radius `1.5 nm` in the wall. The initial
geometry is taken from the converged tube without a pore
(`initialization.base_run: "reference_tube_run"`); the edges are fixed. The
pore energy is the difference with
[examples/reference_tube_fixed.json](examples/reference_tube_fixed.json)
(the same tube from the same generator, without a pore):

```bash
uv run membrane solve examples/reference_tube_run --max-iterations-per-stage 400
uv run membrane init examples/reference_tube_pore.json
uv run membrane solve examples/reference_tube_pore_run --max-iterations-per-stage 400
uv run membrane init examples/reference_tube_fixed.json
uv run membrane solve examples/reference_tube_fixed_run --max-iterations-per-stage 400
```

The definition of the pore radius (projected, with the throat on the
cylindrical mid surface) is in the "Tube with a pore" section of the data
contract.

## Step-by-step run

You need `uv` and Python 3.10 or newer. Run the commands from the
repository root.

1. Install the dependencies and the package into the project environment:

   ```bash
   uv sync
   ```

2. Validate the configuration. For a generated mesh this command also
   builds the geometry in memory and checks it, but does not create the
   output directory:

   ```bash
   uv run membrane validate examples/reference_pore.json
   ```

   A successful response reports the number of nodes and triangles and the
   minimum thickness. On error the command names the invalid field or
   geometric condition.

3. Create the initial state:

   ```bash
   uv run membrane init examples/reference_pore.json
   ```

   The command creates the directory `examples/reference_pore_run`. An
   existing directory is not overwritten. The `--force` flag replaces it if
   it contains the package's `trajectory.json` (including one written by an
   older format version):

   ```bash
   uv run membrane init examples/reference_pore.json --force
   ```

4. Validate the written result:

   ```bash
   uv run membrane validate examples/reference_pore_run
   ```

   The response contains the status `initialized` and the number of
   validated states.

5. Open the initial configuration in a browser:

   ```bash
   uv run membrane view examples/reference_pore_run --port 8765
   ```

   The server listens on `127.0.0.1` only; the page is at
   [http://127.0.0.1:8765](http://127.0.0.1:8765). Stop it with `Ctrl+C`.
   Add `--no-browser` if the browser should not be launched automatically.
   No external libraries or internet access are needed. The server does not
   modify the run directory.

6. Run the optimization. Pore closure is a local condition: the tail ends
   `Y = X + h n` of both monolayers must lie on a common mid surface `M`
   (`midplane.json`), which is itself optimized. The condition is imposed at
   every node with an augmented Lagrangian; the lipid number is free (a
   scale `s` for every connected leaflet of the mesh, a common reservoir
   with chemical potential `σ_m`).
   There is no correspondence between the nodes of the two monolayers, and
   `M` need not be flat. There are three stages: `contact` (penalty
   `ρ = contact_rho0 = 10`), `tighten` (`ρ = contact_rho = 100`) and
   `mesh_relax` (same `ρ`, same mesh-regularization weight); each is an
   outer loop of contact-multiplier updates (up to `contact_max_outer`
   iterations):

   ```bash
   uv run membrane solve examples/reference_pore_run
   ```

   After every stage a validated checkpoint is written (together with the
   contact multipliers, `M` and `s`). The number of L-BFGS iterations of one
   inner solve is set by `--max-iterations-per-stage N` (default 100).
   Running `solve` again on a started run is rejected; `solve --force`
   discards the checkpoint and starts over from the initial state.
   Resuming from the last checkpoint:

   ```bash
   uv run membrane resume examples/reference_pore_run --max-iterations-per-stage 200
   ```

   The L-BFGS history is reset at the beginning of every stage and the
   directors are renormalized, so resuming from a checkpoint reproduces an
   uninterrupted run.

   `--trace-iterations` writes `optimizer_trace.jsonl`: after every accepted
   step, the objective and physical energy, the line-search step, the
   residuals, `contact_gap_max`, `lipid_scale`; after every outer
   iteration, a `contact_outer` record.

   `trajectory.status = converged` means that all tolerances are met: the
   force and the director torque (`0.03 kT/nm`, `0.03 kT` in the reference),
   the contact gap `contact_gap` (`0.01 nm`), thickness and triangle quality.
   The physical energy is `F_phys = membrane_excess + stretch + tension +
   tail_bend` (`tail_bend` is nonzero only for the curved law), without the
   contact multipliers and the numerical regularizations: the conformal
   triangle-shape energy `mesh` and the bending of the free part of `M`,
   `midplane`. The reference pore `r_p = 2 nm` on the 20/32/96 mesh
   converges in about 50 s, `F_phys ≈ 73 kT`; the mesh-refinement limit is
   `≈ 72.6 kT`, the edge line tension `≈ 39 pN` (before the `J0` sign fix
   of 2026-10-28 it was 15.6 kT). Mesh convergence and checks are described
   in the [optimization log](development/optimization_log.md).

## Output

The output directory contains:

```text
examples/reference_pore_run/
├── config.json
├── mesh.json
├── reference.json
├── midplane.json
├── trajectory.json
└── states/
    └── initial.json
```

- `config.json`: a normalized copy of the configuration for viewing and
  resuming the run.
- `mesh.json`: stable vertex and triangle IDs, their orientation and the
  groups `outer_top`, `outer_bottom`, `throat`. Coordinates are not stored
  here.
- `states/initial.json`: coordinates `X`, unit directors `n`, the
  per-lipid area strains `alpha` and the recomputed fields: splay `J_n`,
  the averaged nodal splay, the thickness `h = h0 − h0·α + h0²·J_n/2`
  (`J_n = −∇ₛ·n`), the terminal points `Y = X + h n`, tilt and geometric
  diagnostics.
- `reference.json`: the fixed reference area `A_flat` (the vector area of
  the two outer boundary loops, i.e. of flat leaflets with the same
  polygonal frame).
- `midplane.json`: the reference mid surface `M0`; the normal displacements
  `w` of its nodes are stored in the states (`midplane_w`).
- `trajectory.json`: the list of states and diagnostics and a reference to
  `midplane.json`. Right after `init` the status is `initialized` and the
  energy is `null`; after `solve` it holds the energy components (including
  the stretching `stretch` and the tension `tension`, which acts on the
  lipid number), the gradient norms, the contact gap, `lipid_scale`, the
  tail-fold and self-intersection diagnostics, the final status and the
  stop reason.
- `states/stepNNNNNN.json`: stage checkpoints with the same fields plus the
  contact multipliers `contact_lambda`, `lipid_scale` and `midplane_w`.

The reference configuration produces 7008 nodes and 13 824 triangles (the
flat parts are refined towards the rim). The minimum thickness is about
`1.490 nm`. The initial area strain at all nodes is `α∞ ≈ 3.3·10⁻³`, the
root of `K_a α∞ (1+α∞/2) = σ_m`. The generator sets a smooth tilted
director field on the rim rather than the exact normal of the
semi-ellipse. Any modified initial state is validated again for thickness
and triangle quality.

## Viewing the data

In the browser you can rotate and zoom the 3D model, change the opacity,
and show the neutral and terminal surfaces, the mid surface `M`, the
directors, the boundary groups and the constraints. The coloring options
include the thickness `h`, the area strain `α`, splay `J_n`, tilt and the
thickness margin `min(h_i) − h_min` per triangle. The legend shows the
formula, the range and the threshold. For a field not stored in the state
the interface reports it as "missing"; the value is not replaced with
zero.

The state list and the plots read `trajectory.json` without conversion.
Reload the page after the solver writes a new checkpoint. The buttons in
the "State" section save the current JSON and a PNG snapshot of the scene.
The diagnostics show the objective and physical energy, the gradients, the
contact gap `max|g|`, the lipid-number scale `s`, tail folds, and the
number and depth of self-intersections of the neutral surface.

## What is checked and what is not supported yet

`validate` checks the JSON Schema, references and IDs, mesh connectivity,
face orientation, the two outer loops and the inner throat, the boundary
conditions, unit directors, positive thickness (`h > h_min`), triangle
quality and the consistency of the mid surface `midplane.json`. For a run
directory it also checks all written states and the consistency of the
status with the tolerances.

Self-intersection is checked on the **neutral** surface `X` after every
inner solve: it counts transverse intersections of triangle pairs that are
farther apart than the geodesic length `ell_excl` on the initial mesh, and
their maximum depth. If the depth grows beyond the initial one by more than
`numerics.delta`, the run stops with status `failed`. Touching and
coincident coplanar patches are not detected by this test; between checks
the surface is kept from passing through itself by a limit on the per-step
node displacement (CFL). Tail folds of one monolayer (`tail_fold_count`,
`tail_fold_area`; the projection of the terminal triangle onto the normal
of `M`) are only recorded, without a tolerance.

Pressure (volume work `P·V`) is not supported: the configuration has no
such parameter.

## Importing a ready-made mesh (optional)

Instead of generating a mesh you can import a ready-made one with a
director field. In the configuration, set `initialization.mode: "import"`,
the relative paths `mesh_file`, `state_file` and `midplane_file`, and a
positive `A_flat`. The imported mesh must have vertex and face IDs,
oriented triangles and the groups `outer_top`, `outer_bottom`, `throat`.
The state only needs the coordinates `X` and a unit director `n` for every
vertex; the area strain `alpha` and the other fields are computed, and any
of them present in the file are recomputed and cross-checked. In import
mode, remove `geometry_init` and `mesh_resolution` from the configuration.
All paths in it are relative to the directory of the configuration file.

Import also needs a `midplane_file` with the reference mid surface `M0`
(with `generate_pore` it is built automatically during `init`, and this
step is not needed). It can be built from the tail ends `Y = X + h n` of
the state; `--state` builds `M0` from another state, e.g. a checkpoint:

```bash
uv run membrane midplane my_config.json --out midplane.json
uv run membrane midplane my_config.json --out midplane.json --state some_state.json
```

The command builds a triangular lattice with spacing
`numerics.midplane_spacing` on the best-fit plane of the tail ends (PCA)
and fails if any tail end projects outside its edge. `M` moves only along
the fixed normals of `M0` and must therefore stay a graph over `M0`; for
strongly curved bilayers `M0` has to be built by hand.

## Running the tests

```bash
uv run python -m unittest discover -s tests -v
```

The tests compare the analytic gradients (of the energy, the contact and
the `M` regularization) with central differences at several stages, check
that violated geometric and boundary constraints are rejected, and test the
self-intersection check, the construction and regularization of the mid
surface, and resuming after an interruption at a checkpoint boundary. A
regression test solves the reference pore on a reduced 10/16/48 mesh and
requires the status `converged`, a physical energy in the expected range,
a met contact tolerance, and no self-intersections or tail folds. In CI the
package is installed into a clean environment, then the tests and
`membrane validate` for the full reference configuration are run.

The optional field `numerics.mesh_regularization_scale` multiplies the
weight of the triangle-shape regularization (default 1, 0 disables it);
together with `numerics.midplane_bending` it is used to check the
sensitivity of the result to the numerical regularizations. The results of
these checks and of mesh convergence are in the
[optimization log](development/optimization_log.md). Historical notes on
retired schemes are in [development/archive](development/archive/).
