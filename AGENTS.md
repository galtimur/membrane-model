# Membrane-model conventions

For the current monolayer mechanics model, use the director-splay, tilt and
stretching functional

\[
F = \int_S dA\,\left[
  \frac{\kappa}{2}\left(J_{\mathbf n}-J_0\right)^2
  + \frac{k_t}{2}\left|\mathbf n-\mathbf N\right|^2
\right]
+ \int_S dA_0\,\frac{K_a}{2}\alpha^2,
\qquad J_{\mathbf n}=-\nabla_s\!\cdot\!\mathbf n,
\qquad dA_0=\frac{dA}{1+\alpha},
\qquad \alpha=\frac{a-a_0}{a_0}.
\]

Here, \(\mathbf N\) is the surface normal, \(a\) is the area per lipid at
the neutral surface and \(K_a\) is the stretching modulus of one monolayer.
The director \(\mathbf n\) points from the head to the tail, so a
micelle-like bend (heads on the convex side) has \(\nabla_s\!\cdot\!\mathbf
n<0\). The curvature is defined with the opposite sign,
\(J_{\mathbf n}=-\nabla_s\!\cdot\!\mathbf n\), so that it is positive for a
micelle-like bend and has the same sign as the spontaneous curvature \(J_0\)
in the conventional sign (lysolipids \(J_0>0\), DOPC \(J_0\approx-0.1\)
nm\(^{-1}\), DOPE \(J_0<0\)), as in Akimov et al., Sci. Rep. 7, 12152
(2017). Examples: the outer monolayer of a vesicle of radius \(R\) has
\(J_{\mathbf n}=+2/R\), the inner one \(-2/R\); the outer/inner monolayer of
a tube \(\pm1/r\); the semi-toroidal rim of a pore contributes \(+1/\rho\)
across the rim. Do not write the splay as \((J_{\mathbf n}+J_0)^2\) or
\((\nabla_s\!\cdot\!\mathbf n-J_0)^2\): that turns DOPC into a
lysolipid-like lipid. In code the field `J` / `J_n` / `J_n_lump` is
\(J_{\mathbf n}=-\nabla_s\!\cdot\!\mathbf n\).
In the local planar/small-slope description, \(\mathbf n\) denotes the
in-surface projection of the director.  No cross terms between \(\alpha\)
and splay are included.  The stretching energy is integrated over the
reference (lipid) area \(dA_0=a_0\,dN\), not the current area: its cost per
lipid, \(a_0K_a\alpha^2/2\), is monotone and convex on \(\alpha>-1\) (with
\(\int dA\,K_a\alpha^2/2\) it would be \(a_0(1+\alpha)K_a\alpha^2/2\), which
decreases for \(\alpha<-2/3\)). To second order the two agree.  Discretely,
\(F_{\rm str}=\sum_T sA_{0,T}\,K_a\alpha_T^2/2\).

The mesh is a physical (material) mesh: each triangle's area is tied to its
lipid content, so \(\alpha\) is not an independent field but is derived per
triangle from the current geometry, \(\alpha_T=A_T/(s\,A_{0,T})-1\), where
\(A_{0,T}\) is a fixed reference area for that triangle (computed once from
the initial mesh) and \(s\) is the lipid-number scale of the triangle's
connected mesh component (monolayer sheet): the frame is fixed but the lipid
number is not (every component exchanges with one reservoir at chemical
potential \(\sigma_m\)), so each \(s\) is optimized with the shape. A pore
is one component; a tube without a pore has two, so the inner/outer lipid
ratio is not frozen by the initial mesh. A triangle may still stretch or compress relative to
\(A_{0,T}\), but doing so costs the \(K_a/2\,\alpha^2\) energy above.  That
cost stays bounded (\(\le a_0K_a/2\) per lipid as \(\alpha\to-1\)), so it is
not a hard brake: \(\alpha>-1\) holds because \(A_{0,T}>0\) is finite and
\(\alpha_T\to-1\) only as \(A_T\to0\), which is rejected as a degenerate
triangle and prevented by the mesh-shape barrier. The tension \(\sigma_m\) acts on the lipid number (a
chemical potential per lipid), not on the area:

\[
F_\sigma=\sigma_m a_0\,(N-N_{\rm flat})
=\sigma_m\left[\int_S\frac{dA}{1+\alpha}
-\frac{A_{\rm flat}}{1+\alpha_\infty}\right].
\]

Keep the exact factor \(1/(1+\alpha)\); do not linearize it.  The uniform
far-field strain \(\alpha_\infty\) solves
\(K_a\alpha_\infty(1+\alpha_\infty/2)=\sigma_m\), i.e.
\(\alpha_\infty=\sqrt{1+2\sigma_m/K_a}-1\).  Admissible states require
\(\alpha>-1\).

In the planar, small-curvature approximation, linearized local volume
incompressibility gives

\[
h(\mathbf r)=h_0-h_0\,\alpha(\mathbf r)
-\frac{h_0^2}{2}\,\boldsymbol{\nabla}\!\cdot\!\mathbf n(\mathbf r).
\]

The numerical bilayer model retains this linear law for thickness, with
\(\boldsymbol{\nabla}\!\cdot\!\mathbf n\) replaced by the surface divergence
in the full 3D problem: \(h=h_0-h_0\alpha+\frac{h_0^2}{2}J_{\mathbf n}\),
\(J_{\mathbf n}=-\nabla_s\!\cdot\!\mathbf n\) (a micelle-like bend thickens
the monolayer). Positive thickness must be checked explicitly.

Consequently, in the planar/small-slope approximation,

\[
\mathbf t=\mathbf n-\boldsymbol{\nabla}h
=\mathbf n+h_0\boldsymbol{\nabla}\alpha+\frac{h_0^2}{2}\,
\boldsymbol{\nabla}(\boldsymbol{\nabla}\!\cdot\!\mathbf n).
\]

Do not replace \(\boldsymbol{\nabla}(\boldsymbol{\nabla}\!\cdot\!\mathbf n)\)
with \(\nabla^2\mathbf n\) unless the in-plane curl of \(\mathbf n\) is known
to vanish.

## Pore closure: tail-end contact on the mid surface

The hydrophobic core is closed by a local condition: the tail ends
\(\mathbf Y_i=\mathbf X_i+h_i\mathbf n_i\) of both monolayers lie on one
common inter-monolayer (mid) surface \(M\), which is itself an unknown
(`src/membrane/midplane.py`). Do not assume \(M\) is flat and do not
introduce a top/bottom correspondence; do not go back to a single global
volume constraint (see `development/model_history.md`).

\(M\) is a separate triangulated surface whose nodes move only along the
fixed vertex normals of its reference \(M^0\):
\(\mathbf M_k=\mathbf P^0_k+w_k\boldsymbol\nu^0_k\). Consequently \(M\) must
stay a graph over \(M^0\) (a height field along \(\boldsymbol\nu^0\)); for
strongly curved bilayers the reference \(M^0\) has to be built close to the
expected shape. \(M\) must not be finer than the tail-end mesh.

The bending stiffness \(\kappa_M\) of \(M\) (`numerics.midplane_bending`) is
a virtual regularization parameter, not a physical modulus. It acts only on
the \(M\) nodes that carry less than one monolayer of tail ends (beyond the
hydrophobic edge and the frame), with a Neumann Laplacian, so it removes
their free modes without biasing the tail-carrying part. The physical energy
is always reported without it (and without the contact multiplier/penalty and
the mesh-shape regularization); its influence on the physical energy must
stay below 0.1 kT.

## Pore belt: water cylinder and monolayer edges

Inside a pore, the water cylinder \(\rho<r\) (any \(z\)) is excluded for tail
ends: \(\Phi(\mathbf Y_i)=\max(0,\,r-\rho(\mathbf Y_i))=0\). Tails may touch
the cylinder wall from outside. The constraint is an inequality augmented
Lagrangian (`src/membrane/belt_wall.py`, argument `wall` of
`energy_and_gradient`); a pure penalty is the fallback. \(M\) is not cut at
\(r\): its nodes inside \(\rho<r\) carry no tails and are regularized as
usual, so the radius of the pore does not add a degree of freedom to \(M\).

The monolayer edges \(z=\pm L\) are boundary conditions of the neutral
surface, so \(L\) enters the shape problem through them and through the
volume incompressibility, not only through the belt energy
\(W_h(L,r)\) (`src/membrane/belt.py`). The physical energy excludes the
wall multiplier/penalty like the contact term.

Solver (`numerics.belt`: `radius`, `rho`, optional `mode` "al" or "penalty"
and `penalty_k`): the wall multiplier is per vertex (`wall_lambda` in the
state file) and is updated in the AL outer loop only while the wall gap is
above `tolerances.contact_gap`. The wall gap must satisfy the same tolerance
as the contact gap. `L` is the value of a `fix_position` on the monolayer
edge group: the initial state must lie at `z = ±L` (validated), so
continuation in `L` regenerates the initial state rather than moving fixed
vertices inside the optimizer.
