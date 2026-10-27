# Membrane-model conventions

For the current monolayer mechanics model, use the director-splay, tilt and
stretching functional

\[
F = \int_S dA\,\left[
  \frac{\kappa}{2}\left(\nabla_s\!\cdot\!\mathbf n-J_0\right)^2
  + \frac{k_t}{2}\left|\mathbf n-\mathbf N\right|^2
  + \frac{K_a}{2}\alpha^2
\right],
\qquad \alpha=\frac{a-a_0}{a_0}.
\]

Here, \(\mathbf N\) is the surface normal, \(a\) is the area per lipid at
the neutral surface and \(K_a\) is the stretching modulus of one monolayer.
In the local planar/small-slope description, \(\mathbf n\) denotes the
in-surface projection of the director.  No cross terms between \(\alpha\)
and splay are included.

The mesh is a physical (material) mesh: each triangle's area is tied to its
lipid content, so \(\alpha\) is not an independent field but is derived per
triangle from the current geometry, \(\alpha_T=A_T/(s\,A_{0,T})-1\), where
\(A_{0,T}\) is a fixed reference area for that triangle (computed once from
the initial mesh) and \(s\) is one global lipid-number scale: the frame is
fixed but the lipid number is not (exchange with a reservoir at chemical
potential \(\sigma_m\)), so \(s\) is optimized with the shape. A triangle may still stretch or compress relative to
\(A_{0,T}\), but doing so costs the \(K_a/2\,\alpha^2\) energy above — this
is also the brake that keeps \(\alpha>-1\): since \(A_{0,T}>0\) is finite,
\(\alpha_T\to-1\) only as \(A_T\to0\), which is already rejected as a
degenerate triangle. The tension \(\sigma_m\) acts on the lipid number (a
chemical potential per lipid), not on the area:

\[
F_\sigma=\sigma_m a_0\,(N-N_{\rm flat})
=\sigma_m\left[\int_S\frac{dA}{1+\alpha}
-\frac{A_{\rm flat}}{1+\alpha_\infty}\right].
\]

Keep the exact factor \(1/(1+\alpha)\); do not linearize it.  The uniform
far-field strain \(\alpha_\infty\) solves
\(K_a\alpha_\infty(1+\alpha_\infty)^2=\sigma_m\).  Admissible states require
\(\alpha>-1\).

In the planar, small-curvature approximation, linearized local volume
incompressibility gives

\[
h(\mathbf r)=h_0-h_0\,\alpha(\mathbf r)
-\frac{h_0^2}{2}\,\boldsymbol{\nabla}\!\cdot\!\mathbf n(\mathbf r).
\]

The numerical bilayer model retains this linear law for thickness, with
\(\boldsymbol{\nabla}\!\cdot\!\mathbf n\) replaced by the surface divergence
\(J_{\mathbf n}=\nabla_s\!\cdot\!\mathbf n\) in the full 3D problem. Positive
thickness must be checked explicitly.

Consequently, in the planar/small-slope approximation,

\[
\mathbf t=\mathbf n-\boldsymbol{\nabla}h
=\mathbf n+h_0\boldsymbol{\nabla}\alpha+\frac{h_0^2}{2}\,
\boldsymbol{\nabla}(\boldsymbol{\nabla}\!\cdot\!\mathbf n).
\]

Do not replace \(\boldsymbol{\nabla}(\boldsymbol{\nabla}\!\cdot\!\mathbf n)\)
with \(\nabla^2\mathbf n\) unless the in-plane curl of \(\mathbf n\) is known
to vanish.
