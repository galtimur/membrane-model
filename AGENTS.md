# Membrane-model conventions

For the current monolayer mechanics model, use the director-splay plus tilt
functional

\[
F = \int_S dA\,\left[
  \frac{\kappa}{2}\left(\nabla_s\!\cdot\!\mathbf n-J_0\right)^2
  + \frac{k_t}{2}\left|\mathbf n-\mathbf N\right|^2
\right].
\]

Here, \(\mathbf N\) is the surface normal.  In the local planar/small-slope
description, \(\mathbf n\) denotes the in-surface projection of the director.

Ignore stretching for now (set \(\Delta a=0\)).  In the planar,
small-curvature approximation, linearized local incompressibility gives

\[
h(\mathbf r)=h_0-\frac{h_0^2}{2}\,\boldsymbol{\nabla}\!\cdot\!\mathbf n(\mathbf r).
\]

The numerical bilayer model retains this linear law for thickness, with
\(\boldsymbol{\nabla}\!\cdot\!\mathbf n\) replaced by the surface divergence
\(J_{\mathbf n}=\nabla_s\!\cdot\!\mathbf n\) in the full 3D problem. Positive
thickness must be checked explicitly.

Consequently, in the planar/small-slope approximation,

\[
\mathbf t=\mathbf n-\boldsymbol{\nabla}h
=\mathbf n+\frac{h_0^2}{2}\,
\boldsymbol{\nabla}(\boldsymbol{\nabla}\!\cdot\!\mathbf n).
\]

Do not replace \(\boldsymbol{\nabla}(\boldsymbol{\nabla}\!\cdot\!\mathbf n)\)
with \(\nabla^2\mathbf n\) unless the in-plane curl of \(\mathbf n\) is known
to vanish.
