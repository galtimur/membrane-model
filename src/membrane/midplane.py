"""Inter-monolayer (mid) surface M carrying the tail-end contact condition.

M is its own triangulated surface. Its vertices move only along the fixed
reference vertex normals, M_k = P0_k + w_k nu0_k, so its triangles cannot
collapse in-plane. Every terminal point Y_i = X_i + h_i n_i of the neutral
surface must lie on M (tails of both monolayers meet on M: no void, no
overlap). The signed gap of Y_i is measured to the plane of the M face that
contains the projection of Y_i onto the reference M0:

    g_i = (Y_i - P0_a) . nu_f - sum_k b_k(Y_i) w_k (nu0_k . nu_f),

with b_k the P1 barycentric coordinates in that (fixed) reference face. The
gap is smooth inside a face and continuous across faces. No correspondence
between the two monolayers is needed.
"""

from __future__ import annotations

import math

import numpy as np

from .formats import ValidationError


# Width (in barycentric units) of the blend zone around a face's edges.
BLEND = 0.25


class Midplane:
    def __init__(self, P0, faces):
        self.P0 = np.asarray(P0, float)
        self.faces = np.asarray(faces, dtype=int)
        x = self.P0[self.faces]
        cross = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
        double_area = np.linalg.norm(cross, axis=1)
        if np.any(double_area <= 1e-12):
            raise ValidationError("Degenerate midplane triangle")
        self.nu_f = cross / double_area[:, None]
        # P1 basis gradients (in-plane), b_k(p) = delta_k0 + G_k . (p - P_a).
        self.G = np.stack((np.cross(self.nu_f, x[:, 2] - x[:, 1]),
                           np.cross(self.nu_f, x[:, 0] - x[:, 2]),
                           np.cross(self.nu_f, x[:, 1] - x[:, 0])), axis=1) / double_area[:, None, None]
        normals = np.zeros_like(self.P0)
        for k in range(3):
            np.add.at(normals, self.faces[:, k], cross)
        self.nu0 = normals / np.linalg.norm(normals, axis=1)[:, None]
        self.c = np.einsum("tkj,tj->tk", self.nu0[self.faces], self.nu_f)
        self.centers = x.mean(axis=1)
        self.size = np.sqrt(double_area)
        # Vertex-adjacent face lists, padded with -1, for point-location walks.
        vertex_faces = [[] for _ in self.P0]
        for t, face in enumerate(self.faces):
            for v in face:
                vertex_faces[v].append(t)
        neighbors = [sorted(set(sum((vertex_faces[v] for v in face), []))) for face in self.faces]
        width = max(len(item) for item in neighbors)
        self.neighbors = np.full((len(self.faces), width), -1, dtype=int)
        for t, item in enumerate(neighbors):
            self.neighbors[t, :len(item)] = item
        # Cotangent Laplacian: edge (k, k+1) of a face gets cot of the angle
        # at the opposite vertex k+2, halved.
        edge_faces = np.concatenate((self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]]))
        cot = []
        for k in range(3):
            u, v = x[:, k] - x[:, (k + 2) % 3], x[:, (k + 1) % 3] - x[:, (k + 2) % 3]
            cot.append(np.einsum("ij,ij->i", u, v) / np.linalg.norm(np.cross(u, v), axis=1))
        edges, inverse, counts = np.unique(np.sort(edge_faces, axis=1), axis=0,
                                           return_inverse=True, return_counts=True)
        self.edge_a, self.edge_b = edges[:, 0], edges[:, 1]
        self.edge_weight = np.bincount(inverse.ravel(), weights=np.concatenate(cot) / 2,
                                       minlength=len(edges))
        # Boundary vertices get no Laplacian term of their own (free boundary).
        self.interior = np.ones(len(self.P0), dtype=bool)
        self.interior[edges[counts == 1].ravel()] = False
        self.vertex_area = np.zeros(len(self.P0))
        for k in range(3):
            np.add.at(self.vertex_area, self.faces[:, k], double_area / 6)
        self.assign = None

    def _bary(self, p, f):
        a = self.P0[self.faces[f, 0]]
        b = np.einsum("ikj,ij->ik", self.G[f], p - a)
        b[:, 0] += 1
        return b

    def locate(self, Y):
        """Face containing the projection of each Y onto M0 (walk from cache)."""
        if self.assign is None or len(self.assign) != len(Y):
            self.assign = np.empty(len(Y), dtype=int)
            for start in range(0, len(Y), 512):
                chunk = Y[start:start + 512]
                d = np.sum((chunk[:, None, :] - self.centers[None]) ** 2, axis=2)
                self.assign[start:start + 512] = np.argmin(d, axis=1)
        f = self.assign
        b = self._bary(Y, f)
        worst = b.min(axis=1)
        todo = np.nonzero(worst < -1e-9)[0]
        for _ in range(20):
            if not len(todo):
                break
            cand = self.neighbors[f[todo]]
            valid = cand >= 0
            safe = np.where(valid, cand, 0)
            p = np.repeat(Y[todo], cand.shape[1], axis=0)
            bc = self._bary(p, safe.ravel()).min(axis=1).reshape(cand.shape)
            bc[~valid] = -np.inf
            best = np.argmax(bc, axis=1)
            improved = bc[np.arange(len(todo)), best] > worst[todo] + 1e-12
            moved = todo[improved]
            f[moved] = safe[improved, best[improved]]
            worst[moved] = bc[improved, best[improved]]
            todo = moved[worst[moved] < -1e-9]
        # The walk can stall (e.g. when started from a stale face); resolve
        # the rest exhaustively so the result never depends on the cache.
        # Take the face nearest in 3D (height over its plane plus how far the
        # projection falls outside it), not merely the least-outside one: on
        # a curved closed M (a cylinder) a point just outside a convex edge
        # projects into neither adjacent face but inside faces on the far side.
        stuck = np.nonzero(worst < -1e-9)[0]
        for start in range(0, len(stuck), 64):
            idx = stuck[start:start + 64]
            a = self.P0[self.faces[:, 0]]
            bc = np.einsum("tkj,itj->itk", self.G, Y[idx, None, :] - a[None])
            bc[:, :, 0] += 1
            outside = np.maximum(-bc.min(axis=2), 0.0) * self.size
            height = np.einsum("itj,tj->it", Y[idx, None, :] - a[None], self.nu_f)
            f[idx] = np.argmin(height * height + outside * outside, axis=1)
        return f, self._bary(Y, f)

    def gap_and_gradient(self, Y, w):
        """Signed gaps g, dg/dY (per point, 3-vector) and the sparse dg/dw.

        The gap to the plane of one M face is only defined inside that face's
        prism; neighbouring faces' gaps differ by O(distance * face angle) and
        a hard choice of face makes the energy jump (a tail end stepping from
        one face to another at 1e-12 displacement changed the gap by 0.2 nm).
        Therefore g is a smooth partition-of-unity blend of the gaps of the
        faces around the located one, with weight smoothstep((min_k b_k +
        BLEND)/BLEND) of each face. Returns f of shape (n, K) (candidate
        faces, padded) and dg/dw of shape (n, K, 3).
        """
        f0, _ = self.locate(Y)
        cand = self.neighbors[f0]
        valid = cand >= 0
        safe = np.where(valid, cand, 0)
        a = self.P0[self.faces[safe, 0]]
        d = Y[:, None, :] - a
        G = self.G[safe]
        b = np.einsum("nkij,nkj->nki", G, d)
        b[..., 0] += 1
        kmin = np.argmin(b, axis=2)
        bmin = np.take_along_axis(b, kmin[..., None], axis=2)[..., 0]
        t = np.clip((bmin + BLEND) / BLEND, 0.0, 1.0)
        phi = np.where(valid, t * t * (3 - 2 * t), 0.0)
        dphi = np.where(valid & (t > 0) & (t < 1), 6 * t * (1 - t) / BLEND, 0.0)
        total = phi.sum(axis=1)
        empty = total < 1e-12
        if np.any(empty):
            own = (cand == f0[:, None]) & empty[:, None]
            phi = np.where(empty[:, None], own.astype(float), phi)
            dphi = np.where(empty[:, None], 0.0, dphi)
            total = phi.sum(axis=1)
        wf = w[self.faces[safe]]
        cf = self.c[safe]
        nu = self.nu_f[safe]
        gc = np.einsum("nkj,nkj->nk", d, nu) - np.sum(b * wf * cf, axis=2)
        dgc = nu - np.einsum("nkj,nkji->nki", wf * cf, G)
        share = phi / total[:, None]
        g = np.sum(share * gc, axis=1)
        gradb = np.take_along_axis(G, kmin[..., None, None], axis=2)[:, :, 0, :]
        dphi_dY = dphi[..., None] * gradb
        dg_dY = (np.einsum("nk,nki->ni", share, dgc)
                 + np.einsum("nk,nki->ni", gc - g[:, None], dphi_dY) / total[:, None])
        return g, dg_dY, safe, -share[..., None] * b * cf

    def leaflet_normals(self, X, Y, w, faces, labels):
        """Unit normal of M at each lipid face, oriented like its neutral face.

        The M face is the one under the face's tail-end centroid. The sign
        puts the normal on the leaflet side of M (the side of the neutral
        vertex farthest from M), then one global sign per lipid region
        (`labels`) makes it agree with the region's neutral-face orientation,
        so that a tail-end triangle with the neutral face's orientation has a
        positive projected area.
        """
        P = self.P0 + w[:, None] * self.nu0
        corner = P[self.faces]
        cross = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
        nu = cross / np.linalg.norm(cross, axis=1)[:, None]
        keep = self.assign
        try:
            self.assign = None
            gap = self.gap_and_gradient(X, w)[0][faces]
            self.assign = None
            f, _ = self.locate(Y[faces].mean(axis=1))
        finally:
            self.assign = keep
        far = gap[np.arange(len(faces)), np.argmax(np.abs(gap), axis=1)]
        nu_f = nu[f] * np.where(far < 0, -1.0, 1.0)[:, None]
        x = X[faces]
        neutral = np.einsum("ij,ij->i", np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), nu_f)
        sign = np.ones(len(faces))
        for label in np.unique(labels):
            sel = labels == label
            sign[sel] = 1.0 if np.sum(neutral[sel]) >= 0 else -1.0
        return nu_f * sign[:, None]

    def attachment(self, Y, weight):
        """Tail area carried by each M node per unit M area.

        Barycentric shares of the tail weights W_i at the points' M faces,
        divided by the node's lumped M area: ~2 inside the bilayer (both
        monolayers), ~0 beyond the hydrophobic edge or the frame.
        """
        f, b = self.locate(Y)
        carried = np.zeros(len(self.P0))
        np.add.at(carried, self.faces[f].ravel(), (np.asarray(weight)[:, None] * b).ravel())
        return carried / self.vertex_area

    def regularization(self, w, stiffness, mask=None):
        """Bending energy stiffness/2 * sum_{k in mask} A_k (Lap w)_k^2.

        Purely numerical: it only has to fix the M nodes that carry (almost)
        no tail ends, `mask` (default: all interior nodes). On those nodes the
        natural (Neumann) cotangent Laplacian is used, boundary nodes
        included, so for any heights of the carried nodes the free part has a
        harmonic extension of zero energy: no bias on the tail-carrying part
        and no free modes left. Without it the free edge triangles of M tilt
        and the two monolayers' tails pass each other with zero gaps.
        """
        mask = self.interior if mask is None else np.asarray(mask, dtype=bool)
        dw = w[self.edge_b] - w[self.edge_a]
        flux = self.edge_weight * dw
        lap = np.zeros_like(w)
        np.add.at(lap, self.edge_a, flux)
        np.add.at(lap, self.edge_b, -flux)
        lap = np.where(mask, lap / self.vertex_area, 0.0)
        energy = stiffness / 2 * float(np.dot(self.vertex_area, lap * lap))
        # d/dw of sum A lap^2 / 2 = L^T lap, with L the (unnormalized) graph Laplacian.
        u = stiffness * lap
        du = u[self.edge_a] - u[self.edge_b]
        grad = np.zeros_like(w)
        np.add.at(grad, self.edge_b, self.edge_weight * du)
        np.add.at(grad, self.edge_a, -self.edge_weight * du)
        return energy, grad

    @classmethod
    def from_document(cls, document: dict) -> "Midplane":
        return cls(np.asarray(document["vertices"], float), np.asarray(document["triangles"], dtype=int))


def midplane_document(P, faces, mesh_id: str) -> dict:
    return {"format": "membrane.midplane", "version": 3, "mesh_id": mesh_id,
            "vertices": np.asarray(P, float).tolist(), "triangles": np.asarray(faces, int).tolist()}


def generate_midplane(config: dict, z_mid: float = 0.0):
    """Coarse polar annulus at z = z_mid from pore_radius/2 to one spacing
    beyond outer_radius (so the frame's tail ends, which lie on the circle,
    never fall outside the inscribed polygon of the outer ring).

    The mid surface must not be finer than the terminal points attached to
    it (node-to-surface contact): otherwise it ripples between attachment
    points and both monolayers sit on it at different heights, i.e. the
    tails overlap or leave voids while every gap is formally zero. The
    spacing is numerics.midplane_spacing (~h0).
    """
    g = config["geometry"]
    spacing = config["numerics"]["midplane_spacing"]
    r_in, r_out = g["pore_radius"] / 2, g["outer_radius"] + spacing
    count = max(1, round((r_out - r_in) / spacing))
    radii = np.linspace(r_in, r_out, count + 1)
    rings, P = [], []
    for r in radii:
        m = max(6, round(2 * math.pi * r / spacing))
        rings.append((len(P), m))
        # An irrational azimuthal offset keeps M edges off the symmetry lines of
        # a generated neutral mesh (the gap is only C0 across M edges).
        P += [(r * math.cos(2 * math.pi * (j + 0.381966) / m), r * math.sin(2 * math.pi * (j + 0.381966) / m), z_mid)
              for j in range(m)]
    faces = []
    for (s0, m0), (s1, m1) in zip(rings[:-1], rings[1:]):
        # Zip two rings with different counts by advancing along angle.
        i = j = 0
        while i < m0 or j < m1:
            a, b = s0 + i % m0, s1 + j % m1
            if j >= m1 or (i < m0 and (i + 1) / m0 < (j + 1) / m1):
                faces.append((a, s0 + (i + 1) % m0, b))
                i += 1
            else:
                faces.append((a, s1 + (j + 1) % m1, b))
                j += 1
    faces = np.asarray(faces, dtype=int)
    P = np.asarray(P)
    x = P[faces]
    if np.cross(x[0, 1] - x[0, 0], x[0, 2] - x[0, 0])[2] < 0:
        faces = faces[:, ::-1].copy()
    return P, faces


def generate_midplane_tube(config: dict, radius: float | None = None):
    """Coarse cylinder of radius `radius` (default tube_radius) about the z axis, one spacing
    longer than the tube at each end (the end rings' tail ends must project
    inside it), with outward normals. Rows are staggered by half a step (a
    triangular lattice) with an irrational azimuthal offset, as in
    `generate_midplane`; M nodes move along the radial normals, so M stays a
    graph over this cylinder for any radius change smaller than R.
    """
    g = config["geometry"]
    spacing = config["numerics"]["midplane_spacing"]
    R, half = radius or g["tube_radius"], g["tube_length"] / 2 + spacing
    m = max(6, round(2 * math.pi * R / spacing))
    rows = max(1, round(2 * half / (spacing * math.sqrt(3) / 2)))
    P = [(R * math.cos(2 * math.pi * (j + 0.381966 + 0.5 * (r % 2)) / m),
          R * math.sin(2 * math.pi * (j + 0.381966 + 0.5 * (r % 2)) / m),
          -half + 2 * half * r / rows)
         for r in range(rows + 1) for j in range(m)]
    faces = []
    for r in range(rows):
        for j in range(m):
            a, b = r * m + j, r * m + (j + 1) % m
            u, v = (r + 1) * m + j, (r + 1) * m + (j + 1) % m
            # Row r+1 is shifted by +1/2 (r even) or -1/2 (r odd) of a step.
            faces += [(a, b, u), (b, v, u)] if r % 2 == 0 else [(a, b, v), (a, v, u)]
    faces = np.asarray(faces, dtype=int)
    P = np.asarray(P)
    x = P[faces[0]]
    radial = x[0] - np.array([0.0, 0.0, x[0, 2]])
    if np.dot(np.cross(x[1] - x[0], x[2] - x[0]), radial) < 0:
        faces = faces[:, ::-1].copy()
    return P, faces


def generate_reference_midplane(config: dict, base_dir=None):
    """Reference mid surface M0 of a `generate_*` initialization mode (a
    tube's at the mid radius R_t of its generator, see `tube_parameters`)."""
    if config["initialization"]["mode"] == "generate_tube":
        from .geometry import tube_parameters
        return generate_midplane_tube(config, tube_parameters(config, base_dir)[0])
    return generate_midplane(config)


def midplane_from_tail_ends(Y, spacing: float):
    """Reference mid surface M0 fitted to tail ends Y of a (nearly) closed
    bilayer: a triangular lattice of the given spacing on the best-fit plane
    of Y (PCA), kept within 1.5 spacings of the projected tail ends, with
    node heights = Gaussian-weighted local mean height of Y and a harmonic
    fill where no tail ends are near (e.g. the pore lumen).

    M0 is thereby a graph over one plane; geometries that are not (strongly
    curved bilayers, vesicles) need a hand-built M0.
    """
    Y = np.asarray(Y, float)
    center = Y.mean(axis=0)
    _, _, axes = np.linalg.svd(Y - center, full_matrices=False)
    e1, e2, normal = axes
    # Deterministic orientation: the normal's largest component is positive.
    if normal[np.argmax(np.abs(normal))] < 0:
        normal, e2 = -normal, -e2
    q = np.stack(((Y - center) @ e1, (Y - center) @ e2), axis=1)
    t = (Y - center) @ normal
    lo, hi = q.min(axis=0) - 2 * spacing, q.max(axis=0) + 2 * spacing
    dy = spacing * math.sqrt(3) / 2
    rows = int(math.ceil((hi[1] - lo[1]) / dy)) + 1
    cols = int(math.ceil((hi[0] - lo[0]) / spacing)) + 2
    grid = np.array([(lo[0] + spacing * (c + 0.5 * (r % 2)), lo[1] + dy * r)
                     for r in range(rows) for c in range(cols)])
    faces = []
    for r in range(rows - 1):
        for c in range(cols - 1):
            a, b = r * cols + c, r * cols + c + 1
            u, v = (r + 1) * cols + c, (r + 1) * cols + c + 1
            # Odd rows are shifted right by half a step.
            faces += [(a, b, u), (b, v, u)] if r % 2 == 0 else [(a, b, v), (a, v, u)]
    faces = np.asarray(faces, dtype=int)
    nearest = np.empty(len(grid))
    near_t = np.zeros(len(grid))
    near_w = np.zeros(len(grid))
    sigma = spacing / 2
    for start in range(0, len(grid), 256):
        d2 = np.sum((grid[start:start + 256, None, :] - q[None]) ** 2, axis=2)
        nearest[start:start + 256] = np.sqrt(d2.min(axis=1))
        weight = np.exp(-d2 / (2 * sigma * sigma)) * (d2 <= spacing * spacing)
        near_w[start:start + 256] = weight.sum(axis=1)
        near_t[start:start + 256] = weight @ t
    keep = nearest <= 1.5 * spacing
    faces = faces[np.all(keep[faces], axis=1)]
    used = np.unique(faces)
    index = -np.ones(len(grid), dtype=int)
    index[used] = np.arange(len(used))
    faces, grid, near_t, near_w = index[faces], grid[used], near_t[used], near_w[used]
    known = near_w > 1e-12
    height = np.where(known, near_t / np.where(known, near_w, 1.0), 0.0)
    neighbors = [set() for _ in grid]
    for f in faces:
        for k in range(3):
            neighbors[f[k]].update((f[(k + 1) % 3], f[(k + 2) % 3]))
    neighbors = [np.fromiter(item, dtype=int) for item in neighbors]
    for _ in range(2000):
        filled = np.array([height[item].mean() for item in neighbors])
        change = np.max(np.abs(filled[~known] - height[~known]), initial=0.0)
        height[~known] = filled[~known]
        if change < 1e-10:
            break
    P = center + grid[:, :1] * e1 + grid[:, 1:] * e2 + height[:, None] * normal
    x = P[faces]
    if np.dot(np.cross(x[0, 1] - x[0, 0], x[0, 2] - x[0, 0]), normal) < 0:
        faces = faces[:, ::-1].copy()
    return P, faces
