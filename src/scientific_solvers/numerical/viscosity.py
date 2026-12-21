"""Directional gas diffusion and conservative viscous work on simplices."""

from functools import cached_property, lru_cache

import numpy as np

from ..fem.algebra import batches
from ..fem.quadrature import basis_values, lattice, polynomials, quadrature
from ..mesh import Array, Indices, frozen
from .bernstein import trace_indices
from .space import Matrix, Space, matrix


@lru_cache(maxsize=12)
def _quadrature(d: int, p: int) -> tuple[Array, Array, Array]:
    # The most demanding volume term is ∇v ρ u ∇u.
    b, w = quadrature(d, 4 * p - 2)
    if len(b) * len(lattice(d + 1, p)) * (d + 1) > 4_000_000:
        raise ValueError("Reduce the degree for the viscous quadrature rule.")
    phi, g = polynomials(b, p, bernstein=True)
    derivatives = g.swapaxes(1, 2).reshape(len(b) * (d + 1), -1)
    return frozen(phi), w, frozen(derivatives)


@lru_cache(maxsize=12)
def _derivative_map(d: int, p: int) -> tuple[Array, Indices, Array]:
    """Factor physical derivatives through the degree p-1 coefficient lattice.

    For |a|=p-1 the derivative uses p sum_j u[a+e_j] grad(lambda_j).
    Elevate the result only at DG traces. The same index map, transposed,
    distributes integrated test gradients back onto the order-p lattice.
    """
    top = lattice(d + 1, p)
    lower = lattice(d + 1, p - 1)
    lookup = {tuple(b): i for i, b in enumerate(top)}
    adjacent = np.empty((len(lower), d + 1), dtype=np.int64)
    lift = np.zeros((len(top), len(lower)))
    for j in range(d + 1):
        a = lower.copy()
        a[:, j] += 1
        ids = [lookup[tuple(b)] for b in a]
        adjacent[:, j] = ids
        lift[ids, np.arange(len(lower))] = a[:, j] / p
    points, _ = quadrature(d, 4 * p - 2)
    return (
        frozen(basis_values(points, p - 1, bernstein=True)),
        frozen(adjacent),
        frozen(lift),
    )


class ViscousForm:
    """Apply the directional kinematic diffusion and conservative viscous work.

    The PDEBench generator uses rho * a[i,j] * d_j(u_i) for component i
    along axis j. Normal and transverse diffusivities differ. Gradients
    are stored with the derivative axis first.
    """

    def __init__(self, s: Space, diffusivity: Array):
        self.s = s
        self.coefficient = diffusivity.T
        self.max_diffusivity = float(np.max(diffusivity))
        self.sparse_volume = (
            s.degree == 1 and not s.dg and s.dim >= 2 and s.size >= 2048
        )
        if s.degree == 1:
            grad_norm = np.linalg.norm(s.mesh.gradients, axis=2)
            self.cell_rate = (
                self.max_diffusivity
                * s.mesh.volumes[:, None]
                * grad_norm
                * grad_norm.sum(axis=1, keepdims=True)
            )
        else:
            self._prepare_volume(s)
        if not s.dg:
            return
        f = s.faces
        self.interior = np.flatnonzero(f.right >= 0)
        left, right = f.left[self.interior], f.right[self.interior]
        self.left = s.left[self.interior]
        self.right = s.right[self.interior]
        self.local_l = trace_indices(f.left_nodes[self.interior], s.degree)
        self.local_r = trace_indices(f.right_nodes[self.interior], s.degree)
        h_inv = f.areas[self.interior] / (
            s.dim * np.minimum(s.mesh.volumes[left], s.mesh.volumes[right])
        )
        self.penalty = (
            (s.degree + 1) * (s.degree + s.dim) * self.max_diffusivity * h_inv
        )
        self.face_rate = 2 * self.penalty * f.areas[self.interior] / self.left.shape[1]

    def _prepare_volume(self, s: Space) -> None:
        self.phi, self.weights, self.gradient = _quadrature(s.dim, s.degree)
        self.lower, self.adjacent, self.lift = _derivative_map(s.dim, s.degree)
        self.work = len(self.weights) * (s.dim + 1) * max(s.q, (s.dim + 1) * 3)
        self.cell_rate = np.empty_like(s.dofs, dtype=float)
        for ids in batches(len(s.dofs), self.work):
            # Bound the absolute row sums of the physical diffusion blocks.
            g = self.gradient.reshape(len(self.weights), s.dim + 1, s.q)
            grad = g.swapaxes(1, 2) @ s.mesh.gradients[ids, None]
            norm = np.linalg.norm(grad, axis=-1)
            self.cell_rate[ids] = (
                self.max_diffusivity
                * s.mesh.volumes[ids, None]
                * np.einsum("cqi,cq,q->ci", norm, norm.sum(axis=-1), self.weights)
            )

    def rate(self, rho: Array) -> Array:
        s = self.s
        # Constant gradients integrate against the cell mean exactly.
        local = rho[s.dofs]
        density = (
            local.mean(axis=1, keepdims=True)
            if s.degree == 1
            else local.max(axis=1, keepdims=True)
        )
        bound = s.scatter(self.cell_rate * density)[:, 0]
        if s.dg:
            face = self.face_rate[:, None] * np.maximum(rho[self.left], rho[self.right])
            np.add.at(bound, self.left, face)
            np.add.at(bound, self.right, face)
        return np.asarray(bound / (s.mass * rho))

    @cached_property
    def _cell_maps(self) -> tuple[Matrix, list[Matrix]]:
        """Sparse P1 mean and physical derivatives for large simplex meshes."""
        s = self.s
        rows = np.arange(len(s.dofs), dtype=np.int64)[:, None]
        shape = (len(rows), s.size)
        average = matrix(rows, s.dofs, np.array([1.0 / s.q]), shape)
        gradients = [
            matrix(rows, s.dofs, s.mesh.gradients[:, :, j], shape) for j in range(s.dim)
        ]
        return average, gradients

    def _sparse_volume(self, rhs: Array, density: Array, velocity: Array) -> None:
        """Integrate the same linear density and quadratic work with sparse maps."""
        s = self.s
        mean, gradients = self._cell_maps
        rho = (mean @ density)[:, None]
        momentum = (
            s.q * rho * (mean @ velocity) + mean @ (density[:, None] * velocity)
        ) / (s.q + 1)
        for j, g in enumerate(gradients):
            traction = (
                -(g @ velocity) * self.coefficient.T[:, j] * s.mesh.volumes[:, None]
            )
            rhs[:, 1:-1] += g.T @ (rho * traction)
            rhs[:, -1] += g.T @ np.einsum("ni,ni->n", traction, momentum)

    def _linear_volume(self, rhs: Array, density: Array, velocity: Array) -> Array:
        """For constant gradients, integrate density and momentum by exact means."""
        s = self.s
        u = velocity[s.dofs]
        rho = density[s.dofs, None]
        g = s.mesh.gradients
        specific = self.coefficient.T * np.einsum("cir,cij->crj", u, g)
        traction = -(g @ specific.transpose(0, 2, 1)) * s.mesh.volumes[:, None, None]
        # Integrate P1 density and the P1 times P1 momentum exactly over
        # each cell. The work flux contracts the latter with a constant slope.
        mean_rho = rho.mean(axis=1, keepdims=True)
        mean_momentum = (
            mean_rho * u.sum(axis=1, keepdims=True)
            + (rho * u).mean(axis=1, keepdims=True)
        ) / (s.q + 1)
        rhs[:, 1:-1] += s.scatter(traction * mean_rho)
        rhs[:, -1] += s.scatter(np.sum(traction * mean_momentum, axis=2))[:, 0]
        return np.asarray(specific)

    def _volume(self, rhs: Array, density: Array, velocity: Array) -> Array:
        s = self.s
        d = s.dim
        h = s.mesh.gradients
        u = np.take(velocity, s.dofs, axis=0)
        rho = density[s.dofs]
        n = len(s.dofs)
        r = len(self.adjacent)
        gradients = np.empty((n, r, d * d))
        local = np.zeros((n, s.q, d + 1))
        for ids in batches(n, self.work):
            fields = self.phi @ np.concatenate((rho[ids, :, None], u[ids]), axis=-1)
            weights = fields[..., 0] * self.weights * s.mesh.volumes[ids, None]
            # Transform both trial and test derivatives outside the quadrature
            # loop. The largest table now has only d^2 entries per site.
            grad = s.degree * (h[ids, None].swapaxes(-1, -2) @ u[ids][:, self.adjacent])
            gradients[ids] = grad.reshape(-1, r, d * d)
            flux = (
                self.lower @ (-grad * self.coefficient).reshape(-1, r, d * d)
            ).reshape(len(ids), -1, d, d)
            work = np.einsum("cqji,cqi->cqj", flux, fields[..., 1:])
            stress = np.concatenate((flux, work[..., None]), axis=-1).reshape(
                len(ids), -1, d * (d + 1)
            )
            stress *= weights[..., None]
            tested = (self.lower.T @ stress).reshape(-1, r, d, d + 1)
            contribution = s.degree * (h[ids, None] @ tested)
            for axis, row in enumerate(self.adjacent.T):
                local[ids[:, None], row] += contribution[:, :, axis]
        rhs[:, 1:] += s.scatter(local)
        return gradients

    def add(self, rhs: Array, density: Array, velocity: Array) -> None:
        s = self.s
        if self.sparse_volume:
            self._sparse_volume(rhs, density, velocity)
            return
        if s.degree == 1:
            gradients = self._linear_volume(rhs, density, velocity)
        else:
            gradients = self._volume(rhs, density, velocity)
        if not s.dg:
            return

        # Elevate the gradient to the trace degree once. The linear case
        # has one constant traction per cell and needs no interpolation.
        if s.degree > 1:
            traces = (self.lift @ gradients).reshape(-1, s.q, s.dim, s.dim)
        f = s.faces
        ids_face = self.interior

        def normal_traction(cell: Indices, nodes: Indices) -> Array:
            if s.degree == 1:
                return np.asarray(
                    np.einsum("fij,fj->fi", gradients[cell], f.normals[ids_face])
                )[:, None, :]
            grad = traces[cell[:, None], nodes]
            return np.asarray(
                np.einsum("cqji,cj->cqi", grad * self.coefficient, f.normals[ids_face])
            )

        left_ids, right_ids = self.left, self.right
        left = normal_traction(f.left[ids_face], self.local_l)
        right = normal_traction(f.right[ids_face], self.local_r)
        rl, rr = density[left_ids, None], density[right_ids, None]
        traction = 0.5 * (rl * left + rr * right) - self.penalty[
            :, None, None
        ] * np.maximum(rl, rr) * (velocity[left_ids] - velocity[right_ids])
        energy = 0.5 * np.sum(
            traction * (velocity[left_ids] + velocity[right_ids]),
            axis=-1,
            keepdims=True,
        )
        # Preserve the lumped linear face flux used for shock capturing.
        flux = np.concatenate((traction, energy), axis=-1)
        if s.degree == 1:
            integrated = flux * (f.areas[ids_face, None, None] / s.dim)
        else:
            integrated = (s.face_mass @ flux) * f.areas[ids_face, None, None]
        np.add.at(rhs[:, 1:], left_ids, integrated)
        np.add.at(rhs[:, 1:], right_ids, -integrated)
