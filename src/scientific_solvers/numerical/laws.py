"""Conservation laws in physical units. Storage is primitive, updates conservative."""

from functools import cached_property

import numpy as np

from ..mesh import Array
from ..problems import Problem
from .space import Matrix, Space, diagonal, matrix
from .viscosity import ViscousForm


def speeds(p: Problem, v: Array) -> Array:
    if p.model == "burgers":
        return np.abs(v[:, 0])
    if p.family == "ns_incom":
        return np.linalg.norm(v[:, :2], axis=1)
    if p.family == "swe":
        return np.linalg.norm(v[:, 1:], axis=1) + np.sqrt(
            p.parameters["gravity"] * v[:, 0]
        )
    return np.linalg.norm(v[:, 1:-1], axis=1) + np.sqrt(
        p.parameters["gamma"] * v[:, -1] / v[:, 0]
    )


def _flux(p: Problem, q: Array, v: Array, axis: int) -> Array:
    if p.model == "burgers":
        return 0.5 * q * q
    if p.family == "ns_incom":
        return q * v[:, axis, None]
    velocity = v[:, axis + 1]
    f = q * velocity[:, None]
    if p.family == "swe":
        f[:, axis + 1] += 0.5 * p.parameters["gravity"] * q[:, 0] ** 2
    else:
        f[:, axis + 1] += v[:, -1]
        f[:, -1] += v[:, -1] * velocity
    return f


class Transport:
    """Conservative graph dissipation on the polynomial transport form.

    DG uses a central flux plus local wave-speed jumps. Periodic gas and
    wet shallow-water dynamics use the selective flux in wave_loads.
    """

    def __init__(self, p: Problem, space: Space):
        self.p = p
        self.s = space
        i, j, w = space.graph()
        self.i, self.j, self.w = i, j, w
        if p.family == "ns_incom" and len(i):
            self.forward = np.column_stack(
                [np.asarray(c[i, j]).ravel() for c in space.derivative]
            )
            self.reverse = np.column_stack(
                [np.asarray(c[j, i]).ravel() for c in space.derivative]
            )
            self.viscous_edge = p.parameters["nu"] * np.minimum(
                0.0, np.asarray(space.unit_diffusion[i, j]).ravel()
            )
        self.gas = p.family.endswith("_cfd")
        self.large_volume = (
            self.gas and space.dim >= 2 and not space.dg and space.size >= 2048
        )
        self.viscous = None
        if self.gas:
            eta = p.parameters["eta"]
            longitudinal = p.parameters["zeta"] + eta / 3.0
            if eta + longitudinal > 0:
                self.viscous = ViscousForm(
                    space, eta + longitudinal * np.eye(space.dim)
                )

    def weights(self, v: Array) -> Array:
        speed = speeds(self.p, v)
        return self.w * np.maximum(speed[self.i], speed[self.j])

    def _degrees(self, weights: Array) -> Array:
        return np.bincount(
            self.i, weights=weights, minlength=self.s.size
        ) + np.bincount(self.j, weights=weights, minlength=self.s.size)

    def step_limit(self, v: Array) -> float:
        s = self.s
        w = self.weights(v)
        rate = 2.0 * self._degrees(w) / s.mass
        if self.viscous is not None:
            rate += self.viscous.rate(v[:, 0])
        top = float(np.max(rate))
        return 0.75 / top if top > 0 else np.inf

    def dissipation(self, v: Array) -> Matrix:
        w = self.weights(v)
        a = matrix(self.i, self.j, w, (self.s.size, self.s.size))
        a = a + a.T
        return diagonal(np.asarray(a.sum(axis=1)).ravel()) - a

    def dissipate(self, q: Array, v: Array) -> Array:
        if self.p.family == "ns_incom" and len(self.i):
            # For material advection, the off-diagonal contribution is
            # -(C_ij dot v_j) (q_j-q_i). Bound both orientations of the
            # directed flux, avoiding dissipation on tangential edges.
            forward = np.einsum("ij,ij->i", self.forward, v[self.j, :2])
            reverse = np.einsum("ij,ij->i", self.reverse, v[self.i, :2])
            tracer = np.maximum(0.0, np.maximum(forward, reverse))
            # Only momentum receives physical diffusion. Count the damped
            # part of a viscous edge once when adding numerical viscosity.
            momentum = np.maximum(0.0, tracer + self.viscous_edge)
            weights = np.column_stack((momentum, momentum, tracer))
        else:
            weights = self.weights(v)[:, None]
        return self._exchange(
            (q.take(self.i, axis=0) - q.take(self.j, axis=0)) * weights
        )

    @cached_property
    def _endpoints(self) -> tuple[Matrix, Matrix]:
        """Scatter maps in edge order. Each flux leaves one node and enters another."""
        edges = np.arange(len(self.i))
        weights = np.ones(len(self.i))
        shape = (self.s.size, len(self.i))
        return matrix(self.i, edges, weights, shape), matrix(
            self.j, edges, weights, shape
        )

    def _exchange(self, exchanges: Array) -> Array:
        """Scatter every pair once with opposite signs at its ends."""
        if exchanges.shape[1] > 1 and len(self.i) < 2_000_000:
            # Apply all components in one pass per endpoint. Keep each
            # orientation separate to retain the summation order.
            left, right = self._endpoints
            return np.asarray((left @ exchanges) - (right @ exchanges))
        return np.stack(
            [
                np.bincount(self.i, weights=e, minlength=self.s.size)
                - np.bincount(self.j, weights=e, minlength=self.s.size)
                for e in exchanges.T
            ],
            axis=1,
        )

    def _sensor(self, v: Array) -> Array:
        """Propagate jumps of a positive state and its velocity to incident nodes."""
        i, j = self.i, self.j
        rho = v[:, 0]
        if self.gas:
            pressure = v[:, -1]
            sound = np.sqrt(self.p.parameters["gamma"] * pressure / rho)
            velocity = v[:, 1:-1]
        else:
            gravity = self.p.parameters["gravity"]
            pressure = 0.5 * gravity * rho**2
            sound = np.sqrt(gravity * rho)
            velocity = v[:, 1:]
        density_jump = np.abs(rho[i] - rho[j]) / (rho[i] + rho[j])
        pressure_jump = np.abs(pressure[i] - pressure[j]) / (pressure[i] + pressure[j])
        # At most three velocity components. Accumulate in component order
        # without materializing two (n_edges, dimension) tables.
        velocity_jump = np.zeros(len(i))
        for component in velocity.T:
            velocity_jump += (component[i] - component[j]) ** 2
        strength = np.maximum(
            (2.0 * np.maximum(density_jump, pressure_jump)) ** 2,
            0.6**2 * velocity_jump / (sound[i] + sound[j]) ** 2,
        )
        sensor = np.zeros(len(v))
        np.maximum.at(sensor, i, strength)
        np.maximum.at(sensor, j, strength)
        return np.minimum(sensor, 1.0)

    def wave_loads(self, q: Array, v: Array) -> tuple[Array, Array]:
        """Selective and fully dissipative loads with equal totals."""
        s = self.s
        i, j = self.i, self.j
        speed = speeds(self.p, v)
        w = self.w * np.maximum(speed[i], speed[j])
        edges = (q.take(i, axis=0) - q.take(j, axis=0)) * w[:, None]
        low = self._exchange(edges)
        sensor = self._sensor(v)
        alpha = np.maximum(sensor[i], sensor[j])
        residual = self.residual(q, v)
        if not s.dg:
            # Twice-applied graph Laplacian with a degree normalization in
            # between. Each pair uses a single symmetric blending coefficient.
            degrees = self._degrees(w)[:, None]
            z = np.divide(low, degrees, out=np.zeros_like(low), where=degrees > 0)
            smooth = (z.take(i, axis=0) - z.take(j, axis=0)) * (
                0.25 * w * (1.0 - alpha)
            )[:, None]
            correction = self._exchange(alpha[:, None] * edges + smooth)
            return residual - correction, residual - low

        # Use the exact facet mass on each paired Rusanov jump.
        both = slice(None) if self.p.boundary == "periodic" else s.faces.right >= 0
        left, right = s.left[both], s.right[both]
        top = np.maximum(speed[left], speed[right]).max(axis=1)
        weight = 1.0 - np.maximum(sensor[left], sensor[right]).max(axis=1)
        scale = 0.5 * s.faces.areas[both] * top * weight
        jump = q.take(left, axis=0) - q.take(right, axis=0)
        flux = (s.face_mass @ jump) * scale[:, None, None]
        correction = self._exchange(alpha[:, None] * edges)
        np.add.at(correction, left, flux)
        np.add.at(correction, right, -flux)
        # Interpolate between consistent and lumped mass inversion. The
        # adjustment has zero sum per cell, including for nonuniform meshes.
        load = (residual - correction).reshape(-1, s.q, q.shape[-1])
        exact = 1.0 - sensor.reshape(-1, s.q).max(axis=1)
        if s.degree == 1:
            change = s.q * load - load.sum(axis=1, keepdims=True)
        else:
            # One step of conservative defect correction avoids amplifying
            # poorly conditioned Bernstein modes at high degree.
            change = load - s.q * (s.reference_mass @ load)
        load += exact[:, None, None] * change
        return load.reshape(q.shape), residual - low

    def residual(self, q: Array, v: Array) -> Array:
        p, s = self.p, self.s
        rhs = np.zeros_like(q)
        for axis, c in enumerate(s.derivative):
            rhs -= c @ _flux(p, q, v, axis)
            if p.family == "ns_incom":
                rhs += q * (c @ v[:, axis])[:, None]
        if p.family == "swe" and p.boundary == "wall":
            f = s.faces
            exterior = f.right < 0
            ids = s.left[exterior]
            normal = f.normals[exterior, None, :]
            vnormal = np.sum(v[ids, 1:] * normal, axis=2)
            qnormal = vnormal * q[ids, 0]
            speed = np.abs(vnormal) + np.sqrt(p.parameters["gravity"] * q[ids, 0])
            change = np.empty_like(q[ids])
            change[:, :, 0] = qnormal
            tangent = v[ids, 1:] - vnormal[:, :, None] * normal
            change[:, :, 1:] = qnormal[:, :, None] * (
                tangent - speed[:, :, None] * normal
            )
            np.add.at(rhs, ids, change * f.areas[exterior, None, None] / ids.shape[1])
        if self.viscous is not None:
            self.viscous.add(rhs, v[:, 0], v[:, 1:-1])
        return rhs
