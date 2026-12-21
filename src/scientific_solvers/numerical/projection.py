"""Mixed pressure projection onto discretely divergence-free velocity fields."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from ..mesh import Array
from .space import Space, diagonal


class Projection:
    """Continuous equal-degree pressure tests and the velocity space's lumped metric."""

    def __init__(self, space: Space):
        weights = 1.0 / space.mass
        weights[space.boundary] = 0.0
        self.boundary = space.boundary
        self.gradient = sparse.vstack(space.weak_gradient, format="csr")
        self.action = diagonal(np.tile(weights, space.dim)) @ self.gradient
        test = space.pressure_space
        self.samples = test.dofs.ravel() if space.dg else np.arange(space.size)
        # Pin the mean mode and stabilize unresolved equal-order pressure modes.
        laplace = test.unit_diffusion
        schur = self.gradient.T @ self.action + 1.0e-10 * laplace
        self.factor = splu(schur[1:, 1:].tocsc())
        self.residual = 0.0

    def __call__(self, v: Array, dt: float) -> tuple[Array, Array]:
        u = v.copy()
        u[self.boundary, :2] = 0.0
        velocity = u[:, :2].T.ravel()
        divergence = self.gradient.T @ velocity
        correction = np.r_[0.0, self.factor.solve(divergence[1:])]
        velocity -= self.action @ correction
        u[:, :2] = velocity.reshape(2, -1).T
        self.residual = max(
            self.residual, float(np.max(np.abs(self.gradient.T @ velocity)))
        )
        correction -= correction.mean()
        return u, correction[self.samples] / dt
