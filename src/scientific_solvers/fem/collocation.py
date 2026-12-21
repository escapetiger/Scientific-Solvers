"""Radau IIA collocation in time for semi-discrete finite element equations."""

from collections.abc import Callable
from functools import lru_cache

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import splu
from scipy.special import roots_jacobi

from .._checks import count
from ..mesh import Array, frozen


def stages(degree: int) -> int:
    """Smallest s for which the Radau order 2s-1 reaches p+1."""
    return (count(degree, "degree") + 3) // 2


@lru_cache(maxsize=24)
def tableau(size: int) -> Array:
    """Integrals of the cardinal polynomials on [0, c_i] in a Legendre basis."""
    n = count(size, "stages", 2)
    if n > 256:
        raise ValueError("Use at most 256 Radau stages.")
    z = np.append(roots_jacobi(n - 1, 1, 0)[0], 1.0)
    v = np.polynomial.legendre.legvander(z, n)
    primitive = np.empty((n, n))
    primitive[:, 0] = (1 + z) / 2
    primitive[:, 1:] = (v[:, 2:] - v[:, :-2]) / (2 * (2 * np.arange(1, n) + 1))
    return frozen(np.linalg.solve(v[:, :n].T, primitive.T).T)


def radau_factor(
    mass: sparse.csr_matrix,
    stiffness: sparse.csr_matrix,
    dt: float,
    size: int,
    *,
    line: bool,
    wave: bool = False,
) -> Callable[[Array], Array]:
    """Factor I ⊗ M + dt A ⊗ K once. Return increments at all Radau nodes.

    Supply loads F(Y)-K y_n at the stages of M y' = F(y)-K y. The last
    stage is the end of the step. On a line the coupled matrix has narrow
    spatial bandwidth. For higher dimensions a unitary Schur transform
    reduces the work to shifted spatial solves without a block assembly.
    For waves eliminate the displacement increments using dt A. The
    stage matrix then contains dt² A² and the loads still use dt A.
    """
    a = dt * tableau(size)
    operator = a @ a if wave else a
    n = mass.shape[0]
    if (
        line
        and n * size <= 30000
        and size * mass.nnz + size**2 * stiffness.nnz <= 2_000_000
    ):
        lhs = sparse.kron(sparse.eye(size), mass, format="csc") + sparse.kron(
            operator, stiffness, format="csc"
        )
        factor = splu(lhs)

        def coupled(load: Array) -> Array:
            return np.asarray(factor.solve((a @ load).ravel()).reshape(size, n))

        return coupled
    t, z = linalg.schur(operator, output="complex")
    w = z.T.conj() @ a
    factors = [splu((mass + t[i, i] * stiffness).tocsc()) for i in range(size)]

    def shifted(load: Array) -> Array:
        solution = w @ load
        for i in reversed(range(size)):
            if i + 1 < size:
                solution[i] -= stiffness @ (t[i, i + 1 :] @ solution[i + 1 :])
            solution[i] = factors[i].solve(solution[i])
        return np.asarray((z @ solution).real)

    return shifted
