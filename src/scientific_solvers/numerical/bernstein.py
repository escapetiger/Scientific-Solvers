"""Positive polynomial coordinates for conservative simplex time stepping.

The control points use the finite element library's lattice and trace ordering.
All integrals below are divided by the measure of the physical simplex.
"""

from functools import lru_cache
from math import comb

import numpy as np

from ..fem.quadrature import basis_values, lattice, lobatto
from ..mesh import Array, Indices, frozen


@lru_cache(maxsize=24)
def moments(d: int, p: int, r: int) -> Array:
    """Exact mean products B^p_i B^r_j from the simplex monomial integral."""
    a, b = lattice(d + 1, p), lattice(d + 1, r)
    table = np.array(
        [[comb(i + j, i) for j in range(r + 1)] for i in range(p + 1)], dtype=float
    )
    result = np.ones((len(a), len(b)))
    for k in range(d + 1):
        result *= table[a[:, None, k], b[None, :, k]]
    return frozen(result / float(comb(p + r, p) * comb(p + r + d, d)))


@lru_cache(maxsize=12)
def partials(d: int, p: int) -> Array:
    """Mean products B^p_i ∂B^p_j/∂λ_k in barycentric coordinates."""
    a = lattice(d + 1, p)
    lookup = {tuple(b): i for i, b in enumerate(lattice(d + 1, p - 1))}
    result = np.zeros((len(a), len(a), d + 1))
    product = moments(d, p, p - 1)
    for k in range(d + 1):
        ids = np.flatnonzero(a[:, k])
        reduced = a[ids].copy()
        reduced[:, k] -= 1
        result[:, ids, k] = p * product[:, [lookup[tuple(b)] for b in reduced]]
    return frozen(result)


@lru_cache(maxsize=16)
def evaluation(d: int, p: int, line: bool = False) -> Array:
    """Transform polynomial control values to nodal Lagrange values."""
    if line:
        x = lobatto(p)[0]
        points = np.column_stack((1 - x, x))
    else:
        points = lattice(d + 1, p) / p
    return frozen(basis_values(points, p, bernstein=True))


@lru_cache(maxsize=16)
def _traces(d: int, p: int) -> Indices:
    """Index each oriented facet lattice in its incident cell."""
    from itertools import permutations

    lookup = {tuple(a): i for i, a in enumerate(lattice(d + 1, p))}
    facet = lattice(d, p)
    result = np.zeros(((d + 1) ** d, len(facet)), dtype=np.int64)
    for vertices in permutations(range(d + 1), d):
        index = int(np.dot(vertices, (d + 1) ** np.arange(d)))
        power = np.zeros((len(facet), d + 1), dtype=np.int64)
        power[:, vertices] = facet
        result[index] = [lookup[tuple(a)] for a in power]
    return frozen(result)


def trace_indices(nodes: Indices, p: int) -> Indices:
    """Match both traces in the mesh's common face orientation."""
    if p == 1:
        return nodes
    d = nodes.shape[1]
    result: Indices = _traces(d, p)[nodes @ ((d + 1) ** np.arange(d))]
    return result
