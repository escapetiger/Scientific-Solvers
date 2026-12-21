"""Positive simplex quadrature and polynomial tabulation on reference cells."""

from functools import lru_cache
from itertools import combinations_with_replacement
from math import comb

import numpy as np
from scipy.special import eval_legendre, roots_jacobi

from .._checks import count
from ..mesh import Array, Indices, frozen


def check_rule(dimension: int, order: int) -> None:
    if order > 2048 or order**dimension > 2_000_000:
        raise ValueError("Use at most 2048 points per axis and two million per rule.")


@lru_cache(maxsize=64, typed=True)
def quadrature(dimension: int, degree: int) -> tuple[Array, Array]:
    """Barycentric points and unit-sum weights exact through total degree.

    Integrate a physical simplex by multiplying the weighted sum by its
    length, area or volume. Dimension zero gives a single endpoint.
    """
    d = count(dimension, "dimension", 0)
    if d > 3:
        raise ValueError("Choose simplex dimension 0 to 3.")
    order = count(degree, "quadrature degree", 0) // 2 + 1
    check_rule(d, order)
    # A collapsed unit cube. The Jacobian contributes (1-t)^(d-i-1)
    # to the ith integral, so include this factor in the Jacobi measure.
    bary = np.ones((1, 1))
    weights = np.ones(1)
    for i in range(d):
        x, w = roots_jacobi(order, i, 0)
        t = (1 + x[:, None]) / 2
        tail = (1 - t[:, None, :]) * bary[None, :, :]
        bary = np.column_stack((np.repeat(t, len(bary)), tail.reshape(-1, i + 1)))
        weights = np.kron(w / w.sum(), weights)
    return frozen(bary), frozen(weights)


@lru_cache(maxsize=64)
def lattice(n: int, degree: int) -> Indices:
    """Exponents summing to p on an (n-1)-simplex in local node order."""
    if n < 1 or n > 4 or degree < 0 or comb(degree + n - 1, n - 1) > 100_000:
        raise ValueError("Polynomial lattice exceeds 100,000 basis functions.")
    if n == 2:
        i = np.arange(degree + 1, dtype=np.int64)
        return frozen(np.column_stack((degree - i, i)))
    grid = np.array(
        [
            np.bincount(j, minlength=n) if j else np.zeros(n, dtype=np.int64)
            for j in combinations_with_replacement(range(n), degree)
        ],
        dtype=np.int64,
    )
    return frozen(grid)


def polynomials(
    bary: Array, degree: int, *, bernstein: bool = False
) -> tuple[Array, Array]:
    """Nodal Lagrange or Bernstein basis and partials with respect to λ.

    The output shapes are (..., basis) and (..., basis, vertex). Products
    and their derivatives are evaluated together, including at the nodes.
    """
    derivative = np.empty(
        (*bary.shape[:-1], len(lattice(bary.shape[-1], degree)), bary.shape[-1])
    )
    value = basis_values(bary, degree, bernstein=bernstein, derivative=derivative)
    return value, derivative


def basis_values(
    bary: Array,
    degree: int,
    *,
    bernstein: bool = False,
    derivative: Array | None = None,
) -> Array:
    """Tabulate a simplex basis. Only form partials if a buffer is supplied."""
    n = bary.shape[-1]
    alpha = lattice(n, degree)
    value = np.ones((*bary.shape[:-1], len(alpha)))
    for j in range(n):
        t = bary[..., j]
        # Tabulate each one-variable factor once for all multi-indices.
        f = np.ones((*t.shape, degree + 1))
        df = np.zeros_like(f) if derivative is not None else None
        for k in range(degree):
            if bernstein:
                # The product supplies λ^α/α!. Apply p! after multiplying.
                factor = t / (k + 1)
                slope = 1 / (k + 1)
            else:
                factor = (degree * t - k) / (k + 1)
                slope = degree / (k + 1)
            f[..., k + 1] = f[..., k] * factor
            if df is not None:
                df[..., k + 1] = df[..., k] * factor + slope * f[..., k]
        values = f[..., alpha[:, j]]
        if derivative is not None and df is not None:
            derivative[..., :j] *= values[..., None]
            derivative[..., j] = value * df[..., alpha[:, j]]
        value *= values
    if bernstein:
        for i in range(2, degree + 1):
            value *= i
            if derivative is not None:
                derivative *= i
    return value


@lru_cache(maxsize=16, typed=True)
def lobatto(degree: int) -> tuple[Array, Array, Array]:
    """Legendre–Gauss–Lobatto sites, barycentric weights and nodal derivatives on [0,1]."""
    p = count(degree, "degree")
    check_rule(1, p + 1)
    interior = roots_jacobi(p - 1, 1, 1)[0] if p > 1 else np.empty(0)
    x = np.r_[-1.0, interior, 1.0]
    weights = 1.0 / eval_legendre(p, x)
    nodes = (x + 1.0) * 0.5
    delta = nodes[:, None] - nodes[None, :]
    np.fill_diagonal(delta, 1.0)
    derivative = (weights[None, :] / weights[:, None]) / delta
    np.fill_diagonal(derivative, 0.0)
    np.fill_diagonal(derivative, -derivative.sum(axis=1))
    return frozen(nodes), frozen(weights), frozen(derivative)


def line_values(bary: Array, degree: int) -> Array:
    """Stable cardinal evaluation including points at and near a node."""
    nodes, weights, _ = lobatto(degree)
    dx = bary[..., 1, None] - nodes
    close = np.abs(dx) <= 2.0 * np.finfo(float).eps
    near = close.any(axis=-1, keepdims=True)
    values = np.divide(weights, dx, out=np.zeros_like(dx), where=~near)
    values[close] = 1.0
    return np.asarray(values / values.sum(axis=-1, keepdims=True))


def line_polynomials(bary: Array, degree: int) -> tuple[Array, Array]:
    """On the line λ₁ is the reference coordinate and λ₀ = 1 − λ₁."""
    values = line_values(bary, degree)
    partials = np.zeros((*values.shape, 2))
    partials[..., 1] = values @ lobatto(degree)[2]
    return values, partials
