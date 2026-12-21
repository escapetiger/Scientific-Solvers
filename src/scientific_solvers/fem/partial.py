"""Quadrature-point partial assembly and sum-factorized scalar tensor actions."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import linalg as sla

from ..mesh import Array, Indices, frozen, real
from .algebra import batches
from .forms import Coefficient, _material, _volume
from .quadrature import line_polynomials, polynomials
from .tensor import TensorSpace, VolumeSpace, tensor_quadrature


@lru_cache(maxsize=64)
def _interval(p: int, count: int) -> tuple[Array, Array]:
    x, _ = tensor_quadrature(1, 2 * (count - 1))
    phi, db = polynomials(np.hstack((1 - x, x)), p)
    return frozen(phi), frozen(db[..., 1] - db[..., 0])


def _contract(
    x: Array, phi: Array, grad: Array, d: int, direction: int, reverse: bool
) -> Array:
    """Apply one small dense factor along each successive axis."""
    y = x.reshape(len(x), *((phi.shape[int(not reverse)],) * d))
    for j in range(d):
        m = grad if j == direction else phi
        axis = np.moveaxis(y, j + 1, -1)
        y = np.moveaxis(axis @ (m if reverse else m.T), -1, j + 1)
    return y.reshape(len(x), -1)


def _scalar(
    v: VolumeSpace, op: str, points: Array, cells: Indices, x: Array, reverse: bool
) -> Array:
    """B or Bᵀ for a common scalar reference element."""
    d = v.mesh.dimension
    if isinstance(v, TensorSpace):
        n = round(len(points) ** (1 / d))
        phi, grad = _interval(v.degree, n)
        if op == "value":
            y = _contract(x[..., 0] if reverse else x, phi, grad, d, -1, reverse)
            return y if reverse else y[..., None]
        lengths = v.lengths[cells, None]
        if reverse:
            z = x / lengths
            out = np.zeros((len(x), v.local_size))
            for j in range(d):
                out += _contract(z[..., j], phi, grad, d, j, True)
            return out
        return (
            np.stack([_contract(x, phi, grad, d, j, False) for j in range(d)], axis=-1)
            / lengths
        )
    phi, db = (line_polynomials if v.lobatto else polynomials)(points, v.degree)
    if op == "value":
        return np.asarray(x[..., 0] @ phi if reverse else (x @ phi.T)[..., None])
    gradients = v.mesh.gradients[cells]
    # The dense reference table is common to all simplices, regardless
    # of physical orientation. Transform only the quadrature vectors.
    table = db.swapaxes(1, 2).reshape(-1, v.local_size)
    if reverse:
        return np.asarray((x @ gradients.swapaxes(1, 2)).reshape(len(x), -1) @ table)
    return np.asarray((x @ table.T).reshape(len(x), len(points), d + 1) @ gradients)


def _action(
    v: VolumeSpace, op: str, b: Array, cells: Indices, x: Array, *, reverse: bool
) -> Array:
    if (
        b.ndim == 2
        and v.family in ("H1", "L2")
        and v.components == 1
        and op in ("value", "grad")
    ):
        return _scalar(v, op, b, cells, x, reverse)
    # General vector and per-subcell evaluation shares the physical
    # tabulator with the assembled path, transiently in bounded batches.
    basis = v.tabulate(b, op, cells=cells)
    return np.asarray(
        np.einsum("cqis,cqs->ci" if reverse else "cqis,ci->cqs", basis, x)
    )


@dataclass(frozen=True, slots=True, init=False, eq=False)
class PartialForm:
    """Store weighted material maps at quadrature sites, no local matrices.

    Arguments match bilinear. Use apply, diagonal or as_operator. A
    scalar tensor-product mass or gradient action on box quadrature
    uses one-dimensional interpolation factors in each direction.
    """

    trial: VolumeSpace
    test: VolumeSpace
    trial_op: str
    test_op: str
    cells: Indices
    points: Array
    data: Array
    shape: tuple[int, int]

    def __init__(
        self,
        trial: VolumeSpace,
        test: VolumeSpace | None = None,
        *,
        trial_op: str = "value",
        test_op: str = "value",
        coefficient: Coefficient = 1.0,
        degree: int | None = None,
    ) -> None:
        v = trial if test is None else test
        tables = []
        references: list[Array] = []
        mapping: list[Indices] = []
        scalar_kind = None
        for ids, rows, n, b, x, weights in _volume(
            trial,
            v,
            coefficient,
            degree,
            max(v.components, trial.components) * trial.mesh.dimension,
        ):
            if not mapping:
                b0 = b[0, :1] if b.ndim == 3 else b[:1]
                width = trial.tabulate(b0, trial_op, cells=ids[:1]).shape[-1]
                height = v.tabulate(b0, test_op, cells=ids[:1]).shape[-1]
            data, scalar = _material(coefficient, x, rows, n, width, height)
            if scalar_kind is not None and scalar_kind != scalar:
                raise ValueError("Coefficient shape changes between batches.")
            scalar_kind = scalar
            tables.append(data * weights if scalar else data * weights[..., None, None])
            mapping.append(ids)
            if b.ndim == 3 or not references:
                references.append(b)
        for key, value in (
            ("trial", trial),
            ("test", v),
            ("trial_op", trial_op),
            ("test_op", test_op),
        ):
            object.__setattr__(self, key, value)
        object.__setattr__(self, "shape", (v.ndofs, trial.ndofs))
        object.__setattr__(
            self, "data", frozen(real(np.concatenate(tables), "quadrature data"))
        )
        object.__setattr__(self, "cells", frozen(np.concatenate(mapping)))
        object.__setattr__(
            self,
            "points",
            frozen(np.concatenate(references))
            if len(references) > 1
            else frozen(references[0]),
        )

    def apply(self, x: ArrayLike, *, transpose: bool = False) -> Array:
        """Apply the form to a vector or block of columns, optionally transposed."""
        v = real(x, "operator input")
        trial, test, op, adj = self.trial, self.test, self.trial_op, self.test_op
        if transpose:
            trial, test, op, adj = test, trial, adj, op
        if v.ndim not in (1, 2) or v.shape[0] != trial.ndofs:
            raise ValueError("Expected one coefficient per global trial DOF.")
        if v.ndim == 2:
            if not v.shape[1]:
                return np.empty((test.ndofs, 0))
            return np.column_stack([self.apply(z, transpose=transpose) for z in v.T])
        result = np.zeros(test.ndofs)
        d = trial.mesh.dimension
        work = max(
            s.local_size * s.components
            if (
                self.points.ndim == 3
                or s.family not in ("H1", "L2")
                or s.components != 1
            )
            else 1
            for s in (trial, test)
        )
        for rows in batches(len(self.cells), self.data.shape[1] * d * work):
            cells = self.cells[rows]
            b = self.points[rows] if self.points.ndim == 3 else self.points
            z = _action(trial, op, b, cells, v[trial.dofs[cells]], reverse=False)
            m = self.data[rows]
            if m.ndim == 2:
                z *= m[..., None]
            else:
                z = np.einsum("cqji,cqj->cqi" if transpose else "cqij,cqj->cqi", m, z)
            rhs = _action(test, adj, b, cells, z, reverse=True)
            np.add.at(result, test.dofs[cells], rhs)
        return result

    def as_operator(self) -> sla.LinearOperator:
        return sla.LinearOperator(
            self.shape,
            matvec=self.apply,
            matmat=self.apply,
            rmatvec=lambda x: self.apply(x, transpose=True),
            dtype=np.float64,
        )

    def diagonal(self) -> Array:
        """Assemble the diagonal directly, including repeated periodic IDs."""
        v = self.trial
        if v is not self.test:
            raise ValueError("Use a common test and trial space for the diagonal.")
        result = np.zeros(v.ndofs)
        work = self.data.shape[1] * v.local_size * v.components * v.mesh.dimension
        for rows in batches(len(self.cells), work):
            cells = self.cells[rows]
            b = self.points[rows] if self.points.ndim == 3 else self.points
            dofs = v.dofs[cells]
            a = v.tabulate(b, self.trial_op, cells=cells)
            phi = (
                a
                if self.test_op == self.trial_op
                else v.tabulate(b, self.test_op, cells=cells)
            )
            m = self.data[rows]
            values = a * m[..., None, None] if m.ndim == 2 else a @ m.swapaxes(-1, -2)
            diagonal = np.einsum("cqis,cqis->ci", phi, values)
            if v.periodic:
                for i in np.flatnonzero(
                    (np.diff(np.sort(dofs, axis=1), axis=1) == 0).any(1)
                ):
                    for j, k in enumerate(dofs[i]):
                        peers = np.flatnonzero(dofs[i] == k)
                        if len(peers) > 1:
                            diagonal[i, j] = np.sum(
                                phi[i, :, j] * values[i][:, peers].sum(axis=1)
                            )
            np.add.at(result, dofs, diagonal)
        return result
