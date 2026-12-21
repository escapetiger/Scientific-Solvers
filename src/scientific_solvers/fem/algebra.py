"""Cell assembly, operator actions, constrained solves and local Schur complements."""

import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy import sparse
from scipy.sparse import linalg as sla

from .._checks import count, number, positive
from ..mesh import Array, Indices, frozen, indices, real

type Essential = tuple[ArrayLike, ArrayLike]


def batches(size: int, work: int) -> Iterator[Indices]:
    """Bound temporary tables, including vector basis derivatives."""
    chunk = max(1, 1_000_000 // max(1, work))
    for start in range(0, size, chunk):
        yield np.arange(start, min(start + chunk, size), dtype=np.int64)


def _mapping(data: ArrayLike, n: int) -> Indices:
    ids = indices(data, count(n, "global size"), "local-to-global")
    if ids.ndim != 2:
        raise ValueError("Expected a two-dimensional local-to-global map.")
    return frozen(ids)


@dataclass(frozen=True, slots=True, eq=False)
class ElementVector:
    """A load with one row per element, boundary facet or interface."""

    values: Array
    rows: Indices
    size: int

    def __post_init__(self) -> None:
        data = real(self.values, "element load")
        if data.shape != self.rows.shape:
            raise ValueError("Element vector and row map shapes disagree.")
        object.__setattr__(self, "rows", _mapping(self.rows, self.size))
        object.__setattr__(self, "values", frozen(data))

    def assemble(self) -> Array:
        return np.bincount(
            self.rows.ravel(), weights=self.values.ravel(), minlength=self.size
        )


@dataclass(frozen=True, slots=True, eq=False)
class ElementMatrix:
    """Local blocks [element, test, trial] with row and column maps."""

    values: Array
    rows: Indices
    cols: Indices
    shape: tuple[int, int]

    def __post_init__(self) -> None:
        blocks = real(self.values, "element matrix")
        if (
            len(self.shape) != 2
            or self.rows.ndim != 2
            or self.cols.ndim != 2
            or len(self.cols) != len(self.rows)
            or blocks.shape != (*self.rows.shape, self.cols.shape[1])
        ):
            raise ValueError("Element matrix and local map shapes disagree.")
        object.__setattr__(self, "rows", _mapping(self.rows, self.shape[0]))
        object.__setattr__(self, "cols", _mapping(self.cols, self.shape[1]))
        object.__setattr__(self, "values", frozen(blocks))

    def assemble(self) -> sparse.csr_matrix:
        shape = self.values.shape
        rows = np.broadcast_to(self.rows[:, :, None], shape)
        cols = np.broadcast_to(self.cols[:, None, :], shape)
        matrix = sparse.coo_matrix(
            (self.values.ravel(), (rows.ravel(), cols.ravel())), shape=self.shape
        ).tocsr()
        matrix.eliminate_zeros()
        return matrix

    def apply(self, x: ArrayLike, *, transpose: bool = False) -> Array:
        """Multiply a vector or block of columns without global assembly."""
        v = real(x, "operator input")
        rows, cols = (self.cols, self.rows) if transpose else (self.rows, self.cols)
        m, n = self.shape[::-1] if transpose else self.shape
        if v.ndim not in (1, 2) or v.shape[0] != n:
            raise ValueError("Expected one coefficient per global trial DOF.")
        y = np.einsum(
            "cji,cj...->ci..." if transpose else "cij,cj...->ci...",
            self.values,
            v[cols],
        )
        if v.ndim == 1:
            return np.bincount(rows.ravel(), weights=y.ravel(), minlength=m)
        out = np.zeros((m, v.shape[1]))
        np.add.at(out, rows, y)
        return out

    def as_operator(self) -> sla.LinearOperator:
        def reverse(x: Array) -> Array:
            return self.apply(x, transpose=True)

        return sla.LinearOperator(
            self.shape,
            matvec=self.apply,
            rmatvec=reverse,
            matmat=self.apply,
            rmatmat=reverse,
            dtype=np.float64,
        )

    @property
    def T(self) -> "ElementMatrix":
        return ElementMatrix(
            self.values.transpose(0, 2, 1), self.cols, self.rows, self.shape[::-1]
        )

    def __add__(self, other: "ElementMatrix") -> "ElementMatrix":
        if (
            self.shape != other.shape
            or not np.array_equal(self.rows, other.rows)
            or not np.array_equal(self.cols, other.cols)
        ):
            raise ValueError("Add forms on identical test and trial maps.")
        return ElementMatrix(
            self.values + other.values, self.rows, self.cols, self.shape
        )

    def __mul__(self, value: float) -> "ElementMatrix":
        return ElementMatrix(
            self.values * number(value, "form scale"), self.rows, self.cols, self.shape
        )

    __rmul__ = __mul__

    def __neg__(self) -> "ElementMatrix":
        return self * -1.0

    def __sub__(self, other: "ElementMatrix") -> "ElementMatrix":
        return self + (-other)

    def lump(self) -> "ElementMatrix":
        """Row sum lumping. High-order nodal mass sums can be nonpositive."""
        if self.shape[0] != self.shape[1] or not np.array_equal(self.rows, self.cols):
            raise ValueError("Mass lumping needs identical test and trial maps.")
        diag = self.values.sum(axis=2)
        return ElementMatrix(
            diag[:, :, None] * np.eye(diag.shape[1]), self.rows, self.cols, self.shape
        )

    def inverse(self) -> "ElementMatrix":
        """Invert blocks before assembly, e.g. for DG mass matrices."""
        if self.values.shape[1] != self.values.shape[2]:
            raise ValueError("Local inversion needs square blocks.")
        return ElementMatrix(
            np.linalg.inv(self.values), self.cols, self.rows, self.shape[::-1]
        )


@dataclass(frozen=True, slots=True, eq=False)
class LinearResult:
    """Coefficients, relative free-row residual, iterations and solved system size."""

    x: Array
    residual: float
    iterations: int
    system_size: int


def _essential(data: Essential | None, n: int) -> tuple[Indices, Array]:
    if data is None:
        return np.empty(0, dtype=np.int64), np.empty(0)
    dofs = indices(data[0], n, "essential")
    values = real(data[1], "essential data")
    if (
        dofs.ndim != 1
        or len(dofs) != len(np.unique(dofs))
        or values.shape not in ((), dofs.shape)
    ):
        raise ValueError("Specify each essential DOF once, with matching values.")
    return dofs, np.broadcast_to(values, dofs.shape)


def solve_linear(
    matrix: Any,
    rhs: ArrayLike,
    *,
    essential: Essential | None = None,
    solver: str = "direct",
    rtol: float = 1e-10,
    maxiter: int = 2000,
    preconditioner: Any = None,
) -> LinearResult:
    """Apply essential data by lifting, solve, then check unconstrained rows.

    The default direct solve accepts real dense and sparse matrices. Krylov
    paths also accept a LinearOperator. A supplied inverse preconditioner
    acts on the free rows only. Use CG only for positive definite systems.
    """
    tol = positive(rtol, "relative tolerance")
    count(maxiter, "iteration limit")
    if tol >= 1 or solver not in ("direct", "cg", "minres", "gmres", "bicgstab"):
        raise ValueError(
            "Choose direct, cg, minres, gmres or bicgstab with 0 < rtol < 1."
        )
    if solver == "direct" and preconditioner is not None:
        raise ValueError("Direct solvers do not use a preconditioner.")
    b = real(rhs, "right-hand side")
    if b.ndim != 1 or not len(b):
        raise ValueError("Expected a nonempty right-hand side vector.")
    n = len(b)
    op = isinstance(matrix, sla.LinearOperator)
    if not op:
        if sparse.issparse(matrix):
            a = sparse.csr_matrix(matrix)
            real(a.data, "system matrix")
            a = a.astype(np.float64, copy=False)
        else:
            a = sparse.csr_matrix(real(matrix, "system matrix"))
    else:
        if solver == "direct" or matrix.dtype != np.float64:
            raise ValueError("Use a Krylov solver with a real binary64 operator.")
        a = matrix
    if a.shape != (n, n):
        raise ValueError("Matrix and right-hand side dimensions disagree.")
    fixed, g = _essential(essential, n)
    free = np.setdiff1d(np.arange(n), fixed)
    x = np.zeros(n)
    x[fixed] = g
    if not len(free):
        return LinearResult(frozen(x), 0.0, 0, 0)
    f = (b - a @ x)[free]
    if op:

        def restricted(v: Array) -> Array:
            y = np.zeros(n)
            y[free] = v
            return np.asarray((a @ y)[free])

        system = sla.LinearOperator(
            (len(free),) * 2, matvec=restricted, dtype=np.float64
        )
    else:
        system = a[free][:, free] if len(fixed) else a
    steps = 0

    def iteration(_: object) -> None:
        nonlocal steps
        steps += 1

    if solver == "direct":
        with warnings.catch_warnings():
            warnings.simplefilter("error", sla.MatrixRankWarning)
            try:
                x[free] = sla.spsolve(system, f)
            except sla.MatrixRankWarning as exc:
                raise np.linalg.LinAlgError("Singular finite element system.") from exc
        steps = 1
    else:
        # Legacy GMRES counts inner iterations against maxiter.
        options = {"callback_type": "legacy"} if solver == "gmres" else {}
        defect = f
        # Some stopping tests scale the residual by the operator and
        # solution norms. Check the actual RHS-relative defect separately
        # and solve one correction equation within the remaining budget.
        for _ in range(2):
            sol, info = getattr(sla, solver)(
                system,
                defect,
                rtol=tol,
                maxiter=maxiter - steps,
                M=preconditioner,
                callback=iteration,
                **options,
            )
            if info != 0:
                raise np.linalg.LinAlgError(f"{solver} did not converge (info={info}).")
            x[free] += sol
            defect = f - system @ x[free]
            if steps >= maxiter or np.linalg.norm(defect) <= tol * np.linalg.norm(f):
                break
    scale = float(np.linalg.norm(f)) or 1.0
    residual = float(np.linalg.norm((a @ x - b)[free])) / scale
    if (
        not np.isfinite(x).all()
        or not np.isfinite(residual)
        or residual > max(50 * tol, 1e-11)
    ):
        raise np.linalg.LinAlgError(f"Unresolved free-row residual {residual:.3g}.")
    return LinearResult(frozen(x), residual, steps, len(free))


@dataclass(frozen=True, slots=True, eq=False)
class Schur:
    """Cellwise Schur complement and affine interior reconstruction."""

    matrix: Array
    rhs: Array
    particular: Array
    lift: Array

    def recover(self, trace: ArrayLike) -> Array:
        values = real(trace, "trace coefficients")
        if values.shape != self.rhs.shape:
            raise ValueError("Provide local interface values for every cell.")
        return np.asarray(self.particular - np.einsum("cij,cj->ci", self.lift, values))


def eliminate(
    interior: Array,
    coupling: Array,
    transpose: Array,
    trace: Array,
    load: Array,
    boundary: Array,
) -> Schur:
    """Eliminate the leading block of a batch of two-by-two systems.

    The lower coupling is supplied independently for nonsymmetric forms.
    Solve for the source and all columns together, without explicit inverses.
    """
    a, b, c, d, f, g = (
        real(x, "Schur block")
        for x in (interior, coupling, transpose, trace, load, boundary)
    )
    if f.ndim != 2 or g.ndim != 2:
        raise ValueError("Supply a matrix of local right-hand sides.")
    n, m = f.shape
    k = g.shape[1]
    if (
        len(g) != n
        or a.shape != (n, m, m)
        or b.shape != (n, m, k)
        or c.shape != (n, k, m)
        or d.shape != (n, k, k)
    ):
        raise ValueError("Incompatible local Schur blocks.")
    solution = np.linalg.solve(a, np.concatenate((f[..., None], b), axis=2))
    particular, lift = solution[..., 0], solution[..., 1:]
    return Schur(
        frozen(d - c @ lift),
        frozen(g - np.einsum("cij,cj->ci", c, particular)),
        frozen(particular),
        frozen(lift),
    )


def static_condensation(
    a: ElementMatrix,
    b: ElementVector,
    interior: ArrayLike,
    *,
    essential: Essential | None = None,
    solver: str = "direct",
    rtol: float = 1e-10,
    maxiter: int = 2000,
) -> LinearResult:
    """Solve via private local DOFs and reconstruct the full coefficient vector."""
    n = b.size
    if (
        a.shape != (n, n)
        or not np.array_equal(a.rows, a.cols)
        or not np.array_equal(a.rows, b.rows)
    ):
        raise ValueError("Static condensation requires matching finite element maps.")
    j = indices(interior, a.rows.shape[1], "interior")
    if j.ndim != 1 or not len(j) or len(np.unique(j)) != len(j):
        raise ValueError(
            "Choose distinct local interior DOFs. Increase the element degree if needed."
        )
    i = np.setdiff1d(np.arange(a.rows.shape[1]), j)
    private = a.rows[:, j]
    if np.any(np.bincount(a.rows.ravel(), minlength=n)[private] != 1):
        raise ValueError("Interior DOFs must be private to each element.")
    surface, ids = np.unique(a.rows[:, i], return_inverse=True)
    ids = ids.reshape(len(a.rows), len(i))
    fixed, values = _essential(essential, n)
    if not np.isin(fixed, surface).all() or not len(surface):
        raise ValueError("Keep a nonempty interface containing all essential DOFs.")
    m = len(surface)
    block = a.values
    schur = eliminate(
        block[:, j[:, None], j],
        block[:, j[:, None], i],
        block[:, i[:, None], j],
        block[:, i[:, None], i],
        b.values[:, j],
        b.values[:, i],
    )
    condensed = ElementMatrix(schur.matrix, ids, ids, (m, m))
    g = ElementVector(schur.rhs, ids, m)
    result = solve_linear(
        condensed.assemble(),
        g.assemble(),
        essential=(np.searchsorted(surface, fixed), values),
        solver=solver,
        rtol=rtol,
        maxiter=maxiter,
    )
    x = np.zeros(n)
    x[surface] = result.x
    x[private] = schur.recover(result.x[ids])
    return LinearResult(
        frozen(x), result.residual, result.iterations, result.system_size
    )
