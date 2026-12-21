"""Tensor-product NURBS geometry, rational fields and isogeometric integration."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from math import prod
from typing import Self

import numpy as np
from numpy.typing import ArrayLike
from scipy import sparse
from scipy.interpolate import BSpline

from .._checks import count, polynomial_degree
from ..mesh import Array, Indices, Mesh, frozen, real
from ..problems import check_bounds
from .algebra import ElementMatrix, ElementVector, batches, solve_linear
from .forms import Coefficient, evaluate, inner
from .quadrature import quadrature
from .tensor import tensor_quadrature


def _tensor(axes: Sequence[Array]) -> Array:
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(axes))


def _degrees(degree: int | Sequence[int], d: int) -> tuple[int, ...]:
    p = (degree,) * d if isinstance(degree, int) else tuple(degree)
    if len(p) != d:
        raise ValueError("Provide one spline degree per parameter axis.")
    return tuple(polynomial_degree(i, 1) for i in p)


def _greville(t: Array, p: int) -> Array:
    return np.asarray(
        np.column_stack([t[i : len(t) - p - 1 + i] for i in range(1, p + 1)]).mean(
            axis=-1
        )
    )


def _basis(t: Array, p: int, u: Array) -> tuple[Indices, Array, Array]:
    """Nonzero B-splines on each open knot span, including endpoint limits."""
    spans = np.minimum(np.searchsorted(t, u, side="right") - 1, len(t) - p - 2)
    start = spans - p
    values = np.ones((len(u), 1))
    for k in range(1, p + 1):
        ids = spans[:, None] - k + 1 + np.arange(k)
        scaled = values / (t[ids + k] - t[ids])
        values = np.zeros((len(u), k + 1))
        values[:, :k] += (t[ids + k] - u[:, None]) * scaled
        values[:, 1:] += (u[:, None] - t[ids]) * scaled
    deriv = np.zeros_like(values)
    deriv[:, :-1] -= p * scaled
    deriv[:, 1:] += p * scaled
    return np.asarray(start[:, None] + np.arange(p + 1)), values, deriv


@dataclass(frozen=True, slots=True, eq=False)
class PatchTable:
    """Active control indices, rational values, physical gradients and geometry."""

    dofs: Indices
    values: Array
    gradients: Array
    points: Array
    jacobians: Array
    determinants: Array


@dataclass(frozen=True, slots=True, eq=False, init=False)
class NURBSPatch:
    """One clamped rational tensor patch in one to three dimensions.

    Control point shape is (n1,...,nd,d). Only positive weights and
    orientation-preserving, nonsingular geometry are supported. Internal
    knot multiplicity may vary from one to the polynomial degree.
    """

    knots: tuple[Array, ...]
    degrees: tuple[int, ...]
    control: Array
    weights: Array
    spans: Array

    def __init__(
        self,
        knots: Sequence[ArrayLike],
        degree: int | Sequence[int],
        control: ArrayLike,
        weights: ArrayLike | None = None,
    ) -> None:
        axes = tuple(frozen(real(t, "knots")) for t in knots)
        d = len(axes)
        if d not in (1, 2, 3):
            raise ValueError("Choose one to three knot vectors.")
        degrees = _degrees(degree, d)
        breaks = []
        for t, p in zip(axes, degrees, strict=True):
            values, sizes = np.unique(t, return_counts=True)
            if (
                t.ndim != 1
                or len(values) < 2
                or np.any(np.diff(t) < 0)
                or sizes[0] != p + 1
                or sizes[-1] != p + 1
                or np.any(sizes[1:-1] > p)
            ):
                raise ValueError(
                    "Use clamped knot vectors with connected interior spans."
                )
            breaks.append(values)
        shape = tuple(len(t) - p - 1 for t, p in zip(axes, degrees, strict=True))
        points = real(control, "control points")
        w = np.ones(shape) if weights is None else real(weights, "spline weights")
        if points.shape != (*shape, d) or w.shape != shape or np.any(w <= 0):
            raise ValueError("Provide a matching control net with positive weights.")
        limits = np.stack(
            (_tensor([x[:-1] for x in breaks]), _tensor([x[1:] for x in breaks])),
            axis=1,
        )
        object.__setattr__(self, "knots", axes)
        object.__setattr__(self, "degrees", degrees)
        object.__setattr__(self, "control", frozen(points))
        object.__setattr__(self, "weights", frozen(w))
        object.__setattr__(self, "spans", frozen(limits))

    @classmethod
    def from_axes(
        cls, axes: Sequence[ArrayLike], degree: int | Sequence[int] = 2
    ) -> Self:
        """Identity geometry with simple internal knots at the supplied breaks."""
        d = len(axes)
        if d not in (1, 2, 3):
            raise ValueError("Expected one to three coordinate axes.")
        degrees = _degrees(degree, d)
        knots = []
        sites = []
        for data, p in zip(axes, degrees, strict=True):
            t = real(data, "spline breaks")
            if t.ndim != 1 or len(t) < 2 or np.any(np.diff(t) <= 0):
                raise ValueError("Use increasing spline breaks.")
            axis = np.pad(t, p, mode="edge")
            knots.append(axis)
            sites.append(_greville(axis, p))
        return cls(knots, degrees, _tensor(sites).reshape(*(len(x) for x in sites), d))

    @classmethod
    def box(
        cls,
        bounds: Sequence[Sequence[float]],
        resolution: int | Sequence[int],
        *,
        degree: int | Sequence[int] = 2,
    ) -> Self:
        """Uniform spans on a rectangular box with identity geometry."""
        d = len(bounds)
        limits = check_bounds(bounds, d)
        n = (resolution,) * d if isinstance(resolution, int) else tuple(resolution)
        if len(n) != d:
            raise ValueError("Provide a span count per dimension.")
        return cls.from_axes(
            [
                np.linspace(a, b, count(r, "spans") + 1)
                for (a, b), r in zip(limits, n, strict=True)
            ],
            degree,
        )

    @property
    def dimension(self) -> int:
        return len(self.knots)

    @property
    def ndofs(self) -> int:
        return int(self.weights.size)

    @property
    def local_size(self) -> int:
        return prod(p + 1 for p in self.degrees)

    @property
    def greville(self) -> Array:
        return _tensor(
            [_greville(t, p) for t, p in zip(self.knots, self.degrees, strict=True)]
        )

    def boundary_dofs(self) -> Indices:
        mask = np.ones(self.weights.shape, dtype=bool)
        mask[(slice(1, -1),) * self.dimension] = False
        return np.flatnonzero(mask)

    def refine(self, axis: int, knots: Sequence[float]) -> Self:
        """Insert knots in homogeneous coordinates without changing geometry."""
        if count(axis, "axis", 0) >= self.dimension or not len(knots):
            raise ValueError("Use a valid axis and nonempty insertion sequence.")
        w = self.weights[..., None]
        homogeneous = np.concatenate((w * self.control, w), axis=-1)
        t, p = self.knots[axis], self.degrees[axis]
        spline = BSpline(t, np.moveaxis(homogeneous, axis, 0), p)
        for u in real(knots, "inserted knots"):
            if not t[0] < u < t[-1] or np.sum(spline.t == u) >= p:
                raise ValueError("Insert interior knots up to the spline degree.")
            spline = spline.insert_knot(u)
        axes = list(self.knots)
        axes[axis] = spline.t
        net = np.moveaxis(spline.c, 0, axis)
        return type(self)(
            axes, self.degrees, net[..., :-1] / net[..., [-1]], net[..., -1]
        )

    def tabulate(self, parameters: ArrayLike) -> PatchTable:
        u = real(parameters, "patch coordinates")
        d = self.dimension
        if u.ndim != 2 or u.shape[1] != d or not len(u):
            raise ValueError("Expected parameter points [point, dimension].")
        values = np.ones((len(u), 1))
        grad = np.zeros((len(u), 1, d))
        dofs = np.zeros((len(u), 1), dtype=np.int64)
        for axis, (t, p) in enumerate(zip(self.knots, self.degrees, strict=True)):
            x = u[:, axis]
            if np.any((x < t[0] - 1e-12) | (x > t[-1] + 1e-12)):
                raise ValueError("Coordinates outside the parameter domain.")
            ids, b, db = _basis(t, p, np.clip(x, t[0], t[-1]))
            dofs = (
                dofs[:, :, None] * self.weights.shape[axis] + ids[:, None, :]
            ).reshape(len(u), -1)
            derivatives = grad[:, :, None, :] * b[:, None, :, None]
            derivatives[..., axis] = values[:, :, None] * db[:, None, :]
            values = (values[:, :, None] * b[:, None, :]).reshape(len(u), -1)
            grad = derivatives.reshape(len(u), -1, d)
        w = self.weights.ravel()[dofs]
        numerator = values * w
        denominator = numerator.sum(axis=1, keepdims=True)
        basis = numerator / denominator
        dbasis = grad * w[..., None]
        dbasis = (
            dbasis - basis[..., None] * dbasis.sum(axis=1, keepdims=True)
        ) / denominator[..., None]
        control = self.control.reshape(-1, d)[dofs]
        points = np.einsum("ni,nij->nj", basis, control)
        jac = control.swapaxes(1, 2) @ dbasis
        det = np.linalg.det(jac)
        if np.any(~np.isfinite(det)) or np.any(
            det <= 1e-13 * np.max(np.abs(jac), axis=(1, 2)) ** d
        ):
            raise ValueError("Singular or inverted rational geometry.")
        gradient = dbasis @ np.linalg.inv(jac)
        return PatchTable(dofs, basis, gradient, points, jac, det)

    def coordinates(self, points: ArrayLike) -> Array:
        """Invert the geometry at physical sites with bounded Newton iterations."""
        x = real(points, "physical coordinates")
        d = self.dimension
        if x.ndim != 2 or x.shape[-1] != d or not len(x):
            raise ValueError("Expected physical points [point, dimension].")
        lo = np.array([t[0] for t in self.knots])
        hi = np.array([t[-1] for t in self.knots])
        net = self.control.reshape(-1, d)
        lengths = np.ptp(net, axis=0)
        if np.any(lengths <= 0):
            raise ValueError("Singular rational geometry.")
        u = lo + (hi - lo) * np.clip((x - net.min(axis=0)) / lengths, 0, 1)
        for _ in range(32):
            table = self.tabulate(u)
            delta = x - table.points
            if np.all(np.abs(delta) <= 2e-12 * lengths):
                return np.asarray(u)
            step = np.linalg.solve(table.jacobians, delta[..., None])[..., 0]
            u = np.clip(u + step, lo, hi)
        raise ValueError(
            "Physical site outside the patch or geometry inversion did not converge."
        )


def _integrate(
    patch: NURBSPatch, order: int | None, mesh: Mesh | None = None
) -> Iterator[tuple[Indices, PatchTable, Array]]:
    d = patch.dimension
    # Nonuniform weights make even the geometry measure rational.
    default = max(patch.degrees) + 2
    if np.ptp(patch.weights) > 0:
        default = max(10, 2 * default)
    k = default if order is None else count(order, "Gauss order")
    if mesh is None:
        nodes, weights = tensor_quadrature(d, 2 * k - 1)
        n = len(patch.spans)
    else:
        if mesh.dimension != d or mesh.kind != "structured":
            raise ValueError("Spline integration needs a matching structured mesh.")
        axes = [np.unique(col) for col in mesh.points.T]
        if (
            any(
                not np.array_equal(np.unique(t), axis)
                for t, axis in zip(patch.knots, axes, strict=True)
            )
            or not np.all(patch.weights == 1)
            or not np.allclose(
                patch.control.reshape(-1, d), patch.greville, rtol=0.0, atol=1.0e-13
            )
        ):
            raise ValueError(
                "Simplex integration requires identical Cartesian spans and identity geometry."
            )
        nodes, weights = quadrature(
            d, 2 * k - 1 if order is not None else 2 * sum(patch.degrees) + 1
        )
        n = len(mesh.cells)
    for ids in batches(n, len(weights) * patch.local_size * d):
        if mesh is None:
            cells = patch.spans[ids]
            length = cells[:, 1] - cells[:, 0]
            x = cells[:, 0, None, :] + length[:, None, :] * nodes
            measure = np.prod(length, axis=-1)
        else:
            x = nodes @ mesh.points[mesh.cells[ids]]
            measure = mesh.volumes[ids]
        table = patch.tabulate(x.reshape(-1, d))
        if mesh is not None:
            local = table.dofs.reshape(len(ids), len(weights), -1)
            if np.any(local != local[:, :1]):
                raise ValueError(
                    "Each integration cell must belong to a single knot span."
                )
        det = table.determinants.reshape(len(ids), len(weights))
        yield ids, table, weights * measure[:, None] * det


@dataclass(frozen=True, slots=True, init=False, eq=False)
class NURBSField:
    """Scalar rational field in a given geometry patch."""

    space: NURBSPatch
    coefficients: Array

    def __init__(self, space: NURBSPatch, coefficients: ArrayLike) -> None:
        v = real(coefficients, "control coefficients")
        if v.shape != (space.ndofs,):
            raise ValueError("A field needs one coefficient per control point.")
        object.__setattr__(self, "space", space)
        object.__setattr__(self, "coefficients", frozen(v))

    def _values(self, table: PatchTable, operator: str) -> Array:
        c = self.coefficients[table.dofs]
        if operator == "value":
            return np.asarray(np.sum(c * table.values, axis=1, keepdims=True))
        if operator == "grad":
            return np.asarray(np.einsum("ni,nij->nj", c, table.gradients))
        raise ValueError("Choose value or grad for a spline field.")

    def evaluate(self, parameters: ArrayLike, operator: str = "value") -> Array:
        """Evaluate at *parameter* sites [point, dimension]."""
        sites = real(parameters, "patch coordinates")
        d = self.space.dimension
        if sites.ndim != 2 or sites.shape[1] != d or not len(sites):
            raise ValueError("Expected parameter points [point, dimension].")
        result = np.empty((len(sites), d if operator == "grad" else 1))
        for ids in batches(len(sites), self.space.local_size * d):
            result[ids] = self._values(self.space.tabulate(sites[ids]), operator)
        return result

    def at(self, point: ArrayLike, *, operator: str = "value") -> Array:
        """Sample at a physical coordinate, inverting the patch map."""
        x = real(point, "physical point")
        if x.shape != (self.space.dimension,):
            raise ValueError("Invalid point dimension.")
        return np.asarray(self.evaluate(self.space.coordinates(x[None]), operator)[0])

    def integral(self, operator: str = "value", *, order: int | None = None) -> Array:
        value = np.zeros(self.space.dimension if operator == "grad" else 1)
        for _, table, w in _integrate(self.space, order):
            value += w.ravel() @ self._values(table, operator)
        return value

    def l2_error(
        self,
        exact: Coefficient | None = None,
        operator: str = "value",
        *,
        order: int | None = None,
    ) -> float:
        squared = 0.0
        for ids, table, w in _integrate(self.space, order):
            x = table.points.reshape(*w.shape, -1)
            error = self._values(table, operator).reshape(*w.shape, -1)
            if exact is not None:
                error -= evaluate(
                    exact, x, ids, len(self.space.spans), (error.shape[-1],)
                )
            squared += float(np.einsum("cq,cqs,cqs", w, error, error))
        return float(np.sqrt(squared))


def iga_forms(
    patch: NURBSPatch,
    source: Coefficient = 1.0,
    conductivity: Coefficient = 1.0,
    *,
    order: int | None = None,
    integration_mesh: Mesh | None = None,
) -> tuple[ElementMatrix, ElementMatrix, ElementVector]:
    """Rational stiffness, mass and load, integrated in physical volume.

    Optional Cartesian simplex integration preserves a separate conductivity
    per triangle or tetrahedron inside a structured knot span.
    """
    d = patch.dimension
    n = len(patch.spans) if integration_mesh is None else len(integration_mesh.cells)
    width = patch.local_size
    rows = np.empty((n, width), dtype=np.int64)
    stiffness = np.empty((n, width, width))
    mass = np.empty_like(stiffness)
    rhs = np.empty((n, width))
    for ids, table, w in _integrate(patch, order, integration_mesh):
        rows[ids] = table.dofs[:: w.shape[1]]
        points = table.points.reshape(*w.shape, d)
        k = evaluate(conductivity, points, ids, n)
        if np.any(k <= 0.0):
            raise ValueError("Positive conductivity is required.")
        g = evaluate(source, points, ids, n)
        grad = table.gradients.reshape(*w.shape, width, d)
        basis = table.values.reshape(*w.shape, width, 1)
        stiffness[ids] = inner(grad, grad, k * w)
        mass[ids] = inner(basis, basis, w)
        rhs[ids] = np.einsum("cq,cqi,cq->ci", g, basis[..., 0], w)
    shape = (patch.ndofs,) * 2
    return (
        ElementMatrix(stiffness, rows, rows, shape),
        ElementMatrix(mass, rows, rows, shape),
        ElementVector(rhs, rows, patch.ndofs),
    )


def iga_boundary(patch: NURBSPatch, data: Coefficient) -> tuple[Indices, Array]:
    """Interpolate boundary data by rational collocation at Greville points."""
    ids = patch.boundary_dofs()
    table = patch.tabulate(patch.greville[ids])
    values = evaluate(data, table.points[None], np.array([0]), 1).ravel()
    row = np.repeat(np.arange(len(ids)), patch.local_size)
    collocation = sparse.coo_matrix(
        (table.values.ravel(), (row, table.dofs.ravel())), shape=(len(ids), patch.ndofs)
    ).tocsr()
    return ids, solve_linear(collocation[:, ids], values).x
