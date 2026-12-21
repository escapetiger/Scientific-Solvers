"""Conservative time stepping in continuous or broken polynomial spaces."""

from collections.abc import Sequence
from functools import cached_property
from math import ceil, comb, log
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from .. import fem
from .._checks import polynomial_degree
from ..fem.quadrature import lattice
from ..mesh import Array, Indices, Mesh
from .bernstein import evaluation, moments, partials, trace_indices

# SciPy's sparse types do not provide full public typing. All operators here
# have real binary64 entries and are stored as CSR or CSC on the CPU.
type Matrix = Any


def matrix(row: Indices, col: Indices, values: Array, shape: tuple[int, int]) -> Matrix:
    r, c, v = np.broadcast_arrays(row, col, values)
    a = sparse.coo_matrix((v.ravel(), (r.ravel(), c.ravel())), shape=shape).tocsr()
    a.eliminate_zeros()
    return a


def diagonal(values: Array) -> Matrix:
    return sparse.diags(values, format="csr")


def _block(local: Indices, values: Array, size: int) -> Matrix:
    return matrix(local[:, :, None], local[:, None, :], values, (size, size))


class Space:
    """Use nonnegative Bernstein coordinates on each Pᵖ simplex.

    Equal row sums make the lumped mass positive at every polynomial degree.
    The public finite element field is always stored in the library's nodal
    coordinates. A linear field already has identical coordinates.
    """

    def __init__(
        self,
        mesh: Mesh,
        periodic: tuple[int, ...] = (),
        *,
        dg: bool = False,
        degree: int = 1,
    ):
        self.mesh = mesh
        self.degree = polynomial_degree(degree, 1)
        self.dg = dg
        self.periodic = periodic
        self.faces = mesh.facets(periodic)
        self.dim = mesh.dimension
        self.q = comb(self.dim + degree, self.dim)
        if degree > 1 and self.q**2 * len(mesh.cells) > 16_000_000:
            raise ValueError(
                "Reduce the degree or mesh size before assembling polynomial balance laws."
            )
        self.vertex = (
            mesh.cells.ravel() if dg else np.arange(len(mesh.points), dtype=np.int64)
        )
        # Keep the inexpensive linear numbering used by NOEM's trace layout.
        if degree == 1 and not dg:
            self.view = mesh.identify(periodic)
            self.dofs = self.view[mesh.cells]
        else:
            self.dofs = self.basis.dofs
            corners = np.argmax(lattice(self.dim + 1, degree), axis=0)
            ids = self.dofs[:, corners]
            if dg:
                self.view = ids.ravel()
            else:
                self.view = np.empty(len(mesh.points), dtype=np.int64)
                self.view[mesh.cells] = ids
        self.size = int(self.dofs.max()) + 1
        self.weight = mesh.volumes / self.q
        self.mass: Array = np.bincount(
            self.dofs.ravel(),
            weights=np.repeat(self.weight, self.q),
            minlength=self.size,
        )
        f = self.faces
        self.left = self.dofs[f.left[:, None], trace_indices(f.left_nodes, degree)]
        right_nodes = (
            np.where((f.right < 0)[:, None], f.left_nodes, f.right_nodes)
            if degree > 1
            else f.right_nodes
        )
        self.right = self.dofs[
            np.maximum(f.right, 0)[:, None], trace_indices(right_nodes, degree)
        ]
        self.boundary = np.unique(self.left[f.right < 0])

    @cached_property
    def basis(self) -> fem.Space:
        return fem.Space(
            self.mesh, "L2" if self.dg else "H1", self.degree, periodic=self.periodic
        )

    @cached_property
    def face_mass(self) -> Array:
        return moments(self.dim - 1, self.degree, self.degree)

    @cached_property
    def reference_mass(self) -> Array:
        return moments(self.dim, self.degree, self.degree)

    @cached_property
    def transform(self) -> Matrix:
        # Each H1 row is shared. Use its first cell to evaluate the trace
        # once, independent of vertex valence and periodic identification.
        # The linear NOEM trace quotient is ordered by physical coordinates.
        # Native periodic nodes keep the archive's vertex-based numbering.
        _, first = np.unique(self.basis.dofs, return_index=True)
        cell, local = np.divmod(first, self.q)
        return matrix(
            np.arange(self.size)[:, None],
            self.dofs[cell],
            evaluation(self.dim, self.degree, self.basis.lobatto)[local],
            (self.size, self.size),
        )

    def nodal(self, values: Array) -> Array:
        """Primitive control coordinates to physical nodal values."""
        if self.degree == 1 and (self.dg or not self.periodic):
            return values
        return np.asarray(self.transform @ values)

    def control(self, nodal: Array) -> Array:
        """Convert interpolated native values to Bernstein coefficients cellwise."""
        _, first = np.unique(self.dofs, return_index=True)
        v = self.basis
        local = nodal[v.dofs].transpose(1, 0, 2).reshape(self.q, -1)
        coefficients = np.linalg.solve(
            evaluation(self.dim, self.degree, v.lobatto), local
        )
        values = coefficients.reshape(self.q, len(self.dofs), -1).transpose(1, 0, 2)
        return np.asarray(values.reshape(self.dofs.size, -1)[first])

    def restrict(self, values: Array) -> Array:
        """Elevate piecewise linear inputs without inventing sub-grid data."""
        if self.degree == 1:
            if self.dg:
                return values[self.vertex].copy()
            if not self.periodic:
                return values.copy()
            local = values[self.mesh.cells]
        else:
            local = (lattice(self.dim + 1, self.degree) / self.degree) @ values[
                self.mesh.cells
            ]
            if self.dg:
                return np.asarray(local.reshape(self.size, -1))
        return self.scatter(local * self.weight[:, None, None]) / self.mass[:, None]

    def scatter(self, local: Array) -> Array:
        values = local.reshape(self.dofs.size, -1)
        if self.dg:
            # L2 simplices number every cell's coefficients consecutively.
            return values
        return np.stack(
            [
                np.bincount(self.dofs.ravel(), weights=v, minlength=self.size)
                for v in values.T
            ],
            axis=1,
        )

    @cached_property
    def consistent(self) -> Matrix:
        block = self.mesh.volumes[:, None, None] * self.reference_mass
        return _block(self.dofs, block, self.size)

    def _gradient(self, axis: int) -> Array:
        if self.degree == 1:
            return np.asarray(
                self.weight[:, None, None] * self.mesh.gradients[:, None, :, axis]
            )
        ref = partials(self.dim, self.degree)
        return np.asarray(
            (
                self.mesh.volumes[:, None]
                * self.mesh.gradients[:, :, axis]
                @ ref.reshape(-1, self.dim + 1).T
            ).reshape(-1, self.q, self.q)
        )

    @cached_property
    def derivative(self) -> tuple[Matrix, ...]:
        """Integral of test times strong derivative with a central DG trace."""
        f = self.faces
        internal = f.right >= 0
        left, right = self.left[internal], self.right[internal]
        shape = (self.size, self.size)
        result = []
        for axis in range(self.dim):
            local = self._gradient(axis)
            c = _block(self.dofs, local, self.size)
            if self.dg:
                weight = self.face_mass
                a = (
                    0.5
                    * (f.areas[internal] * f.normals[internal, axis])[:, None, None]
                    * weight
                )
                for rows in (left, right):
                    c += matrix(rows[:, :, None], right[:, None, :], a, shape) - matrix(
                        rows[:, :, None], left[:, None, :], a, shape
                    )
            result.append(c.tocsr())
        return tuple(result)

    @cached_property
    def weak_gradient(self) -> tuple[Matrix, ...]:
        """Continuous pressure gradient paired with either velocity space."""
        if not self.dg:
            return self.derivative
        index = self.pressure_space.dofs
        n = int(np.max(index)) + 1
        return tuple(
            matrix(
                self.dofs[:, :, None],
                index[:, None, :],
                self._gradient(j),
                (self.size, n),
            )
            for j in range(self.dim)
        )

    @cached_property
    def pressure_space(self) -> "Space":
        return Space(self.mesh, self.periodic, degree=self.degree) if self.dg else self

    def stiffness(
        self, coefficient: float | Array = 1.0, *, dirichlet: Sequence[int] = ()
    ) -> Matrix:
        """Diffusion form. DG uses symmetric interior penalty and weak Dirichlet traces."""
        mesh = self.mesh
        k = np.broadcast_to(
            np.asarray(coefficient, dtype=np.float64), mesh.volumes.shape
        )
        if np.any(k < 0.0) or not np.isfinite(k).all():
            raise ValueError("Diffusivity must be finite and nonnegative.")
        if not np.any(k):
            return sparse.csr_matrix((self.size, self.size))
        if self.degree == 1 and not self.dg:
            # Closed-form volume block for the linear simplex.
            g = mesh.gradients
            return _block(
                self.dofs,
                (mesh.volumes * k)[:, None, None] * (g @ g.transpose(0, 2, 1)),
                self.size,
            )
        material = fem.CellData(k)
        if self.dg:
            form, _ = fem.dg_diffusion(self.basis, material, tags=tuple(dirichlet))
        else:
            form = fem.diffusion(self.basis, material).assemble()
        if self.degree == 1:
            return form
        return (self.transform.T @ form @ self.transform).tocsr()

    @cached_property
    def unit_diffusion(self) -> Matrix:
        return self.stiffness()

    def graph(self) -> tuple[Indices, Indices, Array]:
        """Undirected graph from transport integrals, retaining both orientations."""
        first, *remaining = self.derivative
        square = first.multiply(first)
        for component in remaining:
            square = square + component.multiply(component)
        lengths = square.sqrt()
        pairs = sparse.triu(lengths.maximum(lengths.T), k=1, format="coo")
        return (
            pairs.row.astype(np.int64),
            pairs.col.astype(np.int64),
            np.asarray(pairs.data),
        )


class Constrained:
    """Reuse the constrained form for scalar or multiple simultaneous loads.

    Large wave filters can avoid fill by using a verified Jacobi contraction.
    The choice is fixed by the matrix and never by the result of a solve.
    """

    def __init__(self, form: Matrix, fixed: Indices, *, wave_filter: bool = False):
        self.fixed = fixed
        self.free = np.setdiff1d(np.arange(form.shape[0]), fixed)
        self.cross = form[self.free][:, fixed]
        if len(self.free) == 0:
            raise ValueError("There are no free degrees of freedom. Refine the mesh.")
        a = form[self.free][:, self.free].tocsr()
        self.sweeps: int | None = None
        if wave_filter:
            d = a.diagonal()
            if np.all(d > 0):
                off = a - diagonal(d)
                w = off.multiply((-1.0 / d)[:, None]).tocsr()
                ratio = float(abs(w).sum(axis=1).max())
                if ratio <= 0.125:
                    self.diag = d
                    self.iteration = w
                    # For x_0=b and x_{n+1}=b+Wx_n, the scaled residual
                    # equals W^{n+1}b. Bound its infinity norm a priori.
                    target = np.finfo(np.float64).eps / 4
                    self.sweeps = ceil(log(target) / log(ratio)) if ratio else 0
                    return
        self.factor = splu(a.tocsc())

    def _solve(self, rhs: Array) -> Array:
        if self.sweeps is None:
            result: Array = self.factor.solve(rhs)
            return result
        b: Array = rhs / self.diag if rhs.ndim == 1 else rhs / self.diag[:, None]
        x = b
        for _ in range(self.sweeps):
            x = b + self.iteration @ x
        residual = np.max(np.abs(b - x + self.iteration @ x), axis=0)
        limit = 128 * np.finfo(np.float64).eps * np.max(np.abs(b), axis=0)
        if not np.all(residual <= limit):
            raise FloatingPointError(
                "The scaled wave filter residual exceeded tolerance."
            )
        return x

    def __call__(self, rhs: Array, value: float | Array = 0.0) -> Array:
        result = np.empty_like(rhs)
        result[self.fixed] = value
        result[self.free] = self._solve(
            rhs[self.free] - self.cross @ result[self.fixed]
        )
        return result
