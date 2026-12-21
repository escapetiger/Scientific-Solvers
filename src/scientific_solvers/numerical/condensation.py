"""Galerkin assembly in a learned affine trial space with exact exterior traces."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from ..fem import Space as PolynomialSpace
from ..mesh import Array, Indices, Mesh, indices
from ..neural.simplex import ElementOperator
from .space import Constrained, Matrix, Space, matrix


def element_splits(mesh: Mesh, cells: Indices) -> tuple[Indices, Indices]:
    """Original cells and the first child of each cell in subdivision order."""
    selected = indices(cells, len(mesh.cells), "element")
    children = (
        len(mesh.cells)
        - len(selected)
        + (mesh.dimension + 1) * np.arange(len(selected))
    )
    return selected, children


def element_mesh(mesh: Mesh, cells: Indices) -> Mesh:
    """Full P1 control mesh for the selected two-node neural motifs."""
    selected, children = element_splits(mesh, cells)
    return mesh.subdivide(selected).subdivide(children)


@dataclass(slots=True)
class Elements:
    operator: ElementOperator
    interior: Indices
    trace: Indices
    defect: float = 0.0
    assemblies: int = 0

    @classmethod
    def from_space(
        cls, operator: ElementOperator, space: Space | PolynomialSpace, count: int
    ) -> Elements:
        if isinstance(space, PolynomialSpace):
            if space.family != "H1" or space.degree != 1 or space.components != 1:
                raise ValueError(
                    "A neural element needs a continuous linear scalar host."
                )
            view = np.empty(len(space.mesh.points), dtype=np.int64)
            view[space.mesh.cells] = space.dofs
            size = space.ndofs
        else:
            if space.dg or space.degree != 1:
                raise ValueError("A neural element needs a continuous linear host.")
            view, size = space.view, space.size
        if count <= 0 or 2 * count >= size:
            raise ValueError("Invalid continuous neural element layout.")
        interior = view[-2 * count :].reshape(2, count).T
        return cls(operator, interior, np.setdiff1d(np.arange(size), interior))

    def diagnostics(self) -> dict[str, int | float | str]:
        return dict(
            neural_elements=len(self.interior),
            element_assemblies=self.assemblies,
            interior_defect=self.defect,
            operator=self.operator.fingerprint,
            retained_dofs=len(self.trace),
        )


class Reduced:
    """Only the retained variables enter the global factorization."""

    def __init__(
        self,
        form: Matrix,
        fixed: Indices,
        elements: Elements,
        *,
        wave_filter: bool = False,
    ):
        self.elements = elements
        i, t = elements.interior, elements.trace
        a = form.tocsr()
        diag = a.diagonal()[i]
        if np.any(diag <= 0.0):
            raise ValueError("Positive local forms required.")
        root = 1.0 / np.sqrt(diag)
        coupling = np.asarray(a[i[:, 0], i[:, 1]]).ravel() * root.prod(axis=1)
        local = np.arange(i.size, dtype=np.int64).reshape(-1, 2)
        ai = a[i.ravel()][:, i.ravel()].tocoo()
        if np.any(ai.row // 2 != ai.col // 2):
            raise ValueError(
                "Neural elements must share only retained degrees of freedom."
            )
        # A local neural response predicts both the trace basis and load lift.
        blocks = (
            elements.operator.response(coupling) * root[:, :, None] * root[:, None, :]
        )
        self.response = matrix(
            local[:, :, None], local[:, None, :], blocks, (i.size, i.size)
        )
        ordering = np.concatenate((t, i.ravel()))
        self.lift = sparse.vstack(
            (sparse.identity(len(t)), -self.response @ a[i.ravel()][:, t]), format="csr"
        )[np.argsort(ordering)]
        self.form = a
        self.transposed = self.lift.T.tocsr()
        fixed_trace = np.searchsorted(t, fixed)
        if not np.all(np.isin(fixed, t)):
            raise ValueError("An interior neuron cannot be a boundary node.")
        self.factor = Constrained(
            self.transposed @ a @ self.lift, fixed_trace, wave_filter=wave_filter
        )
        elements.assemblies += 1

    def __call__(self, rhs: Array, value: float | Array = 0.0) -> Array:
        private = self.elements.interior.ravel()
        offset = np.zeros_like(rhs)
        offset[private] = self.response @ rhs[private]
        reduced = self.transposed @ (rhs - self.form @ offset)
        field: Array = self.lift @ self.factor(reduced, value) + offset
        residual = (self.form @ field - rhs)[private]
        self.elements.defect = max(
            self.elements.defect, float(np.max(np.abs(residual)))
        )
        return field


def factor(
    form: Matrix,
    fixed: Indices,
    elements: Elements | None,
    *,
    wave_filter: bool = False,
) -> Constrained | Reduced:
    return (
        Constrained(form, fixed, wave_filter=wave_filter)
        if elements is None
        else Reduced(form, fixed, elements, wave_filter=wave_filter)
    )
