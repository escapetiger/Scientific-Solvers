"""Galerkin and skeleton discretizations for scalar and vector elliptic problems."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .._checks import count, positive
from ..mesh import Array, Mesh, frozen, real
from .algebra import (
    ElementMatrix,
    ElementVector,
    LinearResult,
    eliminate,
    solve_linear,
    static_condensation,
)
from .dg import dg_diffusion, dg_elasticity
from .fields import Field, TraceField, essential, trace_projection
from .forms import (
    CellData,
    Coefficient,
    _sides,
    bilinear,
    boundary_load,
    curl_curl,
    diffusion,
    div_div,
    elasticity,
    evaluate,
    inner,
    load,
    mass,
    trace_jump,
)
from .partial import PartialForm
from .spaces import Space, TraceSpace
from .splines import NURBSField, NURBSPatch, iga_boundary, iga_forms
from .tensor import TensorSpace, VolumeSpace


@dataclass(frozen=True, slots=True, eq=False)
class Result[T: (Field, NURBSField) = Field]:
    """A native field and algebraic diagnostics, with method-specific outputs.

    A mixed flux is -k grad(u). Hybridization returns the scalar trace.
    Primal DPG returns the trace of k grad(u) along the fixed face normal
    and a broken test-space residual norm per cell.
    """

    field: T
    method: str
    system_size: int
    residual: float
    iterations: int
    flux: Field | None = None
    trace: TraceField | None = None
    indicators: Array | None = None

    @property
    def ndofs(self) -> int:
        n = self.field.space.ndofs
        if self.flux is not None:
            n += self.flux.space.ndofs
        if self.trace is not None:
            n += self.trace.space.ndofs
        return n


def _solve(
    space: VolumeSpace,
    a: ElementMatrix,
    b: ElementVector,
    data: Coefficient,
    solver: str,
    condense: bool,
    method: str,
) -> Result:
    g = essential(space, data)
    result = (
        static_condensation(a, b, space.interior, essential=g, solver=solver)
        if condense
        else solve_linear(a.assemble(), b.assemble(), essential=g, solver=solver)
    )
    return Result(
        Field(space, result.x),
        method,
        result.system_size,
        result.residual,
        result.iterations,
    )


def _assembly(assembly: str, solver: str | None, eligible: bool) -> str:
    if assembly == "full":
        return "direct" if solver is None else solver
    if assembly != "partial" or not eligible:
        raise ValueError(
            "Partial assembly requires a conforming uncondensed formulation."
        )
    if solver == "direct":
        raise ValueError("Partial assembly requires a Krylov solver.")
    return "cg" if solver is None else solver


def _partial_solve(
    v: VolumeSpace,
    terms: tuple[tuple[str, Coefficient, float], ...],
    source: Coefficient,
    data: Coefficient,
    solver: str,
    name: str,
) -> Result:
    """Apply a sum of quadrature forms with a free-row Jacobi inverse."""
    g = essential(v, data)
    diagonal = np.zeros(v.ndofs)
    operator = None
    for op, k, scale in terms:
        form = PartialForm(v, trial_op=op, test_op=op, coefficient=k)
        term = form.as_operator() * scale
        operator = term if operator is None else operator + term
        diagonal += scale * form.diagonal()
    free = np.setdiff1d(np.arange(v.ndofs), g[0])
    if np.any(diagonal[free] <= 0):
        raise ValueError(
            "Partial Jacobi preconditioning requires positive diagonal entries."
        )
    inverse = sparse.diags(1.0 / diagonal[free]) if free.size else None
    r = solve_linear(
        operator,
        load(v, source).assemble(),
        essential=g,
        solver=solver,
        preconditioner=inverse,
    )
    return Result(Field(v, r.x), name, r.system_size, r.residual, r.iterations)


def _positive(k: Coefficient, *, inverse: bool = False) -> Coefficient:
    """Positive scalar conductivity, with the reciprocal taken pointwise."""

    def check(v: Array) -> Array:
        if np.any(v <= 0.0):
            raise ValueError("Conductivity must be positive.")
        return 1.0 / v if inverse else v

    if isinstance(k, CellData):
        if k.values.ndim != 1:
            raise ValueError("Use scalar conductivity per cell.")
        return CellData(check(k.values), on_simplices=k.on_simplices)
    if callable(k):

        def law(x: Array) -> Array:
            value = real(k(x), "conductivity")
            if value.shape not in ((), x.shape[:-1]):
                raise ValueError("Use scalar conductivity at each point.")
            return check(value)

        return law
    value = real(k, "conductivity")
    if value.ndim != 0:
        raise ValueError("Use scalar conductivity or explicit CellData.")
    return check(value)


def poisson(
    mesh: Mesh,
    source: Coefficient = 1.0,
    *,
    conductivity: Coefficient = 1.0,
    dirichlet: Coefficient = 0.0,
    degree: int = 1,
    method: str = "cg",
    solver: str | None = None,
    assembly: str = "full",
    penalty: float | None = None,
    enrichment: int | None = None,
    tensor: bool = False,
) -> Result:
    """Solve -div(k grad u) = source with scalar k and full Dirichlet data.

    Use cg, cr, condensed, sipg, iipg, nipg, mixed, hybrid, hdg or dpg.
    The degree is p for the primal polynomial or p for the RT family
    paired with discontinuous degree p-1 pressure. Use the forms API
    to compose more general material laws and boundary conditions.
    """
    count(degree, "degree")
    solver = _assembly(assembly, solver, method == "cg")
    if penalty is not None and method not in ("sipg", "iipg", "nipg", "hdg"):
        raise ValueError("This formulation does not use a penalty.")
    penalty = 4.0 if penalty is None else penalty
    if method != "dpg" and enrichment is not None:
        raise ValueError("Only DPG accepts test enrichment.")
    if method in ("iipg", "nipg") and solver in ("cg", "minres"):
        raise ValueError("Use direct, gmres or bicgstab for a nonsymmetric system.")
    if tensor and method not in ("cg", "sipg", "iipg", "nipg", "condensed", "mixed"):
        raise ValueError(
            "Choose cg, condensed, mixed, sipg, iipg or nipg for Cartesian elements."
        )
    basis = TensorSpace if tensor else Space
    k = _positive(conductivity)
    if method in ("mixed", "hybrid"):
        return mixed_darcy(
            mesh,
            source,
            conductivity=k,
            dirichlet=dirichlet,
            degree=degree,
            hybridize=method == "hybrid",
            tensor=tensor,
            solver=solver,
        )
    if method == "hdg":
        return _hdg(mesh, source, k, dirichlet, degree, solver, penalty)
    if method == "dpg":
        return _dpg(mesh, source, k, dirichlet, degree, solver, enrichment)
    if method in ("sipg", "iipg", "nipg"):
        v = basis(mesh, "L2", degree)
        a, g = dg_diffusion(v, k, dirichlet, scheme=method, penalty=penalty)
        result = solve_linear(a, load(v, source).assemble() + g, solver=solver)
        return Result(
            Field(v, result.x),
            method,
            result.system_size,
            result.residual,
            result.iterations,
        )
    if method not in ("cg", "cr", "condensed"):
        raise ValueError("Unknown simplex Poisson method.")
    v = basis(mesh, "CR" if method == "cr" else "H1", degree)
    if assembly == "partial":
        return _partial_solve(v, (("grad", k, 1.0),), source, dirichlet, solver, method)
    return _solve(
        v,
        diffusion(v, k),
        load(v, source),
        dirichlet,
        solver,
        method == "condensed",
        method,
    )


def linear_elasticity(
    mesh: Mesh,
    force: Coefficient,
    *,
    lam: Coefficient = 1.0,
    mu: Coefficient = 1.0,
    dirichlet: Coefficient = 0.0,
    degree: int = 1,
    solver: str | None = None,
    assembly: str = "full",
    condense: bool = False,
    tensor: bool = False,
    method: str = "cg",
    penalty: float | None = None,
) -> Result:
    """Solve -div(2 μ ε(u) + λ div(u) I) = force with prescribed displacement."""
    basis = TensorSpace if tensor else Space
    solver = _assembly(assembly, solver, method == "cg" and not condense)
    if method in ("sipg", "iipg", "nipg"):
        if condense:
            raise ValueError("Use continuous elasticity for static condensation.")
        if method != "sipg" and solver in ("cg", "minres"):
            raise ValueError("Use direct, gmres or bicgstab for a nonsymmetric system.")
        v = basis(mesh, "L2", degree, components=mesh.dimension)
        mat, g = dg_elasticity(
            v,
            lam,
            mu,
            dirichlet,
            scheme=method,
            penalty=4.0 if penalty is None else penalty,
        )
        result = solve_linear(mat, load(v, force).assemble() + g, solver=solver)
        return Result(
            Field(v, result.x),
            method,
            result.system_size,
            result.residual,
            result.iterations,
        )
    if method != "cg" or penalty is not None:
        raise ValueError("Choose cg or an interior penalty elasticity method.")
    v = basis(mesh, "H1", degree, components=mesh.dimension)
    if assembly == "partial":
        return _partial_solve(
            v,
            (("symgrad", mu, 2.0), ("div", lam, 1.0)),
            force,
            dirichlet,
            solver,
            "elasticity",
        )
    return _solve(
        v,
        elasticity(v, lam, mu),
        load(v, force),
        dirichlet,
        solver,
        condense,
        "elasticity",
    )


def maxwell(
    mesh: Mesh,
    source: Coefficient,
    *,
    alpha: Coefficient = 1.0,
    beta: Coefficient = 1.0,
    tangent: Coefficient = 0.0,
    degree: int = 1,
    solver: str | None = None,
    assembly: str = "full",
    condense: bool = False,
    tensor: bool = False,
) -> Result:
    """Definite Maxwell problem with curl-curl and mass terms in H(curl)."""
    solver = _assembly(assembly, solver, not condense)
    v = (TensorSpace if tensor else Space)(mesh, "ND", degree)
    if assembly == "partial":
        return _partial_solve(
            v,
            (("curl", alpha, 1.0), ("value", beta, 1.0)),
            source,
            tangent,
            solver,
            "maxwell",
        )
    return _solve(
        v,
        curl_curl(v, alpha) + mass(v, beta),
        load(v, source),
        tangent,
        solver,
        condense,
        "maxwell",
    )


def grad_div(
    mesh: Mesh,
    source: Coefficient,
    *,
    alpha: Coefficient = 1.0,
    beta: Coefficient = 1.0,
    normal: Coefficient = 0.0,
    degree: int = 1,
    solver: str | None = None,
    assembly: str = "full",
    condense: bool = False,
    tensor: bool = False,
) -> Result:
    """Solve -grad(α div u) + β u = source with prescribed outward flux."""
    solver = _assembly(assembly, solver, not condense)
    v = (TensorSpace if tensor else Space)(mesh, "RT", degree)
    if assembly == "partial":
        return _partial_solve(
            v,
            (("div", alpha, 1.0), ("value", beta, 1.0)),
            source,
            normal,
            solver,
            "grad_div",
        )
    return _solve(
        v,
        div_div(v, alpha) + mass(v, beta),
        load(v, source),
        normal,
        solver,
        condense,
        "grad_div",
    )


def _interface(
    t: TraceSpace, matrix: Array, rhs: Array, data: Coefficient, solver: str
) -> LinearResult:
    a = ElementMatrix(matrix, t.dofs, t.dofs, (t.ndofs, t.ndofs))
    b = ElementVector(rhs, t.dofs, t.ndofs)
    return solve_linear(
        a.assemble(), b.assemble(), essential=trace_projection(t, data), solver=solver
    )


def _scatter_unique(v: Space, local: Array) -> Field:
    coefficients = np.empty(v.ndofs)
    coefficients[v.dofs] = local
    return Field(v, coefficients)


def mixed_darcy(
    mesh: Mesh,
    source: Coefficient = 1.0,
    *,
    conductivity: Coefficient = 1.0,
    dirichlet: Coefficient = 0.0,
    degree: int = 1,
    hybridize: bool = False,
    tensor: bool = False,
    solver: str = "direct",
) -> Result:
    """Solve q = -k grad u and div q = source by RT and discontinuous pressure.

    On the hybrid path each cell owns its flux. Eliminate local saddle
    systems, enforce normal flux continuity on the skeleton, then recover
    pressure and flux from the trace. Boundary pressure is L²-projected.
    """
    if tensor and hybridize:
        raise ValueError("Hybridized RT uses simplex traces.")
    basis = TensorSpace if tensor else Space
    v = basis(mesh, "RT", degree)
    w = basis(mesh, "L2", degree - 1)
    a = mass(v, _positive(conductivity, inverse=True))
    b = bilinear(v, w, trial_op="div")
    source_load = load(w, source, degree=2 * degree + 2)
    if not hybridize:
        if solver == "cg":
            raise ValueError(
                "Use direct, minres, gmres or bicgstab for the mixed saddle system."
            )
        matrix = sparse.bmat(
            [[a.assemble(), -b.assemble().T], [-b.assemble(), None]], format="csr"
        )
        data = boundary_load(v, dirichlet, trace="normal", degree=2 * degree + 2)
        rhs = -np.concatenate((data.assemble(), source_load.assemble()))
        s = solve_linear(matrix, rhs, solver=solver)
        return Result(
            Field(w, s.x[v.ndofs :]),
            "mixed",
            s.system_size,
            s.residual,
            s.iterations,
            flux=Field(v, s.x[: v.ndofs]),
        )
    assert isinstance(v, Space) and isinstance(w, Space)
    t = TraceSpace(mesh, degree - 1)
    n, nv, nw, nt = len(mesh.cells), v.local_size, w.local_size, t.dofs.shape[1]
    local = np.zeros((n, nv + nw, nv + nw))
    local[:, :nv, :nv] = a.values
    local[:, nv:, :nv] = -b.values
    local[:, :nv, nv:] = -b.values.transpose(0, 2, 1)
    coupling = np.zeros((n, nv + nw, nt))
    coupling[:, :nv, :] = trace_jump(t, v, normal=True, degree=2 * degree + 2).values
    f = np.column_stack((np.zeros((n, nv)), -source_load.values))
    reduced = eliminate(
        local,
        coupling,
        -coupling.transpose(0, 2, 1),
        np.zeros((n, nt, nt)),
        f,
        np.zeros((n, nt)),
    )
    s = _interface(t, reduced.matrix, reduced.rhs, dirichlet, solver)
    recovered = reduced.recover(s.x[t.dofs])
    # The conforming RT coefficients must agree on every shared face.
    flux_field = _scatter_unique(v, recovered[:, :nv])
    jump = np.max(np.abs(flux_field.local - recovered[:, :nv]))
    if jump > max(1.0, np.max(np.abs(recovered[:, :nv]))) * 1e-7:
        raise np.linalg.LinAlgError("Hybridized flux traces disagree.")
    return Result(
        _scatter_unique(w, recovered[:, nv:]),
        "hybrid",
        s.system_size,
        s.residual,
        s.iterations,
        flux=flux_field,
        trace=TraceField(t, s.x),
    )


def _hdg(
    m: Mesh,
    source: Coefficient,
    k: Coefficient,
    g: Coefficient,
    p: int,
    solver: str,
    penalty: float,
) -> Result:
    """Symmetric primal hybridizable interior penalty method."""
    v = Space(m, "L2", p)
    t = TraceSpace(m, p)
    n, nv, nt = len(m.cells), v.local_size, t.dofs.shape[1]
    d = m.dimension
    stability = positive(penalty, "penalty") * (p + 1) * (p + d) / d
    a = diffusion(v, k).values.copy()
    b = np.zeros((n, nv, nt))
    c = np.zeros((n, nt, nt))
    for ids, j, x, normal, psi, weights, _ in _sides(t, 2 * p + 2, nv * d):
        points = x @ m.points[m.cells[ids]]
        conductivity = evaluate(k, points, ids, n)
        grad = v.tabulate(x, "grad", cells=ids)
        flux = (conductivity[..., None] * np.einsum("cqis,cs->cqi", grad, normal))[
            ..., None
        ]
        phi = v.tabulate(x, cells=ids)
        trace = psi[..., None]
        inv_h = weights.sum(1) / (d * m.volumes[ids])
        scale = weights * conductivity * stability * inv_h[:, None]
        # a_K(u,v) - <k∂n u, v-μ> - <k∂n v, u-λ> + <τ(u-λ), v-μ>.
        normal_form = inner(phi, flux, weights)
        a[ids] += inner(phi, phi, scale) - normal_form - normal_form.swapaxes(-1, -2)
        b[ids, :, j] = inner(flux, trace, weights) - inner(phi, trace, scale)
        c[ids, j, j] = inner(trace, trace, scale)
    reduced = eliminate(
        a, b, b.transpose(0, 2, 1), c, load(v, source).values, np.zeros((n, nt))
    )
    s = _interface(t, reduced.matrix, reduced.rhs, g, solver)
    field = _scatter_unique(v, reduced.recover(s.x[t.dofs]))
    return Result(
        field, "hdg", s.system_size, s.residual, s.iterations, trace=TraceField(t, s.x)
    )


def _dpg(
    m: Mesh,
    source: Coefficient,
    k: Coefficient,
    g: Coefficient,
    p: int,
    solver: str,
    enrichment: int | None,
) -> Result:
    """Primal DPG with local Riesz solves in an enriched broken H¹ space."""
    extra = max(1, m.dimension - 1)
    if enrichment is not None:
        extra = count(enrichment, "test enrichment", extra)
    v = Space(m, "H1", p)
    t = TraceSpace(m, p - 1)
    w = Space(m, "L2", p + extra)
    n, nv, nw, nt = len(m.cells), v.local_size, w.local_size, t.dofs.shape[1]
    matrix = np.empty((n, nw, nv + nt))
    matrix[:, :, :nv] = bilinear(
        v, w, trial_op="grad", test_op="grad", coefficient=k
    ).values
    matrix[:, :, nv:] = -trace_jump(t, w, degree=2 * w.degree).values
    gram = (diffusion(w) + mass(w)).values
    rhs = load(w, source).values
    riesz = np.linalg.solve(gram, np.concatenate((matrix, rhs[..., None]), axis=2))
    form = matrix.transpose(0, 2, 1) @ riesz
    ids_all = np.column_stack((v.dofs, t.dofs + v.ndofs))
    size = v.ndofs + t.ndofs
    a = ElementMatrix(form[:, :, :-1], ids_all, ids_all, (size, size))
    b = ElementVector(form[:, :, -1], ids_all, size)
    s = solve_linear(
        a.assemble(), b.assemble(), essential=essential(v, g), solver=solver
    )
    residual = rhs - np.einsum("cij,cj->ci", matrix, s.x[ids_all])
    representation = riesz[:, :, -1] - np.einsum(
        "cij,cj->ci", riesz[:, :, :-1], s.x[ids_all]
    )
    indicators = np.sqrt(np.maximum(0.0, np.sum(residual * representation, axis=1)))
    return Result(
        Field(v, s.x[: v.ndofs]),
        "dpg",
        s.system_size,
        s.residual,
        s.iterations,
        trace=TraceField(t, s.x[v.ndofs :]),
        indicators=frozen(indicators),
    )


def iga_poisson(
    patch: NURBSPatch,
    source: Coefficient = 1.0,
    *,
    conductivity: Coefficient = 1.0,
    dirichlet: Coefficient = 0.0,
    order: int | None = None,
    integration_mesh: Mesh | None = None,
    solver: str = "direct",
) -> Result[NURBSField]:
    """Isogeometric Poisson problem on a single rational patch."""
    a, _, b = iga_forms(
        patch, source, conductivity, order=order, integration_mesh=integration_mesh
    )
    s = solve_linear(
        a.assemble(),
        b.assemble(),
        essential=iga_boundary(patch, dirichlet),
        solver=solver,
    )
    return Result(
        NURBSField(patch, s.x), "iga", s.system_size, s.residual, s.iterations
    )
