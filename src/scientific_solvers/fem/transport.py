"""Galerkin, streamline-upwind and DG transport on simplices and tensor cells."""

from collections.abc import Callable
from dataclasses import dataclass
from math import ceil, comb, isqrt

import numpy as np
from numpy.typing import ArrayLike
from scipy import sparse
from scipy.sparse.linalg import splu

from .._checks import count, number, positive
from ..mesh import Array, Mesh, frozen, real
from .algebra import ElementMatrix
from .dg import dg_advection
from .fields import Field
from .forms import cell_batches, convection, inner, mass, rule
from .tensor import TensorSpace, VolumeSpace

type MassFactor = Callable[[sparse.csr_matrix], Callable[[Array], Array]]


@dataclass(frozen=True, slots=True, eq=False)
class History:
    """Native coefficients at equally spaced observation times."""

    space: VolumeSpace
    coefficients: Array
    times: Array
    steps: int

    def field(self, frame: int = -1) -> Field:
        return Field(self.space, self.coefficients[frame])


def _speed(mesh: Mesh, velocity: ArrayLike) -> Array:
    beta = real(velocity, "velocity")
    if beta.shape != (mesh.dimension,):
        raise ValueError("Provide one constant velocity component per dimension.")
    return np.asarray(beta)


def transport_steps(
    mesh: Mesh,
    velocity: ArrayLike,
    degree: int,
    end: float,
    frames: int,
    dt: float | None = None,
    *,
    integrator: str = "midpoint",
) -> int:
    """Number of equal substeps, with exact visits to observation times."""
    beta = _speed(mesh, velocity)
    p = count(degree, "degree", 0)
    intervals = count(frames, "frames", 2) - 1
    delta = positive(end, "end time") / intervals
    rate = float(np.max(np.abs(mesh.gradients @ beta).sum(axis=-1))) / 2
    # Midpoint is limited by phase accuracy. Explicit Taylor stepping uses
    # a polynomial inverse estimate on the directional cell crossing time.
    if integrator not in ("midpoint", "taylor"):
        raise ValueError("Choose midpoint or taylor for linear transport.")
    factor = (p + 1) / 0.4 if integrator == "midpoint" else (p + 1) ** 2 / 0.85
    per_frame = max(1, ceil(delta * rate * factor))
    if dt is not None:
        per_frame = max(per_frame, ceil(delta / positive(dt, "time step")))
    return intervals * per_frame


def streamline(
    space: VolumeSpace, velocity: ArrayLike
) -> tuple[ElementMatrix, ElementMatrix]:
    """Consistent SUPG mass and advection for constant velocity.

    Test with v + τ β·∇v. The local streamline length defines
    τ = 1 / (p Σ_i |β·∇λ_i|). Zero velocity gives the standard mass.
    """
    if space.family != "H1" or space.components != 1:
        raise ValueError("SUPG uses continuous scalar H1 fields.")
    m = space.mesh
    beta = _speed(m, velocity)
    p = space.degree
    speed = (
        2 * np.abs(beta / space.lengths).sum(axis=1)
        if isinstance(space, TensorSpace)
        else np.abs(m.gradients @ beta).sum(axis=1)
    )
    tau = np.divide(1.0, p * speed, out=np.zeros_like(speed), where=speed > 0.0)
    b, w = rule(space, m.dimension, 2 * p)
    M = np.empty((len(space.dofs), space.local_size, space.local_size))
    A = np.empty_like(M)
    for ids, _, weights in cell_batches(space, b, w, space.local_size * m.dimension):
        u = space.tabulate(b, cells=ids)
        advect = (space.tabulate(b, "grad", cells=ids) @ beta)[..., None]
        v = u + tau[ids, None, None, None] * advect
        M[ids] = inner(v, u, weights)
        A[ids] = inner(v, advect, weights)
    shape = space.ndofs, space.ndofs
    return (
        ElementMatrix(M, space.dofs, space.dofs, shape),
        ElementMatrix(A, space.dofs, space.dofs, shape),
    )


def transport_order(degree: int) -> int:
    """Choose a Taylor polynomial stable on a neighborhood of the imaginary axis."""
    p = count(degree, "degree", 0)
    return 4 * (p // 4 + 1)


def _line_penalty(s: VolumeSpace, speed: float) -> sparse.csr_matrix:
    """Continuous interior penalty on graded line meshes."""
    f = s.faces
    internal = f.right >= 0
    left, right = f.left[internal], f.right[internal]
    count_faces = len(left)
    lengths = s.mesh.volumes
    h = 2 * lengths[left] * lengths[right] / (lengths[left] + lengths[right])
    # Canonical neighboring orientations are unnecessary in 1D.
    ids = np.stack((left, right), axis=1).ravel()
    endpoints = np.stack(
        (f.left_nodes[internal, 0], f.right_nodes[internal, 0]), axis=1
    ).ravel()
    bary = np.eye(2)[endpoints][:, None, :]
    grad = s.tabulate(bary, "grad", cells=ids)[:, 0, :, 0]
    grad[1::2] *= -1
    rows = np.repeat(np.arange(count_faces), 2 * s.local_size)
    jump = sparse.coo_matrix(
        (grad.ravel(), (rows, s.dofs[ids].ravel())), shape=(count_faces, s.ndofs)
    ).tocsr()
    scale = 0.02 * abs(speed) * h**2 / s.degree**4
    return (jump.T @ sparse.diags(scale) @ jump).tocsr()


def _blocked_series(generator: Array, order: int) -> Array:
    """Evaluate I + G/2! + ... + G^(order-1)/order! in short blocks.

    For Q_k = I + G Q_(k+1)/(k+1), use powers P_j = G^j/j!
    and coefficients 1/binomial(k+j,j). Each block of width m then
    needs one product with P_m, instead of m dense matrix products.
    The factorial scaling also works for orders above 170.
    """
    width = min(16, isqrt(order))
    powers = np.empty((width + 1, *generator.shape))
    powers[0] = np.eye(len(generator))
    for j in range(1, width + 1):
        np.matmul(powers[j - 1], generator, out=powers[j])
        powers[j] /= j
    tail: Array | None = None
    for k in reversed(range(1, order + 1, width)):
        count = min(width, order - k + 1)
        weights = np.array([1.0 / comb(k + j, j) for j in range(count)])
        block = np.einsum("j,jab->ab", weights, powers[:count])
        if tail is not None:
            block += (powers[width] @ tail) * (1.0 / comb(k + width, width))
        tail = block
    assert tail is not None
    return tail


def _taylor_map(
    generator: sparse.csr_matrix | Array, load: Array, order: int
) -> Callable[[Array], Array]:
    """Horner evaluation of a constant affine step, without its identity term.

    Here G = −dt M⁻¹A, b = dt M⁻¹f. Apply the same polynomial as the
    stage recurrence with a constant last coordinate for the inflow data.
    """
    if isinstance(generator, np.ndarray) and order >= 16:
        series = _blocked_series(generator, order)
        update = series @ generator
        shift = series @ load
    else:
        update = generator
        shift = load
        for k in range(order, 1, -1):
            update = generator + (generator @ update) * (1.0 / k)
            shift = load + (generator @ shift) * (1.0 / k)

    def advance(x: Array) -> Array:
        return np.asarray(x + (update @ x + shift))

    return advance


def _explicit_step(
    s: VolumeSpace,
    left: ElementMatrix,
    A: sparse.csr_matrix,
    source: Array,
    delta: float,
    steps: int,
    mass_factor: MassFactor | None,
) -> Callable[[Array], Array]:
    """Reuse the linear evolution map when both its support and setup cost are small."""
    order = transport_order(s.degree)
    repeated = steps >= 64 and mass_factor is None
    # More stages at high p amortize a larger dense map. Bound its power
    # table by 17 matrices of at most 512 x 512 doubles.
    dense = s.ndofs <= 224 or (
        s.degree >= 12 and s.ndofs <= 512 and steps >= s.ndofs // 2
    )
    if s.family == "L2":
        volumes = (
            np.prod(s.lengths, axis=1) if isinstance(s, TensorSpace) else s.mesh.volumes
        )
        inverse = np.linalg.inv(left.values[0] / volumes[0])
        # Each multiplication can extend the line stencil by one cell
        # on either side. Bound the full map, including periodic wrap.
        entries = s.ndofs * min(s.ndofs, (2 * order + 1) * s.local_size)
        if (
            repeated
            and s.mesh.dimension == 1
            and entries <= 500_000
            and (dense or s.degree <= 12)
        ):
            blocks = inverse[None] / volumes[:, None, None]
            inv = ElementMatrix(blocks, s.dofs, s.dofs, left.shape).assemble()
            generator = (-delta) * (inv @ A)
            if dense and s.degree >= 7:
                generator = generator.toarray()
            return _taylor_map(generator, delta * (inv @ source), order)

        def apply(v: Array) -> Array:
            if isinstance(s, TensorSpace):
                result = np.empty_like(v)
                result[s.dofs] = v[s.dofs] @ inverse.T / volumes[:, None]
                return result
            return np.asarray(
                (v.reshape(-1, s.local_size) @ inverse.T / volumes[:, None]).ravel()
            )
    elif mass_factor is not None:
        solve_mass = mass_factor(left.assemble().tocsr())

        def apply(v: Array) -> Array:
            return solve_mass(v)
    else:
        mass_lu = splu(left.assemble().tocsc())
        if repeated and dense:
            return _taylor_map(
                -delta * mass_lu.solve(A.toarray()),
                delta * mass_lu.solve(source),
                order,
            )

        def apply(v: Array) -> Array:
            return np.asarray(mass_lu.solve(v))

    def advance(x: Array) -> Array:
        term = delta * apply(source - A @ x)
        result = x + term
        for k in range(2, order + 1):
            term = (-delta / k) * apply(A @ term)
            result += term
        return result

    return advance


def transport(
    initial: Field,
    velocity: ArrayLike,
    *,
    end: float = 1.0,
    frames: int = 11,
    method: str = "h1",
    integrator: str = "midpoint",
    inflow: float | None = None,
    mass_factor: MassFactor | None = None,
    dt: float | None = None,
    max_steps: int = 50_000,
    progress: Callable[[str, float, int], None] | None = None,
) -> History:
    """Advance scalar transport by midpoint or order-adaptive Taylor stepping.

    Periodic boundaries require no inflow data. On a nonperiodic line supply
    the constant upwind boundary value. Outgoing flux is unconstrained.
    A continuous Taylor solve may supply a factorization of the assembled
    mass, for example to eliminate private degrees of freedom.
    """
    s = initial.space
    if mass_factor is not None and (method != "h1" or integrator != "taylor"):
        raise ValueError(
            "A custom mass factor requires continuous Galerkin Taylor stepping."
        )
    m = s.mesh
    periodic = len(s.periodic) == m.dimension
    if s.components != 1 or (not periodic and (m.dimension != 1 or inflow is None)):
        raise ValueError("Use periodic scalar transport or specify inflow on a line.")
    if periodic and inflow is not None:
        raise ValueError("Periodic transport takes no inflow data.")
    bc = number(inflow, "inflow") if inflow is not None else 0.0
    beta = _speed(m, velocity)
    steps = transport_steps(m, beta, s.degree, end, frames, dt, integrator=integrator)
    if steps > count(max_steps, "maximum steps"):
        raise ValueError(
            f"Transport needs {steps} steps. Increase the step budget or coarsen the mesh."
        )
    source = np.zeros(s.ndofs)
    if method == "supg":
        left, right = streamline(s, beta)
        A = right.assemble()
    elif method == "h1" and s.family == "H1":
        left = mass(s)
        A = convection(s, beta).assemble()
        if (
            integrator == "taylor"
            and m.dimension == 1
            and not isinstance(s, TensorSpace)
            and not np.allclose(m.volumes, m.volumes[0], rtol=1.0e-12, atol=0.0)
        ):
            A += _line_penalty(s, float(beta[0]))
    elif method in ("upwind", "central") and s.family == "L2":
        left = mass(s)
        A, source = dg_advection(s, beta, inflow=bc, flux=method)
    else:
        raise ValueError("Choose h1 or supg for H1 and upwind or central for L2.")
    if not periodic and s.family == "H1":
        inlet = s.boundary_dofs((-1 if beta[0] >= 0 else 1,))
        weights = np.zeros(s.ndofs)
        weights[inlet] = abs(beta[0])
        source = bc * weights
        A += sparse.diags(weights)
    delta = end / steps
    advance: Callable[[Array], Array]
    if integrator == "midpoint":
        M = left.assemble()
        factor = splu((M + (0.5 * delta) * A).tocsc())
        rhs = M - (0.5 * delta) * A
        offset = delta * source

        def midpoint(x: Array) -> Array:
            return np.asarray(factor.solve(rhs @ x + offset))

        advance = midpoint

    else:
        advance = _explicit_step(s, left, A, source, delta, steps, mass_factor)

    y = initial.coefficients
    output = np.empty((frames, s.ndofs))
    output[0] = y
    interval = steps // (frames - 1)
    for i in range(1, steps + 1):
        y = advance(y)
        if not np.isfinite(y).all():
            raise FloatingPointError("Nonfinite transport field.")
        if i % interval == 0:
            output[i // interval] = y
        if progress and (i % 10 == 0 or i % interval == 0):
            progress("Advancing", i / steps, i)
    return History(s, frozen(output), frozen(np.linspace(0, end, frames)), steps)
