"""Heat flow, scalar waves and symmetric generalized eigenproblems."""

from collections.abc import Callable
from dataclasses import dataclass
from math import ceil

import numpy as np
from numpy.typing import ArrayLike
from scipy import linalg, sparse
from scipy.sparse import linalg as sla

from .._checks import count, positive
from ..mesh import Array, Indices, Mesh, frozen, indices
from .algebra import ElementMatrix
from .collocation import radau_factor, stages, tableau
from .dg import dg_diffusion
from .elliptic import _positive
from .fields import Field, essential
from .forms import Coefficient, diffusion, load, mass
from .transport import History

type Progress = Callable[[str, float, int], None]


@dataclass(frozen=True, slots=True, eq=False)
class Modes:
    """Eigenvalues in increasing order and mass-normalized column vectors."""

    values: Array
    vectors: Array
    residuals: Array


def eigenmodes(
    stiffness: ElementMatrix,
    inertia: ElementMatrix,
    modes: int = 6,
    *,
    fixed: ArrayLike | None = None,
    rtol: float = 1e-10,
) -> Modes:
    """Solve A x = λ M x with homogeneous essential rows.

    Supply a real symmetric positive semidefinite stiffness and a positive
    definite mass form on the same space. A small negative shift admits
    zero modes, including the Neumann constant. Residuals use free rows.
    """
    k = count(modes, "modes")
    tol = positive(rtol, "relative tolerance")
    n = stiffness.shape[0]
    if (
        tol >= 1
        or stiffness.shape != (n, n)
        or inertia.shape != (n, n)
        or not (
            np.array_equal(stiffness.rows, stiffness.cols)
            and np.array_equal(inertia.rows, inertia.cols)
            and np.array_equal(stiffness.rows, inertia.rows)
        )
    ):
        raise ValueError("Use two square forms on one space and tolerance below one.")
    free = np.arange(n)
    if fixed is not None:
        ids = indices(fixed, n, "fixed")
        if ids.ndim != 1:
            raise ValueError("Use an index vector for fixed rows.")
        free = np.setdiff1d(free, ids)
    if k > len(free) or k >= len(free) - 1 and len(free) > 512:
        raise ValueError(
            "Request fewer modes than the number of free rows for a large problem."
        )
    a = stiffness.assemble()[free][:, free]
    m = inertia.assemble()[free][:, free]
    for matrix in (a, m):
        if float(np.abs(matrix - matrix.T).max()) > 1e-12 * float(np.abs(matrix).max()):
            raise ValueError("Use symmetric stiffness and mass matrices.")
    if np.any(m.diagonal() <= 0):
        raise ValueError("The mass matrix must be positive definite.")
    if len(free) <= 128 or k >= len(free) - 1:
        values, x = linalg.eigh(a.toarray(), m.toarray(), subset_by_index=(0, k - 1))
    else:
        ratio = float(np.max(np.abs(a.diagonal()) / m.diagonal()))
        shift = -max(1.0, ratio) * 1e-8
        values, x = sla.eigsh(
            a,
            k=k,
            M=m,
            sigma=shift,
            which="LM",
            tol=tol,
            v0=np.random.default_rng(42).standard_normal(len(free)),
        )
        order = np.argsort(values)
        values, x = values[order], x[:, order]
    # Check every column against the unshifted physical matrices.
    scale = float(sla.norm(a, ord=np.inf)) + np.abs(values) * float(
        sla.norm(m, ord=np.inf)
    )
    norm = np.linalg.norm(x, axis=0) * np.maximum(scale, np.finfo(float).tiny)
    defects = np.linalg.norm(a @ x - (m @ x) * values, axis=0) / norm
    if not np.all(defects <= max(50 * tol, 1e-11)) or not np.allclose(
        x.T @ (m @ x), np.eye(k), rtol=0.0, atol=max(50 * tol, 1e-10)
    ):
        raise np.linalg.LinAlgError(
            "Unresolved eigensystem residual or mass orthogonality."
        )
    vectors = np.zeros((n, k))
    vectors[free] = x
    return Modes(frozen(values), frozen(vectors), frozen(defects))


def evolution_steps(
    mesh: Mesh,
    degree: int,
    end: float,
    frames: int,
    dt: float | None,
    *,
    speed: float | None = None,
) -> int:
    """Equal output intervals with an optional upper bound on the time step.

    Default sampling resolves the domain-scale transient. Wave propagation
    also limits travel per step by the smallest simplex altitude. These
    are accuracy choices for implicit methods, not stability certificates.
    """
    intervals = count(frames, "frames", 2) - 1
    duration = positive(end, "end time")
    count(degree, "degree")
    step = positive(dt, "time step") if dt is not None else duration / 100
    if speed is not None:
        rate = float(np.linalg.norm(mesh.gradients, axis=2).max()) * positive(
            speed, "speed"
        )
        step = min(step, 0.5 / (rate * (degree + 1)))
    return intervals * max(1, ceil(duration / intervals / step))


def _spatial(
    initial: Field,
    source: Coefficient,
    conductivity: Coefficient,
    dirichlet: Coefficient,
    tags: tuple[int, ...] | None,
    penalty: float | None,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, Array, Indices]:
    s = initial.space
    if s.family not in ("H1", "L2") or s.components != 1 or s.degree < 1:
        raise ValueError(
            "Use a scalar H1 or discontinuous L2 field of degree at least one."
        )
    a = _positive(conductivity)
    rhs = load(s, source).assemble()
    if s.family == "H1":
        if penalty is not None:
            raise ValueError("Continuous fields do not use an interior penalty.")
        fixed, g = essential(s, dirichlet, tags=tags)
        if not np.allclose(initial.coefficients[fixed], g, atol=1e-12, rtol=1e-12):
            raise ValueError(
                "Initial values must satisfy the prescribed boundary data."
            )
        stiffness = diffusion(s, a).assemble()
    else:
        fixed = np.empty(0, dtype=np.int64)
        stiffness, b = dg_diffusion(
            s, a, dirichlet, tags=tags, penalty=4.0 if penalty is None else penalty
        )
        rhs += b
    return mass(s).assemble(), stiffness, rhs, np.setdiff1d(np.arange(s.ndofs), fixed)


def _evolve(
    initial: Field,
    velocity: Field | None,
    conductivity: Coefficient,
    source: Coefficient,
    dirichlet: Coefficient,
    tags: tuple[int, ...] | None,
    penalty: float | None,
    end: float,
    frames: int,
    steps: int,
    max_steps: int,
    progress: Progress | None,
    theta: float,
    radau: bool,
) -> tuple[History, History | None]:
    if steps > count(max_steps, "maximum steps"):
        raise ValueError(
            f"Evolution needs {steps} steps. Increase the step limit or coarsen the mesh."
        )
    M, A, f, free = _spatial(initial, source, conductivity, dirichlet, tags, penalty)
    s = initial.space
    dt = end / steps
    wave = velocity is not None
    factor = None
    collocate = None
    if radau and len(free):
        size = stages(s.degree)
        interval_matrix = dt * tableau(size)
        offsets = interval_matrix.sum(axis=1, keepdims=True)
        collocate = radau_factor(
            M[free][:, free],
            A[free][:, free],
            dt,
            size,
            line=s.mesh.dimension == 1,
            wave=wave,
        )
    elif len(free):
        scale = 0.25 * dt**2 if wave else theta * dt
        system = (M + scale * A)[free][:, free]
        factor = sla.splu(system.tocsc())
    states = np.empty((frames, s.ndofs))
    rates = np.empty_like(states) if wave else None
    u = initial.coefficients.copy()
    states[0] = u
    v = np.zeros_like(u)
    if velocity is not None and rates is not None:
        if velocity.space is not s:
            raise ValueError("Initial displacement and velocity must share a space.")
        v[:] = velocity.coefficients
        if np.any(v[np.setdiff1d(np.arange(s.ndofs), free)] != 0.0):
            raise ValueError(
                "Initial velocity must vanish at constrained degrees of freedom."
            )
        rates[0] = v
    interval = steps // (frames - 1)
    for i in range(1, steps + 1):
        # Solve for the increment. Keeping constrained entries unchanged
        # includes the correct stiffness lifting for nonzero boundary data.
        if collocate is not None:
            drive = (f - A @ u)[free]
            if wave:
                # The free stage velocities determine all displacement
                # increments. The prescribed trace has zero velocity.
                dv = collocate(drive - offsets * (A @ v)[free])
                u[free] += interval_matrix[-1] @ (v[free] + dv)
                v[free] += dv[-1]
            else:
                u[free] += collocate(np.broadcast_to(drive, (size, len(free))))[-1]
        elif factor is not None:
            drive = f - A @ u
            rhs = dt * (M @ v + 0.5 * dt * drive) if wave else dt * drive
            change = factor.solve(rhs[free])
            u[free] += change
            if wave:
                v[free] = 2 * change / dt - v[free]
        if not np.isfinite(u).all() or wave and not np.isfinite(v).all():
            raise FloatingPointError("Nonfinite field during time integration.")
        if i % interval == 0:
            states[i // interval] = u
            if rates is not None:
                rates[i // interval] = v
        if progress and (i % 10 == 0 or i % interval == 0):
            progress("Advancing", i / steps, i)
    times = frozen(np.linspace(0, end, frames))
    return History(s, frozen(states), times, steps), History(
        s, frozen(rates), times, steps
    ) if rates is not None else None


def heat(
    initial: Field,
    *,
    conductivity: Coefficient = 1.0,
    source: Coefficient = 0.0,
    dirichlet: Coefficient = 0.0,
    tags: tuple[int, ...] | None = None,
    penalty: float | None = None,
    theta: float | None = None,
    integrator: str | None = None,
    end: float = 1.0,
    frames: int = 11,
    dt: float | None = None,
    max_steps: int = 100_000,
    progress: Progress | None = None,
) -> History:
    """Integrate u_t - div(k grad u) = f with static forcing and boundary data.

    Use θ=1/2 for Crank–Nicolson or θ=1 for backward Euler. A discontinuous
    initial field selects SIPG. Omitted tags prescribe all exterior values.
    With integrator="radau" the time order reaches the spatial degree plus one.
    """
    if integrator not in (None, "crank_nicolson", "radau") or (
        integrator is not None and theta is not None
    ):
        raise ValueError("Choose theta or a heat integrator (crank_nicolson or radau).")
    theta = 0.5 if theta is None else theta
    if not 0.5 <= positive(theta, "theta") <= 1.0:
        raise ValueError("Choose theta between 0.5 and 1.")
    s = initial.space
    steps = evolution_steps(s.mesh, s.degree, end, frames, dt)
    return _evolve(
        initial,
        None,
        conductivity,
        source,
        dirichlet,
        tags,
        penalty,
        end,
        frames,
        steps,
        max_steps,
        progress,
        theta,
        integrator == "radau",
    )[0]


def wave(
    initial: Field,
    velocity: Field | None = None,
    *,
    speed: float = 1.0,
    integrator: str = "newmark",
    source: Coefficient = 0.0,
    dirichlet: Coefficient = 0.0,
    tags: tuple[int, ...] | None = None,
    penalty: float | None = None,
    end: float = 1.0,
    frames: int = 11,
    dt: float | None = None,
    max_steps: int = 100_000,
    progress: Progress | None = None,
) -> tuple[History, History]:
    """Average-acceleration Newmark or Radau IIA for u_tt - c² Δu = f.

    Return both displacement and velocity. Omitted initial velocity means
    rest. Coefficients and prescribed displacements are time independent.
    """
    if integrator not in ("newmark", "radau"):
        raise ValueError("Choose newmark or radau for wave integration.")
    s = initial.space
    steps = evolution_steps(s.mesh, s.degree, end, frames, dt, speed=speed)
    if velocity is None:
        velocity = Field(s, np.zeros(s.ndofs))
    u, v = _evolve(
        initial,
        velocity,
        speed**2,
        source,
        dirichlet,
        tags,
        penalty,
        end,
        frames,
        steps,
        max_steps,
        progress,
        0.5,
        integrator == "radau",
    )
    assert v is not None
    return u, v
