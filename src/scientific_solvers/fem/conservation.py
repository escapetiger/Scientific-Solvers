"""Conservative periodic scalar laws on a line with a consistent mass matrix."""

from collections.abc import Callable
from math import ceil

import numpy as np
from scipy import sparse

from .._checks import count, number, positive
from ..mesh import Array, Mesh, frozen, real
from .collocation import radau_factor, stages
from .dg import dg_diffusion
from .fields import Field
from .forms import diffusion, mass
from .quadrature import quadrature
from .spaces import Space
from .transport import History

type ScalarFunction = Callable[[Array], Array]


def conservation_steps(
    mesh: Mesh,
    max_speed: float,
    degree: int,
    end: float,
    frames: int,
    dt: float | None = None,
) -> int:
    """Resolve the convective crossing time. Diffusion is implicit in every stage."""
    if mesh.dimension != 1:
        raise ValueError("Scalar conservation currently requires a line mesh.")
    duration = positive(end, "end time")
    intervals = count(frames, "frames", 2) - 1
    rate = number(max_speed, "wave speed")
    if rate < 0:
        raise ValueError("Wave speed bounds must be nonnegative.")
    degree = count(degree, "degree")
    step_rate = rate * (degree + 1) ** 2 / float(mesh.volumes.min())
    if dt is not None:
        step_rate = max(step_rate, 1 / positive(dt, "time step"))
    return intervals * max(1, ceil(duration * step_rate / intervals))


def _values(function: ScalarFunction, v: Array, *, speed: bool = False) -> Array:
    out = real(function(v), "wave speed" if speed else "flux")
    if out.shape != v.shape:
        raise ValueError("Supply a scalar function preserving the array shape.")
    if speed and np.min(out) < 0:
        raise ValueError("Wave speed bounds must be nonnegative.")
    return out


def _transport(
    s: Space, flux: ScalarFunction, wavespeed: ScalarFunction, order: int
) -> ScalarFunction:
    # Each basis derivative integrates against f in the volume. The reference
    # table is common to all intervals up to the orientation of the element.
    b, w = quadrature(1, order)
    values = s.tabulate(b, cells=[0])[0, :, :, 0]
    grad = s.tabulate(b, "grad", cells=[0])[0, :, :, 0]
    derivative = grad * (w * s.mesh.volumes[0])[:, None]
    orientation = np.sign(s.mesh.gradients[:, 1, 0])
    orientation *= orientation[0]
    dofs = s.dofs
    f = s.faces
    left = dofs[f.left, s.degree * f.left_nodes[:, 0]]
    right = dofs[f.right, s.degree * f.right_nodes[:, 0]]
    assembly = sparse.csr_matrix(
        (np.ones(dofs.size), (dofs.ravel(), np.arange(dofs.size))),
        shape=(s.ndofs, dofs.size),
    )

    def load(u: Array) -> Array:
        nodal = u[:, dofs]
        volume = _values(flux, nodal @ values.T) @ derivative
        volume *= orientation[None, :, None]
        rhs = np.asarray((assembly @ volume.reshape(len(u), -1).T).T)
        if s.family == "L2":
            # Use one Rusanov flux per interface. Each oriented contribution
            # has exactly one opposite contribution, including the seam.
            traces = u[:, np.stack((left, right))]
            speed = _values(wavespeed, traces, speed=True).max(axis=1)
            normal = f.normals[:, 0]
            numerical = 0.5 * (
                _values(flux, traces).sum(axis=1) * normal
                + speed * (traces[:, 0] - traces[:, 1])
            )
            rhs[:, left] -= numerical
            rhs[:, right] += numerical
        return rhs

    return load


def scalar_conservation(
    initial: Field,
    flux: ScalarFunction,
    wavespeed: ScalarFunction,
    *,
    viscosity: float = 0.0,
    penalty: float | None = None,
    end: float = 1.0,
    frames: int = 11,
    dt: float | None = None,
    max_steps: int = 50_000,
    quadrature_degree: int | None = None,
    progress: Callable[[str, float, int], None] | None = None,
) -> History:
    """Solve u_t + ∂x f(u) = ν u_xx on a periodic interval for smooth fields.

    Use a vectorized flux and a nonnegative speed whose maximum on the two
    traces bounds |f'| between them. The default quadrature integrates
    quadratic fluxes exactly. Discontinuous spaces use Rusanov flux and
    symmetric interior penalty diffusion. No shock limiter is applied.
    """
    s = initial.space
    if (
        not isinstance(s, Space)
        or s.mesh.dimension != 1
        or not s.periodic
        or s.family not in ("H1", "L2")
        or s.degree < 1
        or s.components != 1
    ):
        raise ValueError("Use a scalar periodic H1 or L2 line of degree at least one.")
    nu = number(viscosity, "viscosity")
    if nu < 0:
        raise ValueError("Viscosity must be nonnegative.")
    if penalty is not None and (s.family != "L2" or nu == 0):
        raise ValueError("Only discontinuous diffusion uses a penalty.")
    y = initial.coefficients
    speed = float(_values(wavespeed, y, speed=True).max())
    steps = conservation_steps(s.mesh, speed, s.degree, end, frames, dt)
    if steps > count(max_steps, "maximum steps"):
        raise ValueError(
            f"Conservation law needs {steps} steps. Increase the step budget or coarsen the mesh."
        )
    size = stages(s.degree)
    order = (
        3 * s.degree - 1
        if quadrature_degree is None
        else count(quadrature_degree, "quadrature degree", 0)
    )
    if (order // 2 + 1) * len(s.dofs) * size > 4_000_000 or size * len(
        s.dofs
    ) * s.local_size**2 > 12_000_000:
        raise ValueError("Reduce the degree or mesh size for collocation.")
    load = _transport(s, flux, wavespeed, order)
    M = mass(s).assemble()
    if nu == 0:
        K = sparse.csr_matrix(M.shape)
    elif s.family == "L2":
        K, _ = dg_diffusion(s, nu, penalty=4.0 if penalty is None else penalty)
    else:
        K = diffusion(s, nu).assemble()
    solve = radau_factor(M, K, end / steps, size, line=True)
    output = np.empty((frames, s.ndofs))
    output[0] = y
    interval = steps // (frames - 1)
    for i in range(1, steps + 1):
        base = K @ y
        nodes = np.broadcast_to(y, (size, len(y)))
        tolerance = 32 * np.finfo(float).eps * max(float(np.max(np.abs(y))), 1.0e-12)
        for _ in range(32):
            trial = y + solve(load(nodes) - base)
            if not np.all(np.isfinite(trial)):
                raise FloatingPointError("Nonfinite nonlinear stage. Reduce the step.")
            if np.max(np.abs(trial - nodes)) <= tolerance:
                break
            nodes = trial
        else:
            raise FloatingPointError(
                "Nonlinear stages did not converge. Reduce the time step or use a stabilized scheme."
            )
        y = trial[-1]
        if i % interval == 0:
            output[i // interval] = y
        if progress and (i % 10 == 0 or i % interval == 0):
            progress("Advancing", i / steps, i)
    return History(s, frozen(output), frozen(np.linspace(0, end, frames)), steps)
