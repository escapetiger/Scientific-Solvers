"""Source-free Darcy flow with pressure-dependent permeability.

In selected tiles k(p) = m / (0.1 + |p|). The local Kirchhoff potential
F(p) = sign(p) log(1 + 10 |p|) is harmonic there. Elsewhere k = m. Use
shared pressure unknowns and balance the local weak fluxes. The nonlinear
equations generally have a nonsymmetric Jacobian in pressure coordinates.
"""

from dataclasses import dataclass
from time import perf_counter
from typing import Any

from .._checks import Row, count, number, positive
from ..diffusion import Scalar
from ..elements import INSIDE, PATCH, PatchOperator
from ..fields import P1Field, P1Mesh
from .noem import (
    ElementStats,
    Progress,
    _assemble,
    _hessian,
    _max,
    _scatter,
    _walls,
)


@dataclass(frozen=True, slots=True)
class DarcyStats:
    """Final discrete checks, convergence history and integrated outflow.

    Residuals include the initial guess and each accepted Newton iterate.
    Their normalization is fixed by the prescribed values and the reduced
    operators. Fluxes are positive outward on the left and right walls.
    """

    elements: ElementStats
    residuals: Row
    damping: Row
    outward_flux: tuple[float, float]


def _potential(p: Any) -> Any:
    import numpy as np

    return np.sign(p) * np.log1p(10 * np.abs(p))


def _inverse(v: Any) -> Any:
    import numpy as np

    with np.errstate(over="raise", invalid="raise"):
        return np.sign(v) * np.expm1(np.abs(v)) * 0.1


def solve_darcy(
    pressure: Scalar,
    mesh: P1Mesh,
    *,
    nonlinear: tuple[int, ...],
    patches: tuple[int, ...],
    operator: PatchOperator | None = None,
    materials: Row = (),
    max_steps: int = 40,
    progress: Progress | None = None,
) -> tuple[P1Field, DarcyStats]:
    """Couple linear and nonlinear tiles using damped Newton iterations.

    Parameters
    ----------
    pressure, mesh
        Prescribed pressure on x = 0 and x = width. The horizontal sides
        are impermeable. Use a right diagonal and a multiple of eight
        cells in each direction. All coordinates use the P1Mesh convention.
    nonlinear
        Sorted indices where k(p) = m / (0.1 + |p|). On other tiles k = m.
        Ordered independently from the choice of approximation in patches.
    patches, operator, materials
        Sorted indices of neural tiles, the frozen operator and optional
        positive tile factors m. See numerical.noem.solve_poisson.
    max_steps, progress
        Positive Newton limit and optional callback (phase, step, limit).

    Returns
    -------
    P1Field, DarcyStats
        Continuous nodal pressure and final checks. Local fluxes on a
        nonlinear tile use the linear interpolant of the nodal potential.
        The same convention applies to the matched full P1 control.

    Raises
    ------
    ArithmeticError
        No decreasing step was found, the iteration limit was reached
        or the numerical state left the representable range.
    """
    import numpy as np
    from scipy.sparse import diags
    from scipy.sparse.linalg import splu

    if not isinstance(mesh, P1Mesh) or not callable(pressure):
        raise TypeError("Provide a P1 mesh and boundary pressure function.")
    limit = count(max_steps, "iteration limit")
    if progress:
        progress("assembling", 0, limit)
    start = perf_counter()
    fixed, _ = _walls(mesh, (("top", 0.0), ("bottom", 0.0)))
    active, _, blocks, bound, calls, response, inference = _assemble(
        mesh, 1.0, 0.0, patches, operator, materials, nonlinear
    )
    linear = _hessian([b for b in blocks if not b.nonlinear], active.size)
    inner = _hessian([b for b in blocks if b.nonlinear], active.size)
    free = np.flatnonzero(~fixed[active])
    n = mesh.subdivisions
    left: Any = np.arange(n + 1) * (n + 1)
    right: Any = left + n
    trace = np.zeros(len(mesh.vertices))
    for i in np.concatenate((left, right)):
        trace[i] = number(pressure(*mesh.physical(int(i))), "pressure")
    # Interpolate between matching wall nodes for a deterministic initial guess.
    x = np.arange(n + 1) / n
    guess = trace[left, None] * (1 - x) + trace[right, None] * x
    values = guess.ravel()[active]
    scale = max(
        1e-14,
        _max(abs(linear).sum(axis=1)) * _max(trace)
        + _max(abs(inner).sum(axis=1)) * _max(_potential(trace)),
    )
    positive(scale, "pressure scale")
    assembly = perf_counter() - start - inference

    def residual(p: Any) -> Any:
        return (linear @ p + inner @ _potential(p))[free]

    start = perf_counter()
    factor_seconds = 0.0
    history: list[float] = []
    damping: list[float] = []
    vector = residual(values)
    while True:
        iteration = len(damping)
        if progress:
            progress("newton", iteration, limit)
        history.append(_max(vector) / scale)
        if history[-1] <= 1e-12:
            break
        if iteration == limit:
            raise ArithmeticError("Darcy iteration limit reached.")
        # Differentiate the local transformation column-wise, including
        # on shared interfaces where some incident tiles are linear.
        derivative = diags(1.0 / (np.abs(values) + 0.1))
        jacobian = linear + inner @ derivative
        tick = perf_counter()
        factor = splu(jacobian[free][:, free].tocsc())
        factor_seconds += perf_counter() - tick
        direction = factor.solve(-vector)
        before = float(np.linalg.norm(vector))
        for cut in range(24):
            weight = 0.5**cut
            trial = values.copy()
            trial[free] += weight * direction
            after = residual(trial)
            if np.linalg.norm(after) <= (1 - 1e-4 * weight) * before:
                values, vector = trial, after
                damping.append(weight)
                break
        else:
            raise ArithmeticError("Darcy line search failed.")
    solve_seconds = perf_counter() - start - factor_seconds

    start = perf_counter()
    result = np.empty_like(trace)
    result[active] = values
    for block in blocks:
        if block.transform is not None:
            data = values[block.slots]
            if block.nonlinear:
                data = _potential(data)
            local = data @ block.transform[list(INSIDE)].T
            result[block.ids[:, INSIDE]] = _inverse(local) if block.nonlinear else local
    field = P1Field(mesh, tuple(result.tolist()))
    recovery = perf_counter() - start
    start = perf_counter()
    action = np.zeros_like(trace)
    for block in blocks:
        data = result[block.ids]
        if block.nonlinear:
            data = _potential(data)
        _scatter(action, block.ids, data @ block.matrix.T)
    magnitude = max(_max(result), _max(_potential(result)) if nonlinear else 0.0)
    full = _max(action[~fixed]) / max(1e-14, bound * magnitude)
    flux = -float(action[left].sum()), -float(action[right].sum())
    checks = ElementStats(
        nodes=int(result.size),
        retained=int(active.size),
        free=int(free.size),
        neural_elements=len(patches),
        finite_elements=2 * (n**2 - len(patches) * PATCH**2),
        network_calls=calls,
        projected_defect=history[-1],
        full_defect=full,
        response_defect=response,
        load_shift=0.0,
        heat_balance=None,
        inference_seconds=inference,
        assembly_seconds=assembly,
        factor_seconds=factor_seconds,
        solve_seconds=solve_seconds,
        reconstruction_seconds=recovery,
        diagnostic_seconds=perf_counter() - start,
    )
    return field, DarcyStats(checks, tuple(history), tuple(damping), flux)
