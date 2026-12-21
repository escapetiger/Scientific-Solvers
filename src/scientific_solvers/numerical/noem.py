"""Galerkin assembly with reusable Dirichlet-to-solution elements.

Every patch has the same 8 × 8 reference lattice. A learned interior has
no global degrees of freedom. It uses the lattice only for interpolation,
quadrature and recording. All solver arithmetic is serial CPU binary64.
"""

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from .._checks import Row, count, number, positive, row
from ..diffusion import Poisson
from ..elements import (
    EDGE,
    INSIDE,
    NODES,
    PATCH,
    PatchOperator,
    PatchResponse,
    PatchSamples,
    patch_coordinates,
)
from ..fields import P1Field, P1Mesh, P1Series


def _reference() -> tuple[Any, Any, Any]:
    """Directional stiffness and consistent mass on a unit-spaced P1 stencil."""
    import numpy as np

    # Two right triangles per cell. Horizontal and vertical edges have
    # half weight on the perimeter. The diagonal stiffness entry vanishes.
    x: Any
    y: Any
    m: Any
    x, y, m = (np.zeros((NODES, NODES), dtype=np.float64) for _ in range(3))

    def connect(matrix: Any, a: int, b: int) -> None:
        matrix[a, a] += 0.5
        matrix[b, b] += 0.5
        matrix[a, b] -= 0.5
        matrix[b, a] -= 0.5

    for j in range(PATCH):
        for i in range(PATCH):
            a = j * (PATCH + 1) + i
            b, c, d = a + 1, a + PATCH + 1, a + PATCH + 2
            connect(x, a, b)
            connect(x, c, d)
            connect(y, a, c)
            connect(y, b, d)
            for triangle in ((a, b, d), (a, c, d)):
                for p in triangle:
                    for q in triangle:
                        m[p, q] += (2 if p == q else 1) / 24
    return x, y, m


def patch_samples(
    aspect: float, mass_weight: float, seed: int, *, samples: int = 112
) -> PatchSamples:
    """Draw independent supervised local problems, only for offline training.

    Parameters
    ----------
    aspect
        Physical cell width divided by its height.
    mass_weight
        z in (1−z)K + zM with K the physical unit-diffusion stiffness and
        M the mass on unit-spaced triangles. z = 0 for stationary diffusion.
    seed, samples
        Local NumPy random generator seed and number of independent problems.
        Both trace values and scaled interior weak loads are uniform in [-1,1].

    Returns
    -------
    PatchSamples
        Detached observation tuples. This numerical teacher builds its
        triangles independently of the online reduced assembly.
    """
    import numpy as np

    aspect, z = patch_coordinates(aspect, mass_weight)
    if not NODES <= count(samples, "training count") <= 1024:
        raise ValueError("Need at least one sample per input feature.")
    rng = np.random.default_rng(count(seed, "seed", 0))
    data = rng.uniform(-1, 1, (samples, NODES))
    matrix = np.zeros((NODES, NODES))
    # Element gradients from triangle coordinates, area times material.
    xy = np.array([(aspect * i, j) for j in range(PATCH + 1) for i in range(PATCH + 1)])
    origins = np.array(
        [j * (PATCH + 1) + i for j in range(PATCH) for i in range(PATCH)]
    )
    triangles = (
        origins[:, None, None]
        + np.array([[0, 1, PATCH + 2], [0, PATCH + 2, PATCH + 1]])
    ).reshape(-1, 3)
    coordinates = np.ones((len(triangles), 3, 3))
    coordinates[:, :, 1:] = xy[triangles]
    grads = np.linalg.inv(coordinates)[:, 1:, :]
    local = (1 - z) * aspect * 0.5 * (grads.transpose(0, 2, 1) @ grads) + z * (
        1 + np.eye(3)
    ) / 24
    i, j = np.broadcast_arrays(triangles[:, :, None], triangles[:, None, :])
    np.add.at(matrix, (i.ravel(), j.ravel()), local.ravel())
    rhs = data[:, len(EDGE) :].T - matrix[np.ix_(INSIDE, EDGE)] @ data[:, : len(EDGE)].T
    values = np.linalg.solve(matrix[np.ix_(INSIDE, INSIDE)], rhs).T
    return PatchSamples(
        tuple(map(tuple, data.tolist())), tuple(map(tuple, values.tolist()))
    )


type Fluxes = tuple[tuple[str, float], ...]
type Progress = Callable[[str, int, int], None]


@dataclass(frozen=True, slots=True)
class ElementStats:
    """System sizes and maxima across all steps. Times are wall seconds.

    The projected and full defects are normalized infinity residuals on
    unprescribed nodes. The full denominator bounds the absolute matrix
    row sums by adding absolute element row sums before cancellation.
    Response defect is the largest absolute normalized *entry* residual
    over all local input columns. A pass concerns discrete equations only.

    For pure-flux heat, heat_balance is the largest absolute discrepancy
    from the integral prescribed by the initial state and boundary fluxes.
    When imposing that equality, heat_unconstrained records the peak trial
    discrepancy for a single step from the preceding accepted state. The
    projected check includes its multiplier. Free counts the unknowns in
    the factored block before the scalar constraint.
    """

    nodes: int
    retained: int
    free: int
    neural_elements: int
    finite_elements: int
    network_calls: int
    projected_defect: float
    full_defect: float
    response_defect: float
    load_shift: float
    heat_balance: float | None
    inference_seconds: float
    assembly_seconds: float
    factor_seconds: float
    solve_seconds: float
    reconstruction_seconds: float
    diagnostic_seconds: float
    heat_unconstrained: float | None = None

    @property
    def discrete_pass(self) -> bool:
        """A discrete consistency check, with no reference field involved."""
        return (
            self.projected_defect <= 1e-10
            and self.full_defect <= 1e-5
            and self.response_defect <= 1e-5
        )


def _walls(mesh: P1Mesh, fluxes: Fluxes) -> tuple[Any, Any]:
    """Assemble negative outward heat flux against linear edge functions."""
    import numpy as np

    n = mesh.subdivisions
    grid = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    nodes = {
        "left": (grid[:, 0], 1.0 / n),
        "right": (grid[:, -1], 1.0 / n),
        "bottom": (grid[0, :], mesh.width / n),
        "top": (grid[-1, :], mesh.width / n),
    }
    if type(fluxes) is not tuple:
        raise ValueError("Provide a tuple of (side, outward flux) pairs.")
    boundary: Any = np.zeros(grid.size, dtype=bool)
    load = np.zeros(grid.size)
    for pair in fluxes:
        if (
            type(pair) is not tuple
            or len(pair) != 2
            or type(pair[0]) is not str
            or pair[0] not in nodes
        ):
            raise ValueError("Expected distinct left, right, bottom or top sides.")
        side, value = pair
        ids, h = nodes.pop(side)
        g = number(value, "outward flux")
        load[ids[:-1]] -= g * h / 2
        load[ids[1:]] -= g * h / 2
    for ids, _ in nodes.values():
        boundary[ids] = True
    return boundary, load


def _layout(
    mesh: P1Mesh,
    patches: tuple[int, ...],
    operator: PatchOperator | None,
    materials: Row,
    nonlinear: tuple[int, ...],
) -> tuple[Any, Any, Any, dict[tuple[float, bool, bool], list[int]]]:
    import numpy as np

    n = mesh.subdivisions
    if n % PATCH or mesh.diagonal != "right":
        raise ValueError("Use a right diagonal and a multiple of eight cells per axis.")
    side = n // PATCH
    for indices in (patches, nonlinear):
        if (
            type(indices) is not tuple
            or any(count(p, "patch", 0) >= side * side for p in indices)
            or indices != tuple(sorted(set(indices)))
        ):
            raise ValueError("Use sorted, unique patch indices in row-major order.")
    if (patches and not callable(operator)) or (not patches and operator is not None):
        raise ValueError("Supply an operator exactly when selecting neural patches.")
    if patches:
        patch_coordinates(mesh.width, 0.0)
    if type(materials) is not tuple:
        raise ValueError("Expected a tuple of material multipliers.")
    factors = row(
        materials or (1.0,) * (side * side), side * side, "material multipliers"
    )
    neural = set(patches)
    transformed = set(nonlinear)
    groups: dict[tuple[float, bool, bool], list[int]] = {}
    for i, material in enumerate(factors):
        key = (positive(material, "material multiplier"), i in neural, i in transformed)
        groups.setdefault(key, []).append(i)
    starts = np.arange(0, n, PATCH)
    origins = (starts[:, None] * (n + 1) + starts).ravel()
    local = np.arange(PATCH + 1)
    ids = origins[:, None] + (local[:, None] * (n + 1) + local).ravel()
    keep: Any = np.ones((n + 1) ** 2, dtype=bool)
    keep[ids[np.ix_(patches, INSIDE)]] = False
    active = np.flatnonzero(keep)
    index: Any = np.full(keep.size, -1, dtype=np.int64)
    index[active] = np.arange(active.size)
    return ids, active, index, groups


@dataclass(slots=True)
class _Group:
    """One local energy shared across all patches of the same kind."""

    ids: Any
    slots: Any
    matrix: Any
    transform: Any
    source: Any
    nonlinear: bool

    def project(self, b: Any) -> tuple[Any, Any]:
        if self.transform is None:
            return b, None
        offset = b[:, INSIDE] @ self.source.T
        return (b - offset @ self.matrix[:, INSIDE].T) @ self.transform, offset

    def reconstruct(self, coefficients: Any, offset: Any, field: Any) -> None:
        if self.transform is not None:
            field[self.ids[:, INSIDE]] = (
                coefficients[self.slots] @ self.transform[list(INSIDE)].T + offset
            )


def _scatter(output: Any, ids: Any, values: Any) -> None:
    """Add every incidence once, including repeated corners and shared edges."""
    import numpy as np

    # Materialize the broadcast before indexed accumulation. On some NumPy
    # builds add.at with a repeated 1D operand reads past that operand.
    np.add.at(output, ids.ravel(), np.broadcast_to(values, ids.shape).ravel())


def _max(a: Any) -> float:
    import numpy as np

    return number(
        float(np.max(np.abs(np.asarray(a)), initial=0.0)), "maximum magnitude"
    )


def _assemble(
    mesh: P1Mesh,
    diffusion: float,
    rate: float,
    patches: tuple[int, ...],
    operator: PatchOperator | None,
    materials: Row,
    nonlinear: tuple[int, ...] = (),
) -> tuple[Any, Any, list[_Group], float, int, float, float]:
    """Prepare trial functions in shared coordinates and check their residuals."""
    import numpy as np

    ids, active, index, groups = _layout(mesh, patches, operator, materials, nonlinear)
    kx, ky, mass = _reference()
    aspect = mesh.width
    stiffness = kx / aspect + aspect * ky
    full_rows = np.zeros(index.size)
    cache: dict[float, Any] = {}
    blocks = []
    defect = elapsed = 0.0
    for (factor, neural, transformed), indices in groups.items():
        local = ids[indices]
        k = positive(diffusion * factor, "local diffusion")
        scale = positive(k + rate, "element scale")
        matrix = k * stiffness + rate * mass
        _scatter(full_rows, local, abs(matrix).sum(axis=1))
        transform: Any = None
        source: Any = None
        if neural:
            z = rate / scale
            if z not in cache:
                assert operator is not None
                start = perf_counter()
                response = operator(aspect, z)
                if not isinstance(response, PatchResponse):
                    raise TypeError("Expected a frozen patch response.")
                network = np.array(response.rows)
                elapsed += perf_counter() - start
                # Check all columns without computing a reference inverse.
                target = np.column_stack(
                    (-matrix[np.ix_(INSIDE, EDGE)] / scale, np.eye(len(INSIDE)))
                )
                defect = max(
                    defect,
                    _max((matrix[np.ix_(INSIDE, INSIDE)] / scale) @ network - target),
                )
                cache[z] = network
            network = cache[z]
            slots = index[local[:, EDGE]]
            transform = np.empty((NODES, len(EDGE)))
            transform[list(EDGE)] = np.eye(len(EDGE))
            transform[list(INSIDE)] = network[:, : len(EDGE)]
            source = network[:, len(EDGE) :] / scale
        else:
            slots = index[local]
        blocks.append(_Group(local, slots, matrix, transform, source, transformed))
    return active, mass, blocks, _max(full_rows), len(cache), defect, elapsed


def _hessian(blocks: list[_Group], size: int) -> Any:
    """Assemble T^T A T without materializing either global T or full A."""
    import numpy as np
    from scipy.sparse import coo_matrix

    if not blocks:
        return coo_matrix((size, size)).tocsc()
    entries = []
    rows = []
    cols = []
    for block in blocks:
        slots, transform = block.slots, block.transform
        reduced = block.matrix
        if transform is not None:
            reduced = transform.T @ reduced @ transform
        i, j = np.nonzero(reduced)
        rows.append(slots[:, i].ravel())
        cols.append(slots[:, j].ravel())
        entries.append(np.tile(reduced[i, j], len(slots)))
    return coo_matrix(
        (np.concatenate(entries), (np.concatenate(rows), np.concatenate(cols))),
        shape=(size, size),
    ).tocsc()


def _run(
    mesh: P1Mesh,
    diffusion: float,
    initial: Row,
    forcing: Row | None,
    dt: float | None,
    steps: int,
    intervals: int,
    patches: tuple[int, ...],
    operator: PatchOperator | None,
    materials: Row,
    fluxes: Fluxes,
    mean: float | None,
    adjust_load: bool,
    progress: Progress | None,
) -> tuple[tuple[Row, ...], ElementStats]:
    import numpy as np
    from scipy.sparse.linalg import splu

    if progress:
        progress("assembling", 0, 0)
    start = perf_counter()
    fixed, external = _walls(mesh, fluxes)
    natural = not fixed.any()
    gauge = natural and dt is None
    if (
        gauge != (mean is not None)
        or type(adjust_load) is not bool
        or (adjust_load and not gauge)
    ):
        raise ValueError(
            "Only all-flux Poisson requires a mean and permits load adjustment."
        )
    target = 0.0 if mean is None else number(mean, "area mean")
    area = mesh.width / mesh.subdivisions**2
    rate = 0.0 if dt is None else positive(area / dt, "mass coefficient")
    active, mass, blocks, bound, calls, response, inference = _assemble(
        mesh, diffusion, rate, patches, operator, materials
    )
    hessian = _hessian(blocks, active.size)
    projected_norm = _max(abs(hessian).sum(axis=1))
    state = np.array(initial)
    coeff = state[active].copy()
    measure = np.zeros(state.size)
    for block in blocks:
        _scatter(measure, block.ids, area * mass.sum(axis=1))
    prescribed = fixed[active]
    if gauge:
        prescribed[0] = True
        coeff[0] = 0.0
        if any(
            b.transform is not None and _max(b.transform.sum(axis=1) - 1) > 1e-10
            for b in blocks
        ):
            raise ValueError("All-flux Poisson requires exact constant reproduction.")
    free = np.flatnonzero(~prescribed)
    lift = hessian[free][:, prescribed] @ coeff[prescribed]
    source = None if forcing is None else np.array(forcing)
    shift = 0.0
    if gauge and source is not None:
        mismatch = float(measure @ source + external.sum())
        scale = float(measure @ abs(source) + abs(external).sum())
        if not adjust_load and abs(mismatch) > 1e-12 * max(1e-14, scale):
            raise ValueError("The discrete all-flux load is incompatible.")
        shift = mismatch / mesh.width
        source -= shift
    assembly = perf_counter() - start - inference
    if progress:
        progress("factoring", 0, 0)
    tick = perf_counter()
    factor = splu(hessian[free][:, free].tocsc()) if free.size else None
    # For pure-flux heat the constant test function may be absent from
    # the homogeneous learned space. Constrain total heat in the same
    # minimization. Factor once and reuse H^{-1} T^T measure at every step.
    constrained = natural and dt is not None and bool(patches)
    if constrained:
        moment = measure[active].copy()
        for block in blocks:
            if block.transform is not None:
                _scatter(
                    moment,
                    block.slots,
                    measure[block.ids[:, INSIDE]] @ block.transform[list(INSIDE)],
                )
        assert factor is not None
        influence = factor.solve(moment)
        compliance = positive(float(moment @ influence), "heat compliance")
    factor_time = perf_counter() - tick
    initial_heat = float(measure @ state)
    increment = 0.0 if dt is None else dt * float(external.sum())
    balance = 0.0 if natural and dt is not None else None
    trial = 0.0
    projected = full = solving = recovery = diagnostics = 0.0
    values = [] if dt is None else [initial]
    stride = steps // intervals
    for step in range(steps):
        if progress and step % stride == 0:
            if dt is None:
                progress("solving", 0, 0)
            else:
                progress("advancing", step // stride, intervals)
        tick = perf_counter()
        rhs = external[active].copy()
        local = []
        for block in blocks:
            b = (
                area * source[block.ids]
                if source is not None
                else rate * state[block.ids]
            ) @ mass.T
            reduced, d = block.project(b)
            _scatter(rhs, block.slots, reduced)
            local.append((block, b, d))
        if factor is not None:
            coeff[free] = factor.solve(rhs[free] - lift)
        expected = initial_heat + (step + 1) * increment
        if constrained:
            offset_heat = sum(
                float((measure[block.ids[:, INSIDE]] * d).sum())
                for block, _, d in local
                if d is not None
            )
            mismatch = expected - (float(moment @ coeff) + offset_heat)
            trial = max(trial, abs(mismatch))
            multiplier = mismatch / compliance
            coeff += influence * multiplier
        end = perf_counter()
        solving += end - tick
        result = np.empty_like(state)
        result[active] = coeff
        for block, _, d in local:
            block.reconstruct(coeff, d, result)
        if gauge:
            offset = target - float(measure @ result) / mesh.width
            result += offset
            coeff += offset
        tick = perf_counter()
        recovery += tick - end
        if not np.isfinite(result).all():
            raise ArithmeticError("Non-finite reconstructed field.")
        gradient = hessian @ coeff - rhs
        if constrained:
            gradient -= moment * multiplier
        residual = gradient[~fixed[active]]
        projected = max(
            projected,
            _max(residual) / max(1e-14, projected_norm * _max(coeff) + _max(rhs)),
        )
        # Test the original P1 equations, including every omitted row.
        load = external.copy()
        action = np.zeros_like(load)
        for block, b, _ in local:
            _scatter(load, block.ids, b)
            _scatter(action, block.ids, result[block.ids] @ block.matrix.T)
        full = max(
            full,
            _max((action - load)[~fixed])
            / max(1e-14, bound * _max(result) + _max(load)),
        )
        if balance is not None:
            balance = max(balance, abs(float(measure @ result) - expected))
        diagnostics += perf_counter() - tick
        state = result
        if (step + 1) % stride == 0:
            values.append(tuple(state.tolist()))
    return tuple(values), ElementStats(
        int(state.size),
        int(active.size),
        int(free.size),
        len(patches),
        2 * (mesh.subdivisions**2 - len(patches) * PATCH**2),
        calls,
        projected,
        full,
        response,
        shift,
        balance,
        inference,
        assembly,
        factor_time,
        solving,
        recovery,
        diagnostics,
        trial if constrained else None,
    )


def solve_poisson(
    problem: Poisson,
    mesh: P1Mesh,
    *,
    patches: tuple[int, ...],
    operator: PatchOperator | None = None,
    materials: Row = (),
    fluxes: Fluxes = (),
    mean: float | None = None,
    adjust_load: bool = False,
    progress: Progress | None = None,
) -> tuple[P1Field, ElementStats]:
    """Minimize the mixed energy with a nodally interpolated source.

    Parameters
    ----------
    problem, mesh
        Prescribed physical functions and a matching right-diagonal mesh
        with 8m cells per direction. Learned elements require width in [1,1.5].
    patches, operator
        Sorted zero-based neural tiles, x fastest starting at the lower left,
        and a frozen local network. Use () and no operator for full P1.
    materials
        Optional positive diffusion multipliers for every tile in that order.
    fluxes
        Pairs (side, outward value of −k∇u·n) on natural edges. Remaining
        walls take problem.dirichlet. Dirichlet wins at shared corners.
    mean, adjust_load
        All-flux cases require the area mean. The discrete net load must
        vanish unless the caller explicitly requests constant projection.
        Check the physical compatibility independently before enabling it.
    progress
        Optional callback receiving phase name, completed and total intervals.

    Returns
    -------
    P1Field, ElementStats
        Continuous reconstruction and discrete checks. A failed check is
        returned for inspection. No retry or reference comparison occurs.
    """
    if not isinstance(problem, Poisson):
        raise TypeError("Expected Poisson data.")
    problem.check(mesh)
    fixed, _ = _walls(mesh, fluxes)
    initial = tuple(
        number(problem.dirichlet(*mesh.physical(i)), "boundary value")
        if fixed[i]
        else 0.0
        for i in range(len(mesh.vertices))
    )
    forcing = tuple(
        number(problem.forcing(*mesh.physical(i)), "source")
        for i in range(len(mesh.vertices))
    )
    values, stats = _run(
        mesh,
        problem.diffusion,
        initial,
        forcing,
        None,
        1,
        1,
        patches,
        operator,
        materials,
        fluxes,
        mean,
        adjust_load,
        progress,
    )
    return P1Field(mesh, values[0]), stats


def solve_heat(
    initial: P1Field,
    diffusion: float,
    *,
    horizon: float,
    steps: int,
    intervals: int,
    patches: tuple[int, ...],
    operator: PatchOperator | None = None,
    materials: Row = (),
    fluxes: Fluxes = (),
    progress: Progress | None = None,
) -> tuple[P1Series, ElementStats]:
    """Advance the zero-source heat equation by consistent-mass backward Euler.

    Parameters
    ----------
    initial, diffusion
        Initial nodal temperatures and positive base diffusivity. Freeze
        prescribed walls at their initial values.
    horizon, steps, intervals
        Positive duration, total equal steps and number of output intervals.
        Steps must be divisible by intervals.
    patches, operator, materials, fluxes, progress
        Same conventions as solve_poisson. All-flux runs evolve the integral.

    Returns
    -------
    P1Series, ElementStats
        Initial state and aligned reconstructed checkpoints. All steps reuse
        one reduced factorization. The previous full field enters the load.
        With all-flux walls and neural patches, one scalar constraint enforces
        the integral implied by the initial field and prescribed fluxes.
    """
    if not isinstance(initial, P1Field):
        raise TypeError("Expected an initial P1 field.")
    duration = positive(horizon, "duration")
    if count(steps, "steps") % count(intervals, "intervals"):
        raise ValueError("Require an integral number of steps per checkpoint.")
    times = tuple(duration * (i / intervals) for i in range(intervals + 1))
    values, stats = _run(
        initial.mesh,
        positive(diffusion, "diffusion"),
        initial.values,
        None,
        positive(duration / steps, "step size"),
        steps,
        intervals,
        patches,
        operator,
        materials,
        fluxes,
        None,
        False,
        progress,
    )
    return P1Series(initial.mesh, times, values), stats
