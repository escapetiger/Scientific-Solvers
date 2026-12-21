"""Analytic transport, gas dynamics and a sine-series Darcy reference."""

import argparse
import json
from math import pi
from pathlib import Path

import numpy as np

from scientific_solvers import (
    MESHES,
    Inputs,
    Problem,
    Solution,
    fit_element,
    make_mesh,
    solve,
)
from scientific_solvers.comparison import compare_frame, compare_grid
from scientific_solvers.inputs import conserved
from scientific_solvers.mesh import Array, Mesh
from scientific_solvers.pdebench import Source, read_frame, read_inputs


def transport_error(r: Solution) -> float:
    quad, w = np.polynomial.legendre.leggauss(7)
    weights = 0.5 * np.column_stack((1.0 - quad, 1.0 + quad))
    x = r.mesh.points[r.mesh.cells, 0] @ weights.T
    z = r.local("u") @ weights.T
    exact = np.sin(2.0 * pi * (x - r.problem.end))
    return float(np.sqrt(0.5 * r.mesh.volumes @ ((z - exact) ** 2 @ w)))


def darcy_exact(x: Array, y: Array) -> Array:
    # Stable hyperbolic-cosine ratio on the unit square.
    result = np.zeros_like(x)
    for k in range(1, 202, 2):
        t = k * pi
        ratio = (np.exp(-t * x) + np.exp(-t * (1.0 - x))) / (1.0 + np.exp(-t))
        result += 4.0 * (1.0 - ratio) * np.sin(t * y) / t**3
    return result


def darcy_error(r: Solution) -> float:
    weights = np.eye(3) * 0.5 + 1.0 / 6.0
    x, y = np.einsum("ij,cjd->dci", weights, r.mesh.points[r.mesh.cells])
    defect = r.local("pressure") @ weights.T - darcy_exact(x, y)
    return float(np.sqrt(r.mesh.volumes @ np.mean(defect**2, axis=1)))


def checks() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    element = fit_element()
    for family, resolutions in (
        ("advection", (16, 32, 64, 128)),
        ("darcy", (4, 8, 16, 32)),
    ):
        p = (
            Problem("advection", profile="sine", end=0.25)
            if family == "advection"
            else Problem("darcy", profile="uniform")
        )
        for kind in MESHES:
            for method in ("cg", "dg", "noem"):
                errors = []
                for n in resolutions:
                    m = make_mesh(p.bounds, n, kind=kind, seed=4)
                    model = element if method == "noem" else None
                    r = solve(p, m, method=method, operator=model, frames=2)
                    errors.append(
                        transport_error(r) if family == "advection" else darcy_error(r)
                    )
                orders = np.log2(np.array(errors[:-1]) / errors[1:])
                rows.append(
                    dict(
                        family=family,
                        mesh=kind,
                        method=method,
                        resolutions=list(resolutions),
                        l2=errors,
                        orders=orders.tolist(),
                    )
                )
    return rows


def gas_wave(dim: int) -> Problem:
    """Traveling contact, stationary shear or viscous rotating shear."""
    return Problem(
        f"{dim}d_cfd",
        end=0.25,
        parameters={"eta": 0.01 if dim == 3 else 0.0, "zeta": 0.0},
    )


def wave_inputs(p: Problem, m: Mesh) -> Inputs:
    d = m.dimension
    k = 2 * pi / (p.bounds[-1][1] - p.bounds[-1][0])
    state = np.ones((len(m.points), d + 2))
    state[:, 1:-1] = 0.0
    z = m.points[:, -1]
    if d == 1:
        state[:, 0] += 0.25 * np.sin(k * z)
        state[:, 1] = 1.0
    else:
        state[:, 1] = np.sin(k * z)
        if d == 3:
            state[:, 2] = np.cos(k * z)
    return Inputs(state)


def gas_error(r: Solution) -> float:
    """Relative L2 for the density perturbation or first velocity component."""
    p, mesh = r.problem, r.mesh
    d = mesh.dimension
    k = 2 * pi / (p.bounds[-1][1] - p.bounds[-1][0])
    # Symmetric positive degree-two simplex quadrature.
    scale = 1.0 / np.sqrt(d + 2)
    weights = np.eye(d + 1) * scale + (1.0 - scale) / (d + 1)
    z = mesh.points[mesh.cells, -1] @ weights
    if d == 1:
        exact = 0.25 * np.sin(k * (z - p.end))
        predicted = (r.local("density") - 1.0) @ weights
    else:
        exact = np.sin(k * z) * np.exp(-p.parameters["eta"] * k**2 * p.end)
        predicted = r.local("vx") @ weights
    error = mesh.volumes @ np.mean((predicted - exact) ** 2, axis=1)
    norm = mesh.volumes @ np.mean(exact**2, axis=1)
    return float(np.sqrt(error / norm))


def balance(r: Solution) -> float:
    """Largest absolute drift in integrated mass, momentum or total energy."""

    def total(frame: int) -> Array:
        q = conserved(r.problem, r.values[frame])
        local = (
            q.reshape(*r.mesh.cells.shape, -1) if r.method == "dg" else q[r.mesh.cells]
        )
        result: Array = r.mesh.volumes @ local.mean(axis=1)
        return result

    return float(np.max(np.abs(total(-1) - total(0))))


def gas_checks() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    element = fit_element()
    for d, sizes in enumerate(((16, 32, 64), (6, 12, 24), (3, 4, 6)), start=1):
        p = gas_wave(d)
        for kind in MESHES:
            for method in ("cg", "dg", "noem"):
                errors, drifts, steps = [], [], []
                for n in sizes:
                    mesh = make_mesh(p.bounds, n, kind=kind, seed=19)
                    cells = (
                        np.arange(0, len(mesh.cells), 4) if method == "noem" else None
                    )
                    result = solve(
                        p,
                        mesh,
                        inputs=wave_inputs(p, mesh),
                        method=method,
                        frames=2,
                        elements=cells,
                        operator=element if cells is not None else None,
                    )
                    errors.append(gas_error(result))
                    drifts.append(balance(result))
                    steps.append(int(result.diagnostics["steps"]))
                rows.append(
                    dict(
                        family=p.family,
                        method=method,
                        mesh=kind,
                        resolutions=list(sizes),
                        relative_l2=errors,
                        drift=drifts,
                        steps=steps,
                    )
                )
    return rows


_DRIFT = np.array([0.4, -0.25, 0.1])
_AXIS = np.ones(3) / np.sqrt(3.0)
VORTEX_GRID = tuple(
    (method, kind, n)
    for method in ("cg", "dg", "noem")
    for kind in MESHES
    for n in ((4, 6, 8, 12, 16, 24) if method == "cg" else (4, 6, 8))
)


def vortex(points: Array, t: float) -> Array:
    """Traveling, variable-entropy Euler vortex along a diagonal of the unit torus."""
    xyz = points - t * _DRIFT
    rho = 1.0 + 0.2 * np.sin(2 * pi * xyz.sum(axis=-1))
    # Pick a representative with z=0. The copies are disjoint since R=1/3.
    q = xyz - xyz[..., 2:3]
    q -= np.floor(q + 0.5)
    tangent = np.cross(_AXIS, q)
    shape = np.maximum(1 - 9 * (tangent**2).sum(axis=-1), 0.0)
    velocity = _DRIFT + (6 * shape**2 / np.sqrt(rho))[..., None] * tangent
    pressure = 1.0 - 0.4 * shape**5
    return np.concatenate((rho[..., None], velocity, pressure[..., None]), axis=-1)


def _tetra_rule() -> tuple[Array, Array]:
    """Normalized tensor Gauss quadrature under a collapsed tetrahedral map."""
    nodes, w = np.polynomial.legendre.leggauss(4)
    x, y, z = (s.ravel() for s in np.meshgrid(*[(nodes + 1) / 2] * 3, indexing="ij"))
    weights = np.einsum("i,j,k->ijk", w / 2, w / 2, w / 2).ravel()
    rest = (1 - x) * (1 - y)
    bary = np.column_stack((x, (1 - x) * y, rest * z, rest * (1 - z)))
    return bary, 6 * weights * (1 - x) * rest


def _vortex_norms(coarse: Solution, fine: Solution) -> dict[str, dict[str, float]]:
    """Relative L2 errors using analytic fluctuation norms on the unit cube."""
    mesh = coarse.mesh
    if mesh.fingerprint != fine.mesh.fingerprint or coarse.method != fine.method:
        raise ValueError("Both time grids must use the same spatial discretization.")
    bary, weight = _tetra_rule()
    fields = ("density", "velocity", "pressure")
    # Integrate the compact radial profiles over a cylinder of length sqrt(3).
    volume = pi * np.sqrt(3.0) / 9
    scale = np.array([0.02, 4 * volume / (30 * np.sqrt(0.96)), 0.16 * volume / 11])
    labels = ("initial", "default", "smaller_step", "step_difference", "quadrature")
    squares = np.zeros((len(labels), 5))
    for start in range(0, len(mesh.cells), 1024):
        block = slice(start, start + 1024)
        vertices = mesh.cells[block]
        x = bary @ mesh.points[vertices]
        if coarse.method == "dg":
            vertices = np.arange(start * 4, start * 4 + vertices.size).reshape(-1, 4)
        ref = vortex(x, coarse.problem.end)
        final = bary @ coarse.values[-1, vertices]
        small = bary @ fine.values[-1, vertices]
        for dest, error in zip(
            squares,
            (
                bary @ coarse.values[0, vertices] - vortex(x, 0.0),
                final - ref,
                small - ref,
                small - final,
                ref - np.r_[1, _DRIFT, 1],
            ),
            strict=True,
        ):
            dest += mesh.volumes[block] @ (weight @ (error**2))
    groups = np.column_stack(
        (squares[:, 0], squares[:, 1:4].sum(axis=1), squares[:, 4])
    )
    relative = np.sqrt(groups / scale)
    # This row checks the quadrature on the exact fluctuations alone.
    relative[-1] = abs(relative[-1] - 1.0)
    return {
        label: {k: float(v) for k, v in zip(fields, row, strict=True)}
        for label, row in zip(labels, relative, strict=True)
    }


def vortex_case(method: str, kind: str, n: int) -> dict[str, object]:
    """Hold the mesh fixed and cap the second step at half the shortest first step."""
    p = Problem("3d_cfd", end=0.1, parameters={"eta": 0.0, "zeta": 0.0})
    mesh = make_mesh(p.bounds, n, kind=kind, seed=19)
    data = Inputs(vortex(mesh.points, 0.0))
    ids = np.arange(0, len(mesh.cells), 4) if method == "noem" else None
    operator = fit_element() if ids is not None else None
    runs = []
    step = None
    for _ in range(2):
        r = solve(
            p,
            mesh,
            method=method,
            frames=2,
            inputs=data,
            dt=step,
            elements=ids,
            operator=operator,
        )
        if not balance(r) < 1.0e-9 or np.min(r.values[..., [0, -1]]) <= 0:
            raise ArithmeticError("Vortex balance or positivity check failed.")
        runs.append(r)
        step = 0.5 * float(r.diagnostics["min_dt"])
    return dict(
        method=method,
        mesh=kind,
        n=n,
        steps=[int(r.diagnostics["steps"]) for r in runs],
        min_dt=[float(r.diagnostics["min_dt"]) for r in runs],
        max_dt=[float(r.diagnostics["max_dt"]) for r in runs],
        drift=[balance(r) for r in runs],
        relative_l2=_vortex_norms(*runs),
    )


def file_checks(
    filename: str,
    source: Source,
    resolutions: list[int],
    *,
    sample: int = 0,
    project: bool = False,
) -> list[dict[str, object]]:
    """Refine a CG prediction before reading the final file observation."""
    p = Problem.from_filename(filename)
    if not resolutions or any(a >= b for a, b in zip(resolutions, resolutions[1:])):
        raise ValueError("Provide increasing resolutions.")
    predictions = []
    for i, n in enumerate(resolutions):
        m = make_mesh(p.bounds, n)
        initial = read_inputs(source, p, m, sample=sample, project=project)
        # Resolve the transient initial layer as h decreases for the stiff
        # scalar problem. Flow runs use their state-dependent step limits.
        dt = p.end / (40 * 4**i) if p.family == "1d_reacdiff" else None
        r = solve(p, m, inputs=initial, method="cg", frames=5, dt=dt)
        predictions.append((r, n, dt))
    observed = read_frame(source, family=p.family, sample=sample, frame=-1)
    return [
        {
            "preset": filename,
            "n": n,
            "dt": dt,
            "steps": r.diagnostics["steps"],
            "project_input": project,
            "archive_errors": compare_grid(r, observed, frame=None),
            "errors": compare_frame(r, observed, frame=None),
        }
        for r, n, dt in predictions
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--vortex",
        action="store_true",
        help="Separate time and mesh errors for the oblique 3D vortex.",
    )
    group.add_argument("--gas", action="store_true", help="Run the gas-wave checks.")
    group.add_argument(
        "--input", type=Path, help="Local indexed file for a CG refinement check."
    )
    parser.add_argument(
        "--resolution",
        nargs="+",
        type=int,
        help="Increasing intervals per axis for --input.",
    )
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument(
        "--project-input",
        action="store_true",
        help="Project a fine transient HDF5 input onto the solver grid.",
    )
    args = parser.parse_args()
    if args.input:
        if not args.resolution:
            parser.error("Use --input with --resolution.")
        rows = file_checks(
            args.input.name,
            args.input,
            args.resolution,
            sample=args.sample,
            project=args.project_input,
        )
    else:
        if args.resolution or args.sample or args.project_input:
            parser.error(
                "Use --resolution, --sample and --project-input only with --input."
            )
        if args.vortex:
            rows = [vortex_case(*case) for case in VORTEX_GRID]
        else:
            rows = gas_checks() if args.gas else checks()
    print(json.dumps(rows, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
