#!/usr/bin/env python3
"""Serial FEniCSx Poisson verification against a continuous analytical solution.

This is an opt-in environment/numerical check, not a toolbox implementation,
GPU/MPI verification, speed benchmark or calibration dataset.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path
import sys
import time


def observed_rates(meshes: list[int], errors: list[float]) -> list[float]:
    if len(meshes) != len(errors) or len(meshes) < 4:
        raise ValueError('At least four mesh/error pairs are required.')
    if any(n < 2 for n in meshes) or any(b <= a for a, b in zip(meshes, meshes[1:])):
        raise ValueError('Meshes must be strictly increasing integers >= 2.')
    if any(not math.isfinite(e) or e <= 0 for e in errors):
        raise ValueError('Errors must be finite and positive.')
    rates = [math.log(a/b)/math.log(n1/n0)
             for a, b, n0, n1 in zip(errors, errors[1:], meshes, meshes[1:])]
    if any(b >= a for a, b in zip(errors, errors[1:])):
        raise RuntimeError('The refinement errors are not decreasing.')
    if not all(1.7 <= rate <= 2.3 for rate in rates[-2:]):
        raise RuntimeError(f'Last two L2 rates are outside the declared [1.7, 2.3] window: {rates}')
    return rates


def solve_series(meshes: list[int]) -> dict[str, object]:
    import numpy as np
    import ufl
    import dolfinx
    from dolfinx import fem, mesh
    from dolfinx.fem.petsc import LinearProblem
    from mpi4py import MPI
    from petsc4py import PETSc

    comm = MPI.COMM_WORLD
    if comm.size != 1:
        raise RuntimeError('This gate is serial only. Use a separate approved multi-rank test.')
    if np.dtype(PETSc.ScalarType) != np.dtype(np.float64):
        raise RuntimeError('This pilot requires a real double-precision PETSc scalar build.')
    rows = []
    for n in meshes:
        started = time.perf_counter()
        domain = mesh.create_unit_square(comm, n, n)
        space = fem.functionspace(domain, ('Lagrange', 1))
        fdim = domain.topology.dim-1
        domain.topology.create_connectivity(fdim, domain.topology.dim)
        facets = mesh.locate_entities_boundary(
            domain, fdim, lambda x: np.ones(x.shape[1], dtype=bool)
        )
        dofs = fem.locate_dofs_topological(space, fdim, facets)
        bc = fem.dirichletbc(PETSc.ScalarType(0), dofs, space)
        x = ufl.SpatialCoordinate(domain)
        exact = ufl.sin(np.pi*x[0])*ufl.sin(np.pi*x[1])
        rhs = 2*np.pi**2*exact
        trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
        dx = ufl.Measure('dx', domain=domain, metadata={'quadrature_degree': 8})
        problem = LinearProblem(
            ufl.inner(ufl.grad(trial), ufl.grad(test))*dx,
            ufl.inner(rhs, test)*dx,
            bcs=[bc], petsc_options_prefix=f'ss_validation_n{n}_',
            petsc_options={'ksp_type': 'preonly', 'pc_type': 'lu',
                           'ksp_error_if_not_converged': True},
        )
        numerical = problem.solve()
        numerical.x.scatter_forward()
        reason = int(problem.solver.getConvergedReason())
        if reason <= 0:
            raise RuntimeError(f'PETSc did not converge at n={n}; reason={reason}.')
        if not np.all(np.isfinite(numerical.x.array)):
            raise RuntimeError(f'Non-finite field at n={n}.')
        boundary_max = float(np.max(np.abs(numerical.x.array[dofs]))) if len(dofs) else 0.0
        if boundary_max > 1e-10:
            raise RuntimeError(f'Dirichlet values were not enforced at n={n}.')
        error_squared = comm.allreduce(
            fem.assemble_scalar(fem.form(ufl.inner(numerical-exact, numerical-exact)*dx)),
            op=MPI.SUM,
        )
        norm_squared = comm.allreduce(
            fem.assemble_scalar(fem.form(ufl.inner(exact, exact)*dx)), op=MPI.SUM,
        )
        e2, norm2 = float(np.real(error_squared)), float(np.real(norm_squared))
        if not math.isfinite(e2) or not math.isfinite(norm2) or e2 <= 0 or norm2 <= 0:
            raise RuntimeError(f'Invalid squared norm/error at n={n}.')
        relative = math.sqrt(e2/norm2)
        rows.append({'cells_per_axis': n, 'relative_l2_error': relative,
                     'reference_l2_norm': math.sqrt(norm2), 'ksp_reason': reason,
                     'boundary_max_abs': boundary_max,
                     'elapsed_seconds_including_setup_jit_and_assessment': time.perf_counter()-started})
        print(f'n={n:4d} relative_L2={relative:.8e} KSP_reason={reason}')
    rates = observed_rates(meshes, [row['relative_l2_error'] for row in rows])
    return {
        'status': 'PASS', 'python': sys.version, 'dolfinx': dolfinx.__version__,
        'numpy': np.__version__, 'petsc_version': list(PETSc.Sys.getVersion()),
        'petsc_scalar_dtype': str(np.dtype(PETSc.ScalarType)), 'mpi_ranks': comm.size,
        'problem': 'Unit-square Poisson; zero Dirichlet; sin(pi*x)*sin(pi*y) exact field.',
        'reference_kind': 'Continuous UFL expression; not a same-space interpolant.',
        'quadrature_degree': 8, 'elements': 'P1 Lagrange triangles',
        'rate_criterion': 'Last two relative-L2 rates in [1.7, 2.3]; all errors decreasing.',
        'meshes': rows, 'l2_rates': rates,
        'timing_scope': 'Verification only; includes JIT/setup/evaluation. Not a performance benchmark.',
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--meshes', type=int, nargs='+', default=[8, 16, 32, 64])
    parser.add_argument('--output', type=Path, required=True, help='New JSON report; never overwrite.')
    args = parser.parse_args()
    if len(args.meshes) < 4 or any(n < 2 for n in args.meshes) or any(
        b <= a for a, b in zip(args.meshes, args.meshes[1:])
    ):
        parser.error('Supply at least four strictly increasing mesh sizes >= 2.')
    if max(args.meshes) > 256:
        parser.error('This bootstrap gate limits the largest mesh to 256 per axis.')
    output = args.output.expanduser().resolve()
    if output.exists():
        parser.error('Output exists; choose a new filename to preserve evidence.')
    start = time.perf_counter()
    try:
        report = solve_series(args.meshes)
    except Exception as exc:
        report = {'status': 'FAIL', 'error_type': type(exc).__name__, 'error': str(exc),
                  'meshes_requested': args.meshes, 'python': sys.version}
        print(f"FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
    report['recorded_at_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
    report['total_seconds'] = time.perf_counter()-start
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(f"{report['status']}: report written to {output}")
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
