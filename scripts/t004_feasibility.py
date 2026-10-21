"""Bounded design experiment, not a production benchmark/data generator.

Run from the repository root with PYTHONPATH=src. Prints finite JSON only;
does not write datasets, modify the package, or select final-test instances.
"""

import json
import math
import platform
import subprocess
from importlib.metadata import version
from time import perf_counter

import numpy as np

from scientific_solvers.assessment import assess_relative_l2
from scientific_solvers.contracts import Execution
from scientific_solvers.fenicsx import generate_poisson
from scientific_solvers.p1 import canonical_grid
from scientific_solvers.poisson import PoissonProblem, Solution, refinement_rates


def rates(errors):
    return [math.log(a / b, 2) for a, b in zip(errors, errors[1:])]


def poisson():
    """Time actual existing native solves; only the T002 parameter point."""
    rows = []
    for n in (8, 16, 32, 64):
        started = perf_counter()
        field, execution = generate_poisson(PoissonProblem(n))
        assert field is not None and execution["status"] == "SUCCESS"
        assessment = assess_relative_l2(
            field,
            execution,
            reference=lambda x, y: math.sin(math.pi * x) * math.sin(math.pi * y),
            reference_id="development-sine",
            tolerance=0.05,
        )
        error = assessment["value"]
        assert error is not None
        rows.append(dict(n=n, error=error, seconds=perf_counter() - started))
    observed = refinement_rates((8, 16, 32, 64), tuple(r["error"] for r in rows))
    return dict(rows=rows, rates=observed, scope="native base parameter only")


def heat():
    """Separate modal backward-Euler time error from P1 sampling error.

    This exactly closed two-mode subspace is a small spectral experiment, not
    evidence for a FEniCSx heat adapter or arbitrary initial conditions.
    """
    started = perf_counter()
    kappa, final_time = 0.1, 0.25
    initial = np.array([1.0, 0.25])
    eigenvalues = kappa * math.pi**2 * np.array([2.0, 5.0])
    exact = initial * np.exp(-eigenvalues * final_time)
    temporal = []
    for steps in (16, 32, 64, 128):
        coefficients = initial.copy()
        for _ in range(steps):
            coefficients /= 1 + final_time / steps * eigenvalues
        # Orthogonal sine modes each have squared spatial L2 norm 1/4.
        error = float(np.linalg.norm(coefficients - exact) / np.linalg.norm(exact))
        temporal.append(dict(steps=steps, error=error))
    time_rates = rates([r["error"] for r in temporal])
    assert all(0.9 <= r <= 1.1 for r in time_rates[-2:])

    def reference(x, y):
        return float(
            exact[0] * math.sin(math.pi * x) * math.sin(math.pi * y)
            + exact[1] * math.sin(2 * math.pi * x) * math.sin(math.pi * y)
        )

    execution: Execution = dict(
        status="SUCCESS",
        producer_id="development-analytic-sampling",
        elapsed_seconds=0.0,
        timing_scope="sampling only",
        message="finite samples",
        details={},
    )
    spatial = []
    max_quadrature_difference = 0.0
    reference_norm = float(np.linalg.norm(exact) / 2)
    for n in (8, 16, 32, 64):
        coords, triangles = canonical_grid(n)
        field = Solution(coords, tuple(reference(x, y) for x, y in coords), triangles)
        reports = [
            assess_relative_l2(
                field,
                execution,
                reference=reference,
                reference_id="heat-two-mode",
                tolerance=0.05,
                quadrature_degree=degree,
            )
            for degree in (8, 12)
        ]
        assert abs(reports[0]["reference_l2_norm"] - reference_norm) <= 1e-12
        lo, hi = reports[0]["value"], reports[1]["value"]
        assert lo is not None and hi is not None
        max_quadrature_difference = max(max_quadrature_difference, abs(lo - hi))
        spatial.append(dict(n=n, error=lo))
    spatial_rates = rates([r["error"] for r in spatial])
    assert all(1.7 <= r <= 2.3 for r in spatial_rates[-2:])
    assert max_quadrature_difference <= 1e-10
    return dict(
        temporal=temporal,
        time_rates=time_rates,
        spatial=spatial,
        spatial_rates=spatial_rates,
        quadrature_difference=max_quadrature_difference,
        reference_norm=reference_norm,
        seconds=perf_counter() - started,
        scope="modal time stepping and P1 interpolation; no heat FEM solve",
    )


def transport():
    """Periodic upwind cell averages; integrate their piecewise constant field."""
    started = perf_counter()
    rows = []
    max_mass_drift = 0.0
    quadrature_difference = 0.0
    for speed in (-1.0, 1.0):
        errors = []
        for n in (64, 128, 256, 512):
            h, final_time, phase, beta = 1 / n, 0.25, 0.125, 0.25
            centers = (np.arange(n) + 0.5) * h
            angle = 2 * math.pi * (centers - phase)
            # Exact initial cell averages, not point samples.
            field = np.sinc(1 / n) * np.sin(angle)
            field += beta * np.sinc(2 / n) * np.sin(2 * angle)
            initial_mass = float(np.mean(field))
            initial_norm = float(np.linalg.norm(field))
            steps = math.ceil(abs(speed) * final_time / (0.5 * h))
            courant = abs(speed) * final_time / steps / h
            assert 0 < courant <= 0.5
            for _ in range(steps):
                upstream = np.roll(field, 1 if speed > 0 else -1)
                field = (1 - courant) * field + courant * upstream
            assert np.all(np.isfinite(field))
            assert np.linalg.norm(field) <= initial_norm + 1e-12
            max_mass_drift = max(
                max_mass_drift, abs(float(np.mean(field)) - initial_mass)
            )
            measured = []
            for order in (8, 12):
                points, weights = np.polynomial.legendre.leggauss(order)
                x = centers[:, None] + h / 2 * points
                a = 2 * math.pi * (x - speed * final_time - phase)
                exact = np.sin(a) + beta * np.sin(2 * a)
                error2 = h / 2 * np.sum((field[:, None] - exact) ** 2 * weights)
                norm2 = h / 2 * np.sum(exact**2 * weights)
                assert abs(float(norm2) - (1 + beta**2) / 2) < 1e-12
                measured.append(float(np.sqrt(error2 / norm2)))
            quadrature_difference = max(
                quadrature_difference, abs(measured[0] - measured[1])
            )
            errors.append(measured[0])
            rows.append(dict(speed=speed, n=n, steps=steps, error=measured[0]))
        assert all(0.8 <= r <= 1.2 for r in rates(errors)[-2:])
    assert max_mass_drift < 1e-12 and quadrature_difference < 1e-12
    return dict(
        rows=rows,
        rates_positive=rates([r["error"] for r in rows if r["speed"] > 0]),
        max_mass_drift=max_mass_drift,
        quadrature_difference=quadrature_difference,
        seconds=perf_counter() - started,
        scope="smooth periodic 1D upwind only",
    )


if __name__ == "__main__":
    started = perf_counter()
    report = dict(
        experiment="T004-development-feasibility-v1",
        status="PASS",
        source_revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        dirty=bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True)
        ),
        versions={
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "dolfinx": version("fenics-dolfinx"),
        },
        poisson=poisson(),
        heat=heat(),
        transport=transport(),
    )
    report["total_seconds"] = perf_counter() - started
    print(json.dumps(report, allow_nan=False, indent=2))
