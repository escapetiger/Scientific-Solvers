"""Run the serial manufactured Poisson refinement gate through the adapter.

From the repository root: PYTHONPATH=src python examples/poisson.py
Output is JSON on stdout; no environment or snapshot changes occur.
"""

import json
from dataclasses import asdict

from scientific_solvers.fenicsx import solve_poisson
from scientific_solvers.poisson import MESHES, PoissonProblem, refinement_rates


def main() -> None:
    rows = []
    errors = []
    for n in MESHES:
        solution, execution, validation = solve_poisson(PoissonProblem(n))
        if solution is None or execution.status != "SUCCESS" or validation is None:
            raise RuntimeError(f"Execution failed at n={n}: {execution}")
        if validation.status != "PASS":
            raise RuntimeError(f"Boundary/reference assessment failed: {validation}")
        errors.append(validation.relative_l2_error)
        rows.append(
            {
                "cells_per_axis": n,
                "execution": asdict(execution),
                "validation": asdict(validation),
            }
        )
    rates = refinement_rates(MESHES, tuple(errors))
    print(
        json.dumps(
            {
                "status": "PASS",
                "meshes": rows,
                "l2_rates": rates,
                "criterion": "Order 2; last two rates in [1.7, 2.3]; decreasing errors",
                "scope": "Serial real-float64 P1 Poisson; no MPI/GPU/CI claim",
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
