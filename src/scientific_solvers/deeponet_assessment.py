"""Explicit offline physical-domain assessment of reference-coordinate fields."""

import math

from scientific_solvers import dataset as ds
from scientific_solvers import deeponet as dn
from scientific_solvers.assessment import assess_relative_l2
from scientific_solvers.contracts import Assessment, Execution
from scientific_solvers.poisson import Solution


def assess_prediction(
    candidate: Solution | None,
    execution: Execution,
    parameters: dict[str, float],
    *,
    tolerance: float = 0.05,
    degree: int = 8,
) -> tuple[Assessment, Assessment]:
    """Apply physical Jacobian L and norm floor; preserve shared evaluator.

    Relative error is invariant under the affine pullback. Absolute error and
    reference norm are multiplied by sqrt(L); the floor is transformed before
    assessment. Analytic reference values exist only inside this offline module.
    """
    p = dn.physical_parameters(parameters)
    root = math.sqrt(p["L"])

    def reference(x: float, y: float) -> float:
        return p["b"] + p["A"] / p["kappa"] * (
            math.sin(math.pi * x) + p["beta"] * math.sin(2 * math.pi * x)
        ) * math.sin(math.pi * y)

    report = assess_relative_l2(
        candidate,
        execution,
        reference=reference,
        tolerance=tolerance,
        reference_id="poisson-two-mode-v1:" + ds.digest(ds.encode(p)),
        quadrature_degree=degree,
        reference_norm_floor=1e-12 / root,
    )
    if report["absolute_l2_error"] is not None:
        report["absolute_l2_error"] *= root
    if report["reference_l2_norm"] is not None:
        report["reference_l2_norm"] *= root
    report["scope"] = (
        "offline continuous-reference physical L2; reference-square pullback/Jacobian L"
    )
    report["reference_norm_floor"] = 1e-12
    error = (
        None
        if candidate is None
        else max(
            abs(value - p["b"])
            for (x, y), value in zip(candidate.coordinates, candidate.values)
            if min(abs(x), abs(y), abs(1 - x), abs(1 - y)) <= 2e-14
        )
    )
    boundary: Assessment = {
        "status": "UNVERIFIED"
        if error is None
        else ("PASS" if error <= 1e-10 else "FAIL"),
        "scope": "prescribed constant boundary criterion only",
        "metric": "boundary_max_abs",
        "value": error,
        "threshold": 1e-10,
        "reference_id": None,
        "reference_l2_norm": None,
        "absolute_l2_error": None,
        "quadrature_degree": degree,
        "reference_norm_floor": 1e-12,
        "reason": "No successful candidate"
        if error is None
        else "max abs(u-b) on boundary nodes",
    }
    return report, boundary
