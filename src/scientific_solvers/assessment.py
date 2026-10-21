"""Offline continuous-reference P1 assessment; never imported by producers."""

import math
from collections.abc import Callable
from functools import lru_cache

from scientific_solvers.contracts import Assessment, Execution, finite_number
from scientific_solvers.p1 import determinant, validate_field
from scientific_solvers.poisson import Solution


def _gauss_interval(order: int) -> tuple[tuple[float, float], ...]:
    points = []
    for i in range(1, order + 1):
        root = math.cos(math.pi * (i - 0.25) / (order + 0.5))
        for _ in range(32):
            previous, current = 1.0, root
            for k in range(2, order + 1):
                previous, current = (
                    current,
                    ((2 * k - 1) * root * current - (k - 1) * previous) / k,
                )
            derivative = order * (root * current - previous) / (root * root - 1)
            delta = current / derivative
            root -= delta
            if abs(delta) < 2e-16:
                break
        else:
            raise RuntimeError("Gauss-Legendre root iteration failed.")
        # Recompute the derivative at the final root before calculating weights.
        previous, current = 1.0, root
        for k in range(2, order + 1):
            previous, current = (
                current,
                ((2 * k - 1) * root * current - (k - 1) * previous) / k,
            )
        derivative = order * (root * current - previous) / (root * root - 1)
        points.append(
            ((root + 1) / 2, 1 / ((1 - root * root) * derivative * derivative))
        )
    return tuple(points)


@lru_cache(maxsize=2)
def triangle_rule(degree: int) -> tuple[tuple[float, float, float], ...]:
    """Duffy-mapped tensor Gauss rule, weights summing to 1/2.

    Only candidate polynomial degrees 8 and 12 are supported. With order
    ceil((degree+2)/2), tensor Gauss includes the Duffy (1-r) Jacobian and
    integrates triangle polynomials through the declared degree. The physical
    cell determinant is applied separately, without another area factor.
    """
    if type(degree) is not int or degree not in (8, 12):
        raise ValueError("Supported candidate quadrature degrees are 8 and 12.")
    interval = _gauss_interval((degree + 3) // 2)
    return tuple(
        (r, (1 - r) * s, wr * ws * (1 - r)) for r, wr in interval for s, ws in interval
    )


def assess_relative_l2(
    candidate: Solution | None,
    execution: Execution,
    *,
    reference: Callable[[float, float], float] | None,
    tolerance: float,
    reference_id: str | None = None,
    quadrature_degree: int = 8,
    reference_norm_floor: float = 1e-12,
) -> Assessment:
    """Assess a detached field offline; never change execution or select actions.

    Missing reference/no candidate/near-zero norm gives UNVERIFIED. Non-finite
    fields, references or measurements raise ValueError. A relative-error PASS
    has no implication for the separate boundary or four-grid criteria.
    Numerical defaults are provisional pilot parameters pending owner review.
    """
    rule = triangle_rule(quadrature_degree)
    if not finite_number(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be finite and nonnegative.")
    if not finite_number(reference_norm_floor) or reference_norm_floor <= 0:
        raise ValueError("Reference norm floor must be finite and positive.")
    if execution["status"] not in ("SUCCESS", "FAILED", "TIMED_OUT", "CANCELLED"):
        raise ValueError("Unknown execution status.")
    if (execution["status"] == "SUCCESS") != (candidate is not None):
        raise ValueError("Candidate presence must agree with successful execution.")
    result: Assessment = {
        "status": "UNVERIFIED",
        "scope": "offline continuous-reference L2",
        "metric": "relative_l2_error",
        "value": None,
        "threshold": tolerance,
        "reference_id": reference_id,
        "reference_l2_norm": None,
        "absolute_l2_error": None,
        "quadrature_degree": quadrature_degree,
        "reference_norm_floor": reference_norm_floor,
        "reason": "No usable candidate"
        if candidate is None
        else "Reference unavailable",
    }
    if candidate is None:
        return result
    validate_field(candidate)
    if reference is None:
        return result
    if not isinstance(reference_id, str) or not reference_id:
        raise ValueError("A supplied reference needs a nonempty evidence identity.")
    errors = []
    norms = []
    for tri in candidate.triangles:
        a, b, c = (candidate.coordinates[i] for i in tri)
        ua, ub, uc = (candidate.values[i] for i in tri)
        det = abs(determinant(candidate.coordinates, tri))
        cell_error = 0.0
        cell_norm = 0.0
        for xi, eta, weight in rule:
            x = a[0] + xi * (b[0] - a[0]) + eta * (c[0] - a[0])
            y = a[1] + xi * (b[1] - a[1]) + eta * (c[1] - a[1])
            exact = reference(x, y)
            if not finite_number(exact):
                raise ValueError("Reference returned a non-finite or non-real value.")
            value = (1 - xi - eta) * ua + xi * ub + eta * uc
            delta = value - exact
            cell_error += weight * delta * delta
            cell_norm += weight * exact * exact
        errors.append(det * cell_error)
        norms.append(det * cell_norm)
    try:
        error2, norm2 = math.fsum(errors), math.fsum(norms)
    except OverflowError as exc:
        raise ValueError("Overflow in integrated measurement.") from exc
    if not math.isfinite(error2) or not math.isfinite(norm2) or min(error2, norm2) < 0:
        raise ValueError("Non-finite or invalid integrated measurement.")
    absolute, norm = math.sqrt(error2), math.sqrt(norm2)
    result["absolute_l2_error"], result["reference_l2_norm"] = absolute, norm
    if norm <= reference_norm_floor:
        result["reason"] = "Reference norm at or below declared floor"
        return result
    relative = absolute / norm
    if not math.isfinite(relative):
        raise ValueError("Non-finite relative error.")
    result["value"] = relative
    result["status"] = "PASS" if relative <= tolerance else "FAIL"
    result["reason"] = "Relative L2 error compared with declared threshold"
    return result
