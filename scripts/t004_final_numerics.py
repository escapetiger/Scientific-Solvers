"""Capped Poisson/heat/transport work packages; stdout diagnostics only."""

import argparse
import itertools
import json
import math
import resource
from time import perf_counter

from t004_reference_solvers import heat_case, poisson_case, transport_case

BASE = dict(A=1.0, beta=0.25, kappa=1.0, L=1.0, b=0.0)


def rates(values):
    assert all(math.isfinite(e) and e > 0 for e in values)
    assert all(b < a for a, b in zip(values, values[1:]))
    return [math.log(a / b, 2) for a, b in zip(values, values[1:])]


def poisson():
    rows = []
    cache = {}
    studies = []

    def case(p, n=32):
        key = tuple(sorted(p.items())), n
        if key not in cache:
            report, _ = poisson_case(p, n)
            assert report["status"] == "SUCCESS"
            cache[key] = report
            rows.append(report)
        return cache[key]

    for A, kappa, beta in itertools.product((0.5, 1.5), (0.5, 2.0), (-0.25, 0.25)):
        case(dict(BASE, A=A, kappa=kappa, beta=beta))
    for kappa in (0.25, 0.4, 2.5, 3.0):
        case(dict(BASE, kappa=kappa))
    for b in (0.25, 0.5):
        case(dict(BASE, b=b))
    for changes in (
        dict(beta=-0.25),
        dict(beta=0.25),
        dict(b=0.5),
        dict(L=1.25),
        dict(L=1.5),
    ):
        p = dict(BASE, **changes)
        errors = [case(p, n)["relative_l2"] for n in (8, 16, 32, 64)]
        observed = rates(errors)
        assert all(1.7 <= x <= 2.3 for x in observed[-2:])
        studies.append(dict(parameters=p, errors=errors, rates=observed))
    tightening = []
    for A, kappa in ((0.5, 3.0), (1.5, 0.25)):
        p = dict(BASE, A=A, kappa=kappa)
        normal = case(p)
        tight, _ = poisson_case(p, rtol=1e-13, atol=1e-15)
        delta = abs(normal["relative_l2"] - tight["relative_l2"])
        assert delta < 1e-10
        tightening.append(
            dict(parameters=p, error_difference=delta, ksp_reason=tight["ksp_reason"])
        )
    failed, field = poisson_case(BASE, max_iterations=1)
    assert failed["status"] == "FAILED" and field is None
    try:
        poisson_case(dict(BASE, kappa=0.0))
    except ValueError:
        invalid_rejected = True
    else:
        raise AssertionError("Invalid conductivity accepted")
    return dict(
        cases=rows,
        refinements=studies,
        tolerance_tightening=tightening,
        expected_failure=failed,
        invalid_conductivity_rejected=invalid_rejected,
        max_reference_identity_error=max(r["reference_identity_error"] for r in rows),
        max_boundary_error=max(r["boundary_error"] for r in rows),
        max_quadrature_difference=max(r["quadrature_difference"] for r in rows),
    )


def heat():
    rows = []
    for A, kappa, beta in itertools.product((0.5, 1.5), (0.01, 0.1), (-0.25, 0.25)):
        report, _ = heat_case(dict(BASE, A=A, kappa=kappa, beta=beta))
        assert report["status"] == "SUCCESS"
        rows.append(report)
    for changes in (
        dict(kappa=0.15),
        dict(kappa=0.2),
        dict(kappa=0.1, b=0.25),
        dict(kappa=0.1, b=0.5),
        dict(kappa=0.1, L=1.25),
        dict(kappa=0.1, L=1.5),
    ):
        report, _ = heat_case(dict(BASE, **changes))
        assert report["status"] == "SUCCESS"
        rows.append(report)
    failures = []
    for changes in (dict(kappa=0.1), dict(kappa=0.2, L=1.5)):
        report, field = heat_case(dict(BASE, **changes), fail_step=65)
        assert (
            report["status"] == "FAILED"
            and field is None
            and report["failed_step"] == 65
        )
        failures.append(report)
    reference_resolution_checks = []
    for p, threshold in (
        (dict(BASE, A=1.5, kappa=0.1, beta=-0.25), 0.005),
        (dict(BASE, A=0.5, kappa=0.01, beta=0.25), 0.005),
        (dict(BASE, kappa=0.2), 0.01),
        (dict(BASE, kappa=0.1, L=1.5), 0.01),
    ):
        report, _ = heat_case(p, n=32, steps=512)
        assert report["status"] == "SUCCESS"
        assert max(m["relative_l2"] for m in report["checkpoints"]) <= threshold
        reference_resolution_checks.append(dict(threshold=threshold, report=report))
    return dict(
        cases=rows,
        expected_failures=failures,
        reference_resolution_checks=reference_resolution_checks,
        max_relative_l2=max(c["relative_l2"] for c in rows),
        max_identity_error=max(
            m["reference_identity_error"] for c in rows for m in c["checkpoints"]
        ),
        max_boundary=max(c["boundary_error"] for c in rows),
        scope="selected extremes/OOD at n=16 M=128; not uniform accuracy or temporal certification",
    )


def transport():
    spatial = []
    temporal = []
    for speed in (-1.0, 1.0):
        p = dict(A=1.0, beta=0.25, c=speed, phase=0.125, L=1.0, gamma=0.0)
        space_rows = [
            transport_case(p, n=n, method="semidiscrete")[0]
            for n in (64, 128, 256, 512)
        ]
        time_rows = [transport_case(p, n=64, steps=m)[0] for m in (32, 64, 128, 256)]
        per_time_space = []
        per_time_time = []
        for checkpoint in (1, 2, 3):
            sr = rates(
                [r["checkpoints"][checkpoint]["relative_l2"] for r in space_rows]
            )
            tr = rates([r["temporal_errors"][checkpoint] for r in time_rows])
            assert all(0.8 <= x <= 1.2 for x in sr[-2:] + tr[-2:])
            per_time_space.append(sr)
            per_time_time.append(tr)
        spatial.append(dict(speed=speed, cases=space_rows, rates=per_time_space))
        temporal.append(dict(speed=speed, cases=time_rows, rates=per_time_time))
    try:
        transport_case(dict(A=1.0, beta=0.25, c=1.0, phase=0.0, L=1.0), n=64, steps=4)
    except ValueError:
        invalid_cfl = True
    else:
        raise AssertionError("Invalid CFL accepted")
    ood_cases = []
    for speed in (-1.0, 1.0):
        base = dict(A=1.0, beta=0.25, c=speed, phase=0.125, L=1.0, gamma=0.0)
        for changes in (
            dict(c=1.5 * speed),
            dict(c=2 * speed),
            dict(gamma=0.25),
            dict(gamma=0.5),
            dict(L=1.25),
            dict(L=1.5),
        ):
            report, _ = transport_case(dict(base, **changes), n=128)
            assert report["status"] == "SUCCESS"
            ood_cases.append(report)
    return dict(
        spatial=spatial,
        temporal=temporal,
        invalid_cfl_rejected=invalid_cfl,
        ood_cases=ood_cases,
        scope="independent space and same-cell time errors at all positive checkpoints, both signs",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", choices=("poisson", "heat", "transport"))
    args = parser.parse_args()
    started = perf_counter()
    report = dict(
        work=args.work,
        status="PASS",
        results=globals()[args.work](),
        seconds=perf_counter() - started,
        max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    print(json.dumps(report, allow_nan=False, indent=2))
