"""Bounded transient coupling evidence, not neural/transient calibration."""

import argparse
import math
import resource
from pathlib import Path
from time import perf_counter

import numpy as np

from scientific_solvers import dataset as ds
from scientific_solvers.assessment import assess_relative_l2
from scientific_solvers.transient_partition import heat_partition, transport_partition


def main(output):
    output.mkdir(mode=0o700)
    start = perf_counter()
    p = dict(A=1.0, beta=0.2, kappa=0.05, L=1.0, b=0.0)
    ds.write_json(
        output / "plan.json",
        {
            "heat_parameters": p,
            "heat_mesh": 8,
            "heat_step_counts": [16, 32],
            "transport_velocities": [-1.0, 1.0],
            "transport_mesh": 128,
            "times": [0.0, 0.0625, 0.125, 0.25],
            "scope": "same-discretization coupling, short-horizon classical transient investigation; no neural transient model or calibrated transient reliability",
        },
    )
    heat = []
    for steps in (16, 32):
        fields, report = heat_partition(p, steps=steps)
        baseline, global_report = heat_partition(p, steps=steps, partitioned=False)
        difference = max(
            max(abs(x - y) for x, y in zip(a.values, b.values))
            for a, b in zip(fields, baseline)
        )
        measurements = []
        execution = {
            "status": "SUCCESS",
            "producer_id": "native-heat-partition",
            "elapsed_seconds": report["seconds"],
            "timing_scope": "complete trajectory",
            "message": "completed steps",
            "details": {},
        }
        for t, field in zip((0.0, 0.0625, 0.125, 0.25), fields):

            def exact(x, y):
                return (
                    p["A"]
                    * (
                        math.exp(-2 * p["kappa"] * math.pi**2 * t)
                        * math.sin(math.pi * x)
                        + p["beta"]
                        * math.exp(-5 * p["kappa"] * math.pi**2 * t)
                        * math.sin(2 * math.pi * x)
                    )
                    * math.sin(math.pi * y)
                )

            measured = assess_relative_l2(
                field,
                execution,
                reference=exact,
                reference_id="heat-approved-two-mode-v1",
                tolerance=0.005,
            )
            measurements.append(measured["value"])
        heat.append(
            {
                "steps": steps,
                "partition": report,
                "global": global_report,
                "max_field_difference": difference,
                "continuous_relative_errors": measurements,
                "label_quality": "coarse coupling diagnostic, not qualified label",
            }
        )
        assert difference < 1e-8
    transport = []
    q, w = np.polynomial.legendre.leggauss(8)
    for speed in (-1.0, 1.0):
        tp = dict(A=1.0, beta=0.2, c=speed, L=1.0, phase=0.13, gamma=0.0)
        values, report = transport_partition(tp)
        baseline, _ = transport_partition(tp, partitioned=False)
        assert values == baseline
        h = 1 / 128
        x = (np.arange(128)[:, None] + 0.5) * h + q[None, :] * h / 2
        errors = []
        for t, field in zip((0.0, 0.0625, 0.125, 0.25), values):
            exact = np.sin(2 * np.pi * (x - speed * t - tp["phase"])) + 0.2 * np.sin(
                4 * np.pi * (x - speed * t - tp["phase"])
            )
            error = float(
                np.sum((np.array(field)[:, None] - exact) ** 2 * w[None, :]) * h / 2
            )
            norm = float(np.sum(exact**2 * w[None, :]) * h / 2)
            errors.append(math.sqrt(error / norm))
        transport.append(
            {
                "speed": speed,
                "partition": report,
                "continuous_relative_errors": errors,
                "same_as_global": True,
            }
        )
    result = {
        "heat": heat,
        "transport": transport,
        "wall_seconds": perf_counter() - start,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    ds.write_json(output / "report.json", result)
    print(
        {
            "wall_seconds": result["wall_seconds"],
            "peak_rss_kib": result["peak_rss_kib"],
            "heat_errors": [r["continuous_relative_errors"] for r in heat],
            "transport_errors": [r["continuous_relative_errors"] for r in transport],
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args().output)
