"""Run every advertised library choice with generated data on both mesh types.

Use --highest for the top interactive degrees on a small grid. Multiphysics
applications then take a short two-frame step. Default runs use full durations.
Use --partial for a matrix-free solve on each supporting default configuration.
Pipe --probes output to check_fields.mjs for browser interpolation checks.
No external data, model, reference snapshot or network is required.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scientific_solvers import BASIC_EQUATIONS, MESHES, Solution, solve
from scientific_solvers._codec import encode
from scientific_solvers.basics import exact
from scientific_solvers.comparison import compare_analytic
from scientific_solvers.studies import Record, catalog, configure
from scientific_solvers.workbench.config import preview
from scientific_solvers.workbench.display import field_data


def probes(sol: Solution, graph: Record) -> list[Record]:
    """Independently sample physical points back on the original mesh."""
    rng = np.random.default_rng(349)
    display = graph["mesh"]
    dimension = sol.mesh.dimension
    group = graph.get("subdivisions", 1) ** dimension
    samples: list[Record] = []
    for i in rng.integers(len(display["cells"]), size=5):
        points = np.array([display["points"][k] for k in display["cells"][i]])
        weights = rng.dirichlet(np.ones(dimension + 1))
        x = weights @ points
        parent = int(i) // group
        aux: list[float] = []
        if sol.native and sol.native.flux:
            aux = sol.native.flux.at(x).tolist()
        if sol.native and sol.native.indicators is not None:
            aux = [float(sol.native.indicators[parent])]
        for frame in sorted({0, len(sol.times) - 1}):
            reference = exact(sol.problem, x, float(sol.times[frame]))
            samples.append(
                dict(
                    cell=int(i),
                    coordinates=x.tolist(),
                    weights=weights.tolist(),
                    frame=frame,
                    solution=sol.at(x, frame=frame, cell=parent).tolist(),
                    auxiliary=aux,
                    reference=None if reference is None else reference.tolist(),
                )
            )
    return samples


def check(
    example: Record,
    kind: str,
    method: str,
    mode: str,
    folder: Path,
    *,
    sample: bool = False,
) -> Record:
    name = example["id"]
    request: Record = {
        "problem": {"family": name},
        "mesh": {"kind": kind},
        "method": method,
    }
    if mode == "highest":
        request["mesh"]["resolution"] = 2
        if example["collection"] == "pdebench" and example["balance_law"]:
            request["problem"]["end"] = 0.0001
            request["frames"] = 2
        request["fem"] = {method: {"degree": example["fem"][method]["max"]}}
    if mode == "partial":
        request["fem"] = {method: {"assembly": "partial"}}
    study = configure(request)
    view = preview(study, folder, None)
    assert view["total_runs"] == 1
    p = study.cases[0]
    result = solve(
        p, study.mesh, method=method, frames=study.frames, **study.fem[method]
    )
    assert len(result.times) == study.frames
    path = folder / "field.npz"
    result.save(path)
    restored = Solution.load(path)
    np.testing.assert_array_equal(restored.values, result.values)
    if result.native:
        assert restored.native
        for k, data in result.native.arrays().items():
            np.testing.assert_array_equal(restored.native.arrays()[k], data)
    else:
        assert (
            not restored.native
            and result.diagnostics["degree"] == 1
            and name not in BASIC_EQUATIONS
        )
    graph = field_data(restored)
    size = len(encode(graph))
    if size > 64_000_000:
        raise ValueError(f"{name} {method} exceeds the JSON import budget.")
    error = compare_analytic(restored)
    assert bool(error) == (p.family in BASIC_EQUATIONS)
    gap = None
    if mode == "partial":
        full = solve(p, study.mesh, method=method)
        assert full.native and restored.native
        expected = full.native.coefficients
        gap = float(
            np.linalg.norm(restored.native.coefficients - expected)
            / (np.linalg.norm(expected) or 1.0)
        )
        if gap > 1.0e-6:
            raise ValueError(f"{name} {method} partial assembly discrepancy {gap}.")
    dofs = int(result.diagnostics["spatial_dofs"])
    if dofs > 100000:
        raise ValueError("Exceeded the verification DOF budget.")
    if sample:
        return dict(graph=graph, checks=probes(restored, graph))
    return dict(
        problem=name,
        mesh=kind,
        method=method,
        degree=result.diagnostics["degree"],
        dofs=dofs,
        residual=result.diagnostics.get("residual"),
        steps=result.diagnostics["steps"],
        bytes=size,
        analytic=error,
        partial_gap=gap,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--highest", action="store_true")
    mode.add_argument("--partial", action="store_true")
    parser.add_argument(
        "--probes",
        action="store_true",
        help="Stream each exported graph with numerical controls for check_fields.mjs.",
    )
    args = parser.parse_args()
    choice = "highest" if args.highest else "partial" if args.partial else "default"
    db = catalog(None)
    if args.probes:
        print(json.dumps({"catalog": db, "mode": choice}, allow_nan=False), flush=True)
    failures = []
    with TemporaryDirectory() as folder:
        for example in db["basics"] + db["equations"]:
            for kind in MESHES:
                for method, controls in example["fem"].items():
                    if (
                        kind == "unstructured"
                        and db["fem_methods"][method]["requires_grid"]
                    ):
                        continue
                    if args.partial and "assembly" not in controls["defaults"]:
                        continue
                    try:
                        row = check(
                            example,
                            kind,
                            method,
                            choice,
                            Path(folder),
                            sample=args.probes,
                        )
                    except (
                        ValueError,
                        RuntimeError,
                        ArithmeticError,
                        np.linalg.LinAlgError,
                    ) as exc:
                        failures.append((example["id"], kind, method, str(exc)))
                        continue
                    print(encode(row).decode("utf-8"), flush=True)
    if failures:
        raise SystemExit(f"Failed configurations: {failures}")


if __name__ == "__main__":
    main()
