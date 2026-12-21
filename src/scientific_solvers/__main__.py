"""Command-line entry point for the same problems and methods as the workbench."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from . import __version__
from .catalog import ALL_EQUATIONS, BASIC_EQUATIONS, EQUATIONS, MESHES, PRESETS
from .comparison import cg_control, compare, compare_analytic, compare_file
from .discretizations import (
    FEM_METHODS,
    formulations_for,
    method_groups,
    methods_for,
    requires_grid,
    settings,
)
from .finite_elements import poisson_mesh
from .inputs import initial_fields
from .mesh import Mesh, make_mesh
from .neural.field import FieldNetwork
from .neural.simplex import ElementOperator, fit_element
from .pdebench import read_inputs
from .problems import Problem
from .solve import solve
from .studies import (
    DEFAULT_MODELS,
    decode,
    model_path,
    paired_study,
    run_study,
    workspace_methods,
)
from .training import fit_operator


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scientific-solvers",
        description="Run PDE schemes, train operators, compose strategies and compare benchmarks.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="action", required=True)
    listing = commands.add_parser(
        "list", help="List equations or their published presets."
    )
    listing.add_argument("family", nargs="?", choices=ALL_EQUATIONS)
    selection = listing.add_mutually_exclusive_group()
    selection.add_argument(
        "--basics",
        action="store_true",
        help="List only the Basics models.",
    )
    selection.add_argument(
        "--pdebench", action="store_true", help="List only PDEBench families."
    )
    selection.add_argument(
        "--methods",
        action="store_true",
        help="Show solver groups and formulations for FAMILY.",
    )
    selection.add_argument(
        "--workspace",
        choices=("schemes", "operators", "orchestrators", "benchmarks"),
        help="List supported equation families and method groups in one workspace.",
    )
    selection.add_argument("--fem", action="store_true", help=argparse.SUPPRESS)
    study = commands.add_parser(
        "study", help="Reproduce a saved study and export its results."
    )
    study.add_argument("setup", type=Path, help="A workbench setup JSON file.")
    study.add_argument(
        "--output", type=Path, required=True, help="New ZIP file for the results."
    )
    study.add_argument(
        "--paired",
        nargs="?",
        const="",
        metavar="PRESET",
        help="Apply the same finite elements to the paired Basics or PDEBench model. Optionally select a PDEBench filename.",
    )
    study.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    study.add_argument("--data-dir", type=Path)
    study.add_argument(
        "--progress", action="store_true", help="Report progress to stderr."
    )
    operator = commands.add_parser(
        "operator", help="Run a local operator experiment or inspect its plan."
    )
    operator.add_argument("plan", type=Path, nargs="?", help="Operator plan JSON.")
    operator.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    operator.add_argument("--data-dir", type=Path)
    operator.add_argument(
        "--output", type=Path, help="New ZIP file for the experiment."
    )
    actions = operator.add_mutually_exclusive_group()
    actions.add_argument(
        "--list", action="store_true", help="List operator runs and available models."
    )
    actions.add_argument(
        "--preview", action="store_true", help="Validate the plan and show costs."
    )
    actions.add_argument(
        "--import-model",
        type=Path,
        metavar="NPZ",
        help="Import portable operator weights into the local model library.",
    )
    actions.add_argument(
        "--resume", metavar="ID", help="Resume an interrupted experiment."
    )
    web = commands.add_parser("serve", help="Start the local workbench.")
    web.add_argument("--port", type=int, default=8765)
    web.add_argument("--data-dir", type=Path)
    web.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    for action, name in (
        ("solve", "Run a Basics model or PDEBench problem."),
        ("train", "Fit an FNO on generated CG data."),
    ):
        sub = commands.add_parser(action, help=name)
        sub.add_argument(
            "family", choices=ALL_EQUATIONS if action == "solve" else EQUATIONS
        )
        sub.add_argument(
            "--preset", help="PDEBench filename selecting default physics."
        )
        sub.add_argument("--param", action="append", default=[], metavar="NAME=VALUE")
        sub.add_argument(
            "--bounds", type=float, nargs="+", help="Low and high coordinate per axis."
        )
        sub.add_argument("--end", type=float)
        sub.add_argument("--profile")
        sub.add_argument("--boundary")
        group = sub.add_mutually_exclusive_group()
        group.add_argument(
            "--mesh-file",
            type=Path,
            help="Mesh JSON or meshio file. Cartesian quads and hexes split into simplices.",
        )
        group.add_argument("--mesh", choices=MESHES)
        sub.add_argument("--resolution", type=int, nargs="+", metavar="N")
        sub.add_argument("--mesh-seed", type=int, default=0)
        sub.add_argument("--frames", type=int, default=11)
        sub.add_argument("--dt", type=float)
        sub.add_argument("--max-steps", type=int, default=50_000)
        sub.add_argument("--model", type=Path, help="Local data-only FNO weights.")
        if action == "solve":
            sub.add_argument("--seed", type=int, default=0)
            sub.add_argument(
                "--method",
                metavar="METHOD",
                choices=(*FEM_METHODS, "neural", "noem", "h1", "upwind", "sipg"),
                help="Choose a solver or formulation from list --methods FAMILY.",
            )
            sub.add_argument(
                "--refine",
                type=int,
                help="Adaptive levels with a shared linear Poisson pilot.",
            )
            sub.add_argument(
                "--fraction",
                type=float,
                help="Fraction of squared indicator to mark with --refine.",
            )
            sub.add_argument(
                "--degree", type=int, help="Finite element polynomial degree."
            )
            sub.add_argument(
                "--assembly",
                choices=("full", "partial"),
                help="Operator assembly for conforming elliptic methods.",
            )
            sub.add_argument(
                "--solver", choices=("direct", "cg", "gmres", "minres", "bicgstab")
            )
            sub.add_argument(
                "--scheme",
                choices=("galerkin", "graph"),
                help="Burgers discretization for smooth periodic fields or graph stabilization.",
            )
            sub.add_argument(
                "--integrator",
                choices=("taylor", "midpoint", "radau", "newmark", "crank_nicolson"),
                help="Time integrator for linear advection, heat or waves.",
            )
            sub.add_argument(
                "--penalty", type=float, help="Penalty multiplier for IP and HDG."
            )
            sub.add_argument(
                "--enrichment", type=int, help="Additional test degree for primal DPG."
            )
            sub.add_argument(
                "--elements", type=int, nargs="+", help="Coarse cell indices for NOEM."
            )
            sub.add_argument(
                "--input", type=Path, help="Official HDF5 input, read at frame zero."
            )
            sub.add_argument("--sample", type=int, default=0)
            sub.add_argument(
                "--project-input",
                action="store_true",
                help="Use a lumped P1 projection for fine transient HDF5 inputs.",
            )
            sub.add_argument(
                "--observe",
                type=int,
                metavar="FRAME",
                const=-1,
                nargs="?",
                help="After solving, compare with one input-file observation (default last).",
            )
            sub.add_argument(
                "--output", type=Path, help="Save all frames in NPZ format."
            )
            sub.add_argument(
                "--view",
                type=Path,
                help="Save a result JSON for Open in the workbench.",
            )
            sub.add_argument("--vtu", type=Path, help="Write the final field to VTU.")
            sub.add_argument(
                "--compare",
                action="store_true",
                help="Run a separate CG control afterward.",
            )
        else:
            sub.add_argument("--samples", type=int, default=128)
            sub.add_argument("--iterations", type=int, default=800)
            sub.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
            sub.add_argument("--training-seed", type=int, default=1702)
    return parser


def _query(args: argparse.Namespace) -> tuple[Problem, Mesh]:
    params = {}
    for pair in args.param:
        key, sep, value = pair.partition("=")
        if not sep or key in params:
            raise ValueError("Provide unique --param NAME=VALUE settings.")
        params[key] = float(value)
    bounds = None
    if args.bounds:
        if len(args.bounds) % 2:
            raise ValueError("Provide both ends of each axis.")
        bounds = list(zip(args.bounds[::2], args.bounds[1::2], strict=True))
    filename = getattr(args, "input", None)
    preset = args.preset
    if filename is not None and filename.name in PRESETS:
        if preset is not None and preset != filename.name:
            raise ValueError("Requested preset differs from the input file.")
        preset = filename.name
    p = Problem(
        args.family,
        preset=preset,
        parameters=params,
        bounds=bounds,
        end=args.end,
        seed=getattr(args, "seed", 0),
        profile=args.profile,
        boundary=args.boundary,
    )
    if args.mesh_file:
        if args.resolution or args.mesh_seed:
            raise ValueError("A supplied mesh already fixes the geometry.")
        m = Mesh.read(args.mesh_file)
    else:
        n = args.resolution or [p.resolution]
        m = make_mesh(
            p.bounds,
            n[0] if len(n) == 1 else n,
            kind=args.mesh or "structured",
            seed=args.mesh_seed,
        )
    return p, m


def _run(args: argparse.Namespace) -> None:
    p, mesh = _query(args)
    tic = perf_counter()
    if args.action == "train":
        model = args.model or model_path(DEFAULT_MODELS, p)
        if model.exists() or model.is_symlink():
            raise ValueError("The destination exists. Choose a new --model path.")
        fitted = fit_operator(
            p,
            mesh,
            samples=args.samples,
            frames=args.frames,
            seed=args.training_seed,
            dt=args.dt,
            max_steps=args.max_steps,
            device=args.device,
            iterations=args.iterations,
        )
        model.parent.mkdir(parents=True, exist_ok=True)
        fitted.save(model)
        FieldNetwork.load(model, expected=fitted.fingerprint)
        print(
            json.dumps(
                {
                    "model": str(model),
                    "fingerprint": fitted.fingerprint,
                    "samples": fitted.samples,
                    "seconds": perf_counter() - tic,
                }
            )
        )
        return
    if args.method is None:
        args.method = methods_for(p.family)[0]
    settings(
        p.family,
        args.method,
        degree=args.degree,
        solver=args.solver,
        assembly=args.assembly,
        penalty=args.penalty,
        integrator=args.integrator,
        scheme=args.scheme,
        enrichment=args.enrichment,
    )
    if p.family in BASIC_EQUATIONS and (args.compare or args.input):
        raise ValueError(
            "File inputs and the separate P1 control apply to PDEBench. Compare examples in the workbench."
        )
    paths = [path for path in (args.output, args.view, args.vtu) if path is not None]
    if len({path.resolve() for path in paths}) < len(paths):
        raise ValueError("Choose distinct paths for NPZ, workbench JSON and VTU.")
    if any(path.exists() or path.is_symlink() for path in paths):
        raise ValueError("Output already exists. Choose a new destination.")
    if args.view and args.view.suffix.lower() != ".json":
        raise ValueError("Choose a .json file for the workbench view.")
    if args.vtu and args.vtu.suffix.lower() != ".vtu":
        raise ValueError("Choose a .vtu file for the VTU export.")
    if args.model is not None and args.method != "neural":
        raise ValueError("Only a neural solve accepts --model.")
    if (args.sample or args.project_input) and not args.input:
        raise ValueError("Select an input file for --sample or --project-input.")
    if args.observe is not None and (not args.input or args.observe < -1):
        raise ValueError("Use --observe with --input and a nonnegative frame or -1.")
    if args.compare and args.method == "cg":
        raise ValueError("Compare another method against CG.")
    counts: tuple[int, ...] = ()
    if args.refine is not None:
        if requires_grid(args.method):
            raise ValueError("Adaptive refinement requires simplex Poisson methods.")
        mesh, counts = poisson_mesh(
            p,
            mesh,
            args.refine,
            fraction=0.5 if args.fraction is None else args.fraction,
        )
    elif args.fraction is not None:
        raise ValueError("Choose --refine before setting --fraction.")
    operator: FieldNetwork | ElementOperator | None = None
    if args.method == "neural":
        model = args.model or model_path(DEFAULT_MODELS, p)
        if not model.is_file():
            raise ValueError(
                "Missing operator. Run train for the same physics or supply --model."
            )
        operator = FieldNetwork.load(model)
    if args.method == "noem":
        operator = fit_element()
    data = (
        read_inputs(args.input, p, mesh, sample=args.sample, project=args.project_input)
        if args.input
        else initial_fields(p, mesh)
    )
    selected = (
        None if args.elements is None else np.asarray(args.elements, dtype=np.int64)
    )
    r = solve(
        p,
        mesh,
        method=args.method,
        degree=args.degree,
        solver=args.solver,
        assembly=args.assembly,
        penalty=args.penalty,
        integrator=args.integrator,
        scheme=args.scheme,
        enrichment=args.enrichment,
        inputs=data,
        operator=operator,
        elements=selected,
        frames=args.frames,
        dt=args.dt,
        max_steps=args.max_steps,
    )
    _, display, subdivisions = r.visualization(-1)
    report = {
        **r.metadata(),
        **({"subdivisions": subdivisions} if r.native else {}),
        "execution": "success",
        "validation": "unverified",
        "seconds": perf_counter() - tic,
        "range": {
            k: [float(display[0, :, j].min()), float(display[0, :, j].max())]
            for j, k in enumerate(r.fields)
        },
    }
    if counts:
        report["refinements"] = counts
    if r.native is not None:
        try:
            errors = compare_analytic(r)
            if errors is not None:
                report["analytic"] = errors
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            report["analytic_error"] = str(exc)
    if args.input:
        report["input"] = {
            "sample": args.sample,
            "transfer": r.diagnostics["input_transfer"],
        }
    if args.compare:
        if args.method == "noem" and selected is None:
            selected = np.arange(len(mesh.cells), dtype=np.int64)
        try:
            ref = cg_control(
                r,
                data,
                coarse=mesh,
                elements=selected,
                dt=args.dt,
                max_steps=args.max_steps,
            )
            report["cg_control"] = compare(r, ref)
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            report["cg_control_unavailable"] = str(exc)
    for path in (args.output, args.view, args.vtu):
        if path is not None:
            if path.exists():
                raise ValueError("Output already exists. Choose a new destination.")
            path.parent.mkdir(parents=True, exist_ok=True)
    if args.output:
        r.save(args.output)
    if args.view:
        from .workbench import save_view

        save_view(r, args.view)
    if args.vtu:
        r.write_vtu(args.vtu)
    if args.observe is not None:
        try:
            report["observation"] = compare_file(
                r, args.input, sample=args.sample, frame=args.observe
            )
        except (ValueError, KeyError, IndexError, OSError, ArithmeticError) as exc:
            # A missing target must not discard a completed forward solution.
            report["observation"] = {"unavailable": str(exc)}
    print(json.dumps(report, indent=2, allow_nan=False))


def _list(args: argparse.Namespace) -> None:
    family = args.family
    if args.workspace:
        for key in (family,) if family else ALL_EQUATIONS:
            groups = workspace_methods(key)[args.workspace]
            if groups:
                print(key, ", ".join(groups), sep="\t")
            elif family:
                raise ValueError(
                    "This equation is unavailable in the selected workspace."
                )
        return
    if not family:
        if args.methods:
            raise ValueError("Supply the equation family for --methods.")
        for k, eq in ALL_EQUATIONS.items():
            basic = k in BASIC_EQUATIONS
            if (args.pdebench and basic) or ((args.basics or args.fem) and not basic):
                continue
            print(
                k,
                f"{eq.dimension}D",
                eq.name,
                "Basics" if basic else "PDEBench",
                ", ".join(methods_for(k)),
                sum(v.family == k for v in PRESETS.values()),
                sep="\t",
            )
    elif args.fem:
        # Keep the former listing for scripts that read every formulation.
        for method in formulations_for(family):
            if method in FEM_METHODS:
                info = FEM_METHODS[method]
                print(method, info.name, info.description, sep="\t")
    elif (args.basics and family not in BASIC_EQUATIONS) or (
        args.pdebench and family not in EQUATIONS
    ):
        raise ValueError("Choose a family in this library.")
    elif args.methods or family in BASIC_EQUATIONS:
        for method, choices in method_groups(family).items():
            if method in FEM_METHODS:
                options = settings(family, method)
                print(
                    method,
                    FEM_METHODS[method].name,
                    ", ".join(choices),
                    f"default degree {options['degree']}",
                    sep="\t",
                )
            else:
                print(
                    method, "NOEM" if method == "noem" else "Neural operator", sep="\t"
                )
    else:
        for preset in PRESETS.values():
            if preset.family == family:
                print(preset.filename, preset.profile, preset.boundary, sep="\t")


def _study(args: argparse.Namespace) -> int:
    with args.setup.open("rb") as stream:
        raw = stream.read(4_000_001)
    if len(raw) > 4_000_000:
        raise ValueError("Choose a study up to 4 MB.")
    request = decode(raw)
    if args.paired is not None:
        request = paired_study(request, preset=args.paired or None)
    seen = -1

    def report(phase: str, fraction: float, steps: int) -> None:
        nonlocal seen
        value = int(fraction * 100)
        if value > seen:
            print(f"{value:3}%  {phase}", file=sys.stderr, flush=True)
            seen = value

    state = run_study(
        request,
        args.output,
        models=args.models,
        directory=args.data_dir,
        progress=report if args.progress else None,
    )
    print(
        json.dumps(
            {
                key: state[key]
                for key in (
                    "status",
                    "validation",
                    "family",
                    "methods",
                    "total",
                    "total_runs",
                    "results",
                    "failures",
                    "seconds",
                    "error",
                )
                if key in state
            },
            allow_nan=False,
        )
    )
    return 0 if state["status"] == "success" else 2


def _operator(args: argparse.Namespace) -> int:
    import os
    from tempfile import TemporaryDirectory

    from .lab import import_model, preview, run
    from .lab.experiments import resume_run
    from .lab.exports import bundle
    from .lab.storage import brief, folder, history, library, read
    from .lab.worker import execute

    models = args.models
    if args.output and (
        args.output.exists()
        or args.output.is_symlink()
        or args.output.suffix.lower() != ".zip"
    ):
        raise ValueError("Choose a new .zip file for this experiment.")
    if args.output and (args.list or args.preview or args.import_model):
        raise ValueError("Only a run can produce an experiment archive.")
    if (args.list or args.resume or args.import_model) and args.plan:
        raise ValueError("Select a plan, --list, --import-model or --resume.")
    if args.import_model:
        print(
            json.dumps(import_model(args.import_model, models=models), allow_nan=False)
        )
        return 0
    if args.list:
        items, invalid = library(models)
        print(
            json.dumps(
                {"runs": history(models), "models": items, "invalid": invalid},
                allow_nan=False,
            )
        )
        return 0
    if args.resume:
        resume_run(models, args.resume)
        execute(models, args.data_dir, args.resume)
        state = read(folder(models, args.resume))
    else:
        if not args.plan:
            raise ValueError("Provide an operator plan or choose --list or --resume.")
        with args.plan.open("rb") as stream:
            raw = stream.read(4_000_001)
        if len(raw) > 4_000_000:
            raise ValueError("Choose an operator plan up to 4 MB.")
        request = decode(raw)
        if args.preview:
            print(
                json.dumps(
                    preview(request, models=models, directory=args.data_dir),
                    allow_nan=False,
                )
            )
            return 0
        state = run(request, models=models, directory=args.data_dir)
    if args.output and state["status"] == "success":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as temp:
            path = Path(temp) / "experiment.zip"
            with path.open("xb") as stream:
                bundle(models, state["id"], stream)
            os.link(path, args.output)
    print(json.dumps(brief(state), allow_nan=False))
    if state["status"] == "interrupted":
        return 130
    return 0 if state["status"] == "success" else 2


def main() -> int:
    args = _parser().parse_args()
    try:
        if args.action == "list":
            _list(args)
        elif args.action == "study":
            return _study(args)
        elif args.action == "operator":
            return _operator(args)
        elif args.action == "serve":
            from .workbench.server import serve

            serve(args.port, models=args.models, directory=args.data_dir)
        else:
            _run(args)
    except (
        ValueError,
        RuntimeError,
        TypeError,
        ArithmeticError,
        ImportError,
        OSError,
        KeyError,
        IndexError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
