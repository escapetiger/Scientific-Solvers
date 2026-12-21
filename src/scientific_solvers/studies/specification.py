"""One simulation format for the CLI, Python applications and the web workbench."""

import json
from copy import deepcopy
from dataclasses import dataclass, field, replace
from math import factorial, prod
from pathlib import Path
from typing import Any

import numpy as np

from .._checks import count, number, positive
from .._codec import encode, identity
from ..basics import has_reference
from ..benchmarks import Protocol
from ..catalog import GATES, METHODS, participant_method
from ..discretizations import (
    FEM_METHODS,
    canonical_method,
    methods_for,
    requires_grid,
    series_method,
)
from ..finite_elements import poisson_mesh
from ..inputs import Inputs, initial_fields
from ..mesh import Indices, Mesh, indices, make_mesh
from ..neural.field import signature
from ..neural.library import local_model as local_model
from ..neural.library import model_path as model_path
from ..orchestrators import Route
from ..pdebench import read_inputs
from ..problems import Problem
from ..schemes import StudyLimit as StudyLimit
from ..schemes import scheme_options
from .catalogue import FORMAT as FORMAT
from .catalogue import INPUT_PARAMETERS, PAIRED, preset_file
from .catalogue import Record as Record

DEFAULT_MODELS = Path(".local/scientific-solvers/models")


def _unique(items: list[tuple[str, Any]]) -> Record:
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate JSON key.")
    return result


def decode(raw: bytes) -> Record:
    def invalid(value: str) -> None:
        raise ValueError("Use finite JSON numbers.")

    obj = json.loads(
        raw.decode("utf-8"), object_pairs_hook=_unique, parse_constant=invalid
    )
    if not isinstance(obj, dict):
        raise ValueError("Provide a JSON object.")
    return obj


def _check(obj: object, allowed: set[str]) -> Record:
    if not isinstance(obj, dict) or not set(obj) <= allowed:
        raise ValueError("Unexpected configuration fields.")
    return obj


def _mesh(p: Problem, values: Record) -> Mesh:
    d = p.equation.dimension
    if "points" in values or "cells" in values:
        _check(values, {"points", "cells", "kind"})
        if len(values["points"]) > 50000 or len(values["cells"]) > 80000:
            raise ValueError("Mesh exceeds the interactive preview size.")
        m = Mesh(
            values["points"], values["cells"], kind=values.get("kind", "unstructured")
        )
        if m.bounds != p.bounds:
            raise ValueError("Mesh and equation bounds differ.")
        return m
    _check(values, {"kind", "resolution", "seed"})
    n = values.get("resolution", p.resolution)
    dims = [n] * d if isinstance(n, int) else n
    if not isinstance(dims, list) or len(dims) != d:
        raise ValueError("Supply the number of intervals along each axis.")
    for i in dims:
        count(i, "intervals", 2)
    if prod(dims) * factorial(d) > 60000 or prod(i + 1 for i in dims) > 50000:
        raise ValueError("Reduce the interactive mesh size or use Python.")
    seed = count(values.get("seed", 0), "mesh seed", 0)
    return make_mesh(p.bounds, dims, kind=values.get("kind", "structured"), seed=seed)


def _cases(p: Problem, sweep: object) -> tuple[Problem, ...]:
    if sweep is None:
        return (p,)
    settings = _check(sweep, {"parameter", "values"})
    key = settings["parameter"]
    values = settings["values"]
    if (
        key not in p.parameters
        or not isinstance(values, list)
        or not 2 <= len(values) <= 24
    ):
        raise ValueError("A sweep needs a physical parameter and 2 to 24 values.")
    numbers = [number(x, key) for x in values]
    if len(set(numbers)) != len(numbers):
        raise ValueError("Use distinct sweep values.")
    return tuple(replace(p, parameters={**p.parameters, key: v}) for v in numbers)


def _elements(m: Mesh, values: object) -> Indices:
    if values is None:
        return np.arange(len(m.cells), dtype=np.int64)
    if not isinstance(values, list):
        raise ValueError("Provide a list of element indices.")
    ids = indices(values, len(m.cells), "element")
    if ids.ndim != 1 or not len(ids) or len(np.unique(ids)) != len(ids):
        raise ValueError("Choose distinct cells for NOEM.")
    return ids


@dataclass(frozen=True, slots=True)
class Study:
    cases: tuple[Problem, ...]
    mesh: Mesh
    methods: tuple[str, ...]
    frames: int
    dt: float | None
    elements: Indices | None
    sample: int | None
    project_input: bool
    fem: dict[str, Record]
    adapt: tuple[int, float] | None = None
    refinements: tuple[int, ...] = ()
    levels: tuple[Mesh, ...] = ()
    degrees: tuple[int, ...] = ()
    operator: str | None = None

    workspace: str = "schemes"
    routes: dict[str, Route] = field(default_factory=dict)
    benchmark: Protocol | None = None
    samples: tuple[int, ...] = ()
    versions: dict[str, str] = field(default_factory=dict)

    @property
    def pins(self) -> dict[str, str | None]:
        """Neural participants and the requested operator versions."""
        return {
            key: self.routes[key].operator
            if key in self.routes
            else self.operator
            if key == "neural"
            else self.versions.get(key)
            for key in self.methods
            if participant_method(key) == "neural" or key in self.routes
        }

    def at_level(self, index: int) -> "Study":
        """Select a realization, mesh or polynomial degree for this case."""
        if self.samples:
            return replace(self, sample=self.samples[index])
        if self.degrees:
            p = self.degrees[index]
            return replace(
                self, fem={k: {**v, "degree": p} for k, v in self.fem.items()}
            )
        return replace(self, mesh=self.levels[index]) if self.levels else self

    def source(self, p: Problem, directory: Path | None) -> Path:
        path = preset_file(directory, p.preset or "")
        if path is None or self.sample is None:
            raise ValueError("The chosen PDEBench file is unavailable.")
        return path

    def inputs(self, p: Problem, directory: Path | None) -> Inputs:
        if self.sample is None:
            return initial_fields(p, self.mesh)
        return read_inputs(
            self.source(p, directory),
            p,
            self.mesh,
            sample=self.sample,
            project=self.project_input,
        )


def _degree_sequence(request: Record, resolved: dict[str, str]) -> tuple[int, ...]:
    plan = request.get("convergence")
    if not isinstance(plan, dict):
        return ()
    values = _check(plan, {"degrees"}).get("degrees")
    if not isinstance(values, list) or not 2 <= len(values) <= 8:
        raise ValueError("Choose two to eight polynomial degrees.")
    degrees = tuple(count(x, "polynomial degree", 0) for x in values)
    if tuple(sorted(set(degrees))) != degrees:
        raise ValueError("Choose increasing, distinct polynomial degrees.")
    if any("@" in key for key in resolved) or len(set(resolved.values())) != len(
        resolved
    ):
        raise ValueError(
            "Select each formulation once without a degree tag for a degree study."
        )
    return degrees


def _workspace(request: Record, resolved: dict[str, str], p: Problem) -> str:
    """Keep unscoped study/1 plans readable. Explicit scopes are binding."""
    classical = all(key in FEM_METHODS for key in resolved.values())
    composed = all(key in (*GATES, "noem") for key in resolved.values())
    if "workspace" not in request:
        if p.preset or {"benchmark", "seeds", "samples"} & request.keys():
            return "benchmarks"
        return "schemes" if classical else "orchestrators" if composed else "benchmarks"
    scope = request["workspace"]
    if scope == "schemes":
        if not classical:
            raise ValueError("Schemes only runs classical finite element methods.")
    elif scope == "orchestrators":
        if not composed:
            raise ValueError("Orchestrators runs composed strategies only.")
    elif scope != "benchmarks":
        raise ValueError(
            "Choose Schemes, Orchestrators or Benchmarks for a simulation."
        )
    if scope != "benchmarks" and (
        {"benchmark", "seeds", "samples", "sample"} & request.keys() or p.preset
    ):
        raise ValueError(
            "Open Benchmarks for a protocol, a file or multiple realizations."
        )
    return str(scope)


def _realizations(
    request: Record, p: Problem
) -> tuple[tuple[Problem, ...], tuple[int, ...]]:
    keys = request.keys() & {"samples", "seeds"}
    if not keys:
        return _cases(p, request.get("sweep")), ()
    if len(keys) > 1 or {"sweep", "convergence", "sample"} & request.keys():
        raise ValueError(
            "Use one sweep, one refinement plan or one set of realizations."
        )
    key = next(iter(keys))
    raw = request[key]
    if not isinstance(raw, list) or not 2 <= len(raw) <= 24:
        raise ValueError("Choose 2 to 24 realizations.")
    ids = tuple(count(x, "realization", 0) for x in raw)
    if len(set(ids)) != len(ids):
        raise ValueError("Choose distinct realizations.")
    if key == "seeds":
        return tuple(replace(p, seed=i) for i in ids), ()
    return (p,) * len(ids), ids


def configure(request: Record) -> Study:
    _check(
        request,
        {
            "format",
            "problem",
            "mesh",
            "method",
            "methods",
            "fem",
            "adapt",
            "frames",
            "dt",
            "elements",
            "sample",
            "project_input",
            "operator",
            "workspace",
            "routes",
            "versions",
            "benchmark",
            "seeds",
            "samples",
            "sweep",
            "convergence",
        },
    )
    if request.get("format", FORMAT) != FORMAT:
        raise ValueError("Unsupported study format.")
    physics = _check(
        request["problem"],
        {
            "family",
            "preset",
            "profile",
            "boundary",
            "bounds",
            "parameters",
            "end",
            "seed",
        },
    )
    p = Problem(**physics)
    cases, samples = _realizations(request, p)
    available = methods_for(p.family)
    if "methods" in request:
        chosen = request["methods"]
        if "method" in request:
            raise ValueError("Use either method or methods in one study.")
        if (
            not isinstance(chosen, list)
            or not 2 <= len(chosen) <= len(METHODS)
            or any(not isinstance(method, str) for method in chosen)
            or len(set(chosen)) != len(chosen)
        ):
            raise ValueError("Select two to four distinct comparison methods.")
        methods = tuple(chosen)
    else:
        methods = (request.get("method", available[0]),)
        if not isinstance(methods[0], str) or "@" in methods[0]:
            raise ValueError("Invalid method.")
    resolved = {}
    for key in methods:
        base = participant_method(key)
        if key != base and (
            request.get("workspace") != "benchmarks" or base not in methods
        ):
            raise ValueError(
                "Add variants alongside their primary participant in Benchmarks."
            )
        resolved[key] = (
            base
            if base in GATES
            else canonical_method(p.family, series_method(base)[0])
        )
    more = {k for k, base in resolved.items() if base == "neural" and k != "neural"}
    versions = {
        k: identity(pin) for k, pin in _check(request.get("versions", {}), more).items()
    }
    if more and request.get("sweep"):
        raise ValueError("Compare fixed model versions on a single set of physics.")
    workspace = _workspace(request, resolved, p)
    benchmark = None
    if workspace == "benchmarks" and (
        "benchmark" in request
        or "workspace" in request
        or "seeds" in request
        or "samples" in request
    ):
        benchmark = Protocol.from_dict(p, request.get("benchmark", {}))
        for case in cases:
            benchmark.check(case)
    m = _mesh(
        p,
        _check(
            request.get("mesh", {}), {"points", "cells", "kind", "resolution", "seed"}
        ),
    )
    m.facets(p.periodic)
    n = count(request.get("frames", 11 if p.end else 1), "frames", 2 if p.end else 1)
    if n > 201 or (not p.end and n != 1):
        raise ValueError("Use one steady frame or 2 to 201 transient frames.")
    strategies = {k for k, v in resolved.items() if v in GATES}
    raw = _check(request.get("routes", {}), strategies)
    if raw.keys() != strategies:
        raise ValueError("Choose components and a limit for each routing strategy.")
    routes = {
        key: Route.from_dict(resolved[key], raw[key]).bind(p, m, n)
        for key in methods
        if key in raw
    }
    if request.get("sweep") and any(route.operator for route in routes.values()):
        raise ValueError(
            "Use matching models for each parameter set instead of pinning one operator."
        )
    if benchmark and benchmark.reference == "cg":
        scheme_options(p, m, "cg", {"degree": 1}, n)
    dt = request.get("dt")
    if dt is not None:
        if not p.end or all(v == "neural" for v in resolved.values()):
            raise ValueError("No time step is used by this method.")
        dt = positive(dt, "time step")
    ids = None
    if "noem" in methods:
        ids = _elements(m, request.get("elements"))
    elif request.get("elements") is not None:
        raise ValueError("Only NOEM supports a cell selection.")
    selected = {method for method in methods if resolved[method] in FEM_METHODS}
    controls = _check(request.get("fem", {}), selected)
    degrees = _degree_sequence(request, resolved)
    fem = {}
    for method in methods:
        if method not in selected:
            continue
        options = controls.get(method, {})
        # Prior workbench files stored central/SUPG transport with a fixed
        # implicit midpoint rule. New canonical files carry the rule explicitly.
        if (
            p.family == "advection"
            and method in ("central", "supg")
            and request.get("format") == FORMAT
            and isinstance(options, dict)
            and "degree" in options
            and "integrator" not in options
        ):
            options = {**options, "integrator": "midpoint"}
        if degrees:
            if (
                not isinstance(options, dict)
                or count(options.get("degree", degrees[0]), "degree", 0) != degrees[0]
            ):
                raise ValueError("Start each method at the first degree of the study.")
            options = {**options, "degree": degrees[0]}
        fem[method] = scheme_options(p, m, method, options, n)
    identities = [(resolved[key], fem[key]["degree"]) for key in fem]
    if len(set(identities)) < len(identities):
        raise ValueError(
            "Comparison runs need distinct formulations or polynomial degrees."
        )
    # Each selected discretization must fit the interactive limits.
    for method in methods:
        base = routes[method].scheme.method if method in routes else resolved[method]
        size = m.cells.size if base == "dg" else len(m.points)
        if method == "noem" and ids is not None:
            size += 2 * len(ids)
        if (
            size > (5000 if m.dimension == 3 else 40000)
            or size * n * len(p.equation.fields) > 2_000_000
        ):
            raise StudyLimit(
                f"Reduce resolution or saved frames for the interactive viewer ({method.upper()})."
            )
    if ids is not None and len(m.cells) + 2 * m.dimension * len(ids) > 80000:
        raise StudyLimit("Reduce the NOEM region or mesh size.")
    sample = samples[0] if samples else request.get("sample")
    if sample is not None:
        count(sample, "sample", 0)
        if p.preset is None:
            raise ValueError("Choose a local PDEBench file first.")
        if request.get("sweep") and request["sweep"]["parameter"] in INPUT_PARAMETERS:
            raise ValueError(
                "Choose a PDE coefficient to sweep with a fixed HDF5 input."
            )
    project = request.get("project_input", False)
    if not isinstance(project, bool) or project and (sample is None or not p.end):
        raise ValueError("Use projection only with transient HDF5 inputs.")
    adapt = None
    if "adapt" in request:
        if p.model != "poisson" or any(requires_grid(k) for k in resolved.values()):
            raise ValueError("Adaptive refinement requires simplex Poisson methods.")
        refinement = _check(request["adapt"], {"levels", "fraction"})
        levels = count(refinement.get("levels", 1), "refinement levels")
        fraction = positive(refinement.get("fraction", 0.5), "marking fraction")
        if levels > 3 or fraction > 1:
            raise ValueError(
                "Choose one to three refinement levels and a fraction in (0, 1]."
            )
        adapt = (levels, fraction)
    operator = identity(request["operator"]) if "operator" in request else None
    if operator is not None and (
        "neural" not in methods or request.get("sweep") is not None
    ):
        raise ValueError(
            "A selected operator requires neural prediction on one fixed problem."
        )
    study = Study(
        cases,
        m,
        methods,
        n,
        dt,
        ids,
        sample,
        project,
        fem,
        adapt,
        operator=operator,
        workspace=workspace,
        routes=routes,
        benchmark=benchmark,
        samples=samples,
        versions=versions,
    )
    if "convergence" not in request:
        return study
    if not has_reference(p):
        raise ValueError(
            "Choose a Basics model and profile with an analytic solution for a convergence study."
        )
    mesh = request.get("mesh", {})
    if degrees:
        if adapt or request.get("sweep") is not None:
            raise ValueError("Use one fixed mesh and fixed physics for a degree study.")
        # Validate every order before starting the first solve. Reuse even
        # an imported mesh verbatim throughout the study.
        for degree in degrees[1:]:
            for name in methods:
                scheme_options(p, m, name, {**fem[name], "degree": degree}, n)
        return replace(study, cases=(p,) * len(degrees), degrees=degrees)
    if "points" in mesh or adapt or request.get("sweep") is not None:
        raise ValueError(
            "Use a generated mesh with fixed physics and no adaptive refinement for convergence."
        )
    levels = count(request["convergence"], "number of mesh levels", 2)
    if levels > 4:
        raise ValueError("Choose two to four mesh levels.")
    meshes = [m]
    intervals = mesh.get("resolution", p.resolution)
    counts = intervals if isinstance(intervals, list) else [intervals] * m.dimension
    for level in range(1, levels):
        counts = [2 * v for v in counts]
        try:
            refined = _mesh(p, {**mesh, "resolution": counts})
            refined.facets(p.periodic)
            for name in methods:
                scheme_options(p, refined, name, fem[name], n)
        except ValueError as exc:
            raise StudyLimit(
                f"Mesh level {level + 1} exceeds the study limits. Reduce the initial grid, degree or number of levels."
            ) from exc
        meshes.append(refined)
    return replace(study, cases=(p,) * levels, levels=tuple(meshes))


def model_bindings(
    study: Study, models: Path, *, preview: bool = False
) -> tuple[Record, list[str]]:
    """Resolve input-compatible versions once and identify identical configurations."""
    found: Record = {}
    cache: dict[tuple[str, str | None], Record | None] = {}
    unique: set[bytes] = set()
    duplicates = []
    for key, pin in study.pins.items():
        versions = []
        for case in study.cases:
            lookup = signature(case), pin
            if lookup not in cache:
                try:
                    model = local_model(models, case, pin)
                except ValueError:
                    if not preview or pin is None:
                        raise
                    # Keep the setup editable when pinned weights are absent or stale.
                    # Starting a job always uses strict validation.
                    model = None
                cache[lookup] = (
                    None
                    if model is None
                    else {"samples": model.samples, "fingerprint": model.fingerprint}
                )
            versions.append(cache[lookup])
        found[key] = versions
        if all(versions):
            settings = study.routes[key].to_dict() if key in study.routes else {}
            settings.pop("operator", None)
            config = encode([participant_method(key), settings, versions])
            if config in unique:
                duplicates.append(key)
            unique.add(config)
    return found, duplicates


def prepare_mesh(study: Study) -> Study:
    """Choose one deterministic pilot mesh per study, including parameter sweeps."""
    if study.adapt is None or study.refinements:
        return study
    p = study.cases[0]
    levels, fraction = study.adapt

    limit = 2000 if study.mesh.dimension == 3 else 12000
    try:
        m, history = poisson_mesh(
            p, study.mesh, levels, fraction=fraction, max_cells=limit
        )
    except ValueError as exc:
        raise StudyLimit(
            f"Refinement failed. {exc} The adaptive preview allows {limit} cells."
        ) from exc
    for method in study.methods:
        scheme_options(p, m, method, study.fem[method], 1)
    return replace(study, mesh=m, refinements=history)


def canonical(request: Record, study: Study) -> Record:
    """Apply the same defaults when opening setups across the CLI and web workbench."""
    p = Problem(**request["problem"])
    mesh = request.get("mesh", {})
    if "points" not in mesh:
        mesh = {"kind": study.mesh.kind, "resolution": p.resolution, "seed": 0, **mesh}
    return {
        **request,
        "format": FORMAT,
        "problem": p.to_dict(),
        "mesh": mesh,
        **(
            {"method": study.methods[0]}
            if len(study.methods) == 1
            else {"methods": list(study.methods)}
        ),
        "frames": study.frames,
        **({"fem": study.fem} if study.fem else {}),
        **(
            {"routes": {k: v.to_dict() for k, v in study.routes.items()}}
            if study.routes
            else {}
        ),
        **({"benchmark": study.benchmark.to_dict()} if study.benchmark else {}),
        **(
            {"adapt": {"levels": study.adapt[0], "fraction": study.adapt[1]}}
            if study.adapt
            else {}
        ),
    }


def paired_study(request: Record, *, preset: str | None = None) -> Record:
    """Apply the same finite elements to a related Basics or PDEBench problem.

    Transfer the generated base grid, finite element choices, saved frame count
    and optional step cap. The target supplies all physics and input data.
    Degree studies transfer their highest degree. Sampling, sweeps and
    refinement plans stay with the source.
    """
    source = configure(request)
    target = PAIRED.get(source.cases[0].family)
    if target is None:
        raise ValueError("This equation has no paired model in the other library.")
    if len(source.methods) != len(source.fem):
        raise ValueError(
            "Select only finite element methods to copy between libraries."
        )
    if "points" in request.get("mesh", {}):
        raise ValueError("Choose a generated grid before switching between models.")
    problem = Problem(target, preset=preset)
    setup = canonical(request, source)
    result: Record = {
        key: deepcopy(setup[key])
        for key in ("method", "methods", "mesh", "fem", "frames", "dt")
        if key in setup
    }
    if source.degrees:
        result["fem"] = source.at_level(-1).fem
    result["problem"] = problem.to_dict()
    return canonical(result, configure(result))
