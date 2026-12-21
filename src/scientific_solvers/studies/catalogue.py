"""Browser metadata built from the same model and method registries as Python."""

from pathlib import Path
from types import MappingProxyType
from typing import Any

from ..basics import references
from ..catalog import (
    ALL_EQUATIONS,
    BASIC_EQUATIONS,
    EQUATIONS,
    GATES,
    MESHES,
    METHODS,
    PRESETS,
    UPSTREAM,
    model_id,
)
from ..discretizations import (
    FEM_METHODS,
    degree_minimum,
    formulations_for,
    is_transport,
    method_groups,
    methods_for,
    primary_family,
    requires_grid,
    settings,
    uses_balance_law,
)
from ..problems import Problem
from ..schemes import max_degree as max_degree

type Record = dict[str, Any]
FORMAT = "scientific-solvers/study/1"

# Each pair has the same spatial dimension and finite element formulations.
# Physics and data provenance remain independent between the two libraries.
_APPLICATIONS = {
    "advection_1d": "advection",
    "burgers_1d": "burgers",
    "poisson_2d": "darcy",
}
PAIRED = MappingProxyType({**_APPLICATIONS, **{v: k for k, v in _APPLICATIONS.items()}})

# A file supplies the initial state, coefficient and force. Varying their
# generator settings would repeat the same calculation under a new label.
INPUT_PARAMETERS = frozenset(
    {
        "phase",
        "amplitude",
        "radius",
        "inner",
        "outer",
        "ratio",
        "mach",
        "low",
        "high",
        "force",
        "speed",
        "concentration",
    }
)


def preset_file(directory: Path | None, name: str) -> Path | None:
    if directory is not None and name in PRESETS:
        for candidate in (name, PRESETS[name].relative_path):
            target = directory
            for part in Path(candidate).parts:
                target = target / part
                if target.is_symlink():
                    break
            else:
                if target.is_file():
                    return target
    return None


def workspace_methods(family: str) -> dict[str, tuple[str, ...]]:
    """Selectable groups in each workspace, before mesh and model checks."""
    methods = methods_for(family)
    classical = tuple(key for key in methods if key in FEM_METHODS)
    operators = ("neural",) if "neural" in methods else ()
    gates = GATES if operators and classical else ()
    regional = ("noem",) if "noem" in methods else ()
    return {
        "schemes": classical,
        "operators": operators,
        "orchestrators": (*gates, *regional),
        "benchmarks": (*methods, *gates),
    }


def _equation(k: str) -> Record:
    q = ALL_EQUATIONS[k]
    return {
        "id": k,
        "name": q.name,
        "expression": q.expression,
        "description": q.description,
        "dimension": q.dimension,
        "fields": q.fields,
        "profiles": q.profiles,
        "boundaries": q.boundaries,
        "defaults": Problem(k).to_dict(),
        "resolution": Problem(k).resolution,
        "input_parameters": sorted(INPUT_PARAMETERS.intersection(dict(q.defaults))),
        "methods": methods_for(k),
        "workspaces": workspace_methods(k),
        "groups": method_groups(k),
        "collection": "basics" if k in BASIC_EQUATIONS else "pdebench",
        "model": model_id(k),
        "paired": PAIRED.get(k),
        "balance_law": uses_balance_law(k),
        "transport": is_transport(k),
        "references": references(k),
        "fem": {
            m: {
                "family": primary_family(k, m),
                "min": degree_minimum(k, m),
                "max": max_degree(k, m),
                "defaults": settings(k, m),
            }
            for m in formulations_for(k)
            if m in FEM_METHODS
        },
    }


def catalog(directory: Path | None) -> Record:
    return {
        "format": FORMAT,
        "revision": UPSTREAM,
        "methods": list(METHODS),
        "meshes": list(MESHES),
        "equations": [_equation(k) for k in EQUATIONS],
        "basics": [_equation(k) for k in BASIC_EQUATIONS],
        "fem_methods": {
            k: {
                "name": v.name,
                "description": v.description,
                "requires_grid": requires_grid(k),
            }
            for k, v in FEM_METHODS.items()
        },
        "presets": [
            {
                "name": v.filename,
                "family": v.family,
                "profile": v.profile,
                "boundary": v.boundary,
                "parameters": dict(v.parameters),
                "end": v.end,
                "interval": v.interval,
                "split": v.split,
                "path": v.relative_path,
                "resolution": Problem.from_filename(v.filename).resolution,
                "available": preset_file(directory, v.filename) is not None,
            }
            for v in PRESETS.values()
        ],
    }
