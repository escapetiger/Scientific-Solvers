"""Browser previews for validated studies, including mesh data and step estimates."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from ..basics import profile, velocity
from ..benchmarks import case_kind
from ..catalog import BASIC_EQUATIONS, participant_method
from ..discretizations import series_method, uses_balance_law
from ..fem import conservation_steps, evolution_steps, transport_steps
from ..finite_elements import scalar_initial
from ..inputs import Inputs, prolong
from ..neural.field import signature
from ..numerical.condensation import element_mesh
from ..numerical.evolve import initial_steps
from ..numerical.space import Space
from ..studies import (
    DEFAULT_MODELS,
    FORMAT,
    Record,
    Study,
    StudyLimit,
    canonical,
    catalog,
    configure,
    decode,
    local_model,
    model_path,
    prepare_mesh,
)
from ..studies.specification import model_bindings
from .display import mesh_fields

# Earlier applications imported these study utilities through this module.
__all__ = [
    "DEFAULT_MODELS",
    "FORMAT",
    "Record",
    "Study",
    "StudyLimit",
    "canonical",
    "catalog",
    "configure",
    "decode",
    "local_model",
    "model_path",
    "prepare_mesh",
    "mesh_fields",
    "preview",
]


def _steps(study: Study, data: Inputs, method: str) -> int | None:
    p = study.cases[0]
    if participant_method(method) == "neural" or not p.end:
        return None
    if method in study.routes:
        scheme = study.routes[method].scheme
        return _steps(
            replace(study, fem={scheme.method: dict(scheme.options)}),
            data,
            scheme.method,
        )
    m = study.mesh
    opts = study.fem.get(method, {})
    if method in study.fem and not uses_balance_law(p.family, opts):
        if p.model == "burgers":
            degree = int(opts["degree"])
            initial = scalar_initial(p, m, series_method(method)[0], degree, data)
            speed = float(np.max(np.abs(initial.coefficients)))
            return conservation_steps(m, speed, degree, p.end, study.frames, study.dt)
        if p.model in ("heat", "wave"):
            return evolution_steps(
                m,
                int(study.fem[method]["degree"]),
                p.end,
                study.frames,
                study.dt,
                speed=p.parameters.get("speed"),
            )
        return transport_steps(
            m,
            velocity(p),
            int(study.fem[method]["degree"]),
            p.end,
            study.frames,
            study.dt,
            integrator=str(study.fem[method]["integrator"]),
        )
    if method == "noem" and study.elements is not None:
        data = prolong(data, m, study.elements)
        m = element_mesh(m, study.elements)
        if p.family == "advection":
            return transport_steps(
                m, velocity(p), 1, p.end, study.frames, study.dt, integrator="taylor"
            )
    base = series_method(method)[0]
    space = Space(
        m,
        p.periodic,
        dg=base == "dg",
        degree=int(study.fem.get(method, {}).get("degree", 1)),
    )
    return initial_steps(p, space, data, frames=study.frames, dt=study.dt)


def preview(study: Study, models: Path, directory: Path | None) -> Record:
    study = prepare_mesh(study)
    p = study.cases[0]
    m = study.mesh
    data = study.inputs(p, directory)
    names = p.equation.fields
    if p.family in BASIC_EQUATIONS:
        names = (
            ("source",)
            if len(names) == 1
            else tuple("f" + axis for axis in "xyz"[: m.dimension])
        )
        if p.end:
            names = ("u",)
        field = profile(p, m.points).reshape(len(m.points), -1)
    elif data.permeability is not None:
        names = ("permeability",)
        field = data.permeability[:, None]
    else:
        assert data.state is not None
        field = data.state
        names = names[: field.shape[1]]
        if data.force is not None:
            field = np.column_stack((field, data.force))
            names = (*names, "fx", "fy")
    versions, duplicates = model_bindings(study, models, preview=True)
    counts = [item["samples"] if item else 0 for item in versions.get("neural", [])]
    finest = study.at_level(-1)
    estimates = {method: _steps(finest, data, method) for method in study.methods}
    return {
        "mesh": mesh_fields(m),
        **({"degrees": study.degrees} if study.degrees else {}),
        **(
            {
                "levels": [
                    {"cells": len(grid.cells), "h": grid.diameter}
                    for grid in study.levels
                ]
            }
            if study.levels
            else {}
        ),
        **({"refinements": study.refinements} if study.refinements else {}),
        "fields": names,
        "values": field.tolist(),
        "sampling": "cell" if data.permeability is not None else "node",
        "workspace": study.workspace,
        "kind": case_kind(p, study.sample),
        "operators": versions,
        "duplicates": duplicates,
        "physics": signature(p),
        "models": [n > 0 for n in counts],
        "training_samples": counts,
        "estimated_steps": estimates[study.methods[0]]
        if len(study.methods) == 1
        else None,
        "steps_by_method": estimates,
        "total_runs": len(study.methods) * len(study.cases),
        "cases": len(study.cases),
        "time": p.end,
        "frames": study.frames,
        "elements": 0 if study.elements is None else len(study.elements),
    }
