"""Same-origin operator routes. No raw filesystem paths enter the protocol."""

import re
from collections.abc import Callable
from dataclasses import replace
from tempfile import TemporaryFile
from typing import BinaryIO

from .._codec import encode, mapping
from ..inputs import initial_fields
from ..lab import Grid, preview, reuse_checkpoint
from ..lab.data import Record
from ..lab.exports import bundle, field, results_csv
from ..lab.jobs import OperatorJobs, probe
from ..lab.storage import ACTIVE, folder, resolve
from ..neural.library import load_checked, version_path
from ..problems import Problem
from ..studies.jobs import Busy, Jobs
from .display import field_csv, field_data

PREFIX = "/api/operators"
RUN = PREFIX + r"/runs/([a-f0-9]{32})"
CONTROL = RUN + r"/(pause|cancel|resume|cleanup)"
MODEL = PREFIX + r"/models/([a-f0-9]{64})\.(json|npz)"
POINT = RUN + r"/(best|latest)\.npz"
FIELD = RUN + r"/fields/([0-9]{1,3})\.(json|npz|csv)"
POST = (
    PREFIX + "/preview",
    PREFIX + "/runs",
    PREFIX + "/device",
    PREFIX + "/template",
    PREFIX + "/reuse",
)
type Respond = Callable[[int, bytes | BinaryIO, str, str | None], None]


def get(lab: OperatorJobs, path: str, send: Respond) -> None:
    def json(value: object) -> None:
        send(200, encode(value), "application/json", None)

    if path == PREFIX:
        json(lab.catalog())
    elif path == PREFIX + "/runs":
        json(lab.history())
    elif match := re.fullmatch(RUN, path):
        json(lab.status(match[1]))
    elif match := re.fullmatch(RUN + r"/results\.zip", path):
        with TemporaryFile() as out:
            with lab.lock:
                bundle(lab.models, match[1], out)
            send(200, out, "application/zip", f"operator-{match[1][:8]}.zip")
    elif match := re.fullmatch(RUN + r"/metrics\.csv", path):
        state = lab.status(match[1])
        if state["operation"] != "train" and state["status"] != "success":
            raise KeyError(match[1])
        send(200, results_csv(state), "text/csv", f"metrics-{match[1][:8]}.csv")
    elif match := re.fullmatch(FIELD, path):
        key, index, kind = match.groups()
        with lab.lock:
            sol, truth, data = field(lab.models, key, int(index))
        if kind == "json":
            json(
                {
                    **field_data(sol, reference=False),
                    "truth": truth.tolist() if truth is not None else None,
                }
            )
        elif kind == "csv":
            send(200, field_csv(sol), "text/csv", f"prediction-{index}.csv")
        else:
            send(200, data, "application/octet-stream", f"prediction-{index}.npz")
    elif match := re.fullmatch(POINT, path):
        key, point = match.groups()
        with lab.lock:
            if lab.status(key)["status"] in ACTIVE:
                raise Busy("Wait for a complete checkpoint.")
            _, parent = resolve(lab.models, {"trial": key, "checkpoint": point})
            data = (
                folder(lab.models, key) / f"weights-{parent['epoch']}.npz"
            ).read_bytes()
        send(200, data, "application/octet-stream", f"{point}-{key[:8]}.npz")
    elif match := re.fullmatch(MODEL, path):
        fp, kind = match.groups()
        model = version_path(lab.models, fp)
        load_checked(model, fp)
        if kind == "json":
            card = model.with_name("model.json")
            if card.is_symlink():
                raise KeyError(fp)
            send(200, card.read_bytes(), "application/json", f"operator-{fp[:8]}.json")
        else:
            send(
                200,
                model.read_bytes(),
                "application/octet-stream",
                f"operator-{fp[:8]}.npz",
            )
    else:
        raise KeyError(path)


def post(
    lab: OperatorJobs, studies: Jobs, path: str, request: Record
) -> tuple[int, Record]:
    if path == PREFIX + "/preview":
        return 200, preview(request, models=lab.models, directory=lab.directory)
    if path == PREFIX + "/template":
        if request.get("operation") != "infer" or request.get("query") != {
            "kind": "problem"
        }:
            raise ValueError("Choose a model for an equation input template.")
        plan = preview(request, models=lab.models, directory=lab.directory)["request"]
        p = replace(Problem(**plan["problem"]), seed=plan["data"]["seed"])
        mesh = Grid(**plan["data"]["grid"]).build(p)
        values = initial_fields(p, mesh)
        return 200, {
            "inputs": {
                k: a.tolist()
                for k in ("state", "force", "permeability")
                if (a := getattr(values, k)) is not None
            },
            "mesh": {
                "points": mesh.points.tolist(),
                "cells": mesh.cells.tolist(),
                "fingerprint": mesh.fingerprint,
                "grid": plan["data"]["grid"],
                "fields": list(p.equation.fields[: values.state.shape[1]])
                if values.state is not None
                else ["permeability"],
            },
        }
    if path == PREFIX + "/device":
        mapping(request)
        return 200, probe()
    with studies.lock:
        if path == PREFIX + "/reuse":
            with lab.lock:
                if studies.active or lab.active:
                    raise Busy("Wait for the local worker before keeping weights.")
                mapping(request, "target")
                return 200, reuse_checkpoint(request["target"], models=lab.models)
        if path == PREFIX + "/runs":
            if studies.active:
                raise Busy("The solver is running another job.")
            return 202, lab.start(request)
        if match := re.fullmatch(CONTROL, path):
            key, action = match.groups()
            if action == "resume" and studies.active:
                raise Busy("The solver is running another job.")
            return 200, lab.control(key, action, request)
    raise KeyError(path)
