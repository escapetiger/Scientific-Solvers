"""Serialized local jobs, cooperative status and process-level cancellation."""

import csv
import os
from collections.abc import Callable
from datetime import datetime, timezone
from io import StringIO
from multiprocessing import get_context
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory
from threading import RLock, Thread
from time import perf_counter
from typing import BinaryIO
from zipfile import ZipFile

from .._codec import encode
from ..catalog import BASIC_EQUATIONS
from ..comparison import (
    MatchedFields,
    compare_file,
    measure_observation,
    observed_order,
    read_observation,
    result_series,
)
from ..discretizations import series_method
from ..solution import Solution
from .scores import evaluation, scores_csv, totals
from .specification import (
    DEFAULT_MODELS,
    Record,
    Study,
    canonical,
    configure,
    model_bindings,
)
from .worker import execute, failure_message, run_cases


def _orders(results: list[Record], entry: Record) -> Record:
    """Compare only adjacent mesh levels of the same solver and component."""
    previous = next(
        (
            r
            for r in results
            if r["case"] + 1 == entry["case"] and r["method"] == entry["method"]
        ),
        None,
    )
    if not previous or not previous.get("analytic"):
        return {}
    if previous["diagnostics"]["degree"] != entry["diagnostics"]["degree"]:
        # A fixed-grid degree study has no empirical order in h.
        return {}
    return {
        name: observed_order(
            previous["h"],
            entry["h"],
            previous["analytic"][name]["l2"],
            data["l2"],
            scale=data["reference_l2"],
        )
        for name, data in entry.get("analytic", {}).items()
    }


def _convergence_csv(results: list[Record]) -> str:
    buffer = StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "level",
            "method",
            "degree",
            "field",
            "h",
            "cells",
            "dofs",
            "steps",
            "max_dt",
            "l2_error",
            "reference_l2",
            "relative_l2",
            "observed_order",
            "seconds",
        ]
    )
    for row in results:
        stats = row["diagnostics"]
        for field, error in row.get("analytic", {}).items():
            writer.writerow(
                [
                    row["case"] + 1,
                    row["method"],
                    stats["degree"],
                    field,
                    row["h"],
                    stats["cells"],
                    stats["spatial_dofs"],
                    stats["steps"],
                    stats.get("max_dt"),
                    error["l2"],
                    error["reference_l2"],
                    error["relative_l2"],
                    row["orders"].get(field),
                    row["seconds"],
                ]
            )
    return buffer.getvalue()


def _validated(request: Record, operation: str, models: Path) -> tuple[Record, Study]:
    if operation not in ("solve", "train", "compare"):
        raise ValueError("Invalid run operation.")
    study = configure(request)
    # Reopening a saved run or its ZIP must preserve the actual
    # defaults even when the caller supplied a minimal specification.
    request = canonical(request, study)
    if operation != "solve" and (
        study.benchmark or "workspace" in request or study.routes
    ):
        raise ValueError(
            "Use a simulation for this workspace. Train field operators in Operators."
        )
    if operation == "train" and study.operator:
        raise ValueError("Use Operators to fine-tune a selected model.")
    if operation == "train" and "neural" not in study.methods:
        raise ValueError("Training requires the neural operator method.")
    if operation == "compare" and len(study.methods) > 1:
        raise ValueError(
            "Run selected methods together via jobs. A separate CG control requires a single method."
        )
    if operation == "compare" and study.cases[0].family in BASIC_EQUATIONS:
        raise ValueError(
            "Choose Compare methods to run several algorithms on a Basics model."
        )
    if operation == "compare" and study.methods == ("cg",):
        raise ValueError("Choose another method to compare to CG.")
    bindings, duplicates = model_bindings(study, models)
    if operation != "train" and any(not all(v) for v in bindings.values()):
        raise ValueError("Train a matching operator for each parameter set first.")
    if duplicates:
        raise ValueError(
            "Choose distinct model versions or routing settings for repeated participants."
        )
    if bindings and "workspace" in request and not request.get("sweep"):
        # The result archive must replay the versions that passed preflight.
        # A user draft may still request the default by leaving the pin empty.
        versions = dict(study.versions)
        for name, rows in bindings.items():
            fp = rows[0]["fingerprint"]
            if name == "neural":
                request["operator"] = fp
            elif name in study.routes:
                request["routes"][name]["operator"] = fp
            else:
                versions[name] = fp
        if versions:
            request["versions"] = versions
        study = configure(request)
    return request, study


def _record(key: str, request: Record, study: Study, operation: str) -> Record:
    return {
        "id": key,
        "status": "running",
        "operation": operation,
        **(
            {"workspace": study.workspace}
            if "workspace" in request or study.benchmark or study.routes
            else {}
        ),
        **evaluation(study, request),
        "phase": "Starting",
        "fraction": 0.0,
        "steps": 0,
        "case": 0,
        "total": len(study.cases),
        "total_runs": len(study.cases)
        * (1 if operation == "train" else len(study.methods)),
        "methods": list(study.methods),
        "method_progress": {},
        "failures": [],
        "results": [],
        "models": [],
        "created": datetime.now(timezone.utc).isoformat(),
        "validation": "unverified",
        "request": request,
        "start": perf_counter(),
    }


def _apply(record: Record, event: Record) -> None:
    if "completed" in event:
        if "h" in event:
            event["orders"] = _orders(record["results"], event)
        record["results"].append(event)
        record["results"].sort(key=lambda result: result["completed"])
    elif "failure" in event:
        record["failures"].append(event["failure"])
    elif "baseline" in event:
        case = event.pop("baseline")
        record["baselines"] = {**record["baselines"], str(case): event}
    elif "scored" in event:
        index = event.pop("scored")
        for i, row in enumerate(record["results"]):
            if row["completed"] == index:
                record["results"][i] = {**row, **event}
                break
    elif "control" in event:
        index = event.pop("control")
        previous = record["results"][index]
        record["results"][index] = {**previous, **event}
    elif "trained" in event:
        record["models"].append(event)
    else:
        record.update(event)


def _finish(record: Record, final: Record) -> None:
    record.update(final)
    record["phase"] = {
        "success": "Complete",
        "failed": "Failed",
        "cancelled": "Cancelled",
    }[final["status"]]
    if record["status"] == "success":
        record["fraction"] = 1.0
    record["seconds"] = perf_counter() - record["start"]
    if "benchmark" in record:
        record["totals"] = totals(record)


def _bundle(state: Record, folder: Path, stream: BinaryIO) -> None:
    count = len(state["results"])
    if not count:
        raise IndexError("No completed results.")
    with ZipFile(stream, "w") as archive:
        if "benchmark" in state:
            archive.writestr("scores.csv", scores_csv(state))
        if state["request"].get("convergence"):
            archive.writestr("convergence.csv", _convergence_csv(state["results"]))
        archive.writestr("setup.json", encode(state["request"]))
        archive.writestr(
            "summary.json", encode({k: v for k, v in state.items() if k != "request"})
        )
        for entry in state["results"]:
            i = entry["completed"]
            name = f"case-{i + 1:02d}.npz"
            if len(state["methods"]) > 1:
                name = f"case-{entry['case'] + 1:02d}-{entry['method']}.npz"
            archive.write(folder / f"{i}.npz", name)


def run_study(
    request: Record,
    output: Path,
    *,
    models: Path = DEFAULT_MODELS,
    directory: Path | None = None,
    progress: Callable[[str, float, int], None] | None = None,
) -> Record:
    """Run a local study with the same cases, limits and ZIP as the workbench.

    Runs synchronously, including in interactive Python. When a method
    fails, completed runs are still exported. Inspect the returned status
    and failures. No output is created if every solve failed.
    """
    if output.exists() or output.is_symlink():
        raise ValueError("Output already exists. Choose a new ZIP path.")
    if not output.parent.is_dir():
        raise ValueError("Choose an existing output directory.")
    request, study = _validated(request, "solve", models)
    state = _record(token_hex(16), request, study, "solve")

    def emit(event: Record) -> None:
        if "status" in event:
            _finish(state, event)
            if progress is not None:
                progress(state["phase"], state["fraction"], state["steps"])
        else:
            _apply(state, event)
            if progress is not None and "fraction" in event:
                progress(state["phase"], state["fraction"], state["steps"])

    with TemporaryDirectory(prefix="study-") as work:
        folder = Path(work)
        try:
            run_cases(study, "solve", folder, models, directory, emit)
        except (ValueError, ArithmeticError, RuntimeError, OSError, ImportError) as exc:
            _finish(state, {"status": "failed", "error": failure_message(exc)})
        state.pop("start")
        state.update(method=request.get("method"), family=request["problem"]["family"])
        if state["results"]:
            # Construct the whole archive before publishing it. Linking on
            # the destination filesystem also rejects a concurrent writer.
            with TemporaryDirectory(prefix=".results-", dir=output.parent) as temp:
                staged = Path(temp) / "study.zip"
                with staged.open("xb") as stream:
                    _bundle(state, folder, stream)
                os.link(staged, output)
    return state


class Busy(RuntimeError):
    """The single local compute slot is in use."""


class Jobs:
    def __init__(self, models: Path, directory: Path | None):
        self.models = models.resolve()
        self.directory = directory
        self.models.parent.mkdir(parents=True, exist_ok=True)
        self.storage = TemporaryDirectory(prefix="fields-", dir=self.models.parent)
        self.lock = RLock()
        self.jobs: dict[str, Record] = {}
        self.active: str | None = None
        self.process: BaseProcess | None = None
        self.reader: Thread | None = None
        self.closed = False
        # Keep at most one case decoded while the user moves through saved frames.
        self._matched: tuple[str, int, MatchedFields] | None = None

    def start(self, request: Record, operation: str) -> Record:
        request, study = _validated(request, operation, self.models)
        with self.lock:
            if self.closed or self.active is not None:
                raise Busy("The local engine is running another job.")
            while len(self.jobs) >= 20:
                old = next(iter(self.jobs))
                self.jobs.pop(old)
                if self._matched is not None and self._matched[0] == old:
                    self._matched = None
                folder = Path(self.storage.name) / old
                for file in folder.iterdir():
                    file.unlink()
                folder.rmdir()
            key = token_hex(16)
            folder = Path(self.storage.name) / key
            folder.mkdir(mode=0o700)
            context = get_context("spawn")
            rx, tx = context.Pipe(duplex=False)
            proc = context.Process(
                target=execute,
                args=(tx, request, operation, folder, self.models, self.directory),
                daemon=True,
            )
            record = _record(key, request, study, operation)
            try:
                proc.start()
            except BaseException:
                rx.close()
                folder.rmdir()
                raise
            finally:
                tx.close()
            self.active = key
            self.jobs[key] = record
            self.process = proc
            self.reader = Thread(
                target=self._monitor, args=(key, rx, proc), daemon=True
            )
            self.reader.start()
            return self.status(key)

    def _monitor(self, key: str, rx: Connection, proc: BaseProcess) -> None:
        final: Record = {
            "status": "failed",
            "error": "The numerical worker exited before completion.",
        }
        try:
            with rx:
                while True:
                    event = rx.recv()
                    if "status" in event:
                        final = event
                        break
                    with self.lock:
                        record = self.jobs[key]
                        _apply(record, event)
        except EOFError, OSError:
            pass
        finally:
            proc.join(timeout=3.0)
            if proc.is_alive():
                proc.kill()
                proc.join()
            with self.lock:
                record = self.jobs[key]
                if record["status"] == "stopping":
                    final = {"status": "cancelled"}
                elif proc.exitcode != 0 and final["status"] == "success":
                    final = {
                        "status": "failed",
                        "error": "The worker could not finish cleanly.",
                    }
                _finish(record, final)
                self.active = self.process = None
                proc.close()

    def status(
        self, key: str, *, cancel: bool = False, include: bool = False
    ) -> Record:
        with self.lock:
            record = self.jobs[key]
            if cancel and key == self.active and self.process is not None:
                record["status"] = "stopping"
                record["phase"] = "Stopping"
                if self.process.is_alive():
                    self.process.terminate()
            result = {k: v for k, v in record.items() if k not in ("start", "request")}
            result.update(
                seconds=record.get("seconds", perf_counter() - record["start"]),
                results=list(record["results"]),
                models=list(record["models"]),
                failures=list(record["failures"]),
                method=record["request"].get("method"),
                family=record["request"]["problem"]["family"],
            )
            if include:
                result["request"] = record["request"]
            return result

    def history(self) -> list[Record]:
        with self.lock:
            return [self.status(key) for key in reversed(self.jobs)]

    @staticmethod
    def _entry(record: Record, index: int) -> Record:
        for entry in record["results"]:
            if entry["completed"] == index:
                return dict(entry)
        raise IndexError("Result unavailable.")

    def result(self, key: str, index: int) -> tuple[Solution, bytes]:
        with self.lock:
            record = self.jobs[key]
            self._entry(record, index)
            file = Path(self.storage.name) / key / f"{index}.npz"
            return Solution.load(file), file.read_bytes()

    def comparison(self, key: str, case: int) -> MatchedFields:
        """Only completed siblings of one case may share a comparison chart."""
        with self.lock:
            record = self.jobs[key]
            if record["status"] in ("running", "stopping"):
                raise Busy("Finish the run before comparing results.")
            if self._matched is not None and self._matched[:2] == (key, case):
                return self._matched[2]
            entries = [r for r in record["results"] if r["case"] == case]
            if len(entries) < 2:
                raise IndexError("Two completed methods are required.")
            folder = Path(self.storage.name) / key
            solutions = [
                Solution.load(folder / f"{r['completed']}.npz") for r in entries
            ]
            if any(
                result_series(sol) != series_method(r["method"])[0]
                for sol, r in zip(solutions, entries, strict=True)
            ):
                raise ValueError("A result no longer matches its method.")
            selection = (
                record["request"].get("elements")
                if any(sol.method == "noem" for sol in solutions)
                else None
            )
            matched = MatchedFields(
                solutions, elements=selection, names=[r["method"] for r in entries]
            )
            self._matched = (key, case, matched)
            return matched

    def observe(self, key: str, index: int, frame: int) -> Record:
        """Explicit offline read. No job status, prediction or weights can change."""
        record = self.status(key, include=True)
        if record["status"] in ("running", "stopping"):
            raise Busy("Finish the run before reading observations.")
        result, _ = self.result(key, index)
        expected = self._entry(record, index)["observation_input"]
        study = configure(record["request"]).at_level(
            self._entry(record, index)["case"]
        )
        if not expected or study.sample is None:
            raise ValueError("Use a local file with its published physical conditions.")
        p = result.problem
        if result.diagnostics.get("input_sha256") != expected:
            raise ValueError("The saved input identity has changed.")
        return compare_file(
            result, study.source(p, self.directory), sample=study.sample, frame=frame
        )

    def observe_case(self, key: str, case: int, frame: int) -> Record:
        """Measure all available benchmark fields against the same file snapshot."""
        record = self.status(key, include=True)
        if record["status"] in ("running", "stopping"):
            raise Busy("Finish the run before reading observations.")
        entries = [r for r in record["results"] if r["case"] == case]
        if not entries or "benchmark" not in record:
            raise ValueError("Select a benchmark case with completed participants.")
        study = configure(record["request"]).at_level(case)
        p = study.cases[case]
        expected = entries[0]["observation_input"]
        if (
            not expected
            or study.sample is None
            or any(r["observation_input"] != expected for r in entries)
        ):
            raise ValueError(
                "Use a shared file input with its published physical conditions."
            )
        observed = read_observation(
            p, study.source(p, self.directory), study.sample, frame, expected
        )
        reports = []
        folder = Path(self.storage.name) / key
        for entry in entries:
            measurement: Record = {"participant": entry["method"]}
            try:
                sol = Solution.load(folder / f"{entry['completed']}.npz")
                if (
                    sol.problem != p
                    or sol.diagnostics.get("input_sha256") != expected
                    or result_series(sol) != series_method(entry["method"])[0]
                ):
                    raise ValueError("The saved result no longer matches this case.")
                measurement.update(measure_observation(sol, observed))
            except (ValueError, OSError, ArithmeticError, IndexError, KeyError) as exc:
                measurement["error"] = failure_message(exc)
            reports.append(measurement)
        return {
            "case": case,
            "sample": study.sample,
            "input_sha256": expected,
            "observations": reports,
        }

    def bundle(self, key: str, stream: BinaryIO) -> None:
        """Snapshot only completed cases. Already compressed arrays are stored as is."""
        with self.lock:
            state = self.status(key, include=True)
            _bundle(state, Path(self.storage.name) / key, stream)

    def close(self) -> None:
        with self.lock:
            self.closed = True
            if self.active:
                self.status(self.active, cancel=True)
            reader = self.reader
        if reader is not None:
            reader.join()
        self._matched = None
        self.storage.cleanup()
