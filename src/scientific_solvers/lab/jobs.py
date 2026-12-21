"""Local process lifecycle and recovery for operator experiments."""

import subprocess
import sys
from importlib.util import find_spec
from multiprocessing import get_context
from multiprocessing.process import BaseProcess
from pathlib import Path
from threading import RLock, Thread

from .._codec import mapping
from ..neural.architecture import ACTIVATIONS, KINDS
from ..neural.library import storage
from ..studies.jobs import Busy
from ..studies.specification import decode
from .data import Record, datasets
from .experiments import initialize, resume_run
from .metrics import METRICS
from .plans import FORMAT
from .storage import (
    ACTIVE,
    brief,
    cleanup,
    folder,
    history,
    library,
    orphaned,
    read,
    update,
)
from .worker import execute


def probe() -> Record:
    """Keep framework and accelerator initialization out of the HTTP process."""
    command = """
import json,torch
cuda = torch.cuda.is_available()
print(json.dumps(dict(version=str(torch.__version__),cuda=cuda,
    device=torch.cuda.get_device_name() if cuda else None)))
"""
    try:
        result = subprocess.run(
            [sys.executable, "-B", "-c", command],
            capture_output=True,
            timeout=20,
            check=True,
        )
        return decode(result.stdout)
    except (ValueError, subprocess.SubprocessError, OSError) as exc:
        raise ValueError(
            "Device check failed. Check the optional PyTorch installation."
        ) from exc


class OperatorJobs:
    """One spawned process. Atomic records outlive browser and server restarts."""

    def __init__(self, models: Path, directory: Path | None):
        self.models = models
        self.directory = directory
        self.lock = RLock()
        self.active: str | None = None
        self.process: BaseProcess | None = None
        self.reader: Thread | None = None
        self.closed = False

    def catalog(self) -> Record:
        installed, invalid = library(self.models)
        return {
            "format": FORMAT,
            "models": installed,
            "invalid": invalid,
            "datasets": datasets(self.directory),
            "generated": datasets(storage(self.models, "datasets")),
            "training": find_spec("torch") is not None,
            "metrics": METRICS,
            "blocks": KINDS,
            "activations": ACTIVATIONS,
        }

    def history(self) -> list[Record]:
        result = history(self.models)
        return [
            brief(self.status(r["id"])) if r["status"] in ACTIVE else r for r in result
        ]

    def start(self, raw: Record, *, resume: str | None = None) -> Record:
        with self.lock:
            if self.closed or self.active:
                raise Busy("The local operator worker is busy.")
            state = (
                resume_run(self.models, resume)
                if resume
                else initialize(raw, models=self.models, directory=self.directory)
            )
            key = state["id"]
            proc = get_context("spawn").Process(
                target=execute, args=(self.models, self.directory, key), daemon=True
            )
            try:
                proc.start()
            except Exception:
                update(
                    folder(self.models, key),
                    state,
                    status="failed",
                    phase="Could not start worker",
                    error="Unable to create the operator process.",
                )
                raise
            self.active = key
            self.process = proc
            self.reader = Thread(target=self._monitor, args=(proc, key), daemon=True)
            self.reader.start()
            return brief(state)

    def _monitor(self, proc: BaseProcess, key: str) -> None:
        root = folder(self.models, key)
        while proc.is_alive():
            proc.join(timeout=0.25)
            if (root / "stop").is_file() or (root / "pause").is_file():
                proc.join(timeout=2)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=2)
                if proc.is_alive():
                    proc.kill()
                break
        proc.join()
        with self.lock:
            try:
                state = read(root)
                if state["status"] in ACTIVE:
                    if (root / "stop").is_file():
                        update(root, state, status="cancelled", phase="Cancelled")
                    elif (root / "pause").is_file():
                        update(root, state, status="paused", phase="Paused")
                    else:
                        update(
                            root,
                            state,
                            status="interrupted",
                            phase="Interrupted",
                            error="The worker stopped before completion. Resume the run.",
                        )
            finally:
                self.active = self.process = None
                proc.close()

    def status(self, key: str) -> Record:
        with self.lock:
            root = folder(self.models, key)
            state = read(root)
            if key != self.active and orphaned(state):
                update(
                    root,
                    state,
                    status="interrupted",
                    phase="Interrupted",
                    error="Worker unavailable. Resume the run.",
                )
            if self.active == key:
                if state["status"] not in ACTIVE:
                    # Expose a terminal state only after the process releases the compute slot.
                    state.update(status="running", phase="Closing worker")
                elif (root / "pause").is_file() or (root / "stop").is_file():
                    state["phase"] = (
                        "Pausing" if (root / "pause").is_file() else "Stopping"
                    )
            return {
                k: v
                for k, v in state.items()
                if k not in ("owner", "lineage", "training_record", "moments")
            }

    def control(self, key: str, action: str, body: Record) -> Record:
        with self.lock:
            root = folder(self.models, key)
            if action == "cleanup":
                mapping(body, "apply")
                if type(body["apply"]) is not bool:
                    raise ValueError(
                        "Specify whether to remove this run's temporary data."
                    )
                if key == self.active:
                    raise Busy("Wait for this run to finish.")
                return cleanup(root, apply=body["apply"])
            mapping(body)
            if action == "resume":
                return self.start({}, resume=key)
            if (
                action not in ("pause", "cancel")
                or self.active != key
                or not self.process
            ):
                raise ValueError("Select an active run to pause or stop.")
            if action == "pause" and read(root)["operation"] != "train":
                raise ValueError("Only training supports pause.")
            marker = root / ("pause" if action == "pause" else "stop")
            marker.touch(mode=0o600)
            return brief(self.status(key))

    def close(self) -> None:
        with self.lock:
            self.closed = True
            reader = self.reader
            if self.active is not None:
                (folder(self.models, self.active) / "pause").touch(mode=0o600)
        if reader is not None:
            reader.join(timeout=2)
            with self.lock:
                if self.process is not None and self.process.is_alive():
                    self.process.terminate()
            reader.join(timeout=3)
            with self.lock:
                if self.process is not None and self.process.is_alive():
                    self.process.kill()
            reader.join()
