"""Same-origin HTTP transport and field downloads for the loopback workbench."""

import http.server
import mimetypes
import re
import shutil
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from typing import BinaryIO, cast

from .._codec import encode, mapping
from ..inputs import UnresolvedProfile
from ..lab.imports import MAX_MODEL_BYTES, register
from ..lab.jobs import OperatorJobs
from ..pdebench import measure_transfer
from ..studies import (
    DEFAULT_MODELS,
    StudyLimit,
    canonical,
    catalog,
    configure,
    decode,
    library,
    paired_study,
)
from ..studies.jobs import Busy, Jobs
from ..studies.scores import scores_csv
from . import operators
from .config import preview
from .display import comparison_mesh, field_csv, field_data, reference_data

_STATIC = files("scientific_solvers.workbench") / "static"
_ASSETS = {
    p.name
    for p in _STATIC.iterdir()
    if p.name.endswith((".js", ".html", ".svg", ".css"))
}
_JOB = r"/api/jobs/([a-f0-9]{32})"
_RECIPE = r"/api/library/([a-f0-9]{64})"
_PLOT = _JOB + r"/cases/([0-9]{1,2})/comparison(?:/([0-9]{1,3})/([0-9]{1,2}))?"
_RESULT = _JOB + r"/results/([0-9]{1,2})\.(json|npz|csv|vtu)"


class Workbench(http.server.ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 16

    def __init__(
        self,
        port: int = 8765,
        *,
        models: Path = DEFAULT_MODELS,
        directory: Path | None = None,
    ):
        self.models = models.resolve()
        self.directory = directory.resolve() if directory is not None else None
        if self.directory is not None and not self.directory.is_dir():
            raise ValueError("Select an existing PDEBench data directory.")
        self.jobs = Jobs(self.models, self.directory)
        self.operators = OperatorJobs(self.models, self.directory)
        super().__init__(("127.0.0.1", port), Handler)

    def server_close(self) -> None:
        super().server_close()
        self.operators.close()
        self.jobs.close()


class Handler(http.server.BaseHTTPRequestHandler):
    timeout = 20
    server_version = "ScientificSolvers"
    sys_version = ""

    @property
    def app(self) -> Workbench:
        return cast(Workbench, self.server)

    def log_message(self, format: str, *args: object) -> None:
        # Keep job identifiers and request payloads out of access logs.
        pass

    def _send(
        self,
        status: int,
        body: bytes | BinaryIO,
        mime: str = "application/json",
        filename: str | None = None,
    ) -> None:
        try:
            self.send_response(status)
            self.send_header(
                "Content-Type",
                mime
                + (
                    "; charset=utf-8"
                    if mime.startswith("text/") or mime == "application/json"
                    else ""
                ),
            )
            size = len(body) if isinstance(body, bytes) else body.seek(0, 2)
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", "no-store")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'; img-src 'self' blob: data:",
            )
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            if filename:
                self.send_header(
                    "Content-Disposition", f'attachment; filename="{filename}"'
                )
            self.end_headers()
            if self.command != "HEAD":
                if isinstance(body, bytes):
                    self.wfile.write(body)
                else:
                    body.seek(0)
                    shutil.copyfileobj(body, self.wfile)
        except BrokenPipeError, ConnectionResetError:
            pass

    def _error(self, status: int, reason: str) -> None:
        self._send(status, encode({"error": reason}))

    def _local(self) -> bool:
        port = self.app.server_port
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        if (
            len(self.headers.get_all("Host", [])) != 1
            or len(self.headers.get_all("Origin", [])) > 1
            or host not in (f"127.0.0.1:{port}", f"localhost:{port}")
            or (origin is not None and origin != "http://" + host)
            or self.headers.get("Sec-Fetch-Site") == "cross-site"
        ):
            self._error(403, "Use the local workbench origin.")
            return False
        return True

    def _result(self, key: str, index: int, kind: str) -> None:
        sol, archive = self.app.jobs.result(key, index)
        filename = f"{sol.problem.family}-{sol.method}-{index + 1}.{kind}"
        if kind == "json":
            field = field_data(sol, reference=self.path.endswith("?reference=1"))
            self._send(200, encode(field))
        elif kind == "csv":
            self._send(200, field_csv(sol), "text/csv", filename)
        elif kind == "vtu":
            with TemporaryDirectory() as folder:
                path = Path(folder) / "field.vtu"
                sol.write_vtu(path)
                self._send(200, path.read_bytes(), "application/octet-stream", filename)
        else:
            self._send(200, archive, "application/octet-stream", filename)

    def _plot(
        self, key: str, case: int, frame: str | None, component: str | None
    ) -> None:
        matched = self.app.jobs.comparison(key, case)
        observe = self.path.endswith("?reference=1")
        if frame is None or component is None:
            self._send(
                200,
                encode(
                    {
                        "mesh": comparison_mesh(matched),
                        "fields": matched.fields,
                        "times": matched.times.tolist(),
                        "methods": matched.names,
                        "subdivisions": matched.subdivisions,
                        "native": matched.native,
                        "probes": matched.probe_geometry(),
                        **(reference_data(matched.results[0]) if observe else {}),
                    }
                ),
            )
            return
        field = matched.fields[int(component)]
        index = int(frame)
        values = matched.local(field, index)
        # One scalar at a time bounds memory for time-dependent DG and NOEM fields.
        ranges: dict[str, tuple[float, float]] = {}
        errors: dict[str, float] = {}
        norms, distances = matched.metrics(
            field,
            index,
            samples=values,
            ranges=ranges,
            analytic=errors if observe else None,
        )
        self._send(
            200,
            encode(
                {
                    "frame": index,
                    "time": float(matched.times[index]),
                    "field": field,
                    "samples": {
                        k: x.tolist()
                        for k, x in matched.probe_samples(field, index).items()
                    },
                    "values": {m: v.ravel().tolist() for m, v in values.items()},
                    "l2": norms,
                    "distances": distances,
                    **(
                        {
                            "reference_l2": errors["reference_l2"],
                            "errors": {k: errors[k] for k in matched.names},
                        }
                        if errors
                        else {}
                    ),
                    **({"ranges": ranges} if ranges else {}),
                }
            ),
        )

    def do_GET(self) -> None:
        if not self._local():
            return
        path = self.path.partition("?")[0]
        try:
            if path == "/api/catalog":
                self._send(200, encode(catalog(self.app.directory)))
            elif path == operators.PREFIX or path.startswith(operators.PREFIX + "/"):
                operators.get(self.app.operators, path, self._send)
            elif path == "/api/library":
                self._send(200, encode(library.library(self.app.models)))
            elif match := re.fullmatch(_RECIPE, path):
                self._send(200, encode(library.read(self.app.models, match[1])))
            elif match := re.fullmatch(_JOB + r"/scores\.csv", path):
                state = self.app.jobs.status(match[1])
                if state["status"] in ("running", "stopping"):
                    raise Busy("Finish the run before exporting scores.")
                self._send(
                    200,
                    scores_csv(state).encode("utf-8"),
                    "text/csv; charset=utf-8",
                    "scores.csv",
                )
            elif path == "/api/jobs":
                self._send(200, encode(self.app.jobs.history()))
            elif match := re.fullmatch(_JOB, path):
                self._send(200, encode(self.app.jobs.status(match[1], include=True)))
            elif match := re.fullmatch(_JOB + r"/results\.zip", path):
                with TemporaryFile() as output:
                    self.app.jobs.bundle(match[1], output)
                    self._send(
                        200, output, "application/zip", "scientific-solvers-results.zip"
                    )
            elif match := re.fullmatch(_PLOT, path):
                self._plot(match[1], int(match[2]), match[3], match[4])
            elif match := re.fullmatch(_RESULT, path):
                self._result(match[1], int(match[2]), match[3])
            else:
                asset = "index.html" if path == "/" else path[1:]
                if asset not in _ASSETS:
                    self._error(404, "Unknown route.")
                    return
                self._send(
                    200,
                    (_STATIC / asset).read_bytes(),
                    mimetypes.guess_type(asset)[0] or "application/octet-stream",
                )
        except KeyError, IndexError, FileNotFoundError:
            self._error(404, "This run or result is unavailable.")
        except Busy as exc:
            self._error(409, str(exc))
        except (ValueError, ArithmeticError) as exc:
            self._error(422, str(exc)[:240])
        except ImportError:
            self._error(422, "VTU export requires meshio.")
        except OSError:
            self._error(422, "Check the local result files.")

    do_HEAD = do_GET

    def do_POST(self) -> None:
        if not self._local():
            return
        cancel = re.fullmatch(_JOB + r"/cancel", self.path)
        observation = re.fullmatch(
            _JOB + r"/results/([0-9]{1,2})/observation", self.path
        )
        group = re.fullmatch(_JOB + r"/cases/([0-9]{1,2})/observations", self.path)
        operations = {
            "/api/jobs": "solve",
            "/api/compare": "compare",
            "/api/train": "train",
        }
        importing = self.path == operators.PREFIX + "/import"
        operator_route = (
            importing
            or self.path in operators.POST
            or re.fullmatch(operators.CONTROL, self.path)
        )
        recipe = re.fullmatch(_RECIPE + r"/(apply|remove)", self.path)
        if not (
            cancel or observation or group or operator_route or recipe
        ) and self.path not in (
            "/api/library",
            *operations,
            "/api/preview",
            "/api/transfer",
            "/api/setup",
            "/api/paired",
        ):
            self._error(404, "Unknown route.")
            return
        mime = "application/octet-stream" if importing else "application/json"
        if (
            len(self.headers.get_all("Content-Type", [])) != 1
            or self.headers.get_content_type() != mime
            or self.headers.get_all("X-Workbench") != ["1"]
            or "Transfer-Encoding" in self.headers
        ):
            self._error(
                415,
                "Expected an operator NPZ request."
                if importing
                else "Expected a workbench JSON request.",
            )
            return
        length = self.headers.get("Content-Length", "")
        if (
            len(self.headers.get_all("Content-Length", [])) != 1
            or not length.isascii()
            or not length.isdigit()
            or len(length) > 8
            or not 1 <= int(length) <= (MAX_MODEL_BYTES if importing else 4_000_000)
        ):
            self._error(413, "Request exceeds the interactive size limit.")
            return
        try:
            body = self.rfile.read(int(length))
            if len(body) != int(length):
                raise ValueError("Incomplete request.")
            if importing:
                with self.app.jobs.lock, self.app.operators.lock:
                    if self.app.jobs.active or self.app.operators.active:
                        raise Busy(
                            "Wait for the local worker before importing weights."
                        )
                    item = register(self.app.models, body)
                self._send(200, encode(item))
                return
            request = decode(body)
            if operator_route:
                code, data = operators.post(
                    self.app.operators, self.app.jobs, self.path, request
                )
                self._send(code, encode(data))
            elif recipe:
                if recipe[2] == "apply":
                    self._send(
                        200, encode(library.apply(self.app.models, recipe[1], request))
                    )
                else:
                    mapping(request)
                    self._send(200, encode(library.remove(self.app.models, recipe[1])))
            elif self.path == "/api/library":
                self._send(200, encode(library.save(self.app.models, request)))
            elif cancel:
                if request:
                    raise ValueError("Expected an empty cancellation request.")
                self._send(200, encode(self.app.jobs.status(cancel[1], cancel=True)))
            elif observation or group:
                if set(request) - {"frame"}:
                    raise ValueError("Select only an observation frame.")
                match = observation or group
                assert match is not None
                read = (
                    self.app.jobs.observe if observation else self.app.jobs.observe_case
                )
                report = read(match[1], int(match[2]), request.get("frame", -1))
                self._send(200, encode(report))
            elif self.path == "/api/paired":
                self._send(200, encode(paired_study(request)))
            elif self.path == "/api/setup":
                study = configure(request)
                setup = canonical(request, study)
                try:
                    study.inputs(study.cases[0], self.app.directory)
                except UnresolvedProfile as exc:
                    # Return only the normalized draft. A preview must still pass before execution.
                    self._send(
                        422,
                        encode({"error": str(exc), "edit": "solver", "draft": setup}),
                    )
                else:
                    self._send(200, encode(setup))
            elif self.path == "/api/transfer":
                study = configure(request)
                if study.sample is None:
                    raise ValueError("Select a local input sample first.")
                p = study.cases[0]
                report = measure_transfer(
                    study.source(p, self.app.directory),
                    p,
                    study.mesh,
                    sample=study.sample,
                    project=study.project_input,
                )
                self._send(200, encode(report))
            elif self.path == "/api/preview":
                study = configure(request)
                self._send(
                    200, encode(preview(study, self.app.models, self.app.directory))
                )
            else:
                with self.app.jobs.lock:
                    if self.app.operators.active:
                        raise Busy("The operator worker is running another job.")
                    result = self.app.jobs.start(request, operations[self.path])
                self._send(202, encode(result))
        except Busy as exc:
            self._error(409, str(exc))
        except KeyError, IndexError:
            self._error(
                404 if cancel else 422,
                "Check the run identifier, required inputs and sample number.",
            )
        except (StudyLimit, UnresolvedProfile) as exc:
            self._send(422, encode({"error": str(exc)[:240], "edit": "solver"}))
        except (ValueError, TypeError, ArithmeticError, RecursionError) as exc:
            self._error(422, str(exc)[:240])
        except OSError, ImportError:
            self._error(422, "Check local data files and optional dependencies.")


def serve(port: int, *, models: Path, directory: Path | None) -> None:
    with Workbench(port, models=models, directory=directory) as app:
        print(f"Scientific Solvers at http://127.0.0.1:{app.server_port}/", flush=True)
        try:
            app.serve_forever()
        except KeyboardInterrupt:
            pass
