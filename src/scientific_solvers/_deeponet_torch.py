"""Optional CPU-only PyTorch boundary for the bounded Poisson experiment.

Import explicitly only when PyTorch is available. Core preprocessing remains in
`deeponet`; no numerical/reference evaluator or dataset reader is imported here.
No global dtype/device changes. CPU thread, RNG and deterministic settings are
scoped and restored. GPU functionality/performance are deliberately unverified.
"""

import math
import random
import resource
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from typing import cast

import torch
from torch import Tensor, nn

from scientific_solvers import dataset as ds
from scientific_solvers import deeponet as dn
from scientific_solvers.contracts import Execution
from scientific_solvers.p1 import Coordinates, Triangles, validate_field
from scientific_solvers.poisson import Solution


@contextmanager
def cpu_session(seed: int | None = None) -> Iterator[None]:
    """Scope intra-op=1, strict deterministic algorithms and optional CPU seed."""
    rng = torch.get_rng_state()
    py_rng = random.getstate()
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        if seed is not None:
            torch.set_rng_state(
                torch.Generator(device="cpu").manual_seed(seed).get_state()
            )
            random.seed(seed)
        yield
    finally:
        torch.set_rng_state(rng)
        random.setstate(py_rng)
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic, warn_only=warn)


class DeepONet(nn.Module):
    """83->64->64->32 branch, 2->64->64->32 trunk; explicit physical b lift."""

    def __init__(
        self, normalization: ds.Record, *, input_transform: str = "raw"
    ) -> None:
        super().__init__()
        if input_transform not in ("raw", "conductivity"):
            raise ValueError("Unsupported forcing input transform")
        self.input_transform = input_transform
        self.normalization = dn.validate_normalization(normalization)
        self.output_scale = ds.number(ds.obj(self.normalization["field"])["scale"])
        self.branch = self._network((83, 64, 64, 32))
        self.trunk = self._network((2, 64, 64, 32))
        self.bias = nn.Parameter(torch.zeros((), dtype=torch.float64, device="cpu"))

    def inputs(self, parameters: dict[str, float]) -> tuple[float, ...]:
        """Query-only preprocessing, identical for training and independent inference."""
        values = dn.branch_inputs(parameters, self.normalization)
        if self.input_transform == "raw":
            return values
        kappa = dn.physical_parameters(parameters)["kappa"]
        return (*(v / kappa for v in values[:81]), *values[81:])

    @staticmethod
    def _network(widths: tuple[int, ...]) -> nn.Sequential:
        layers: list[nn.Module] = []
        for index, (a, b) in enumerate(zip(widths, widths[1:])):
            layers.append(nn.Linear(a, b, dtype=torch.float64, device="cpu"))
            if index < len(widths) - 2:
                layers.append(nn.Tanh())
        return nn.Sequential(*layers)

    def forward(self, branch: Tensor, queries: Tensor, boundary: Tensor) -> Tensor:
        """CPU float64 [B,83], reference [Q,2], b[B,1] -> physical u[B,Q]."""
        for value in (branch, queries, boundary):
            if (
                value.device.type != "cpu"
                or value.dtype != torch.float64
                or not bool(torch.isfinite(value).all())
            ):
                raise ValueError("Finite CPU float64 inputs required")
        if (
            branch.ndim != 2
            or branch.shape[1] != 83
            or branch.shape[0] < 1
            or queries.ndim != 2
            or queries.shape[1] != 2
            or queries.shape[0] < 1
            or boundary.shape != (branch.shape[0], 1)
        ):
            raise ValueError("Expected [B,83], [Q,2], [B,1]")
        if bool(((queries < -2e-14) | (queries > 1 + 2e-14)).any()):
            raise ValueError("Queries outside reference square")
        return self._evaluate(branch, queries, boundary)

    def _evaluate(self, branch: Tensor, queries: Tensor, boundary: Tensor) -> Tensor:
        """Validated CPU call or explicit CUDA adapter; same network arithmetic."""
        B = cast(Tensor, self.branch(branch))
        T = cast(Tensor, self.trunk(2 * queries - 1))
        x, y = queries[:, 0], queries[:, 1]
        gate = 16 * x * (1 - x) * y * (1 - y)
        edge = ((queries.abs() <= 2e-14) | (torch.abs(queries - 1) <= 2e-14)).any(dim=1)
        gate = torch.where(edge, torch.zeros_like(gate), gate)
        output = boundary + self.output_scale * gate * (B @ T.T + self.bias)
        if not bool(torch.isfinite(output).all()):
            raise ValueError("Non-finite prediction")
        return output


def predict_field(
    model: DeepONet,
    parameters: dict[str, float],
    coordinates: Coordinates,
    triangles: Triangles,
) -> tuple[Solution | None, Execution]:
    """Reference-free inference; input geometry has no label values.

    Inference mode intentionally stops autograd; output is copied to owned
    CPU-float64 tuples. Precondition errors raise; numerical execution failure
    returns FAILED and no candidate, never an accuracy assessment or fallback.
    """
    started = perf_counter()
    p = dn.physical_parameters(parameters)
    geometry = Solution(coordinates, (0.0,) * len(coordinates), triangles)
    validate_field(geometry)
    inputs = model.inputs(p)
    report: Execution = {
        "status": "SUCCESS",
        "producer_id": "torch-deeponet-poisson",
        "elapsed_seconds": 0.0,
        "timing_scope": "CPU preprocessing/tensor conversion/uncached forward/detached P1 export",
        "message": "Finite reference-coordinate P1 candidate; accuracy assessed offline",
        "details": {
            "coordinate_frame": dn.COORDINATE_FRAME,
            "L": p["L"],
            "b": p["b"],
            "device": "cpu",
            "dtype": "float64",
            "trunk_cache": False,
        },
    }
    try:
        with cpu_session(), torch.inference_mode():
            model.eval()
            prediction = model.forward(
                torch.tensor([inputs], dtype=torch.float64),
                torch.tensor(coordinates, dtype=torch.float64),
                torch.tensor([[p["b"]]], dtype=torch.float64),
            )
            values = cast(list[float], prediction[0].detach().clone().tolist())
        candidate = Solution(
            coordinates, tuple(ds.number(v) for v in values), triangles
        )
        validate_field(candidate)
    except (ValueError, RuntimeError, ArithmeticError) as exc:
        candidate = None
        report["status"] = "FAILED"
        report["message"] = f"{type(exc).__name__}: {exc}"
    report["elapsed_seconds"] = perf_counter() - started
    return candidate, report


def predict_field_cuda(
    model: DeepONet,
    parameters: dict[str, float],
    coordinates: Coordinates,
    triangles: Triangles,
) -> tuple[Solution | None, Execution]:
    """Explicit CUDA:0 float64 inference, then owned CPU P1 export.

    Copies the CPU model per call; includes model/input transfer, synchronization,
    forward and export in reported time. No GPU training/default device mutation
    or reference access. Caller model remains on CPU. CUDA unavailability/failure
    returns FAILED/no field. Global device high-water memory is not reset.
    """
    started = perf_counter()
    p = dn.physical_parameters(parameters)
    validate_field(Solution(coordinates, (0.0,) * len(coordinates), triangles))
    if model.bias.device.type != "cpu":
        raise ValueError("CUDA adapter requires an owned CPU source model")
    execution: Execution = {
        "status": "FAILED",
        "producer_id": "torch-deeponet-cuda",
        "elapsed_seconds": 0.0,
        "timing_scope": "CPU preprocessing, model/input transfer, synchronized CUDA forward and detached CPU P1 export",
        "message": "CUDA unavailable",
        "details": {"device": "cuda:0", "dtype": "float64"},
    }
    if not torch.cuda.is_available():
        execution["elapsed_seconds"] = perf_counter() - started
        return None, execution
    candidate = None
    try:
        with cpu_session(), torch.inference_mode():
            device = torch.device("cuda:0")
            native = deepcopy(model).to(device)
            native.eval()
            branch = torch.tensor([model.inputs(p)], dtype=torch.float64, device=device)
            query = torch.tensor(coordinates, dtype=torch.float64, device=device)
            boundary = torch.tensor([[p["b"]]], dtype=torch.float64, device=device)
            torch.cuda.synchronize(device)
            values = cast(
                list[float], native._evaluate(branch, query, boundary)[0].cpu().tolist()
            )
            torch.cuda.synchronize(device)
            candidate = Solution(
                coordinates, tuple(ds.number(v) for v in values), triangles
            )
            validate_field(candidate)
            execution["status"] = "SUCCESS"
            execution["message"] = (
                "CUDA execution completed; reference accuracy remains offline"
            )
            execution["details"]["gpu_name"] = str(torch.cuda.get_device_name(device))
            execution["details"]["device_process_high_water_bytes"] = int(
                torch.cuda.max_memory_allocated(device)
            )
    except (RuntimeError, ValueError, ArithmeticError) as exc:
        candidate = None
        execution["status"] = "FAILED"
        execution["message"] = f"{type(exc).__name__}: {exc}"
    execution["elapsed_seconds"] = perf_counter() - started
    return candidate, execution


def _finite_state(value: object) -> None:
    if isinstance(value, Tensor):
        if value.device.type != "cpu" or not bool(torch.isfinite(value).all()):
            raise ValueError("Invalid checkpoint tensor")
    elif isinstance(value, dict):
        for item in value.values():
            _finite_state(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _finite_state(item)
    elif value is not None and type(value) not in (bool, int, float, str):
        raise ValueError("Unsupported training-state value")
    elif type(value) in (int, float):
        ds.number(value)


def make_state(
    model: DeepONet,
    optimizer: torch.optim.Adam,
    step: int,
    score: float,
    configuration: ds.Record,
) -> ds.Record:
    ds.integer(step)
    if ds.number(score) < 0:
        raise ValueError("Invalid selection score")
    ds.encode(configuration)
    if dn.transform_from_configuration(configuration) != model.input_transform:
        raise ValueError("Checkpoint configuration/input preprocessing mismatch")
    state: ds.Record = {
        "schema_version": 1,
        "format": "t005-cpu-deeponet-v1",
        "configuration": deepcopy(configuration),
        "normalization": deepcopy(model.normalization),
        "model": deepcopy(dict(model.state_dict())),
        "optimizer": deepcopy(optimizer.state_dict()),
        "step": step,
        "best_score": score,
        "torch_rng": torch.get_rng_state().clone(),
        "python_rng": random.getstate(),
    }
    _finite_state(state)
    return state


def save_checkpoint(path: Path, state: ds.Record) -> None:
    """Validate before exclusive binary+JSON creation; not crash atomic."""
    _validate_state(state)
    metadata = path.with_suffix(".json")
    if path.exists() or metadata.exists():
        raise FileExistsError(path)
    with path.open("xb") as stream:
        torch.save(state, stream)
    ds.write_json(
        metadata,
        {
            "schema_version": 1,
            "format": "t005-cpu-deeponet-v1",
            "sha256": ds.digest(path.read_bytes()),
            "bytes": path.stat().st_size,
            "configuration_sha256": ds.digest(ds.encode(state["configuration"])),
            "normalization_sha256": ds.digest(ds.encode(state["normalization"])),
        },
    )


def _validate_state(value: object) -> ds.Record:
    state = ds.obj(
        value,
        {
            "schema_version",
            "format",
            "configuration",
            "normalization",
            "model",
            "optimizer",
            "step",
            "best_score",
            "torch_rng",
            "python_rng",
        },
    )
    if (
        type(state["schema_version"]) is not int
        or state["schema_version"] != 1
        or state["format"] != "t005-cpu-deeponet-v1"
    ):
        raise ValueError("Unsupported checkpoint schema")
    ds.encode(state["configuration"])
    config = ds.obj(state["configuration"])
    dn.transform_from_configuration(config)
    if (
        config.get("coordinate_frame") != dn.COORDINATE_FRAME
        or config.get("device") != "cpu"
        or config.get("dtype") != "float64"
        or config.get("branch_layers") != [83, 64, 64, 32]
        or config.get("trunk_layers") != [2, 64, 64, 32]
    ):
        raise ValueError("Unsupported architecture/frame/dtype/device")
    dn.validate_normalization(state["normalization"])
    ds.integer(state["step"])
    if ds.number(state["best_score"]) < 0:
        raise ValueError("Invalid score")
    _finite_state(state)
    rng = state["torch_rng"]
    if (
        not isinstance(rng, Tensor)
        or rng.dtype != torch.uint8
        or rng.shape != torch.get_rng_state().shape
    ):
        raise ValueError("Invalid CPU RNG state")
    python = state["python_rng"]
    if type(python) is not tuple or len(python) != 3:
        raise ValueError("Invalid Python RNG state")
    return state


def load_checkpoint(path: Path) -> tuple[DeepONet, torch.optim.Adam, ds.Record]:
    """Hash check before weights-only decoding; CPU inference needs no dataset."""
    metadata = ds.obj(
        ds.decode(path.with_suffix(".json").read_bytes()),
        {
            "schema_version",
            "format",
            "sha256",
            "bytes",
            "configuration_sha256",
            "normalization_sha256",
        },
    )
    if (
        type(metadata["schema_version"]) is not int
        or metadata["schema_version"] != 1
        or metadata["format"] != "t005-cpu-deeponet-v1"
    ):
        raise ValueError("Unsupported checkpoint metadata")
    raw = path.read_bytes()
    if len(raw) != metadata["bytes"] or ds.digest(raw) != metadata["sha256"]:
        raise ValueError("Checkpoint integrity failure")
    state = _validate_state(torch.load(path, map_location="cpu", weights_only=True))
    if (
        ds.digest(ds.encode(state["configuration"])) != metadata["configuration_sha256"]
        or ds.digest(ds.encode(state["normalization"]))
        != metadata["normalization_sha256"]
    ):
        raise ValueError("Configuration/normalization hash mismatch")
    with cpu_session():
        model = DeepONet(
            ds.obj(state["normalization"]),
            input_transform=dn.transform_from_configuration(
                ds.obj(state["configuration"])
            ),
        )
        expected = model.state_dict()
        weights = ds.obj(state["model"])
        if set(expected) != set(weights):
            raise ValueError("Unexpected model weights")
        for key, tensor in expected.items():
            value = weights[key]
            if (
                not isinstance(value, Tensor)
                or value.dtype != torch.float64
                or value.shape != tensor.shape
            ):
                raise ValueError("Model tensor shape/dtype mismatch")
        model.load_state_dict(weights, strict=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        optimizer.load_state_dict(cast(dict[str, object], state["optimizer"]))
        model.eval()
    return model, optimizer, state


def restore_rng(state: ds.Record) -> None:
    """Restore only after model/optimizer construction; deliberate training action."""
    _validate_state(state)
    torch.set_rng_state(cast(Tensor, state["torch_rng"]))
    random.setstate(cast(tuple[object, ...], state["python_rng"]))


def _integrals(errors: Tensor, triangles: Tensor, areas: Tensor) -> Tensor:
    u = errors[:, triangles]
    a, b, c = u[:, :, 0], u[:, :, 1], u[:, :, 2]
    return (areas * (a * a + b * b + c * c + a * b + a * c + b * c) / 6).sum(dim=1)


def check_budget(started: float, seconds: float, rss_kib: int) -> None:
    if perf_counter() - started >= seconds:
        raise TimeoutError("CPU training wall budget exhausted")
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > rss_kib:
        raise MemoryError("CPU process RSS budget exhausted")


def fit(
    rows: list[ds.Record],
    labels: list[Solution],
    normalization: ds.Record,
    configuration: ds.Record,
    *,
    steps: int = 2000,
    seconds: float = 600.0,
    rss_kib: int = 2 * 1024**2,
) -> tuple[ds.Record, ds.Record]:
    """Deterministic full batch; validation selects, never supplies gradients.

    Limits include import/data loading only in the separate process cap; this
    timer covers model setup and all optimizer/validation steps. One update is
    the maximum cooperative-check granularity. Return best checkpoint + costs.
    """
    if (
        type(steps) is not int
        or not 1 <= steps <= 2000
        or not 0 < seconds <= 600
        or type(rss_kib) is not int
        or not 0 < rss_kib <= 2 * 1024**2
    ):
        raise ValueError("Unsupported resource budget")
    if (
        len(rows) != 12
        or len(labels) != 12
        or [r["role"] for r in rows] != ["train"] * 8 + ["validation"] * 4
    ):
        raise PermissionError("Frozen 8/4 experiment required")
    started = perf_counter()
    with cpu_session(dn.SEED):
        check_budget(started, seconds, rss_kib)
        model = DeepONet(
            normalization,
            input_transform=dn.transform_from_configuration(configuration),
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        xy = torch.tensor(labels[0].coordinates, dtype=torch.float64)
        triangles = torch.tensor(labels[0].triangles, dtype=torch.int64)
        parameters = [ds.parameters(r) for r in rows]
        branch = torch.tensor(
            [model.inputs(p) for p in parameters],
            dtype=torch.float64,
        )
        boundary = torch.tensor([[p["b"]] for p in parameters], dtype=torch.float64)
        target = torch.tensor([s.values for s in labels], dtype=torch.float64)
        lengths = torch.tensor([p["L"] for p in parameters], dtype=torch.float64)
        reference_areas = torch.tensor(
            dn.cell_weights(labels[0], 1.0), dtype=torch.float64
        )
        areas = lengths[:, None] * reference_areas[None, :]
        reference_norm2 = _integrals(target, triangles, areas)
        scale = ds.number(ds.obj(normalization["field"])["scale"])
        history: list[ds.Record] = []
        best: ds.Record | None = None
        best_score = math.inf
        for step in range(steps + 1):
            check_budget(started, seconds, rss_kib)
            if step:
                model.train()
                optimizer.zero_grad(set_to_none=True)
                prediction = model.forward(branch[:8], xy, boundary[:8])
                losses = _integrals(prediction - target[:8], triangles, areas[:8]) / (
                    lengths[:8] * scale**2
                )
                loss = losses.mean()
                if not bool(torch.isfinite(loss)):
                    raise ValueError("Non-finite training objective")
                cast(Callable[[], None], loss.backward)()
                if any(
                    p.grad is None or not bool(torch.isfinite(p.grad).all())
                    for p in model.parameters()
                ):
                    raise ValueError("Invalid training gradients")
                optimizer.step()
            if step % 100 == 0 or step == steps:
                model.eval()
                with torch.inference_mode():
                    prediction = model.forward(branch, xy, boundary)
                    errors = _integrals(prediction - target, triangles, areas)
                    score = float(torch.sqrt(errors[8:] / reference_norm2[8:]).mean())
                    train_loss = float((errors[:8] / (lengths[:8] * scale**2)).mean())
                history.append(
                    {
                        "step": step,
                        "training_objective": train_loss,
                        "validation_relative_p1_mean": score,
                    }
                )
                if score < best_score:
                    best_score = score
                    best = make_state(model, optimizer, step, score, configuration)
        check_budget(started, seconds, rss_kib)
        assert best is not None
        return best, {
            "status": "SUCCESS",
            "completed_steps": steps,
            "selected_step": best["step"],
            "selection_metric": "mean validation relative P1 error against qualified numerical labels",
            "history": history,
            "training_wall_seconds": perf_counter() - started,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "seed": dn.SEED,
            "intraop_threads": 1,
            "interop_threads": torch.get_num_interop_threads(),
            "device": "cpu",
            "dtype": "float64",
            "deterministic_algorithms": True,
        }
