"""Validation-driven fitting. Every yielded epoch is safe to resume."""

from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import cos, isfinite, pi
from typing import Any

import numpy as np

from .._checks import count, number
from .._codec import encode
from ..mesh import Array, Mesh, frozen
from ..problems import Problem
from .architecture import Architecture, harmonics, neighborhood
from .field import FieldNetwork, _analysis, _basis, _quadrature, signature
from .fit import Pairs, statistics, training_arrays


@dataclass(frozen=True, slots=True)
class Training:
    """One pass over all training examples per epoch. Zero patience disables stopping."""

    epochs: int = 40
    batch: int = 8
    optimizer: str = "adamw"
    rate: float = 0.003
    schedule: str = "cosine"
    decay: float = 0.0001
    clip: float = 1.0
    objective: str = "mse"
    patience: int = 10
    seed: int = 1702
    device: str = "cpu"
    update: str = "all"

    def __post_init__(self) -> None:
        for key, allowed in (
            ("optimizer", ("adamw", "adam", "sgd")),
            ("schedule", ("cosine", "constant", "step")),
            ("objective", ("mse", "mae", "huber", "relative")),
            ("device", ("cpu", "cuda")),
            ("update", ("all", "head")),
        ):
            if getattr(self, key) not in allowed:
                raise ValueError(f"Choose {key} from {', '.join(allowed)}.")
        for key, minimum, maximum in (
            ("epochs", 1, 10_000),
            ("batch", 1, 1024),
            ("patience", 0, 10_000),
            ("seed", 0, 2**32 - 1),
        ):
            if count(getattr(self, key), key, minimum) > maximum:
                raise ValueError(f"{key.title()} cannot exceed {maximum}.")
        if not 1e-8 <= number(self.rate, "learning rate") <= 1:
            raise ValueError("Use a learning rate between 1e-8 and 1.")
        if not 0 <= number(self.decay, "weight decay") <= 1:
            raise ValueError("Weight decay must be between 0 and 1.")
        if not 0 < number(self.clip, "gradient norm limit") <= 1e4:
            raise ValueError("Use a positive gradient norm limit up to 10000.")

    def learning_rate(self, epoch: int) -> float:
        if self.schedule == "constant" or self.epochs == 1:
            return self.rate
        fraction = (epoch - 1) / (self.epochs - 1)
        if self.schedule == "step":
            return self.rate * (
                0.1 if fraction >= 0.75 else 0.3 if fraction >= 0.5 else 1.0
            )
        return self.rate * (0.525 + 0.475 * cos(pi * fraction))


@dataclass(frozen=True, slots=True, eq=False)
class Checkpoint:
    """Detached CPU state. No framework object, device handle or executable pickle."""

    model: FieldNetwork
    context: str
    epoch: int
    best_epoch: int
    best_loss: float
    moments: dict[str, Array]
    row: dict[str, Any]


def _context(
    p: Problem, mesh: Mesh, architecture: Architecture, options: Training, *sets: Array
) -> str:
    key = sha256(
        encode(
            [signature(p), mesh.fingerprint, architecture.to_dict(), asdict(options)]
        )
    )
    for a in sets:
        key.update(encode(a.shape))
        key.update(a.astype("<f8", copy=False).tobytes())
    return key.hexdigest()


def fit_epochs(
    problem: Problem,
    mesh: Mesh,
    training: Pairs,
    validation: Pairs,
    *,
    architecture: Architecture = Architecture(),
    options: Training = Training(),
    initial: FieldNetwork | None = None,
    resume: Checkpoint | None = None,
    progress: Callable[[int, int, int], None] | None = None,
) -> Iterator[Checkpoint]:
    """Yield the initial baseline and each completed epoch.

    New trials may reuse an initial model with its original normalization
    and quadrature convention. Resuming requires identical examples and
    options. Epoch-local permutations eliminate any global RNG dependence.
    Training uses float32. Yielded models and optimizer moments are
    synchronized, detached and copied to immutable CPU binary64 arrays.
    """
    import torch

    from .tensors import forward

    if initial is not None and resume is not None:
        raise ValueError("Choose a warm start or an exact resume.")
    if options.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Select CPU in Training setup.")
    count(len(training), "training pairs", 2)
    count(len(validation), "validation pairs")
    x, y = training_arrays(problem, mesh, training)
    xv, yv = training_arrays(problem, mesh, validation, len(training[0][1]))
    seen = {sha256(a.tobytes()).digest() for a in x}
    if any(sha256(a.tobytes()).digest() in seen for a in xv):
        raise ValueError(
            "Training and validation inputs overlap. Choose distinct trajectories."
        )
    context = _context(problem, mesh, architecture, options, x, y, xv, yv)
    if resume is not None:
        if (
            resume.context != context
            or not 0 <= resume.best_epoch <= resume.epoch < options.epochs
        ):
            raise ValueError(
                "Resume requires the same architecture, examples and training options."
            )
        initial = resume.model
    if options.update == "head" and initial is None:
        raise ValueError("Readout-only tuning requires a fitted model.")
    frequencies = harmonics(mesh.dimension, architecture.radius)
    basis, analysis = _basis(problem, mesh, frequencies)
    shapes = architecture.shapes(problem, y.shape[2])
    if initial is None:
        gram = analysis @ basis
        center, scale = statistics(x)
        mean, deviation = statistics(y)
        rng = np.random.default_rng(options.seed)
        start = {
            key: np.zeros(shape)
            if key.endswith("bias")
            else rng.normal(size=shape) / np.sqrt(shape[-2])
            for key, shape in shapes.items()
        }
    else:
        if (
            signature(initial.problem) != signature(problem)
            or initial.blueprint != architecture
            or not np.array_equal(initial.frequencies, frequencies)
            or initial.mean.shape != y.shape[2:]
        ):
            raise ValueError(
                "Warm starts require matching physics, times and architecture."
            )
        gram = initial.gram
        analysis = _analysis(basis, analysis, gram, mesh.dimension)
        center, scale, mean, deviation = (
            initial.center,
            initial.scale,
            initial.mean,
            initial.deviation,
        )
        start = initial.weights

    def tensor(a: Array) -> torch.Tensor:
        return torch.tensor(a, dtype=torch.float32, device=options.device)

    synth, projection = tensor(basis), tensor(analysis)
    spatial = tensor(_quadrature(mesh))
    edges = None
    if architecture.layers("graph"):
        graph = neighborhood(mesh, problem.periodic).tocoo()
        indices = torch.tensor(
            np.stack((graph.row, graph.col)), dtype=torch.long, device=options.device
        )
        edges = torch.sparse_coo_tensor(
            indices, tensor(graph.data), size=graph.shape, check_invariants=True
        ).coalesce()
    weights = {
        k: torch.nn.Parameter(
            tensor(v),
            requires_grad=bool(v.size)
            and (options.update == "all" or k in ("head", "head_bias")),
        )
        for k, v in start.items()
    }
    trainable = {k: v for k, v in weights.items() if v.requires_grad}
    params = list(trainable.values())
    optim: torch.optim.Optimizer
    if options.optimizer == "sgd":
        optim = torch.optim.SGD(
            params,
            lr=options.rate,
            momentum=0.9,
            weight_decay=options.decay,
            foreach=False,
        )
    elif options.optimizer == "adam":
        optim = torch.optim.Adam(
            params, lr=options.rate, weight_decay=options.decay, foreach=False
        )
    else:
        optim = torch.optim.AdamW(
            params, lr=options.rate, weight_decay=options.decay, foreach=False
        )
    if resume is not None and resume.epoch:
        keys = (
            ("momentum_buffer",)
            if options.optimizer == "sgd"
            else ("step", "exp_avg", "exp_avg_sq")
        )
        expected = {f"{k}.{j}" for k in trainable for j in keys}
        if resume.moments.keys() != expected:
            raise ValueError("Incomplete optimizer state.")
        for key, param in trainable.items():
            for name in keys:
                value = resume.moments[f"{key}.{name}"]
                if (
                    value.shape != (() if name == "step" else tuple(param.shape))
                    or not np.isfinite(value).all()
                ):
                    raise ValueError("Invalid optimizer state.")
                optim.state[param][name] = (
                    torch.tensor(value, dtype=torch.float32, device="cpu")
                    if name == "step"
                    else tensor(value)
                )

    def predict(a: torch.Tensor) -> torch.Tensor:
        return forward(a, weights, architecture.blocks, synth, projection, edges)

    def objective(a: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        outputs = predict(a)
        residual = outputs - target
        if options.objective == "relative":
            # The vector norm has a finite zero subgradient for an exact match.
            weights_sq = spatial / residual.shape[-1]
            norm: torch.Tensor = torch.linalg.vector_norm(
                residual * torch.sqrt(weights_sq)[:, None], dim=(-2, -1)
            )
            scale = target.square().mean(dim=-1) @ spatial
            return (norm / torch.sqrt(scale + 1e-8)).mean()
        if options.objective == "mae":
            error = residual.abs()
        elif options.objective == "huber":
            error = torch.nn.functional.huber_loss(outputs, target, reduction="none")
        else:
            error = residual.square()
        by_sample = error.mean(dim=-1) @ spatial
        return by_sample.mean()

    def prepare(a: Array, b: Array) -> tuple[torch.Tensor, torch.Tensor]:
        return tensor((a - center) / scale), tensor(
            ((b - mean) / deviation).reshape(len(b), len(basis), -1)
        )

    inputs, labels = prepare(x, y)
    check, truth = prepare(xv, yv)
    batch = min(options.batch, len(x))
    total = (len(x) + batch - 1) // batch

    def evaluate(a: torch.Tensor, target: torch.Tensor) -> float:
        with torch.no_grad():
            losses = [
                objective(a[i : i + batch], target[i : i + batch])
                * min(batch, len(a) - i)
                for i in range(0, len(a), batch)
            ]
            return float((torch.stack(losses).sum() / len(a)).item())

    best = resume.best_loss if resume else float("inf")
    best_epoch = resume.best_epoch if resume else 0
    for epoch in range(resume.epoch + 1 if resume else 0, options.epochs + 1):
        rate = options.learning_rate(max(1, epoch))
        for group in optim.param_groups:
            group["lr"] = rate
        norms = []
        if epoch:
            order = np.random.default_rng((options.seed, epoch)).permutation(len(x))
            for step, offset in enumerate(range(0, len(x), batch)):
                if progress:
                    progress(epoch, step, total)
                ids = torch.as_tensor(
                    order[offset : offset + batch], device=options.device
                )
                optim.zero_grad(set_to_none=True)
                loss = objective(inputs[ids], labels[ids])
                torch.autograd.backward(loss)
                norms.append(
                    torch.nn.utils.clip_grad_norm_(
                        params, options.clip, error_if_nonfinite=True
                    )
                )
                optim.step()
        loss_train, loss_val = evaluate(inputs, labels), evaluate(check, truth)
        if not (isfinite(loss_train) and isfinite(loss_val)):
            raise ArithmeticError(
                "Nonfinite loss. Reduce learning rate or check the training inputs."
            )
        if loss_val < best:
            best, best_epoch = loss_val, epoch
        model = FieldNetwork.from_weights(
            problem,
            len(training),
            frequencies,
            gram,
            center,
            scale,
            mean,
            deviation,
            {k: v.detach().cpu().double().numpy() for k, v in weights.items()},
            architecture,
        )
        with torch.no_grad():
            portable = model.on_mesh(mesh)._forward(training[0][0], lambda *_: None)
            fitted = (
                predict(inputs[:1])[0]
                .reshape(portable.shape)
                .detach()
                .cpu()
                .double()
                .numpy()
            )
            if not np.allclose(
                (portable - mean) / deviation, fitted, rtol=3e-4, atol=3e-4
            ):
                raise ArithmeticError("Frozen model differs from device inference.")
        moments = {
            f"{k}.{j}": frozen(v.detach().cpu().double().numpy())
            for k, param in trainable.items()
            for j, v in optim.state.get(param, {}).items()
        }
        stopped = bool(options.patience and epoch - best_epoch >= options.patience)
        row = {
            "epoch": epoch,
            "training": loss_train,
            "validation": loss_val,
            "rate": rate,
            "gradient": float(torch.stack(norms).max().item()) if norms else None,
            "updates": epoch * total,
            "early_stop": stopped,
        }
        yield Checkpoint(model, context, epoch, best_epoch, best, moments, row)
        if stopped:
            break
