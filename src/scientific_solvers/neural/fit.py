"""Optional PyTorch training, with deterministic local initialization and batches."""

from collections.abc import Callable, Sequence

import numpy as np

from .._checks import count
from ..inputs import Inputs
from ..mesh import Array, Mesh, real
from ..problems import Problem
from .architecture import Block, harmonics
from .field import FieldNetwork, _analysis, _basis, _encode, _features, _units

type Pairs = Sequence[tuple[Inputs, Array]]


def _modes(mesh: Mesh, radius: int | None) -> Array:
    d = mesh.dimension
    if radius is None:
        radius = max(
            1, min((14, 6, 3)[d - 1], int(round(len(mesh.points) ** (1 / d))) // 2)
        )
    count(radius, "frequency radius", 1)
    return harmonics(d, radius)


def training_arrays(
    problem: Problem, grid: Mesh, group: Pairs, ticks: int | None = None
) -> tuple[Array, Array]:
    """Encode physical labels, excluding the supplied initial state."""
    features = []
    targets = []
    for data, target in group:
        data.check(problem, grid)
        features.append(_features(problem, grid, data))
        y = real(target, "training field")
        if (
            y.ndim != 3
            or y.shape[1:] != (len(grid.points), len(problem.equation.fields))
            or (len(y) < 2 if problem.end else len(y) != 1)
            or (ticks is not None and len(y) != ticks)
        ):
            raise ValueError("Training field shape mismatch.")
        ticks = len(y)
        with np.errstate(divide="raise", invalid="raise"):
            targets.append(
                _encode(
                    problem,
                    (y[1:] if problem.end else y) / _units(problem, grid, data),
                ).transpose(1, 0, 2)
            )
    return np.stack(features), np.stack(targets)


def statistics(values: Array) -> tuple[Array, Array]:
    center = values.mean(axis=(0, 1))
    scale = np.maximum(
        values.std(axis=(0, 1)), 1.0e-6 * np.maximum(1.0, np.abs(center))
    )
    return center, scale


def fit_pairs(
    problem: Problem,
    mesh: Mesh,
    pairs: Pairs,
    *,
    additional: Sequence[tuple[Mesh, Pairs]] = (),
    seed: int = 1702,
    width: int = 24,
    layers: int = 4,
    modes: int | None = None,
    iterations: int = 400,
    device: str = "cpu",
    progress: Callable[[float], None] | None = None,
) -> FieldNetwork:
    """Fit on authorized training fields [frame, vertex, channel] at uniform times.

    The first mesh sets the quadrature convention. Additional groups may use
    different cell layouts, vertex counts or resolutions at the same times.
    Minibatches sample one mesh in proportion to its number of examples.
    Training is float32 on the requested device. Frozen parameters are
    detached, synchronized and copied to CPU binary64 for portable inference.
    """
    import torch

    from .tensors import forward as apply

    count(seed, "training seed", 0)
    count(width, "width", 2)
    count(layers, "layers")
    count(iterations, "iterations")
    groups = [(mesh, pairs), *additional]
    n = count(sum(len(group) for _, group in groups), "training pairs", 2)
    if any(not len(group) for _, group in groups):
        raise ValueError("Provide at least one pair on each training mesh.")
    if device not in ("cpu", "cuda") or (
        device == "cuda" and not torch.cuda.is_available()
    ):
        raise ValueError("Choose CPU or an available CUDA device.")
    rng = np.random.default_rng(seed)
    frequencies = _modes(mesh, modes)
    basis, projection = _basis(problem, mesh, frequencies)
    gram = projection @ basis
    sets: list[tuple[Array, Array, Array, Array]] = []
    ticks = None
    for grid, group in groups:
        xx, yy = training_arrays(problem, grid, group, ticks)
        ticks = len(group[0][1])
        b, w = (
            (basis, projection) if grid is mesh else _basis(problem, grid, frequencies)
        )
        sets.append(
            (
                xx,
                yy,
                b,
                _analysis(b, w, gram, grid.dimension),
            )
        )
    # Statistics on training nodes only. Each example uses its own mesh.
    x = np.concatenate([a.reshape(-1, a.shape[-1]) for a, _, _, _ in sets])[None]
    outputs = np.concatenate([a.reshape(-1, *a.shape[2:]) for _, a, _, _ in sets])[None]
    center, scale = statistics(x)
    mean, deviation = statistics(outputs)

    def tensor(a: Array) -> torch.Tensor:
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    pool = [
        (
            tensor((xx - center) / scale),
            tensor(((y - mean) / deviation).reshape(len(y), len(b), -1)),
            tensor(b),
            tensor(w),
        )
        for xx, y, b, w in sets
    ]
    m = len(frequencies)
    o = pool[0][1].shape[-1]
    shapes = {
        "lift": (x.shape[-1], width),
        "lift_bias": (width,),
        "local": (layers, width, width),
        "spectrum": (layers, 2, m, width, width),
        "bias": (layers, width),
        "head": (width, o),
        "head_bias": (o,),
    }
    weights = {}
    for key, shape in shapes.items():
        init = (
            np.zeros(shape)
            if key.endswith("bias")
            else rng.normal(size=shape) / np.sqrt(shape[-2])
        )
        weights[key] = torch.nn.Parameter(tensor(init))

    blocks = (Block(),) * layers

    def forward(batch: torch.Tensor) -> torch.Tensor:
        return apply(batch, weights, blocks, synth, analysis)

    optim = torch.optim.AdamW(list(weights.values()), lr=0.003, weight_decay=1.0e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, T_max=iterations, eta_min=1.0e-4
    )
    choices = (
        rng.choice(len(pool), iterations, p=np.array([len(g[0]) for g in pool]) / n)
        if len(pool) > 1
        else np.zeros(iterations, dtype=np.int64)
    )
    for step in range(iterations):
        inputs, labels, synth, analysis = pool[choices[step]]
        batch_size = min(32, len(inputs))
        ids = torch.as_tensor(
            rng.choice(len(inputs), size=batch_size, replace=False), device=device
        )
        optim.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(forward(inputs[ids]), labels[ids])
        torch.autograd.backward(loss)
        torch.nn.utils.clip_grad_norm_(list(weights.values()), 1.0)
        optim.step()
        schedule.step()
        if progress and (step == iterations - 1 or step % 20 == 0):
            progress((step + 1) / iterations)
    inputs, _, synth, analysis = pool[0]
    with torch.no_grad():
        prediction = forward(inputs[:1])[0].reshape(len(mesh.points), *mean.shape)
        check = prediction.detach().cpu().double().numpy()
    model = FieldNetwork.from_weights(
        problem,
        n,
        frequencies,
        gram,
        center,
        scale,
        mean,
        deviation,
        {k: v.detach().cpu().double().numpy() for k, v in weights.items()},
    )
    restored = model.on_mesh(mesh)._forward(pairs[0][0], lambda *_: None)
    if not np.allclose((restored - mean) / deviation, check, rtol=2.0e-4, atol=2.0e-4):
        raise ArithmeticError("Frozen operator differs from training inference.")
    return model
