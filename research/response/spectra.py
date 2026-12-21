"""Audit the fixed-speed P1 workspace model on new frequency bands."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scientific_solvers import FieldNetwork, Inputs, make_mesh, solve
from scientific_solvers.neural.propagation import transport_p1
from scientific_solvers.neural.response import SpectralResponse

BANDS = ((1, 3), (4, 8), (9, 15), (16, 24))
TIMES = np.linspace(0.0, 0.5, 6)
TRIAL = "bb2141cfba0b9335526ba9078bd4ba77"
MODEL = "434823f7a03d6dc59aea4e4fb8b510f95751c9dc484df8e34ae4d133a3748efa"
DIGEST = "e89a8b8c2e42a5671d93d0a32104b7ed5a19adeb7a5ab19964f3822c97d3f854"


def profiles(seed):
    rng = np.random.default_rng(seed)
    x = np.arange(64) / 64
    for low, high in BANDS:
        a = 2 * np.pi * x[:, None] * np.arange(low, high + 1)
        basis = np.column_stack((np.sin(a), np.cos(a)))
        for i in range(64):
            samples = basis @ rng.normal(size=basis.shape[1])
            samples /= np.sqrt(np.mean(samples**2))
            yield f"{low}-{high}", i, np.r_[samples, samples[0]]


def assess(initial, predicted, *, speed=1.0, length=1.0):
    """Integrate both P1 fields exactly and solve for the best P1 approximation."""
    n = predicted.shape[-1] - 1
    x = np.linspace(0, 1, n + 1)
    original = np.linspace(0, 1, 65)
    if (
        initial.shape != (65,)
        or predicted.shape != (len(TIMES), n + 1)
        or not np.isfinite(predicted).all()
        or not np.allclose(predicted[:, 0], predicted[:, -1], rtol=0, atol=1e-12)
        or not np.allclose(
            predicted[0], np.interp(x, original, initial), rtol=0, atol=1e-12
        )
    ):
        raise ValueError("Invalid input or prediction")
    # Eigenvalues of the periodic linear-element mass matrix.
    mass = (2 + np.cos(2 * np.pi * np.arange(n // 2 + 1) / n)) / (3 * n)
    errors, floor = [], []
    for t, values in zip(TIMES[1:], predicted[1:], strict=True):
        shift = t * speed / length
        edges = np.unique(np.r_[x, (original + shift) % 1])
        half = np.diff(edges) / 2
        q = (edges[:-1] + half)[:, None] + half[:, None] * np.array([-1, 1]) / np.sqrt(
            3
        )
        w = np.repeat(half, 2)
        q = q.ravel()
        ref = np.interp((q - shift) % 1, original, initial)
        norm = w @ ref**2
        if not (length * norm > 1e-24 and np.isfinite(norm)):
            raise ValueError("Undefined physical norm")
        errors.append(float(np.sqrt((w @ (np.interp(q, x, values) - ref) ** 2) / norm)))
        ix = np.minimum((q * n).astype(int), n - 1)
        right = q * n - ix
        load = np.bincount(ix, w * (1 - right) * ref, minlength=n)
        load += np.bincount((ix + 1) % n, w * right * ref, minlength=n)
        best = np.fft.irfft(np.fft.rfft(load) / mass, n=n)
        diff = np.interp(q, x, np.r_[best, best[0]]) - ref
        floor.append(float(np.sqrt((w @ diff**2) / norm)))
    if np.max(np.subtract(floor, errors)) > 1e-12:
        raise ArithmeticError("Best approximation contradicts the measurement")
    return errors, floor


def retained(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected Fourier checkpoint")
    model = FieldNetwork.load(path, expected=MODEL)
    p = model.problem
    mesh = make_mesh(p.bounds, 64)
    order = np.argsort(mesh.points[:, 0])
    if not (
        p.family == "advection"
        and p.boundary == "periodic"
        and p.parameters["beta"] == 1
        and p.end == 0.5
        and np.array_equal(mesh.points[order, 0], np.linspace(0.0, 1.0, 65))
    ):
        raise ValueError("Incompatible query grid")

    def predict(initial):
        data = np.empty((65, 1))
        data[order, 0] = initial
        solution = solve(
            p, mesh, method="neural", operator=model, inputs=Inputs(data), frames=6
        )
        if not np.array_equal(solution.times, TIMES):
            raise ValueError("Incompatible checkpoints")
        return solution.values[:, order, 0]

    return predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path(".local/accuracy-02/models/.operators/runs")
        / TRIAL
        / "weights-80.npz",
    )
    parser.add_argument("--fit", type=Path)
    parser.add_argument("--refinement", type=int, default=1, choices=(1, 2, 4, 8))
    args = parser.parse_args()
    if args.fit is None:
        if args.refinement != 1:
            raise ValueError("The original control uses the training mesh.")
        predict = retained(args.weights)
        fingerprint = MODEL
    else:
        fingerprint = json.loads((args.fit / "fit.json").read_text())["transport"][
            "selected"
        ]
        model = SpectralResponse.from_bytes(
            (args.fit / f"{fingerprint}.json").read_bytes(), sha256=fingerprint
        )

        def predict(initial):
            return transport_p1(
                model,
                initial,
                speed=1.0,
                length=1.0,
                times=TIMES,
                refinement=args.refinement,
            )

    for band, i, initial in profiles(args.seed):
        start = perf_counter()
        values = predict(initial)
        elapsed = perf_counter() - start
        error, floor = assess(initial, values)
        print(
            json.dumps(
                dict(
                    band=band,
                    model=fingerprint,
                    index=i,
                    seed=args.seed,
                    intervals=values.shape[1] - 1,
                    input=hashlib.sha256(initial.astype("<f8").tobytes()).hexdigest(),
                    relative=error,
                    best=floor,
                    seconds=elapsed,
                ),
                allow_nan=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
