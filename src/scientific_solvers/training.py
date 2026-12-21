"""Explicit offline training with generated finite element supervision."""

from dataclasses import replace
from math import pi

import numpy as np

from ._checks import count
from .inputs import Inputs, initial_fields
from .mesh import Mesh
from .neural.field import FieldNetwork
from .neural.fit import fit_pairs
from .numerical.evolve import Progress
from .problems import Problem
from .solve import solve


def _example(p: Problem, mesh: Mesh, rng: np.random.Generator) -> Inputs:
    """Independent random realizations, including perturbations of fixed profiles."""
    train = replace(p, seed=int(rng.integers(0, 2**32)))
    parameters = dict(train.parameters)
    if p.profile in ("sine", "gaussian") and "phase" in parameters:
        parameters["phase"] = float(rng.uniform())
    if p.family == "swe" and p.profile == "radial":
        parameters["radius"] *= float(rng.uniform(0.85, 1.3))
    data = initial_fields(replace(train, parameters=parameters), mesh)
    coords = mesh.points
    domain = np.asarray(p.bounds)
    unit = (coords - domain[:, 0]) / (domain[:, 1] - domain[:, 0])
    direction = rng.integers(1, 3, size=mesh.dimension)
    wave = np.cos(2 * pi * (unit @ direction + rng.random()))
    if data.permeability is not None:
        variation = wave[mesh.cells].mean(axis=1)
        return Inputs(
            permeability=data.permeability
            * np.exp(rng.uniform(-0.12, 0.12) + 0.08 * variation)
        )
    assert data.state is not None
    state = data.state.copy()
    if p.family.endswith("_cfd"):
        state[:, [0, -1]] *= np.exp(
            0.04 * wave[:, None] + rng.uniform(-0.08, 0.08, (1, 2))
        )
        state[:, 1:-1] *= rng.uniform(0.88, 1.12)
    elif p.family == "swe":
        state[:, 0] *= np.exp(0.03 * wave + rng.uniform(-0.10, 0.10))
    elif p.family == "1d_reacdiff":
        state *= rng.uniform(0.65, 1.0)
    elif p.family == "diff_sorp":
        state *= rng.uniform(0.7, 1.3)
    else:
        state *= rng.uniform(0.75, 1.25)
    return Inputs(state, force=data.force)


def fit_operator(
    problem: Problem,
    mesh: Mesh,
    *,
    samples: int = 32,
    frames: int = 11,
    seed: int = 1702,
    width: int = 24,
    layers: int = 4,
    modes: int | None = None,
    iterations: int = 400,
    device: str = "cpu",
    dt: float | None = None,
    max_steps: int = 50_000,
    progress: Progress | None = None,
) -> FieldNetwork:
    """Generate an independent CG training set and fit a Fourier neural operator.

    This routine never accepts observations from the requested evaluation
    trajectory. A query's seed and filename do not select training labels.
    """
    count(samples, "training pairs", 2)
    count(seed, "training seed", 0)
    rng = np.random.default_rng(seed)
    train = replace(problem, seed=0, preset=None)
    pairs = []
    for i in range(samples):
        if progress:
            progress("Generating training fields", 0.55 * i / samples, i)
        data = _example(train, mesh, rng)
        label = solve(
            train,
            mesh,
            inputs=data,
            method="cg",
            frames=frames,
            dt=dt,
            max_steps=max_steps,
        )
        pairs.append((data, label.values))

    def report(fraction: float) -> None:
        if progress:
            progress("Fitting neural operator", 0.55 + 0.44 * fraction, samples)

    model = fit_pairs(
        train,
        mesh,
        pairs,
        seed=seed,
        width=width,
        layers=layers,
        modes=modes,
        iterations=iterations,
        device=device,
        progress=report,
    )
    if progress:
        progress("Checking operator", 1.0, samples)
    return model
