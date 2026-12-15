"""Run one bounded CPU trial or reload only its selected checkpoint."""

import argparse
import os
import resource
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import torch

from scientific_solvers import _spectral_torch as op
from scientific_solvers import dataset as ds
from scientific_solvers._deeponet_torch import check_budget, cpu_session
from scientific_solvers.stage1 import normalization, read_fields

SEED = 20261215
LIMIT = 2 * 1024**2
DATA = Path("/data")
OUT = Path("/out")
CRITERION = "mean of relative spatial L2 against numerical validation fields, maximum over positive transient times, earliest minimum"


def check(start):
    check_budget(start, 1750, LIMIT)
    if sum(p.stat().st_size for p in OUT.iterdir()) > 128 * 1024**2:
        raise RuntimeError("Retained model budget exhausted")


def mass_product(grid, cells, values):
    """Apply the exact P0 or P1 physical mass matrix to [modes,points]."""
    if cells is None:
        return values * grid.diff()
    tri = grid[cells]
    area = torch.linalg.det(tri[:, 1:] - tri[:, :1]).abs() / 2
    local = values[:, cells]
    local = (local + local.sum(-1, keepdim=True)) * area[None, :, None] / 12
    return torch.zeros_like(values).index_add_(1, cells.flatten(), local.flatten(1))


def dataset(family, role, digest):
    params, targets, ids = [], [], []
    grid = cells = None
    for g, field in read_fields(DATA, family, role, complete_sha256=digest):
        p = ds.parameters(g)
        if p["L"] != 1 or p.get("b", 0) != 0:
            raise ValueError("This optimization needs the unshifted training domain")
        points = op._tensor(
            field["edges"] if family == "transport" else field["coordinates"]
        )
        triangles = (
            None
            if family == "transport"
            else torch.tensor(field["triangles"], dtype=torch.long, device="cpu")
        )
        if grid is None:
            grid, cells = points, triangles
        elif not torch.equal(grid, points) or (
            cells is not None and not torch.equal(cells, triangles)
        ):
            raise ValueError("Nonmatching physical grids")
        params.append(p)
        ids.append(g["group_id"])
        values = op._tensor(field["values"])
        targets.append(values.reshape(-1, values.shape[-1]))
    times = [] if family == "poisson" else ds.TIMES
    modes = op.basis(family, 1.0, grid)
    labels = torch.stack(targets)
    weighted = mass_product(grid, cells, modes.T)
    gram = weighted @ modes
    rhs = labels @ weighted.T
    # Compute each denominator once, without constructing a dense mass matrix.
    norm2 = torch.stack([(v * mass_product(grid, cells, v)).sum(-1) for v in labels])
    if not bool((norm2 > 1e-24).all()):
        raise ValueError("Unverified relative error")
    return {
        "features": op.features(family, params, times),
        "times": times,
        "groups": ids,
        "grid": grid,
        "example": params[0],
        "gram": gram,
        "rhs": rhs,
        "norm2": norm2,
    }


def relative_squared(family, model, split, index):
    data = tuple(x[index] for x in split["features"])
    coeff = op.coefficients(family, model, data)
    square = ((coeff @ split["gram"] - 2 * split["rhs"][index]) * coeff).sum(-1)
    result = 1 + square / split["norm2"][index]
    if not bool(result.isfinite().all()) or bool((result < -1e-12).any()):
        raise ArithmeticError("Invalid reduced mass norm")
    return result.clamp_min(0)


def train(family, sha):
    started = perf_counter()
    if any(
        (DATA / family / role).exists()
        for role in (
            "calibration",
            "final_id",
            "final_ood_condition",
            "final_ood_parameter",
            "final_ood_geometry",
        )
    ):
        raise PermissionError("Unexpected held-out mount")
    stats = normalization(DATA, family, complete_sha256=sha)
    train = dataset(family, "train", sha)
    valid = dataset(family, "validation", sha)
    assert len(train["groups"]) == 128 and len(valid["groups"]) == 32
    assert not set(train["groups"]).intersection(valid["groups"])
    model = op.network(family)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    weights = op._tensor([1.0] if family == "poisson" else [0.125, 0.25, 0.375, 0.25])
    config = {
        "version": op.VERSION,
        "family": family,
        "dataset_sha256": sha,
        "dtype": "float64",
        "device": "cpu",
        "seed": SEED,
        "batch": 16,
        "updates": 2000,
        "optimizer_name": "Adam",
        "lr": 0.003,
        "criterion": CRITERION,
        "criterion_sha256": ds.digest(CRITERION.encode()),
        "train_ids": train["groups"],
        "validation_ids": valid["groups"],
        "normalization": stats,
        "torch": str(torch.__version__),
    }
    ds.write_json(OUT / "configuration.json", config)
    best = None
    log = []
    check(started)
    for step in range(2001):
        if step:
            begin = perf_counter()
            model.train()
            index = torch.randint(128, (16,), device="cpu")
            optimizer.zero_grad(set_to_none=True)
            loss = (relative_squared(family, model, train, index) @ weights).mean()
            loss.backward()
            optimizer.step()
            if step == 1:
                elapsed = perf_counter() - begin
                forecast = perf_counter() - started + elapsed * 1999
                probe = {
                    "seconds": elapsed,
                    "forecast_seconds": forecast,
                    "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                }
                ds.write_json(OUT / "probe.json", probe)
                print("Minibatch", family, probe, flush=True)
                check(started)
                if forecast >= 1700:
                    raise RuntimeError("Excessive minibatch cost")
        if step % 100 == 0:
            check(started)
            model.eval()
            with torch.no_grad():
                errors = relative_squared(family, model, valid, slice(None)).sqrt()
                worst = errors[:, 1:].amax(1) if family != "poisson" else errors[:, 0]
                score = float(worst.mean())
            log.append(
                {
                    "step": step,
                    "score": score,
                    "per_case": worst.tolist(),
                    "seconds": perf_counter() - started,
                }
            )
            if best is None or score < best["score"]:
                best = {
                    **config,
                    "step": step,
                    "score": score,
                    "weights": deepcopy(model.state_dict()),
                    "optimizer": deepcopy(optimizer.state_dict()),
                    "rng": torch.get_rng_state(),
                }
    ds.write_json(OUT / "selection.json", log)
    with (OUT / "selected.pt").open("xb") as stream:
        torch.save(best, stream)
    model.load_state_dict(best["weights"])
    example = op.predict(family, model, valid["example"], valid["grid"], valid["times"])
    ds.write_json(
        OUT / "example.json",
        {
            "parameters": valid["example"],
            "grid": valid["grid"].tolist(),
            "times": valid["times"],
            "prediction": example.tolist(),
        },
    )
    check(started)
    result = {
        "step": best["step"],
        "score": best["score"],
        "model_sha256": ds.digest((OUT / "selected.pt").read_bytes()),
        "seconds": perf_counter() - started,
        "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    ds.write_json(OUT / "result.json", result)
    print("Selected", family, result, flush=True)


def reload_only(family, sha):
    if DATA.exists():
        raise PermissionError("Reload must not mount training data")
    result = ds.decode((OUT / "result.json").read_bytes())
    example = ds.decode((OUT / "example.json").read_bytes())
    model, state = op.load_model(
        OUT / "selected.pt", result["model_sha256"], family, sha
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    optimizer.load_state_dict(state["optimizer"])
    if state["step"] != result["step"] or state["score"] != result["score"]:
        raise ValueError("Selection mismatch")
    output = op.predict(
        family,
        model,
        example["parameters"],
        op._tensor(example["grid"]),
        example["times"],
    )
    expected = op._tensor(example["prediction"])
    torch.testing.assert_close(output, expected, rtol=0.0, atol=1e-12)
    print(family, "reload", float((output - expected).abs().max()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=ds.BENCHMARKS)
    parser.add_argument("sha")
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    if not __debug__ or os.environ.get("SS_TRIAL") != "isolated":
        raise RuntimeError("Use the Stage 1 namespace launcher with assertions")
    with cpu_session(SEED):
        (reload_only if args.reload else train)(args.family, args.sha)
