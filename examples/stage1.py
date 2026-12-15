"""Private development examples from a checkout. Run one mode per process."""

import argparse
from pathlib import Path

from scientific_solvers import dataset as ds

CONTRACTS = Path("research/contracts")
PRIVATE = Path(".local")


def inspect_train(family: str) -> None:
    """Read one training field. Print only its representation and size."""
    from scientific_solvers.stage1 import read_fields

    catalog = ds.obj(ds.decode((CONTRACTS / "stage1-datasets.json").read_bytes()))
    _, field = next(
        read_fields(
            PRIVATE / "s10-01",
            family,
            "train",
            complete_sha256=ds.text(catalog["complete_sha256"]),
        )
    )
    times = ds.items(field["times"])
    values = ds.items(field["values"])
    width = len(ds.items(values[0])) if times else len(values)
    print(family, field["representation"], field["dtype"], len(times) or 1, width)


def infer(family: str, bad_input: bool) -> None:
    """Compare a detached prediction with the saved inference example only."""
    import torch

    from scientific_solvers import _spectral_torch as op

    bundle = ds.obj(ds.decode((CONTRACTS / "stage1-models.json").read_bytes()))
    trial = ds.obj(ds.obj(bundle["trials"])[family])
    root = PRIVATE / ds.text(trial["id"])
    raw = (root / "example.json").read_bytes()
    if ds.digest(raw) != ds.obj(trial["files"])["example.json"]:
        raise ValueError("Example digest mismatch")
    example = ds.obj(ds.decode(raw))
    model, _ = op.load_model(
        root / "selected.pt",
        ds.text(trial["model_sha256"]),
        family,
        ds.text(bundle["dataset_sha256"]),
    )
    params = ds.parameters({"benchmark": family, "parameters": example["parameters"]})
    grid = torch.tensor(example["grid"], device="cpu", dtype=torch.float64)
    times = [ds.number(t) for t in ds.items(example["times"])]
    if bad_input:
        times = [0.25, 0.125]
    prediction = op.predict(family, model, params, grid, times)
    expected = torch.tensor(example["prediction"], device="cpu", dtype=torch.float64)
    torch.testing.assert_close(prediction, expected, rtol=0.0, atol=1e-12)
    print(
        family,
        tuple(prediction.shape),
        "max drift",
        float((prediction - expected).abs().max()),
        "execution SUCCESS, accuracy UNVERIFIED",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=ds.BENCHMARKS)
    parser.add_argument("mode", choices=("train-field", "infer", "bad-time"))
    args = parser.parse_args()
    if args.mode == "train-field":
        inspect_train(args.family)
    else:
        try:
            infer(args.family, args.mode == "bad-time")
        except ValueError as exc:
            parser.error(str(exc))
