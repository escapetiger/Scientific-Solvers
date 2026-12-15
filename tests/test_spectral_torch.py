"""Spectral operator tests use synthetic query inputs only."""

import math
from pathlib import Path

import pytest

from scientific_solvers import dataset as ds

pytestmark = [pytest.mark.integration, pytest.mark.numerical]


@pytest.mark.parametrize("family", ["poisson", "heat"])
def test_physical_boundary_and_time(family: str) -> None:
    import torch

    from scientific_solvers import _spectral_torch as op
    from scientific_solvers._deeponet_torch import cpu_session

    with cpu_session(30):
        model = op.network(family)
    p = dict(A=1.2, beta=0.1, b=0.37, L=1.5, kappa=0.1)
    grid = op._tensor([[0, 0.5], [1.5, 0.5], [0.2, 0], [0.5, 1], [0.75, 0.5]])
    times = [] if family == "poisson" else ds.TIMES
    prediction = op.predict(family, model, p, grid, times)
    if family == "poisson":
        with pytest.raises(ValueError, match="family mismatch"):
            op.predict("heat", model, p, grid, ds.TIMES)
    assert not prediction.requires_grad and prediction.dtype == torch.float64
    assert (prediction[..., :4] == 0.37).all()
    if family == "heat":
        assert tuple(prediction.shape) == (4, 5)
        assert prediction[0, -1].item() == pytest.approx(1.57)
        assert prediction[-1, -1].item() != prediction[0, -1].item()
        assert torch.allclose(
            prediction[2], op.predict(family, model, p, grid, [0.125])[0]
        )
    else:
        assert tuple(prediction.shape) == (5,)
    with pytest.raises(ValueError):
        op.predict(family, model, p, grid, [] if times else [0.1])
    with pytest.raises(ValueError, match="physical rectangle"):
        op.predict(family, model, p, grid + 0.01, times)
    with pytest.raises(ValueError, match="float64"):
        op.predict(family, model, p, grid.float(), times)
    with pytest.raises(ValueError):
        op.predict(family, model, {**p, "kappa": -1.0}, grid, times)


def test_periodic_physical_averages_and_signs() -> None:
    import torch

    from scientific_solvers import _spectral_torch as op
    from scientific_solvers._deeponet_torch import cpu_session

    with cpu_session(31):
        model = op.network("transport")
    p = dict(A=0.5, beta=-0.1, gamma=0.45, phase=0.3, c=-0.9, L=1.25)
    edges = op._tensor([0.0, 0.1, 0.3, 0.85, 1.25])
    result = op.predict("transport", model, p, edges, ds.TIMES)
    assert result.shape == (4, 4)
    assert (result @ edges.diff()).abs().max() < 1e-14

    def primitive(x: float) -> float:
        theta = math.tau * (x / 1.25 - 0.3)
        return (
            -1.25
            / math.tau
            * (
                0.5 * math.cos(theta)
                - 0.025 * math.cos(2 * theta)
                + 0.15 * math.cos(3 * theta)
            )
        )

    for i, (a, b) in enumerate(zip(edges.tolist(), edges.tolist()[1:])):
        assert result[0, i].item() == pytest.approx(
            (primitive(b) - primitive(a)) / (b - a), abs=1e-13
        )
    reverse = op.predict("transport", model, {**p, "c": 0.9}, edges, ds.TIMES)
    assert torch.equal(result[0], reverse[0])
    assert not torch.equal(result[-1], reverse[-1])
    with pytest.raises(ValueError):
        op.predict("transport", model, p, edges.flip(0), ds.TIMES)
    for times in ([0.2, 0.1], [0.1, 0.1], [0.3], [float("nan")], []):
        with pytest.raises(ValueError):
            op.predict("transport", model, p, edges, times)


def test_invalid_or_damaged_checkpoint(tmp_path: Path) -> None:
    import torch

    from scientific_solvers import _spectral_torch as op
    from scientific_solvers._deeponet_torch import cpu_session

    with pytest.raises(ValueError):
        op.network("unknown")
    with cpu_session(1):
        model = op.network("heat")
    path = tmp_path / "sample.pt"
    data = "a" * 64
    weights = model.state_dict()
    state = {
        "family": "heat",
        "version": op.VERSION,
        "dataset_sha256": data,
        "dtype": "float64",
        "device": "cpu",
        "weights": weights,
    }
    torch.save(state, path)
    sha = ds.digest(path.read_bytes())
    rng = torch.get_rng_state()
    op.load_model(path, sha, "heat", data)
    assert torch.equal(rng, torch.get_rng_state())
    with pytest.raises(ValueError, match="Incompatible"):
        op.load_model(path, sha, "poisson", data)
    with pytest.raises(ValueError, match="Incompatible"):
        op.load_model(path, sha, "heat", "b" * 64)
    weights["0.weight"][0, 0] = math.nan
    torch.save(state, path)
    with pytest.raises(ValueError, match="hash"):
        op.load_model(path, sha, "heat", data)
    with pytest.raises(ValueError, match="weights"):
        op.load_model(path, ds.digest(path.read_bytes()), "heat", data)
    with pytest.raises(ArithmeticError):
        op.predict(
            "heat",
            model,
            dict(A=1.0, beta=0.0, kappa=0.05, L=1.0, b=0.0),
            op._tensor([[0.5, 0.5]]),
            [0.25],
        )
