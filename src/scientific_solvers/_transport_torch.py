"""Optional PyTorch bridge for periodic cell-average requests."""

from typing import Any

from scientific_solvers.coordinated_transport import TransportPredictor


def transport_provider(model: Any, p: dict[str, float]) -> TransportPredictor:
    """Evaluate the selected operator on a requested sequence of periodic cells."""
    import torch

    from scientific_solvers import _spectral_torch as op

    def predict(
        region: int,
        edges: tuple[float, ...],
        indices: tuple[int, ...],
        times: tuple[float, ...],
    ) -> object:
        with torch.no_grad():
            data = op.features("transport", [p], list(times))
            modes = op.coefficients("transport", model, data)[0]
            basis = op.basis("transport", p["L"], op._tensor(edges))
            ids = torch.tensor(indices, dtype=torch.int64, device="cpu")
            values = modes @ basis.index_select(0, ids).T
            if values.dtype != torch.float64 or values.device.type != "cpu":
                raise ValueError("Expected double precision on CPU")
            return values.detach().numpy().copy(order="C")

    return predict
