"""Query-time error estimates using specified input structure and candidate fields."""

import numpy as np
from numpy.typing import ArrayLike

from ._checks import count, number, positive
from .mesh import Array, real


def transport_bounds(
    averages: ArrayLike,
    candidate: ArrayLike,
    *,
    speed: float,
    length: float,
    times: ArrayLike,
    max_mode: int,
) -> Array:
    """Estimate continuous relative L2 errors of periodic cell averages, by frame.

    The initial condition must be a real Fourier polynomial of known degree
    at most max_mode, strictly below Nyquist. Its N uniform cell averages
    are supplied in physical order. Candidate shape is [len(times), N].
    This assumption about the underlying function cannot be inferred from
    a grid alone. Reject visible out-of-band RMS above 1e-12 relative to
    input RMS. Smaller components are treated as input roundoff.

    The bound for the retained input is conditional on real arithmetic.
    Compute on NumPy CPU in float64 with complex128 Fourier coefficients.
    No future solution, learned weights or reference labels are required.
    """
    initial = real(averages, "initial averages")
    values = real(candidate, "candidate averages")
    t = real(times, "times")
    c = number(speed, "velocity")
    period = positive(length, "period")
    degree = count(max_mode, "maximum mode", 0)
    if initial.ndim != 1 or initial.size < 2 or 2 * degree >= initial.size:
        raise ValueError("Provide uniform averages resolving the stated bandwidth.")
    if t.ndim != 1 or not t.size or t[0] < 0 or np.any(np.diff(t) <= 0):
        raise ValueError("Supply nonnegative increasing observation times.")
    n = len(initial)
    if values.shape != (len(t), n):
        raise ValueError("Provide one complete set of cell averages per time.")
    scale = float(np.max(np.abs(initial)))
    if scale == 0:
        raise ValueError("A relative error estimate needs a nonzero input.")

    with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
        full = np.fft.rfft(initial / scale, norm="forward")
        weights = np.full(len(full), 2.0)
        weights[0] = 1.0
        if n % 2 == 0:
            weights[-1] = 1.0
        retained = slice(0, degree + 1)
        tail = slice(degree + 1, None)
        energy = weights * np.abs(full) ** 2
        if energy[tail].sum() > 1e-24 * energy.sum():
            raise ValueError("Input energy outside the declared frequency band.")

        # Orthogonal P0 projection loses at most (pi*m/N)^2/3 of the
        # energy of mode m. Undo the cell integration only in this norm.
        m = np.arange(degree + 1, dtype=np.float64)
        modal = energy[retained] / np.sinc(m / n) ** 2
        norm2 = modal.sum()
        if scale <= 1e-12 / (np.sqrt(period) * np.sqrt(norm2)):
            raise ValueError("A relative estimate needs an input norm above 1e-12.")
        projection = np.sum(modal * (np.pi * m / n) ** 2) / 3

        # A separate RK4 diagnostic for the input modes. Its stability
        # polynomial is contractive for these imaginary steps. Accumulate
        # the fifth-order remainder of each step by telescoping the product.
        phase = np.outer(t * c / period, 2 * np.pi * m)
        if np.max(np.abs(phase)) >= 2.0**49:
            raise ArithmeticError("Too many substeps to resolve the transport phase.")
        steps = np.maximum(1, np.ceil(8 * np.abs(phase))).astype(np.int64)
        z = -1j * phase / steps
        rk = 1 + z * (1 + z * (1 + z * (1 + z / 4) / 3) / 2)
        forecast = full[retained] * rk**steps
        remainder = np.abs(full[retained]) * steps * np.abs(z) ** 5 / 120

        output = np.fft.rfft(values / scale, axis=1, norm="forward")
        discrepancy = np.abs(output)
        discrepancy[:, retained] = np.abs(output[:, retained] - forecast) + remainder
        result = np.sqrt((projection + (discrepancy**2) @ weights) / norm2)
    if not np.isfinite(result).all():
        raise ArithmeticError("Non-finite transport estimate.")
    return np.asarray(result, dtype=np.float64)
