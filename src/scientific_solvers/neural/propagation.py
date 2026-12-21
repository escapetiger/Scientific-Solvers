"""Spatial analysis and synthesis for learned constant-coefficient responses.

All fields are on uniform grids. Input data and times use physical units.
The outputs are detached float64 CPU arrays. FFT intermediates are complex128.
"""

from collections.abc import Callable
from dataclasses import dataclass
from sys import maxsize

import numpy as np
from numpy.typing import ArrayLike
from scipy.fft import dstn, idstn

from .._checks import count, number, positive
from ..inputs import Inputs
from ..mesh import Array, Mesh, real
from ..problems import Problem
from ..solution import Solution
from .response import SpectralResponse

# Keep the truncation in the resolution estimate and the P1 readout identical.
SPECTRAL_BLOCKS = 4


def _times(values: ArrayLike) -> Array:
    t = real(values, "times")
    if t.ndim != 1 or not t.size or t[0] < 0 or np.any(np.diff(t) <= 0):
        raise ValueError("Supply nonnegative increasing observation times.")
    return t


def _checked(values: Array) -> Array:
    if not np.isfinite(values).all():
        raise ArithmeticError("Non-finite reconstructed field.")
    return values


def dirichlet(
    model: SpectralResponse,
    data: ArrayLike,
    *,
    kappa: float,
    lengths: tuple[float, float],
    trace: float = 0.0,
    times: ArrayLike | None = None,
) -> Array:
    """Map forcing (Poisson) or compatible initial temperatures (heat) to P1 nodes.

    Supply a uniform rectangular array [nx+1,ny+1] including the boundary.
    Poisson reads interior forcing samples only. Heat has zero source.
    The constant boundary value is lifted exactly. Returns [frames,nx+1,ny+1].
    """
    u = real(data, "rectangular field")
    if u.ndim != 2 or min(u.shape) < 3 or len(lengths) != 2:
        raise ValueError("Use a rectangular grid with interior nodes.")
    b = number(trace, "boundary value")
    c = positive(kappa, "coefficient")
    nx, ny = u.shape
    ax, ay = (positive(side, "length") for side in lengths)
    interior = u[1:-1, 1:-1]
    if model.family == "poisson":
        if times is not None:
            raise ValueError("Poisson has no observation times.")
        t = np.ones(1)
    elif model.family == "heat":
        if times is None or np.any(u[[0, -1]] != b) or np.any(u[:, [0, -1]] != b):
            raise ValueError(
                "Heat requires times and an initial field with the supplied trace."
            )
        t = _times(times)
        interior = interior - b
    else:
        raise ValueError("A Dirichlet rectangle requires a Poisson or heat response.")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        lam = (np.pi * np.arange(1, nx - 1)[:, None] / ax) ** 2 + (
            np.pi * np.arange(1, ny - 1) / ay
        ) ** 2
        modal = dstn(interior, type=1, norm="ortho")
        out = np.full((len(t), nx, ny), b)
        for i, current in enumerate(t):
            if current == 0:
                out[i] = u
                continue
            gain = model.gain(lam * c * current)[..., 0]
            out[i, 1:-1, 1:-1] += idstn(modal * gain, type=1, norm="ortho")
    return _checked(out)


def _cycles(
    model: SpectralResponse, speed: float, length: float, times: ArrayLike
) -> Array:
    if model.family != "transport":
        raise ValueError("Select a transport response.")
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        result = _times(times) * number(speed, "velocity") / positive(length, "period")
    if np.any(np.abs(result) >= 2.0**52):
        raise ArithmeticError("Too many cycles for a fractional phase in float64.")
    return result


def transport_cells(
    model: SpectralResponse,
    averages: ArrayLike,
    *,
    speed: float,
    length: float,
    times: ArrayLike,
) -> Array:
    """Propagate resolved harmonics of N periodic cell averages, returning [frames,N].

    The transform acts on cell integrals divided by cell width, with no
    deconvolution. On even grids the Nyquist mode uses the real gain only.
    """
    v = real(averages, "periodic averages")
    if v.ndim != 1 or v.size < 2:
        raise ValueError("Supply a vector of at least two cell averages.")
    cycles = _cycles(model, speed, length, times)
    modes = np.fft.rfft(v)
    out = np.empty((len(cycles), len(v)))
    for i, c in enumerate(cycles):
        if c == 0:
            out[i] = v
            continue
        a, b = model.gain(c * np.arange(len(modes))).T
        out[i] = np.fft.irfft(modes * (a + 1j * b), n=len(v))
    return _checked(out)


def _periodic_nodes(initial: ArrayLike) -> Array:
    v = real(initial, "periodic nodal values")
    if v.ndim != 1 or len(v) < 3 or v[0] != v[-1]:
        raise ValueError("Repeat the first periodic value at the last node.")
    return v


def relative_jumps(initial: ArrayLike, *, length: float) -> float:
    """RMS second difference divided by the RMS of the continuous periodic P1 field."""
    v = _periodic_nodes(initial)[:-1]
    period = positive(length, "period")
    scale = float(np.max(np.abs(v)))
    if scale == 0:
        raise ValueError("A relative target needs a nonzero initial norm.")
    u = v / scale
    right = np.roll(u, -1)
    rms = np.sqrt(np.mean(u * (2 * u + right)) / 3)
    if scale <= 1e-12 / (np.sqrt(period) * rms):
        raise ValueError("A relative target needs an initial norm above 1e-12.")
    jump = np.roll(u, 1) - 2 * u + right
    return float(np.sqrt(np.mean(jump**2)) / rms)


def transport_p1(
    model: SpectralResponse,
    initial: ArrayLike,
    *,
    speed: float,
    length: float,
    times: ArrayLike,
    refinement: int = 1,
) -> Array:
    """Propagate a periodic piecewise linear function, including its repeated endpoint.

    With N input intervals and M = N*refinement, return [frames,M+1].
    Use the continuous Fourier coefficients of the initial P1 interpolant
    and project the propagated spectrum onto the output P1 mass matrix.
    Truncate at |k| < 4M. No fine input or reference field is required.
    """
    v = _periodic_nodes(initial)
    cycles = _cycles(model, speed, length, times)
    n = len(v) - 1
    m = count(refinement, "refinement") * n
    if m > maxsize // (16 * SPECTRAL_BLOCKS):
        raise ValueError("The refined complex spectrum exceeds the array index range.")
    k = np.arange(SPECTRAL_BLOCKS * m)
    # P1 trial and test functions contribute separate sinc-squared factors.
    spectrum = np.fft.fft(v[:-1], norm="forward")[k % n]
    spectrum *= (np.sinc(k / n) * np.sinc(k / m)) ** 2
    constant = spectrum[0]
    spectrum[::m] = 0
    mass = (2 + np.cos(2 * np.pi * np.arange(m) / m)) / 3
    out = np.empty((len(cycles), m + 1))
    for j, c in enumerate(cycles):
        if c == np.rint(c):
            out[j] = np.interp(np.arange(m + 1) / refinement, np.arange(n + 1), v)
            continue
        a, b = model.gain(k * c).T
        # Sum all positive aliases of each mass-matrix mode and include
        # their conjugates. The constant deserves a single contribution.
        rhs = (spectrum * (a + 1j * b)).reshape(-1, m).sum(axis=0)
        rhs = rhs + np.roll(rhs[::-1].conj(), 1)
        rhs[0] = constant
        out[j, :m] = np.fft.ifft(rhs / mass, norm="forward").real
        out[j, -1] = out[j, 0]
    return _checked(out)


@dataclass(frozen=True, slots=True)
class PeriodicP1:
    """Bind the P1 transfer to solve(..., method="neural") on a uniform line."""

    response: SpectralResponse

    def predict(
        self,
        problem: Problem,
        mesh: Mesh,
        inputs: Inputs,
        *,
        frames: int,
        progress: Callable[[str, float, int], None],
    ) -> Solution:
        if (
            problem.family != "advection"
            or problem.boundary != "periodic"
            or mesh.dimension != 1
        ):
            raise ValueError("Select periodic advection on a line.")
        inputs.check(problem, mesh)
        assert inputs.state is not None
        count(frames, "frames", 2)
        start, end = problem.bounds[0]
        order = np.argsort(mesh.points[:, 0])
        x = (mesh.points[order, 0] - start) / (end - start)
        if not np.allclose(x, np.linspace(0, 1, len(x)), atol=2e-13, rtol=0):
            raise ValueError("Use a uniform line for Fourier propagation.")
        initial = inputs.state[order, 0].copy()
        if abs(initial[0] - initial[-1]) > 1e-12:
            raise ValueError("Initial endpoint traces must agree.")
        # Roundoff in an analytic periodic profile can differ at the seam.
        initial[-1] = initial[0]
        progress("Predicting", 0.15, 0)
        t = np.linspace(0, problem.end, frames)
        result = transport_p1(
            self.response,
            initial,
            speed=problem.parameters["beta"],
            length=end - start,
            times=t,
        )
        values = np.empty((frames, len(x), 1))
        values[:, order, 0] = result
        values[0] = inputs.state
        progress("Collecting", 1.0, 0)
        return Solution(
            problem,
            mesh,
            "neural",
            t,
            values,
            {
                **inputs.source_metadata(),
                "operator": self.response.fingerprint,
                "spatial_dofs": len(x),
                "steps": 0,
                "cells": len(mesh.cells),
            },
        )
