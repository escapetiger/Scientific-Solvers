"""Conservative periodic advection of one-dimensional cell averages."""

import math

from scientific_solvers.contracts import finite_number


def advance_upwind(
    values: tuple[float, ...], *, speed: float, cell_width: float, dt: float, steps: int
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Advance one window and record the time integral of every face flux.

    Parameters
    ----------
    values
        Finite averages on N uniform periodic cells ordered by increasing x.
        The input is an immutable tuple. Computation uses Python floats on CPU.
    speed, cell_width, dt
        Signed nonzero velocity, positive cell width and positive time step.
        The benchmark restricts the absolute Courant number to at most 0.5.
    steps
        Positive number of forward Euler updates.

    Returns
    -------
    averages, fluxes
        Detached tuples of length N. Entry i of fluxes is transported mass
        through the right face of cell i, positive towards increasing x.
        The last entry crosses the periodic seam. Each step uses old values.

    Raises
    ------
    ValueError
        For invalid data, geometry, step count or Courant number.
    ArithmeticError
        If an update or integrated face flux becomes non-finite.
    """
    if type(values) is not tuple or not values or not all(map(finite_number, values)):
        raise ValueError("A nonempty tuple of finite cell averages is required.")
    if type(steps) is not int or steps < 1:
        raise ValueError("A positive integer step count is required.")
    if not all(map(finite_number, (speed, cell_width, dt))) or min(cell_width, dt) <= 0:
        raise ValueError("Use finite speed and positive finite spacing and time step.")
    displacement = float(speed) * float(dt)
    courant = abs(displacement) / float(cell_width)
    if not 0 < courant <= 0.5:
        raise ValueError("Periodic transport requires 0 < CFL <= 0.5.")

    current = [float(v) for v in values]
    totals = [0.0] * len(current)
    for _ in range(steps):
        # Face i has left cell i and right cell (i + 1) modulo N.
        upstream = current if speed > 0 else current[1:] + current[:1]
        flux = [displacement * u for u in upstream]
        for i, amount in enumerate(flux):
            totals[i] += amount
            current[i] -= (amount - flux[i - 1]) / cell_width
            if not math.isfinite(current[i]) or not math.isfinite(totals[i]):
                raise ArithmeticError("Non-finite periodic transport update.")
    return tuple(current), tuple(totals)
