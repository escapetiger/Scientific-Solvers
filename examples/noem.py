"""Two paper problems and a reusable rectangular neural-operator element.

Run this example with NumPy and SciPy and one BLAS thread. Both teachers
generate local synthetic data. No model files or global labels are needed.
"""

from hashlib import sha256
from math import pi, sin, sqrt

from scientific_solvers.diffusion import Heat, Poisson
from scientific_solvers.elements import Conductivity
from scientific_solvers.fields import P1Field, P1Mesh
from scientific_solvers.neural.elements import LineNetwork, fit_line
from scientific_solvers.neural.patch import PatchNetwork, fit_patch
from scientific_solvers.numerical.bar import Segment, line_samples, solve_bar
from scientific_solvers.numerical.darcy import solve_darcy
from scientific_solvers.numerical.noem import patch_samples, solve_heat, solve_poisson


def quadratic(t: float) -> float:
    return 1 + 3 * t * (t - 1)


def periodic(t: float) -> float:
    return 0.8 + 0.5 * sin(4 * pi * t)


def train_line(law: Conductivity) -> LineNetwork:
    """Fit from independent unit-interval trace and source problems."""
    return fit_line(line_samples(law, seed=3701), seed=3701)


def bars() -> None:
    """Ouyang et al. (2026), quadratic middle element and periodic bar."""
    middle = Segment(1.0, quadratic, operator=train_line(quadratic))
    field, info = solve_bar((Segment(1.0), middle, Segment(1.0)), traction=0.1)
    print("FE / NOE / FE", field.values, "free gradient", info.residual)
    assert abs(field.values[2] - 0.1 * (1 + 4 * pi / (3 * sqrt(3)))) < 1e-6

    repeated = Segment(1 / 8, periodic, source=0.5, operator=train_line(periodic))
    field, info = solve_bar((repeated,) * 8, right=0.0)
    print("Eight NOEs", field.values, "value and slope in tile 3", field.sample(2, 0.5))
    assert abs(sum(info.reactions) + 0.5) < 1e-10


def rectangles(model: PatchNetwork) -> None:
    """Reuse the same weights across two physical problems and time steps."""
    width = 1.3
    k = 0.25
    mesh = P1Mesh(width, 32)
    # x fastest, bottom row first. Adjacent tiles share their whole trace.
    tiles = (1, 4, 5, 6, 9, 10)
    problem = Poisson(width, k, lambda x, y: 1 + x * y, lambda x, y: x - y)
    field, stats = solve_poisson(problem, mesh, patches=tiles, operator=model)
    assert stats.discrete_pass and stats.retained == stats.nodes - 49 * len(tiles)
    print("Poisson", stats.retained, "of", stats.nodes, "nodes", field.at(0.7, 0.6))

    heat = Heat(width, k, lambda x, y: sin(pi * x / width) * sin(pi * y))
    series, stats = solve_heat(
        P1Field(mesh, heat.project(mesh)),
        k,
        horizon=0.25,
        steps=48,
        intervals=4,
        patches=tiles,
        operator=model,
    )
    assert stats.discrete_pass and stats.network_calls == 1
    print("Heat", series.times, "full discrete defect", stats.full_defect)

    # Tile-wise constant permeability and two insulating walls.
    pressure, stats = solve_poisson(
        Poisson(width, 1.0, lambda x, y: 0.0, lambda x, y: 1 - x / width),
        mesh,
        patches=tiles,
        operator=model,
        materials=tuple(
            12.0 if i in (5, 10) else 3.0 if i in (6, 9) else 1.0 for i in range(16)
        ),
        fluxes=(("top", 0.0), ("bottom", 0.0)),
    )
    assert stats.discrete_pass
    print("Darcy pressure at center", pressure.at(width / 2, 0.5))

    # Coordinates are one half of those in the paper's 2 by 2 square.
    # Permeability is 1 / (0.1 + |pressure|) in the central square.
    center = (5, 6, 9, 10)
    flow, info = solve_darcy(
        lambda x, y: 2.5 - 5 * x,
        P1Mesh(1.0, 32),
        nonlinear=center,
        patches=center,
        operator=model,
    )
    assert info.elements.discrete_pass and abs(sum(info.outward_flux)) < 1e-8
    print("Nonlinear Darcy", flow.at(0.25, 0.5), "wall fluxes", info.outward_flux)
    print("Newton residuals", info.residuals)


if __name__ == "__main__":
    bars()
    network = fit_patch(patch_samples, seed=3702)
    raw = network.to_bytes()
    # In a later process retain this digest separately from the weight file.
    expected = sha256(raw).hexdigest()
    print("Patch weights", len(raw), "bytes", expected)
    rectangles(PatchNetwork.from_bytes(raw, sha256=expected))
