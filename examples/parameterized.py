"""Solve three smooth parameterized problems on a CPU using the product alone.

Run as a module from the source distribution. FEM needs only NumPy and SciPy.
Pass --fit to add predictions using the selected development checkpoints.
"""

import argparse
from pathlib import Path

import numpy as np

from scientific_solvers import SpectralResponse, fem, guard_transport, make_mesh
from scientific_solvers.mesh import Array
from scientific_solvers.neural.propagation import dirichlet, transport_cells
from scientific_solvers.orchestrators import CheckedTransport

FINGERPRINTS = {
    "poisson": "681ce843794c4635e83f3e9731b013e6da1bfcebd09260f040a243ca3382d5b4",
    "heat": "1b3760e11d1ca54bab4a01c71073973df63fb7ae5e0d84dcebf408ccebdbcfd0",
    "transport": "ac0fe9c406220d69b6d3688f065c1e94b77f0c9d1a477ee3893b76a5982ea21f",
}
QUERIES = {
    "poisson": dict(A=0.5, beta=-0.25, L=1.5, b=0.25, kappa=0.25),
    "heat": dict(A=1.5, beta=0.25, L=1.25, b=0.5, kappa=0.2),
    "transport": dict(A=0.5, beta=0.0, L=1.5, gamma=0.5, c=-2.0, phase=0.125),
}
TIMES = (0.0, 0.0625, 0.125, 0.25)
FRAMES = [0, 1, 2, 4]
type Parameters = dict[str, float]


def checkpoint(directory: Path, family: str) -> SpectralResponse:
    fingerprint = FINGERPRINTS[family]
    return SpectralResponse.from_bytes(
        (directory / f"{fingerprint}.json").read_bytes(), sha256=fingerprint
    )


def rectangle(family: str, p: Parameters, sites: Array) -> Array:
    """Sample the forcing for Poisson or the initial temperature for heat."""
    x = sites[..., 0] / p["L"]
    y = sites[..., 1]
    a, b = p["A"], p["A"] * p["beta"]
    ambient = p["b"]
    if family == "poisson":
        a *= np.pi**2 * (1 + p["L"] ** -2)
        b *= np.pi**2 * (1 + 4 * p["L"] ** -2)
        ambient = 0.0
    elif family != "heat":
        raise ValueError("Choose poisson or heat.")
    u = np.sin(np.pi * y) * (a * np.sin(np.pi * x) + b * np.sin(2 * np.pi * x))
    return np.asarray(ambient + np.where((x == 1) | (y == 1), 0.0, u))


def periodic(p: Parameters, x: Array, *, intervals: int | None = None) -> Array:
    """Evaluate the physical input or its exact averages at cell midpoints."""
    harmonics = np.arange(1, 4)
    theta = 2 * np.pi * (x / p["L"] - p["phase"])
    weights = np.array([p["A"], p["A"] * p["beta"], p["gamma"]])
    if intervals is not None:
        weights *= np.sinc(harmonics / intervals)
    return np.asarray(np.sin(theta[..., None] * harmonics) @ weights)


def initial_averages(p: Parameters) -> Array:
    centers = (np.arange(512, dtype=np.float64) + 0.5) * (p["L"] / 512)
    return periodic(p, centers, intervals=512)


def predict(model: SpectralResponse, p: Parameters) -> Array:
    """Return one steady or four transient frames in the benchmark representation."""
    if model.family == "transport":
        data = initial_averages(p)
        return transport_cells(model, data, speed=p["c"], length=p["L"], times=TIMES)
    grid = np.linspace(0.0, 1.0, 33)
    sites = np.stack(np.meshgrid(p["L"] * grid, grid, indexing="ij"), axis=-1)
    result = dirichlet(
        model,
        rectangle(model.family, p, sites),
        kappa=p["kappa"],
        lengths=(p["L"], 1.0),
        trace=p["b"],
        times=TIMES if model.family == "heat" else None,
    )
    return result.reshape(len(result), -1)


def finite_elements(family: str, p: Parameters) -> tuple[Array, int]:
    """Independently solve the same physical problem and export comparable fields."""
    if family == "transport":
        mesh = make_mesh([(0.0, p["L"])], 512)
        dg = fem.Space(mesh, "L2", degree=1, periodic=(0,))
        initial = fem.project(dg, lambda x: periodic(p, x[..., 0]), degree=8)
        history = fem.transport(
            initial,
            [p["c"]],
            method="upwind",
            integrator="taylor",
            end=TIMES[-1],
            frames=5,
        )
        # The mean of a linear polynomial is the mean of its endpoints.
        return history.coefficients[FRAMES][:, dg.dofs].mean(axis=-1), history.steps
    mesh = make_mesh([(0.0, p["L"]), (0.0, 1.0)], 32)
    if family == "poisson":
        result = fem.poisson(
            mesh,
            lambda x: rectangle(family, p, x),
            conductivity=p["kappa"],
            dirichlet=p["b"],
        )
        nodes = result.field.space.nodes
        output = result.field.coefficients[None, :]
        steps = 0
    else:
        cg = fem.Space(mesh, "H1", degree=1)
        nodes = cg.nodes
        start = fem.Field(cg, rectangle(family, p, nodes))
        series = fem.heat(
            start,
            conductivity=p["kappa"],
            dirichlet=p["b"],
            dt=TIMES[-1] / 64,
            theta=1.0,
            end=TIMES[-1],
            frames=5,
        )
        output = series.coefficients[FRAMES]
        steps = series.steps
    return output[:, np.lexsort((nodes[:, 1], nodes[:, 0]))], steps


def checked_transport(p: Parameters, candidate: Array | None) -> CheckedTransport:
    """Check all four frames using physical input only. Run DG once if necessary."""
    return guard_transport(
        initial_averages(p),
        candidate,
        speed=p["c"],
        length=p["L"],
        times=TIMES,
        max_mode=3 if p["gamma"] else 2,
        limit=0.01 if p["gamma"] else 0.005,
        recover=lambda: finite_elements("transport", p)[0],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, help="directory with the three responses")
    parser.add_argument("--save", type=Path, help="new .npz file for the output arrays")
    args = parser.parse_args()
    outputs: dict[str, Array] = {"times": np.array(TIMES)}
    for family, p in QUERIES.items():
        field, steps = finite_elements(family, p)
        outputs[f"{family}_fem"] = field
        print(
            f"{family:10s} {len(field)} frame(s), {field.shape[1]} values, {steps} steps"
        )
        if args.fit is not None:
            learned = predict(checkpoint(args.fit, family), p)
            outputs[f"{family}_neural"] = learned
            print(
                f"           max absolute nodal or cell difference {np.max(np.abs(field - learned)):.6g}"
            )
            if family == "transport":
                decision = checked_transport(p, learned)
                outputs["transport_checked"] = decision.values
                outputs["transport_bounds"] = decision.bounds
                print(
                    f"           max estimated relative L2 {decision.bounds.max():.4%}, DG recovery {decision.recovered}"
                )
    if args.save:
        with args.save.open("xb") as f:
            np.savez_compressed(f, allow_pickle=False, **outputs)


if __name__ == "__main__":
    main()
