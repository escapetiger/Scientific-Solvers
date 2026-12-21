"""One trained neural element for conduction around one to 100 insulated holes.

Use --rows 3 --vtk plate.vtk to inspect temperature and flux in a VTK viewer.
Only NumPy and SciPy are needed to run the example.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from scientific_solvers.neural.ring import RingNetwork, fit_ring
from scientific_solvers.numerical.noem import ElementStats
from scientific_solvers.numerical.perforated import (
    PlateField,
    ring_samples,
    solve_plate,
)


def walls(x: float, y: float) -> float:
    """Dirichlet data on the left and right walls, respectively."""
    return 1.0 if x == 0.0 else -1.0


def write_vtk(path: Path, plate: PlateField, *, neural: bool) -> None:
    """Write all physical triangles, temperatures and exact element heat fluxes."""
    n = len(plate.vertices)
    m = len(plate.triangles)
    with path.open("x", encoding="ascii", newline="\n") as f:
        f.write(
            "# vtk DataFile Version 4.2\nInsulated openings\nASCII\nDATASET UNSTRUCTURED_GRID\n"
        )
        f.write(f"POINTS {n} double\n")
        for x, y in plate.vertices:
            f.write(f"{x} {y} 0\n")
        f.write(f"CELLS {m} {4 * m}\n")
        for i, j, k in plate.triangles:
            f.write(f"3 {i} {j} {k}\n")
        f.write(f"CELL_TYPES {m}\n" + "5\n" * m)
        f.write(f"POINT_DATA {n}\nSCALARS temperature double 1\nLOOKUP_TABLE default\n")
        for u in plate.values:
            f.write(f"{u}\n")
        f.write(f"CELL_DATA {m}\nSCALARS neural_element int 1\nLOOKUP_TABLE default\n")
        for i in range(m):
            f.write("1\n" if neural and i >= plate.exterior_triangles else "0\n")
        f.write("VECTORS heat_flux double\n")
        for i, j, k in plate.triangles:
            x, y = plate.vertices[i]
            a, b = plate.vertices[j]
            c, d = plate.vertices[k]
            v, w = plate.values[j] - plate.values[i], plate.values[k] - plate.values[i]
            det = (a - x) * (d - y) - (c - x) * (b - y)
            # q = -grad u at unit conductivity.
            f.write(
                f"{(w * (b - y) - v * (d - y)) / det} {(v * (c - x) - w * (a - x)) / det} 0\n"
            )


def write_report(
    path: Path,
    plate: PlateField,
    stats: ElementStats,
    control: PlateField,
    full: ElementStats,
) -> None:
    """Save a self-contained field comparison. Only numeric data enters the HTML."""
    if plate.triangles != control.triangles or plate.vertices != control.vertices:
        raise ValueError("Both runs need identical physical meshes.")
    if not (
        stats.discrete_pass
        and full.discrete_pass
        and stats.neural_elements
        and full.neural_elements == 0
    ):
        raise ValueError("Use checked NOEM and P1 results in that order.")
    data = json.dumps(
        dict(
            size=plate.width,
            points=plate.vertices,
            cells=plate.triangles,
            values=plate.values,
            reference=control.values,
            outer=plate.exterior_triangles,
            reduced=stats.free,
            original=full.free,
            holes=stats.neural_elements,
            defect=stats.full_defect,
        ),
        allow_nan=False,
        separators=(",", ":"),
    )
    html = Path(__file__).with_name("plate.html").read_text(encoding="utf-8")
    if html.count("__PLATE_DATA__") != 1:
        raise ValueError("Missing or repeated plate data slot.")
    with path.open("x", encoding="utf-8") as file:
        file.write(html.replace("__PLATE_DATA__", data.replace("<", "\\u003c")))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=range(1, 11), default=3)
    parser.add_argument("--vtk", type=Path, help="New output file, never overwritten")
    parser.add_argument(
        "--html", type=Path, help="New offline comparison with a matched P1 solve"
    )
    args = parser.parse_args()
    network = fit_ring(ring_samples(seed=3703), seed=3703)
    raw = network.to_bytes()
    key = sha256(raw).hexdigest()
    frozen = RingNetwork.from_bytes(raw, sha256=key)
    for count in sorted({1, args.rows}):
        field, stats = solve_plate(walls, holes_per_axis=count, operator=frozen)
        if not stats.discrete_pass:
            raise ArithmeticError("Discrete checks failed.")
        print(
            f"{count**2} openings, {stats.free} free unknowns, full defect {stats.full_defect:.3g}, model {key}"
        )
        if count == args.rows and args.vtk is not None:
            write_vtk(args.vtk, field, neural=True)
        if count == args.rows and args.html is not None:
            control, full = solve_plate(walls, holes_per_axis=count)
            write_report(args.html, field, stats, control, full)


if __name__ == "__main__":
    main()
