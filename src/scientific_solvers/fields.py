"""Detached real binary64 observations. Geometry belongs to each field."""

from dataclasses import dataclass, field
from typing import Literal

from ._checks import Row as Row
from ._checks import axis, count, number, positive, row

type Vertex = tuple[float, float]
type Triangle = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class P1Mesh:
    """Uniform reference square with physical map (xi,y) -> (width*xi,y).

    Vertices are ordered by y then x. A right diagonal joins southwest and
    northeast. The reference-to-physical Jacobian determinant is width.
    """

    width: float
    subdivisions: int
    diagonal: Literal["right", "left"] = "right"
    vertices: tuple[Vertex, ...] = field(init=False, repr=False, compare=False)
    triangles: tuple[Triangle, ...] = field(init=False, repr=False, compare=False)
    boundary: tuple[int, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        n = count(self.subdivisions, "subdivisions", 2)
        object.__setattr__(self, "width", positive(self.width, "width"))
        if self.diagonal not in ("right", "left"):
            raise ValueError("Choose a right or left diagonal.")
        positive(self.width / (n * n), "cell determinant")
        vertices = tuple((i / n, j / n) for j in range(n + 1) for i in range(n + 1))
        boundary = tuple(
            k for k, (x, y) in enumerate(vertices) if x in (0.0, 1.0) or y in (0.0, 1.0)
        )
        cells: list[Triangle] = []
        for j in range(n):
            for i in range(n):
                a = j * (n + 1) + i
                b, c, d = a + 1, a + n + 1, a + n + 2
                cells.extend(
                    ((a, b, d), (a, d, c))
                    if self.diagonal == "right"
                    else ((a, b, c), (b, d, c))
                )
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "triangles", tuple(cells))
        object.__setattr__(self, "boundary", boundary)

    def physical(self, index: int) -> Vertex:
        """Map one node by its zero-based index to physical coordinates."""
        x, y = self.vertices[count(index, "node", 0)]
        return self.width * x, y


@dataclass(frozen=True, slots=True)
class P1Field:
    """One real value at each node on the declared continuous P1 mesh."""

    mesh: P1Mesh
    values: Row

    def __post_init__(self) -> None:
        if not isinstance(self.mesh, P1Mesh):
            raise TypeError("P1 mesh required.")
        row(self.values, len(self.mesh.vertices), "nodal values")

    def at(self, x: float, y: float) -> float:
        """Piecewise affine interpolation in physical coordinates, without extrapolation."""
        x, y = number(x, "x"), number(y, "y")
        if not 0 <= x <= self.mesh.width or not 0 <= y <= 1:
            raise ValueError("Outside physical domain.")
        n = self.mesh.subdivisions
        u, v = (x / self.mesh.width) * n, y * n
        i, j = min(n - 1, int(u)), min(n - 1, int(v))
        r, s = u - i, v - j
        k = j * (n + 1) + i
        a, b, c, d = (self.values[p] for p in (k, k + 1, k + n + 1, k + n + 2))
        if self.mesh.diagonal == "right":
            if r >= s:
                return (1 - r) * a + (r - s) * b + s * d
            return (1 - s) * a + r * d + (s - r) * c
        if r + s <= 1.0:
            return (1 - r - s) * a + r * b + s * c
        return (1 - s) * b + (r + s - 1) * d + (1 - r) * c


@dataclass(frozen=True, slots=True)
class P1Series:
    """Immutable nodal checkpoints [time, vertex] sharing one geometry."""

    mesh: P1Mesh
    times: Row
    values: tuple[Row, ...]

    def __post_init__(self) -> None:
        axis(self.times, "times")
        if type(self.values) is not tuple or len(self.values) != len(self.times):
            raise ValueError("Require one nodal row per checkpoint.")
        for values in self.values:
            P1Field(self.mesh, values)

    def at_time(self, time: float) -> P1Field:
        return P1Field(self.mesh, self.values[self.times.index(number(time, "time"))])
