"""Physical diffusion data on (0,width) x (0,1)."""

from collections.abc import Callable
from dataclasses import dataclass

from ._checks import positive
from .fields import P1Mesh

type Scalar = Callable[[float, float], float]


def zero(x: float, y: float) -> float:
    """Homogeneous Dirichlet data."""
    return 0.0


@dataclass(frozen=True, slots=True)
class Poisson:
    """-div(diffusion grad u) = forcing, with Dirichlet data on the whole boundary.

    Both functions take physical x and y. Keep callbacks deterministic.
    """

    width: float
    diffusion: float
    forcing: Scalar
    dirichlet: Scalar = zero

    def __post_init__(self) -> None:
        object.__setattr__(self, "width", positive(self.width, "width"))
        object.__setattr__(self, "diffusion", positive(self.diffusion, "diffusion"))
        if not callable(self.forcing) or not callable(self.dirichlet):
            raise TypeError("Expected physical forcing and boundary functions.")

    def check(self, mesh: P1Mesh) -> None:
        if not isinstance(mesh, P1Mesh) or mesh.width != self.width:
            raise ValueError("Mesh and domain widths must match.")


@dataclass(frozen=True, slots=True)
class Heat:
    """u_t = diffusion * Laplacian(u), fixed constant boundary and zero source."""

    width: float
    diffusion: float
    initial: Scalar
    boundary: float = 0.0

    def __post_init__(self) -> None:
        from ._checks import number

        object.__setattr__(self, "width", positive(self.width, "width"))
        object.__setattr__(self, "diffusion", positive(self.diffusion, "diffusion"))
        object.__setattr__(self, "boundary", number(self.boundary, "boundary"))
        if not callable(self.initial):
            raise TypeError("Expected initial data at physical coordinates.")

    def project(self, mesh: P1Mesh) -> tuple[float, ...]:
        """Interpolate at nodes. Snap boundary roundoff only."""
        from math import isclose

        from ._checks import number

        if not isinstance(mesh, P1Mesh) or mesh.width != self.width:
            raise ValueError("Incompatible heat domain.")
        values = [
            number(self.initial(*mesh.physical(i)), "initial value")
            for i in range(len(mesh.vertices))
        ]
        for i in mesh.boundary:
            if not isclose(values[i], self.boundary, rel_tol=1e-13, abs_tol=1e-13):
                raise ValueError("Initial state violates the prescribed heat boundary.")
            values[i] = self.boundary
        return tuple(values)
