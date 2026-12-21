"""One-dimensional NOEM. Local shapes may be supplied by any frozen operator."""

from dataclasses import dataclass
from math import fsum
from random import Random

from .._checks import Row, count, number, positive, row
from ..elements import Conductivity, LineBasis, LineOperator, LineSamples, material_id


def uniform(t: float) -> float:
    """Unit material on a conventional segment."""
    return 1.0


def _quadrature(order: int) -> tuple[tuple[float, float], ...]:
    import numpy as np

    if not 4 <= count(order, "quadrature") <= 256:
        raise ValueError("Use 4 to 256 Gauss points.")
    xi, weights = np.polynomial.legendre.leggauss(order)
    return tuple(
        (float(x), float(w)) for x, w in zip((xi + 1) / 2, weights / 2, strict=True)
    )


def line_samples(
    law: Conductivity, *, seed: int, samples: int = 64, sites: int = 160
) -> LineSamples:
    """Generate local supervised values for −(k v′)′ = q on [0,1].

    Parameters
    ----------
    law
        Positive deterministic conductivity on the unit interval.
    seed
        Private local pseudo-random seed. Endpoint data and load are sampled
        uniformly in [-0.5, 0.5] and [-1, 1], respectively.
    samples, sites
        Independent problems and equally spaced interior observations.

    Returns
    -------
    LineSamples
        Physical values computed by integrating the flux once per cell
        with an eight-point Gauss rule. This is an offline teacher only.
    """
    key = material_id(law)
    rng = Random(count(seed, "seed", 0))
    n = count(sites, "sites", 3) + 1
    if n > 4097 or not 2 <= count(samples, "samples") <= 4096:
        raise ValueError("Unreasonable local sample dimensions.")
    gauss = _quadrature(8)
    a = [0.0]
    b = [0.0]
    for j in range(n):
        sites_and_weights = [((j + x) / n, w / n) for x, w in gauss]
        pairs = [
            (x, w / positive(law(x), "conductivity")) for x, w in sites_and_weights
        ]
        a.append(a[-1] + fsum(v for _, v in pairs))
        b.append(b[-1] + fsum(x * v for x, v in pairs))
    inputs = tuple(
        (rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), rng.uniform(-1, 1))
        for _ in range(samples)
    )
    values = []
    for left, right, q in inputs:
        flux = (right - left + q * b[-1]) / a[-1]
        values.append(tuple(left + flux * a[j] - q * b[j] for j in range(1, n)))
    return LineSamples(key, tuple(i / n for i in range(1, n)), inputs, tuple(values))


@dataclass(frozen=True, slots=True)
class Segment:
    """A P1 or neural element with physical length, local k(t) and constant f."""

    length: float
    law: Conductivity = uniform
    source: float = 0.0
    operator: LineOperator | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "length", positive(self.length, "element length"))
        object.__setattr__(self, "source", number(self.source, "source"))
        if not callable(self.law):
            raise TypeError("A local coefficient function is required.")
        if self.operator is not None:
            if not callable(self.operator) or self.operator.material != material_id(
                self.law
            ):
                raise ValueError("Operator and material differ.")
            if self.basis(0.0)[:2] != (0.0, 0.0) or self.basis(1.0)[:2] != (1.0, 0.0):
                raise ValueError("The learned basis violates the endpoint trace.")

    def basis(self, t: float) -> LineBasis:
        t = number(t, "local coordinate")
        if not 0 <= t <= 1:
            raise ValueError("Local coordinate outside [0,1].")
        p = (t, 0.0, 1.0, 0.0) if self.operator is None else self.operator(t)
        row(p, 4, "line shapes")
        return p


@dataclass(frozen=True, slots=True)
class LineField:
    """Shared nodal values and the actual local reconstruction, including slopes."""

    segments: tuple[Segment, ...]
    values: Row

    def __post_init__(self) -> None:
        if (
            type(self.segments) is not tuple
            or not self.segments
            or not all(isinstance(s, Segment) for s in self.segments)
        ):
            raise ValueError("Provide a nonempty tuple of segments.")
        row(self.values, len(self.segments) + 1, "line field")

    def sample(self, index: int, t: float) -> tuple[float, float]:
        """Get (value, physical derivative) from the indicated side of a joint."""
        part = self.segments[count(index, "segment index", 0)]
        p, s, dp, ds = part.basis(t)
        left, right = self.values[index : index + 2]
        q = part.length**2 * part.source
        value = (1 - p) * left + p * right + q * s
        gradient = ((right - left) * dp + q * ds) / part.length
        return number(value, "value"), number(gradient, "slope")


@dataclass(frozen=True, slots=True)
class LineStats:
    """Potential at equilibrium, free gradient, and external endpoint reactions."""

    energy: float
    residual: float
    reactions: tuple[float, float]


def solve_bar(
    segments: tuple[Segment, ...],
    *,
    left: float = 0.0,
    right: float | None = None,
    traction: float = 0.0,
    quadrature: int = 64,
) -> tuple[LineField, LineStats]:
    """Minimize the mixed energy with a prescribed left value.

    Parameters
    ----------
    segments
        Consecutive physical elements. Supply an operator to replace the
        linear interior by a learned shape. Every adjacent pair shares a node.
    left, right
        Prescribed values. Omit right for a natural right boundary.
    traction
        k u′ at the right boundary. Positive adds external work.
    quadrature
        Number of Gauss points per element for the energy and its variations.

    Returns
    -------
    LineField, LineStats
        A detached tuple of coefficients with local evaluators and diagnostics.
    """
    if (
        type(segments) is not tuple
        or not segments
        or not all(isinstance(e, Segment) for e in segments)
    ):
        raise ValueError("Provide a nonempty tuple of segments.")
    left = number(left, "left value")
    traction = number(traction, "traction")
    if right is not None:
        right = number(right, "right value")
        if traction:
            raise ValueError("Choose either a right value or a right traction.")
    rule = _quadrature(quadrature)
    n = len(segments)
    # The matrix has zero row sum on each element. Accumulate off-diagonal
    # magnitudes and both load entries, including the affine NOE correction.
    k = []
    load = [0.0] * (n + 1)
    constants = []
    for i, element in enumerate(segments):
        h, f = element.length, element.source
        a = b = c = 0.0
        for t, w in rule:
            p, s, dp, ds = element.basis(t)
            conductivity = positive(element.law(t), "conductivity")
            a += w * conductivity * dp**2 / h
            b += w * h * f * (p - conductivity * dp * ds)
            c += w * h**3 * f**2 * (0.5 * conductivity * ds**2 - s)
        k.append(positive(a, "element stiffness"))
        load[i] += h * f - b
        load[i + 1] += b
        constants.append(c)
    load[-1] += traction
    end = n + 1 if right is None else n
    diag = [k[i - 1] + (k[i] if i < n else 0.0) for i in range(1, end)]
    rhs = load[1:end]
    if rhs:
        rhs[0] += k[0] * left
        if right is not None:
            rhs[-1] += k[-1] * right
    for j in range(1, len(rhs)):
        scale = k[j] / positive(diag[j - 1], "Newton pivot")
        diag[j] -= scale * k[j]
        rhs[j] += scale * rhs[j - 1]
    result = [left] + [0.0] * (n - 1) + [right if right is not None else 0.0]
    for i in reversed(range(1, end)):
        term = k[i] * result[i + 1] if i + 1 < end else 0.0
        result[i] = (rhs[i - 1] + term) / positive(diag[i - 1], "Newton pivot")
    field = LineField(segments, tuple(result))
    gradient = [-v for v in load]
    energy = fsum(constants) - fsum(f * u for f, u in zip(load, result, strict=True))
    for j, stiffness in enumerate(k):
        inc = result[j + 1] - result[j]
        flux = stiffness * inc
        gradient[j] -= flux
        gradient[j + 1] += flux
        energy += 0.5 * flux * inc
    residual = max(map(abs, gradient[1:end]), default=0.0)
    return field, LineStats(
        number(energy, "energy"),
        number(residual, "residual"),
        (number(gradient[0], "left reaction"), number(gradient[-1], "right reaction")),
    )
