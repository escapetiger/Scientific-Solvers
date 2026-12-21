"""An offline, rational upper envelope for the direct learned card operator.

The mathematical object has the exact dyadic weights of the checkpoint.
The calculation excludes floating-point execution and the hybrid corrections.
It never uses evaluation queries. See analysis.md for the assumptions and proof.
"""

import argparse
import json
from fractions import Fraction as Q
from math import factorial, isqrt
from pathlib import Path

from scientific_solvers.neural.response import SpectralResponse

TANH_EPS = Q(1, 10**18)
SECTIONS = 1024


def root_upper(a):
    """Round a nonnegative rational square root upwards."""
    scale = 10**20
    return Q(isqrt(a.numerator * scale**2 // a.denominator) + 1, scale)


def atan_inverse(q):
    """An even number of terms is a lower bound. The next term bounds the tail."""
    lower = sum(Q((-1) ** i, (2 * i + 1) * q ** (2 * i + 1)) for i in range(16))
    return lower, lower + Q(1, 33 * q**33)


def pi_interval():
    a, b = atan_inverse(5)
    c, d = atan_inverse(239)
    return 16 * a - 4 * d, 16 * b - 4 * c


PI, PI_HIGH = pi_interval()


def tanh_approx(y):
    """A rational within TANH_EPS. All intermediate rounding is outwards."""
    if abs(y) > Q(5, 2):
        raise ValueError("Hidden argument outside the enclosed interval")
    scale = 10**26
    low = int(2 * abs(y) * scale)
    high = low + 1
    lower = upper = a = b = scale
    for j in range(1, 41):
        a = (a * low) // (scale * j)
        b = -((-b * high) // (scale * j))
        lower += a
        upper += b
    # Uniform ratio below 1/2 for all terms following order 41.
    upper += 2 * (-((-b * high) // (scale * 41)))
    bottom = ((lower - scale) * scale) // (lower + scale)
    top = -((-(upper - scale) * scale) // (upper + scale))
    if not (0 <= bottom <= top <= scale and Q(top - bottom, scale) <= TANH_EPS):
        raise ArithmeticError("Tanh enclosure is too wide")
    return Q(bottom if y >= 0 else -bottom, scale)


def nodes(family, slopes, centers, rows, x):
    """Residual and first derivative at x, using rational approximations to tanh."""
    gain = list(rows[0])
    first = [Q(0)] * len(gain)
    second = first.copy()
    for a, b, w in zip(slopes, centers, rows[1:], strict=True):
        t = tanh_approx(a * (x - b))
        d = a * (1 - t * t)
        for i, v in enumerate(w):
            gain[i] += v * t
            first[i] += v * d
            second[i] -= 2 * v * a * t * d
    if family == "poisson":
        return abs((1 + x) * gain[0] - 1), abs(gain[0] + (1 + x) * first[0])

    scale = Q(1, 2) if family == "heat" else Q(1, 4)
    h = [scale * x * g for g in gain]
    h[0] += 1
    dh = [scale * (g + x * d) for g, d in zip(gain, first, strict=True)]
    ddh = [scale * (2 * d + x * z) for d, z in zip(first, second, strict=True)]
    if family == "heat":
        return abs(dh[0] + h[0] / 2), abs(ddh[0] + dh[0] / 2)

    def defect(y, dy):
        return abs(dy[0] - PI * y[1] / 2) + abs(dy[1] + PI * y[0] / 2)

    return defect(h, dh), defect(dh, ddh)


def enclose(model):
    """Cubic Hermite bounds on the residual in every subinterval of [0,1]."""
    slopes = list(map(Q, model.slopes.tolist()))
    centers = list(map(Q, model.centers.tolist()))
    rows = [list(map(Q, r)) for r in model.readout.tolist()]
    if max(map(abs, slopes)) > Q(5, 2) or not all(0 <= c <= 1 for c in centers):
        raise ValueError("Unexpected feature scales")
    weight = sum(abs(v) for row in rows for v in row)
    # The following uniform cushions cover the error of the node calculations.
    if weight > 100000 or PI_HIGH - PI > Q(1, 10**20) or PI_HIGH >= Q(22, 7):
        raise ValueError("Recompute node error allowances for these weights")
    eps = Q(1, 10**10)

    def bound(order):
        # Polynomial coefficient sum for derivatives of tanh is <= 2^j j!
        return (
            (2**order)
            * factorial(order)
            * sum(
                abs(a) ** order * sum(map(abs, w))
                for a, w in zip(slopes, rows[1:], strict=True)
            )
        )

    if model.family == "poisson":
        fourth = 2 * bound(4) + 4 * bound(3)
    else:

        def step(j):
            return (bound(j) + j * bound(j - 1)) / 2

        fourth = step(5) + 2 * step(4)

    h = Q(1, SECTIONS)
    remainder = h**4 * fourth / 384
    bounds = []
    left, dl = nodes(model.family, slopes, centers, rows, Q(0))
    for j in range(1, SECTIONS + 1):
        right, dr = nodes(model.family, slopes, centers, rows, j * h)
        bounds.append(max(left, right) + eps + h * (max(dl, dr) + eps) / 4 + remainder)
        left, dl = right, dr
    if model.family == "poisson":
        return max(bounds), max(bounds), remainder
    # Duhamel on a contractive scalar or unitary complex evolution.
    integral = h * sum(bounds)
    if integral >= 1:
        raise ArithmeticError("No useful contraction estimate")
    # At most five heat steps with exp(2.5)<13. Unit normalization
    # doubles the transport error at most, as does optional squaring.
    gain = (65 if model.family == "heat" else 4) * integral
    return integral, gain, remainder


def triangle(m):
    """Relative P1 interpolation error bound for sin(m*pi*x)*sin(pi*y)."""

    def moment(d):
        a, b, c = m * m, 1, d * d
        return a * a + b * b + c * c + a * b + b * c + c * a

    return (PI_HIGH / 32) ** 2 * root_upper(Q(moment(m - 1) + moment(m + 1), 720))


def rounded(value):
    """Return a decimal rounded up to 12 places, as text for the record."""
    n = -((-value.numerator * 10**12) // value.denominator)
    return f"{n // 10**12}.{n % 10**12:012d}"


def envelope(models):
    trials = json.loads((models / "fit.json").read_text())
    out = {}
    for family in ("poisson", "heat", "transport"):
        key = trials[family]["selected"]
        model = SpectralResponse.from_bytes(
            (models / f"{key}.json").read_bytes(), sha256=key
        )
        if family != model.family:
            raise ValueError("Wrong family")
        local, gain, remainder = enclose(model)
        record = dict(
            model=key,
            local=rounded(local),
            gain=rounded(gain),
            hermite=rounded(remainder),
        )
        for kind in ("base", "third"):
            if family == "transport":
                ratio = Q(20, 17) if kind == "base" else Q(5)
                interpolation = PI_HIGH / 512 * root_upper(ratio / 3)
                total = gain + interpolation
            else:
                interpolation = triangle(1) + triangle(2) / 4
                total = gain + (1 + gain) * interpolation
            record[kind] = dict(
                representation=rounded(interpolation), total=rounded(total)
            )
        out[family] = record
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path)
    print(json.dumps(envelope(parser.parse_args().models), indent=2))
