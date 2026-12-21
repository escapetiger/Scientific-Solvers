"""Pure-Python checks for scalar controls and immutable CPU observations."""

import math

type Row = tuple[float, ...]


def number(value: object, name: str) -> float:
    """A parameter may be a Python float or an exactly representable integer."""
    if type(value) in (float, int) and isinstance(value, (float, int)):
        try:
            if math.isfinite(value) and float(value) == value:
                return float(value)
        except OverflowError:
            pass
    raise ValueError(f"{name} must be a finite binary64 scalar.")


def positive(value: object, name: str) -> float:
    scalar = number(value, name)
    if scalar <= 0.0:
        raise ValueError(f"{name} must be positive.")
    return scalar


def count(value: object, name: str, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return value


def polynomial_degree(value: int, minimum: int = 0, *, lobatto: bool = False) -> int:
    """Bound basis allocation before constructing any multi-index tables."""
    p = count(value, "polynomial degree", minimum)
    if lobatto:
        # A mass integral needs p+1 sites. Use the same rule budget as quadrature.
        if p + 1 > 2048:
            raise ValueError(
                "This polynomial degree needs more than 2048 quadrature points."
            )
        return p
    if p > 32:
        raise ValueError(
            "Polynomial degree exceeds the binary64 implementation limit of 32."
        )
    return p


def label(value: object, name: str) -> str:
    if type(value) is not str or not value.strip() or value != value.strip():
        raise ValueError(f"{name} must be a nonempty label without surrounding spaces.")
    return value


def row(values: Row, size: int, name: str) -> Row:
    """Never iterate a live backend object or silently cast array values."""
    if (
        type(values) is not tuple
        or len(values) != size
        or any(type(v) is not float or not math.isfinite(v) for v in values)
    ):
        raise ValueError(f"{name} must contain {size} finite Python floats in a tuple.")
    return values


def axis(values: Row, name: str, minimum: int = 2) -> None:
    if (
        type(values) is not tuple
        or len(values) < minimum
        or row(values, len(values), name)[0] != 0.0
        or any(b <= a for a, b in zip(values, values[1:]))
    ):
        raise ValueError(f"{name} must increase strictly from zero.")
