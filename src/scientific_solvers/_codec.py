"""Strict canonical JSON. Only data with a known schema enters from bytes."""

import hashlib
import json
import re
from typing import Any


def encode(value: object) -> bytes:
    return (
        json.dumps(
            value,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        + "\n"
    ).encode("ascii")


def decode(data: bytes) -> Any:
    if type(data) is not bytes:
        raise TypeError("Expected bytes.")
    try:
        value = json.loads(data.decode("ascii"))
        if encode(value) != data:
            raise ValueError("Expected canonical JSON without duplicate keys.")
    except (RecursionError, ValueError, OverflowError) as exc:
        raise ValueError("Invalid canonical data.") from exc
    return value


def mapping(value: object, *names: str) -> dict[str, Any]:
    if type(value) is not dict or set(value) != set(names):
        raise ValueError(f"Expected exactly {names}.")
    return value


def sequence(value: object) -> list[Any]:
    if type(value) is not list:
        raise ValueError("Expected a JSON array.")
    return value


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def identity(value: object) -> str:
    if type(value) is not str or re.fullmatch(r"[a-f0-9]{64}", value) is None:
        raise ValueError("Expected a lowercase SHA-256 identity.")
    return value


def verified(data: bytes, expected: str) -> bytes:
    if digest(data) != identity(expected):
        raise ValueError("Content digest mismatch.")
    return data
