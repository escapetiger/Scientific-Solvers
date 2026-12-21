"""Recheck both native methods on the fixed development inputs with NumPy and SciPy."""

import argparse
import hashlib
import json
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from examples.parameterized import FINGERPRINTS, checkpoint, finite_elements, predict
from independent import physical

GROUPS = {
    "pilot": (96, "9d8e09d8294a17c7ecedceb978d55858651fcfa6c8b768915ab76b254ace921b"),
    "confirm-1": (
        768,
        "32571ac5fa5fe6375d36637c9ab92d4a2cd2c1d852287d1828789f3c19e47e9a",
    ),
    "replicate-1": (
        768,
        "13f60dbc4f17264396d7e4f777600b0430c7c0dd8d5332620b4e75aa176ca203",
    ),
    "corners": (
        1836,
        "cb16a939ffa1ed68ad57303904993febaab1f66e10194b5ffc65fe55453da121",
    ),
    "reference-1": (
        384,
        "c33b34f01b62ea1372131bf8add7b9a0f28c550f98ddfca2416e87d2690a2308",
    ),
}


def inputs(source, split):
    size, digest = GROUPS[split]
    data = (source / f"{split}.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Incorrect development inputs for {split}")
    cases = json.loads(data)
    if len(cases) != size or len({r["group"] for r in cases}) != size:
        raise ValueError(f"Missing or duplicate inputs for {split}")
    return cases


def measure(family, parameters, values):
    """The pinned groups have strictly positive reference norm at every frame."""
    frames = 1 if family == "poisson" else 4
    width = 512 if family == "transport" else 1089
    if values.shape != (frames, width) or not np.isfinite(values).all():
        raise ValueError("Missing or non-finite fields")
    errors = physical(family, parameters, values)
    if errors.shape != (frames,) or not np.isfinite(errors).all():
        raise ValueError("Unverified assessment")
    primary = errors[0] if family == "poisson" else max(errors[1:])
    return dict(relative=errors.tolist(), peak=float(primary))


def verify(root, splits, output):
    models = {f: checkpoint(root / "fit", f) for f in FINGERPRINTS}
    expected = sum(GROUPS[key][0] for key in splits)
    total = 0
    passed = 0
    print(
        "Cohort        Family      Population      Passed       FEM     Neural     Limit"
    )
    for split in splits:
        cells = defaultdict(list)
        for group in inputs(root / "groups", split):
            family, p = group["family"], group["parameters"]
            # Complete both predictions before consulting any analytic solutions.
            values, steps = finite_elements(family, p)
            learned = predict(models[family], p)
            fem = measure(family, p, values)
            neural = measure(family, p, learned)
            profile = group["profile"]
            limit = 0.005 if profile == "id" else 0.01
            ok = max(fem["peak"], neural["peak"]) <= limit
            cells[family, profile, limit].append((ok, fem["peak"], neural["peak"]))
            total += 1
            passed += ok
            if output is not None:
                item = dict(
                    split=split,
                    group=group["group"],
                    family=family,
                    profile=profile,
                    steps=steps,
                    model=models[family].fingerprint,
                    fem=fem,
                    neural=neural,
                    limit=limit,
                    passed=ok,
                )
                print(json.dumps(item, allow_nan=False), file=output)
        for (f, profile, cap), results in cells.items():
            ok, a, b = zip(*results, strict=True)
            print(
                f"{split:14}{f:12}{profile:15}{sum(ok):4}/{len(ok):<4}"
                f"{max(a):10.5%}{max(b):11.5%}{cap:10.1%}",
                flush=True,
            )
    print(f"{passed}/{expected} scheduled pairs passed the tighter development limits.")
    if not passed == total == expected or not expected:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("."), help="contains groups/ and fit/"
    )
    parser.add_argument("--full", action="store_true", help="include all five cohorts")
    parser.add_argument("--save", type=Path, help="new file for per-case JSON lines")
    args = parser.parse_args()
    with args.save.open("x") if args.save else nullcontext() as file:
        verify(args.root, list(GROUPS) if args.full else ["pilot"], file)
