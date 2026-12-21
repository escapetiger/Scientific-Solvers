"""Run one or more fixed development examples and optionally export each field.

The product and the frozen research solver use separate import roots. Run
from the repository or from the root of the local demonstration archive.
"""

import argparse
import hashlib
import json
from pathlib import Path

FAMILIES = ("poisson", "heat", "transport")
METHODS = ("classical", "neural", "corrected", "hybrid")
CASES = ("id", "parameter", "condition", "geometry", "combined")


def parameters(family, case):
    # All examples are members of the declared deterministic stress grid.
    p = dict(A=0.5, beta=-0.25, L=1.5 if case in ("geometry", "combined") else 1.0)
    offset = 0.5 if case in ("condition", "combined") else 0.0
    shifted = case in ("parameter", "combined")
    if family == "transport":
        p.update(gamma=offset, phase=0.125, c=-2.0 if shifted else -1.25)
    else:
        shifted_k, base = (0.25, 0.5) if family == "poisson" else (0.2, 0.1)
        p.update(b=offset, kappa=shifted_k if shifted else base)
    return p


def solve(root, families, cases, methods):
    from bridge import run
    from matrix import POLICY
    from scientific_solvers.outcomes import _trace
    from src.scientific_solvers.neural.response import SpectralResponse

    raw = (root / "gate/policy.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != POLICY:
        raise ValueError("Wrong calibration digest")
    policy = json.loads(raw)
    for f in families:
        trusted = policy[f]["model"]
        model = None
        if methods != ["classical"]:
            model = SpectralResponse.from_bytes(
                (root / "fit" / f"{trusted}.json").read_bytes(), sha256=trusted
            )
        for case in cases:
            p = parameters(f, case)
            for method in methods:
                cutoff = policy[f]["cutoff"] if method == "hybrid" else None
                pred = None if method == "classical" else model
                result = run(f, p, method, pred, cutoff)
                yield dict(
                    family=f,
                    case=case,
                    parameters=p,
                    method=method,
                    model=result["model_sha256"],
                    field=result["field"],
                    **_trace(f, method, result),
                )


def evaluate(outputs, directory):
    from scientific_solvers.strategy import in_domain
    from score import assess, measurement

    print(
        f"{'Family':11}{'Case':11}{'Method':11}{'Action':12}{'Worst L2':>11}{'Limit':>9}   Verdict"
    )
    rows = []
    for r in outputs:
        f, p = r["family"], r["parameters"]
        profile = "id" if in_domain(f, p) else "ood"
        if (r["case"] == "id") != (profile == "id"):
            raise ValueError("Wrong example population")
        field = r.pop("field")
        metrics = None if field is None else measurement(f, p, field)
        row = assess(dict(r, profile=profile), metrics)
        error = "unknown" if row["error"] is None else f"{row['error']:.5%}"
        action = (
            "fallback"
            if r["fallback"]
            else "correction"
            if r["corrected"]
            else "direct"
            if r["direct"]
            else "-"
        )
        print(
            f"{f:11}{r['case']:11}{r['method']:11}{action:12}{error:>11}"
            f"{row['limit']:9.1%}   {row['validation']}"
        )
        if directory is not None and field is not None:
            filename = f"{f}-{r['case']}-{r['method']}.json"
            with (directory / filename).open("x") as file:
                print(
                    json.dumps(field, allow_nan=False, separators=(",", ":")), file=file
                )
            row["file"] = filename
        rows.append(row)
    if directory is not None:
        with (directory / "summary.json").open("x") as file:
            print(json.dumps(rows, indent=2, allow_nan=False), file=file)
    n = sum(r["passed"] for r in rows)
    print(
        f"{n}/{len(rows)} passed in development. Execution and assessment were separate."
    )
    if n != len(rows) or not rows:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("."), help="contains fit/ and gate/"
    )
    parser.add_argument("--family", choices=(*FAMILIES, "all"), default="all")
    parser.add_argument("--case", choices=(*CASES, "all"), default="all")
    parser.add_argument("--method", choices=(*METHODS, "all"), default="hybrid")
    parser.add_argument(
        "--save", type=Path, help="new directory for fields and metrics"
    )
    args = parser.parse_args()
    if args.save:
        args.save.mkdir()

    def choices(choice, items):
        return list(items) if choice == "all" else [choice]

    outputs = list(
        solve(
            args.root,
            choices(args.family, FAMILIES),
            choices(args.case, CASES),
            choices(args.method, METHODS),
        )
    )
    evaluate(outputs, args.save)


if __name__ == "__main__":
    main()
