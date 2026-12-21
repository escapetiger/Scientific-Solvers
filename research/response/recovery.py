"""Run a complete partitioned transport example with a single DG recovery budget."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from demo import CASES, parameters
from guard import TESTS
from review import POLICY, digest, read, require


def propose(root, case, states):
    """The isolated study process supplies candidates but never grades them."""
    from guard import candidate
    from src.scientific_solvers.neural.response import SpectralResponse

    policy = root / "gate/policy.json"
    require(digest(policy) == POLICY, "Unrecognized calibration")
    gate = read(policy)["transport"]
    uid = gate["model"]
    model = SpectralResponse.from_bytes(
        (root / f"fit/{uid}.json").read_bytes(), sha256=uid
    )
    p = parameters("transport", case)
    for state in states:
        v, info = candidate(p, model, gate["cutoff"], state)
        row = dict(
            state=state,
            parameters=p,
            model=uid,
            attempt=info,
            candidate=None if v is None else v.tolist(),
        )
        print(json.dumps(row, allow_nan=False))


def demonstrate(args, states):
    from examples.parameterized import TIMES, checked_transport
    from independent import physical

    # Only the subprocess loads the original partition solver. Its parameters
    # are fixed examples from the stress grid. No reference is passed between stages.
    cmd = [
        sys.executable,
        "-B",
        str(Path(__file__).resolve()),
        "--propose",
        "--case",
        args.case,
        "--state",
        args.state,
        "--root",
        str(args.root),
    ]
    repo = Path(__file__).resolve().parents[2]
    imports = os.pathsep.join((str(args.study.resolve()), str(repo)))
    child = subprocess.run(
        cmd,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        env={**os.environ, "PYTHONPATH": imports},
        timeout=210,
    )
    rows = list(map(json.loads, child.stdout.splitlines()))
    for r, state in zip(rows, states, strict=True):
        p = r["parameters"]
        require(
            r["state"] == state and p == parameters("transport", args.case),
            "Wrong query",
        )
        chosen = checked_transport(p, r["candidate"])
        r.update(
            recovered=chosen.recovered,
            bounds=chosen.bounds.tolist(),
            proposal_bounds=(
                None
                if chosen.proposal_bounds is None
                else chosen.proposal_bounds.tolist()
            ),
            values=chosen.values.tolist(),
            times=TIMES,
        )
    print(f"Periodic transport, {args.case} input, 512 physical cell averages")
    print(f"{'Provider':14} {'Recovery':12} {'Bound':>11} {'Measured':>11}  Verdict")
    for r in rows:
        errors = physical("transport", r["parameters"], np.array(r["values"]))
        limit = 0.01 if r["parameters"]["gamma"] else 0.005
        passed = bool(
            np.all(errors <= limit) and np.all(errors <= np.array(r["bounds"]) + 1e-10)
        )
        r.update(limit=limit, relative=errors.tolist(), passed=passed)
        action = "DG P1" if r["recovered"] else "none"
        print(
            f"{r['state']:14} {action:12} {max(r['bounds']):11.5%} "
            f"{max(errors[1:]):11.5%}  {'PASS' if passed else 'FAIL'}"
        )
    if args.save:
        with args.save.open("x") as f:
            print(json.dumps(rows, allow_nan=False), file=f)
    if not all(r["passed"] for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("."), help="contains fit/ and gate/"
    )
    parser.add_argument(
        "--study",
        type=Path,
        default=Path("study"),
        help="directory of archived study modules",
    )
    parser.add_argument("--case", choices=CASES, default="combined")
    parser.add_argument("--state", choices=(*TESTS, "all"), default="all")
    parser.add_argument(
        "--save", type=Path, help="new JSON file with trajectories and measurements"
    )
    parser.add_argument("--propose", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    states = TESTS if args.state == "all" else (args.state,)
    if args.propose:
        propose(args.root, args.case, states)
    else:
        demonstrate(args, states)
