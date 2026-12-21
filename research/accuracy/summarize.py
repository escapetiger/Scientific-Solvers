"""Audit completeness before reporting any comparison."""

import json
from pathlib import Path
from statistics import median


def summarize(rows):
    results = {}
    seen = set()
    for family in ("poisson", "heat", "transport"):
        for profile in ("id", "ood_parameter", "ood_condition", "ood_geometry"):
            ids = None
            for label in ("neural", "hybrid", "strict"):
                cell = [
                    r
                    for r in rows
                    if (r["family"], r["profile"], r["route"])
                    == (family, profile, label)
                ]
                current = {r["group"] for r in cell}
                if (
                    len(current) != 64
                    or len(cell) != 64
                    or current & seen
                    or (ids is not None and current != ids)
                ):
                    raise ValueError("Missing, duplicate or unpaired case")
                ids = current
                errors = []
                for r in cell:
                    m = r["metrics"]
                    e = m["primary"] if m else None
                    if e is not None:
                        if e != max(
                            m["relative"] if family == "poisson" else m["relative"][1:]
                        ):
                            raise ValueError("Wrong checkpoint")
                        errors.append(e)
                    ok = (
                        r["execution"] == "SUCCESS"
                        and e is not None
                        and e <= (0.05 if profile == "id" else 0.1)
                    )
                    if ok != r["passed"]:
                        raise ValueError("Wrong grade")
                results[f"{family}/{profile}/{label}"] = dict(
                    passed=sum(r["passed"] for r in cell),
                    measured=len(errors),
                    maximum=max(errors, default=None),
                    median_ms=1000 * median(r["seconds"] for r in cell),
                    corrections=sum(r["corrected"] for r in cell),
                    direct=sum(r["direct"] for r in cell),
                    fallback=sum(r["fallback"] for r in cell),
                )
            seen.update(ids)
    if len(rows) != 2304:
        raise ValueError("Unexpected rows")
    return results


if __name__ == "__main__":
    path = Path(".local/accuracy-01/rows.jsonl")
    print(
        json.dumps(
            summarize([json.loads(line) for line in path.read_text().splitlines()]),
            indent=2,
        )
    )
