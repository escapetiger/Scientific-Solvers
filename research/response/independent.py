"""Cross-check full-grid product inference and continuous errors independently."""

import argparse
import hashlib
import json
from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np

from scientific_solvers.neural.propagation import dirichlet, transport_cells
from scientific_solvers.neural.response import SpectralResponse

T = np.array([0.0, 1 / 16, 1 / 8, 1 / 4])
N = 32


def load(models, family):
    key = json.loads((models / "fit.json").read_text())[family]["selected"]
    return SpectralResponse.from_bytes(
        (models / f"{key}.json").read_bytes(), sha256=key
    )


def product(model, p):
    """Use only the package and grid data, independently of the archived bridge."""
    length = p["L"]
    if model.family == "transport":
        # Integrate the supplied initial waveform by a separate Gauss rule.
        xi, w = np.polynomial.legendre.leggauss(5)
        points = (np.arange(512)[:, None] + (1 + xi) / 2) / 512
        theta = 2 * np.pi * (points - p["phase"])
        values = p["A"] * (np.sin(theta) + p["beta"] * np.sin(2 * theta)) + p[
            "gamma"
        ] * np.sin(3 * theta)
        return transport_cells(
            model, values @ (w / 2), speed=p["c"], length=length, times=T
        )
    x = np.arange(N + 1) * np.pi / N
    modes = np.array([1.0, 2.0])
    coeff = p["A"] * np.array([1.0, p["beta"]])
    heat = model.family == "heat"
    if not heat:
        coeff *= np.pi**2 * (1 + (modes / length) ** 2)
    field = np.outer(np.sin(np.outer(x, modes)) @ coeff, np.sin(x))
    field[[0, -1]] = 0.0
    field[:, [0, -1]] = 0.0
    if heat:
        field += p["b"]
    result = dirichlet(
        model,
        field,
        lengths=(length, 1.0),
        kappa=p["kappa"],
        trace=p["b"],
        times=T if heat else None,
    )
    return result.reshape(len(result), -1)


@cache
def triangulation():
    i, j = np.indices((N, N))
    a = (i * (N + 1) + j).ravel()
    cells = np.vstack(
        (
            np.column_stack((a, a + 1, a + N + 2)),
            np.column_stack((a, a + N + 1, a + N + 2)),
        )
    )
    ids = np.arange((N + 1) ** 2)
    points = np.column_stack((ids // (N + 1), ids % (N + 1))) / N
    return cells, points


@cache
def gram():
    # Build the cross terms of the two interpolation remainders against
    # every P1 basis function once, on an independent degree-10 tensor rule.
    cells, points = triangulation()
    a, w = np.polynomial.legendre.leggauss(10)
    r, s = np.meshgrid((a + 1) / 2, (a + 1) / 2)
    bary = np.column_stack(
        (r.ravel(), ((1 - r) * s).ravel(), ((1 - r) * (1 - s)).ravel())
    )
    weight = (np.outer(w, w) * (1 - r)).ravel() / (4 * N * N)

    def basis(xy):
        return np.sin(np.pi * xy[..., 0:1] * np.array([1.0, 2.0])) * np.sin(
            np.pi * xy[..., 1:]
        )

    nodal = basis(points)
    diff = bary @ nodal[cells] - basis(bary @ points[cells])
    cross = np.zeros_like(nodal)
    np.add.at(cross, cells, bary.T @ (diff * weight[:, None]))
    gram2 = np.einsum("q,cqi,cqj->ij", weight, diff, diff)
    return nodal, cross, gram2


def norm2(values, family):
    if family == "transport":
        return np.mean(values**2, axis=1)
    cells, _ = triangulation()
    # A P1 triangle mass matrix has diagonal area/6 and off diagonal area/12.
    local = values[:, cells]
    return np.sum(local.sum(axis=-1) ** 2 + (local**2).sum(axis=-1), axis=1) / (
        24 * N * N
    )


def physical(family, p, values):
    if family == "transport":
        modes = np.arange(1, 4)
        weight = np.array([p["A"], p["A"] * p["beta"], p["gamma"]])
        xi = np.arange(513) / 512
        angle = 2 * np.pi * (xi - p["phase"] - p["c"] * T[:, None] / p["L"])
        primitive = -np.cos(angle[:, :, None] * modes) @ (weight / (modes * 2 * np.pi))
        avg = 512 * np.diff(primitive, axis=1)
        projection = np.sum(weight**2 * (1 - np.sinc(modes / 512) ** 2) / 2)
        return np.sqrt(
            (norm2(values - avg, family) + projection) / np.sum(weight**2 / 2)
        )
    basis, cross, gram2 = gram()
    if family == "poisson":
        amplitude = p["A"] * np.array([[1.0, p["beta"]]]) / p["kappa"]
    else:
        rates = p["kappa"] * (np.pi**2 + (np.pi * np.arange(1, 3) / p["L"]) ** 2)
        amplitude = np.exp(-T[:, None] * rates) * np.array([p["A"], p["A"] * p["beta"]])
    err = values - p["b"] - amplitude @ basis.T
    squared = (
        norm2(err, family)
        + 2 * np.sum((err @ cross) * amplitude, axis=1)
        + np.sum((amplitude @ gram2) * amplitude, axis=1)
    )
    denominator = (
        p["b"] ** 2
        + 8 * p["b"] * amplitude[:, 0] / np.pi**2
        + np.sum(amplitude**2, axis=1) / 4
    )
    return np.sqrt(squared / denominator)


def canonical(source, uid, family, p):
    data = (source / uid).read_bytes()
    if hashlib.sha256(data).hexdigest() != uid:
        raise ValueError("Field bytes differ")
    record = json.loads(data)
    if record["times"] != ([] if family == "poisson" else T.tolist()):
        raise ValueError("Times changed")
    val = np.array(record["values"])
    if family == "transport":
        if not np.allclose(
            record["edges"], np.linspace(0, p["L"], 513), rtol=0, atol=2e-14
        ):
            raise ValueError("Wrong physical edges")
        return val
    coords = np.array(record["coordinates"])
    ix = np.rint(N * coords).astype(int)
    ids = ix[:, 0] * (N + 1) + ix[:, 1]
    cells, points = triangulation()
    if not np.allclose(points[ids], coords, rtol=0, atol=2e-14) or np.unique(
        ids
    ).size != len(points):
        raise ValueError("Wrong coordinates")

    def keys(t):
        return np.sort(np.sort(t, axis=1) @ np.array([1, 2000, 4_000_000]))

    if not np.array_equal(keys(cells), keys(ids[np.asarray(record["triangles"])])):
        raise ValueError("Wrong P1 connectivity")
    return val[:, np.argsort(ids)]


def check(root, experiment, limits):
    calls = root / experiment
    plan = json.loads((calls / "plan.json").read_text())
    groups = json.loads((root / "groups" / (plan["split"] + ".json")).read_text())
    selected = 1 if plan["experiment"] == "confirm-1" else 0
    models = {f: load(root / "fit", f) for f in ("poisson", "heat", "transport")}
    expected = {"neural", "hybrid"}
    if plan["experiment"] != "corners":
        expected.update(("prior", "corrected", "classical"))
    by_group = defaultdict(dict)
    for line in (root / (experiment + "-scores.jsonl")).read_text().splitlines():
        row = json.loads(line)
        if row["repeat"] != (0 if row["route"] == "prior" else selected):
            continue
        target = by_group[row["group"]]
        if row["route"] in target or row["execution"] != "SUCCESS":
            raise ValueError("Repeated or unavailable primary output")
        target[row["route"]] = row
    checks = []
    for g in groups:
        family, p = g["family"], g["parameters"]
        rows = by_group.pop(g["group"])
        if set(rows) != expected:
            raise ValueError("Unpaired query")
        pred = product(models[family], p)
        fields = {}
        gap = 0.0
        for method, r in rows.items():
            field = canonical(calls / "fields", r["field"], family, p)
            measured = physical(family, p, field)
            if not np.isfinite(measured).all():
                raise ArithmeticError("Undefined independent error")
            gap = max(gap, float(np.max(np.abs(measured - r["metrics"]["relative"]))))
            fields[method] = field
        delta = float(np.max(np.abs(pred - fields["neural"])))
        kind = "third" if p.get("gamma", 0) else "base"
        upper = float(limits[family][kind]["total"])
        if (
            models[family].fingerprint != limits[family]["model"]
            or rows["neural"]["model"] != models[family].fingerprint
        ):
            raise ValueError("Mismatched trained response")
        discrepancy = np.sqrt(
            norm2(fields["hybrid"] - pred, family) / norm2(pred, family)
        )
        bound = float(np.max(upper + (1 + upper) * discrepancy))
        actual = float(np.max(physical(family, p, pred)))
        if not (
            delta < 1e-10
            and gap < 1e-10
            and actual <= upper
            and rows["hybrid"]["error"] <= bound
            and bound <= rows["hybrid"]["limit"]
        ):
            raise AssertionError((g["group"], delta, gap, upper, actual, bound))
        checks.append(
            dict(
                group=g["group"],
                family=family,
                profile=g["profile"],
                product_error=actual,
                delta=delta,
                gap=gap,
                hybrid_check=bound,
            )
        )
    if by_group:
        raise ValueError("Unexpected group")
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("envelope", type=Path)
    parser.add_argument("experiment")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    checks = check(args.root, args.experiment, json.loads(args.envelope.read_text()))
    with args.out.open("x") as f:
        for record in checks:
            print(json.dumps(record, allow_nan=False), file=f)
    for fam in ("poisson", "heat", "transport"):
        selected = [c for c in checks if c["family"] == fam]
        print(
            fam,
            len(selected),
            {
                k: max(c[k] for c in selected)
                for k in ("product_error", "delta", "gap", "hybrid_check")
            },
        )
