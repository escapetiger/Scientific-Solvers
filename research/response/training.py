"""Fit only on independent ID fields. Validation chooses width before calibration."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.fft import dstn

from scientific_solvers.neural.response import SpectralResponse, fit_response

FAMILIES = ("poisson", "heat", "transport")
TRAIN = "594aba7fa11ca87e65cf2ccafb4424154092f7cbcb8d4409e2b37fb1a3598db1"
VALIDATION = "39847a0159159724fa6f81399164a82996e36c8954afc5ae29c2720c8c6b082a"
TIMES = np.array([0.0, 0.0625, 0.125, 0.25])


def observations(family, p):
    """Project independent physical training snapshots. No new harmonics in training."""
    modes = np.arange(1, 3)
    if p["L"] != 1 or p.get("b", 0) != 0 or p.get("gamma", 0) != 0:
        raise ValueError("ID fields only")
    if family == "transport":
        edges = np.linspace(0, 1, 513)
        cycles = edges[None, :] - p["phase"] - TIMES[:, None] * p["c"]
        # Antiderivatives give cell averages of translated training inputs.
        primitive = (
            -p["A"]
            * (
                np.cos(2 * np.pi * cycles)
                + 0.5 * p["beta"] * np.cos(4 * np.pi * cycles)
            )
            / (2 * np.pi)
        )
        fields = 512 * np.diff(primitive, axis=1)
        coeff = np.fft.rfft(fields, norm="forward")[:, 1:3]
        valid = np.abs(coeff[0]) >= 1e-10
        z = TIMES[1:, None] * p["c"] * modes[None, valid]
        ratio = (coeff[1:, valid] / coeff[0, valid]).ravel()
        return z.ravel(), np.column_stack((ratio.real, ratio.imag))

    x = np.arange(1, 32) / 32
    waves = np.sin(np.pi * modes[:, None, None] * x[None, :, None]) * np.sin(np.pi * x)
    lam = np.pi**2 * (1 + modes**2)
    amplitude = p["A"] * np.array([1.0, p["beta"]])
    if family == "poisson":
        args = p["kappa"] * lam[None, :]
        data = np.vstack((amplitude * lam, amplitude / p["kappa"]))
    else:
        args = p["kappa"] * lam * TIMES[1:, None]
        data = amplitude * np.exp(-p["kappa"] * lam * TIMES[:, None])
    fields = np.einsum("tm,mij->tij", data, waves)
    coeff = dstn(fields, type=1, axes=(1, 2), norm="ortho")[:, :2, 0]
    valid = np.abs(coeff[0]) >= 1e-10
    return args[:, valid].ravel(), (coeff[1:, valid] / coeff[0, valid]).reshape(-1, 1)


def samples(source, family, role):
    expected = {"train": TRAIN, "validation": VALIDATION}[role]
    raw = (source / f"{role}.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Incorrect training or validation roster")
    obs = [
        observations(family, r["parameters"])
        for r in json.loads(raw)
        if r["family"] == family
    ]
    args = np.concatenate([a for a, _ in obs])
    targets = np.concatenate([g for _, g in obs])
    if role == "train" and family != "poisson":
        short = np.abs(args) <= (0.25 if family == "transport" else 0.5)
        return args[short], targets[short]
    return args, targets


def fit(source, target):
    target.mkdir()
    report = {}
    for family in FAMILIES:
        start = perf_counter()
        args, targets = samples(source, family, "train")
        data_time = perf_counter() - start
        start = perf_counter()
        z, validation = samples(source, family, "validation")
        val_time = perf_counter() - start
        trials = []
        for width in (8, 12, 16, 24):
            for seed in range(1702, 1705):
                start = perf_counter()
                model = fit_response(family, args, targets, width=width, seed=seed)
                train_time = perf_counter() - start
                raw = model.to_bytes()
                (target / f"{model.fingerprint}.json").write_bytes(raw)
                start = perf_counter()
                loaded = SpectralResponse.from_bytes(raw, sha256=model.fingerprint)
                error = np.linalg.norm(loaded.gain(z) - validation, axis=1)
                if family != "transport":
                    error /= np.abs(validation[:, 0])
                selection_time = perf_counter() - start
                trials.append(
                    dict(
                        width=width,
                        seed=seed,
                        peak=float(error.max()),
                        model=model.fingerprint,
                        fit_seconds=train_time,
                        validation_seconds=selection_time,
                    )
                )
        peaks = {
            w: max(r["peak"] for r in trials if r["width"] == w)
            for w in (8, 12, 16, 24)
        }
        width = min(
            (w for w in peaks if peaks[w] <= 1e-6), default=min(peaks, key=peaks.get)
        )
        best = next(r for r in trials if r["width"] == width and r["seed"] == 1702)
        report[family] = dict(
            trials=trials,
            width=width,
            selected=best["model"],
            train=TRAIN,
            validation=VALIDATION,
            rows=len(args),
            validation_rows=len(z),
            data_seconds=data_time,
            validation_data_seconds=val_time,
        )
        print(family, len(args), peaks, width, best["model"], flush=True)
    (target / "fit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    options = parser.parse_args()
    fit(options.source, options.target)
