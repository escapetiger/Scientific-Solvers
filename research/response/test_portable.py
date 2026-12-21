"""Audit the standalone check and stress a separate conditional bound off-card."""

import numpy as np
import portable
import pytest

from scientific_solvers import transport_bounds


def test_reject_changed_rosters_and_incomplete_data(tmp_path, monkeypatch):
    (tmp_path / "pilot.json").write_text("[]")
    with pytest.raises(ValueError, match="Incorrect development"):
        portable.inputs(tmp_path, "pilot")
    for result in (np.zeros((3, 512)), np.full((4, 512), np.nan)):
        with pytest.raises(ValueError, match="Missing"):
            portable.measure("transport", {}, result)

    def check(errors):
        monkeypatch.setattr(portable, "physical", lambda *args: np.array(errors))
        return portable.measure("transport", {}, np.zeros((4, 512)))

    with pytest.raises(ValueError, match="Unverified"):
        check([0.0, 0.1])
    with pytest.raises(ValueError, match="Unverified"):
        check([np.nan, 0.0, 0.0, 0.0])
    assert check([0.03, 0.01, 0.02, 0.005])["peak"] == 0.02


def test_bad_proposal_fails_the_pair_and_is_counted(tmp_path, monkeypatch):
    item = dict(group="a", family="poisson", profile="id", parameters={})
    field = np.zeros((1, 1089))
    monkeypatch.setattr(portable, "GROUPS", {"pilot": (1, "")})
    monkeypatch.setattr(portable, "inputs", lambda *args: [item])
    monkeypatch.setattr(portable, "checkpoint", lambda *args: None)
    monkeypatch.setattr(portable, "finite_elements", lambda *args: (field, 0))
    monkeypatch.setattr(portable, "predict", lambda *args: field + 1)
    monkeypatch.setattr(portable, "physical", lambda f, p, v: v[:, 0])
    with pytest.raises(SystemExit) as exc:
        portable.verify(tmp_path, ["pilot"], None)
    assert exc.value.code == 1


@pytest.mark.numerical
def test_bandwidth_audit():
    rng = np.random.default_rng(20261225)
    xi, w = np.polynomial.legendre.leggauss(16)
    t = np.array([0.0, 0.0625, 0.125, 0.25, 1.3])
    lo = np.full(4, np.inf)
    hi = -lo
    counts = [0, 0]
    for _ in range(1024):
        n = int(rng.integers(3, 161))
        k = int(rng.integers(0, (n + 1) // 2))
        counts[n % 2] += 1
        length = rng.uniform(0.25, 4)
        velocity = rng.uniform(-5, 5)
        amplitude = 10 ** rng.uniform(-8, 8)
        mean = rng.uniform(0.25, 2)
        modes = np.arange(1, k + 1)
        weights = rng.normal(size=k) / np.sqrt(max(k, 1))
        phases = rng.uniform(-np.pi, np.pi, size=k)
        point = ((np.arange(n)[:, None] + (1 + xi) / 2) / n)[None, :, :]
        offset = t[:, None, None] * velocity / length
        waves = []
        for x in (point - offset, point + offset):
            waves.append(
                amplitude
                * (mean + np.cos(2 * np.pi * x[..., None] * modes + phases) @ weights)
            )
        target, reversed_wave = waves
        avg = target @ (w / 2)
        norm = (target**2 @ (w / 2)).sum(axis=1)
        proposals = (
            avg,
            0.75 * avg,
            reversed_wave @ (w / 2),
            avg + rng.normal(size=avg.shape) * amplitude * 0.2,
        )
        for j, candidate in enumerate(proposals):
            estimate = transport_bounds(
                avg[0], candidate, speed=velocity, length=length, times=t, max_mode=k
            )
            relative = np.sqrt(
                (((candidate[:, :, None] - target) ** 2) @ (w / 2)).sum(axis=1) / norm
            )
            assert np.isfinite(estimate).all() and np.all(relative <= estimate + 1e-10)
            lo[j] = min(lo[j], min(estimate - relative))
            hi[j] = max(hi[j], max(estimate - relative))
    print("Even and odd grid counts", counts, "minimum and maximum slack", lo, hi)
