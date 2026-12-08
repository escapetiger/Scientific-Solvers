"""Independent same-discretization comparisons, conservation and failed windows."""

from typing import cast

import pytest

from scientific_solvers.transient_partition import heat_partition, transport_partition

pytestmark = [pytest.mark.integration, pytest.mark.numerical]


def test_native_heat_partition_and_same_step_recovery() -> None:
    import numpy as np

    p = dict(A=1.0, beta=0.2, kappa=0.05, L=1.0, b=0.0)
    base, _ = heat_partition(p, steps=16, partitioned=False)
    fields, report = heat_partition(p, steps=16)
    assert report["status"] == "SUCCESS" and len(fields) == 4
    assert (
        max(np.max(np.abs(np.array(a.values) - b.values)) for a, b in zip(base, fields))
        < 1e-8
    )
    energies = cast(list[float], report["energy"])
    assert all(b <= a + 1e-12 for a, b in zip(energies, energies[1:]))
    recovered, record = heat_partition(p, steps=16, fail_step=3)
    assert record["status"] == "SUCCESS" and record["fallback_steps"] == [3]
    assert np.max(np.abs(np.array(recovered[-1].values) - base[-1].values)) < 1e-8
    partial, record = heat_partition(p, steps=16, fail_step=3, fallback=False)
    assert record["status"] == "FAILED" and len(partial) < 4


@pytest.mark.parametrize("speed", [-1.0, 1.0])
def test_transport_shared_halos_and_mass(speed: float) -> None:
    p = dict(A=1.0, beta=0.2, c=speed, L=1.0, phase=0.13, gamma=0.0)
    baseline, _ = transport_partition(p, partitioned=False)
    fields, report = transport_partition(p)
    assert fields == baseline and report["max_mass_drift"] < 1e-14  # type: ignore[operator]
    assert report["interface_flux_jump"] == 0.0
    with pytest.raises(ValueError):
        transport_partition(p, steps=4)
    with pytest.raises(ValueError):
        transport_partition(p, steps=1000000)
