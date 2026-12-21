"""Small HDF5 layouts with distinct axes, initial inputs and later observations."""

from pathlib import Path

import numpy as np
import pytest

from scientific_solvers import EQUATIONS, PRESETS, Problem, make_mesh
from scientific_solvers.pdebench import measure_transfer, read_frame, read_inputs

h5py = pytest.importorskip("h5py")


@pytest.mark.parametrize("family", tuple(EQUATIONS))
def test_official_layout(tmp_path: Path, family: str) -> None:
    name = next(k for k, v in PRESETS.items() if v.family == family)
    p = Problem.from_filename(name)
    m = make_mesh(p.bounds, 4, kind="unstructured")
    path = tmp_path / name
    d = p.equation.dimension
    shape = (6, 4, 3)[:d]
    coords = [
        np.linspace(a, b, n, endpoint=False) + (b - a) / (2 * n)
        for (a, b), n in zip(p.bounds, shape, strict=True)
    ]
    field = np.arange(np.prod(shape)).reshape(shape) / 100.0 + 0.1
    time = np.array([0.0, 0.25, 0.5])
    samples = np.stack(
        [np.stack([field + j * 0.2 + i * 0.1 for i in range(2)]) for j in range(2)]
    )
    with h5py.File(path, "w") as f:
        if family in ("diff_sorp", "swe", "2d_reacdiff"):
            for j in range(2):
                g = f.create_group(f"{j:04d}")
                for a, x in zip("xyz"[:d], coords, strict=True):
                    g["grid/" + a] = x
                g["grid/t"] = time[:2]
                if family == "2d_reacdiff":
                    g["data"] = np.stack((samples[j], -samples[j]), axis=-1).swapaxes(
                        1, 2
                    )
                else:
                    g["data"] = samples[j, ..., None]
        elif family == "ns_incom":
            f["velocity"] = np.stack((samples, -samples), axis=-1)
            f["particles"] = samples[..., None]
            f["force"] = np.stack((samples[:, 0], samples[:, 0] * 3.0), axis=-1)
            f["t"] = np.tile(time[:2], (2, 1))
        else:
            for a, x in zip("xyz"[:d], coords, strict=True):
                f[a + "-coordinate"] = x
            f["t-coordinate"] = time
            if family.endswith("_cfd"):
                for i, key in enumerate(
                    ["density", "pressure", *("Vx", "Vy", "Vz")[:d]]
                ):
                    f[key] = (i + 1) * samples
            elif family == "darcy":
                f["nu"] = samples[:, 0]
                f["tensor"] = samples[:, :1]
            else:
                f["tensor"] = samples
    index = 0 if family == "darcy" else 1
    frame = read_frame(path, sample=1, frame=index)
    assert frame.frames == 1 + index and frame.time == time[index]
    last = read_frame(path, sample=1, frame=-1)
    assert last.index == index and last.time == frame.time
    with pytest.raises(ValueError):
        read_frame(path, frame=-2)
    assert np.allclose(frame.fields[p.equation.fields[0]], samples[1, index])
    assert not frame.fields[p.equation.fields[0]].flags.writeable
    if family == "2d_reacdiff":
        assert frame.fields["v"].shape == (6, 4)
        assert np.allclose(frame.fields["v"], -frame.fields["u"])
    if family == "swe":
        assert list(frame.fields) == ["height"]
    data = read_inputs(path, p, m, sample=1)
    data.check(p, m)
    report = measure_transfer(path, p, m, sample=1)
    assert report["archive_grid"] == list(shape)
    assert data.origin and report["input_sha256"] == data.origin.digest
    errors = report["errors"]
    expected = {"permeability"} if family == "darcy" else set(frame.fields)
    assert isinstance(errors, dict) and set(errors) == expected
    for channel, metrics in errors.items():
        factor = 3.0 if channel == "fy" else 1.0
        if family.endswith("_cfd"):
            factor = 1.0 + ["density", "pressure", "vx", "vy", "vz"].index(channel)
        initial = factor * samples[1, 0]
        assert metrics["reference_rms"] == pytest.approx(np.sqrt(np.mean(initial**2)))
        assert np.isfinite(metrics["relative_l2"])
    if family == "darcy":
        with pytest.raises(ValueError, match="transient"):
            read_inputs(path, p, m, sample=1, project=True)
    else:
        coarse = make_mesh(p.bounds, 2)
        projected = read_inputs(path, p, coarse, sample=1, project=True)
        projected.check(p, coarse)
        assert projected.state is not None
        if family == "swe":
            assert np.all(projected.state[:, 1:] == 0.0)
        if family == "ns_incom":
            assert projected.force is not None
            np.testing.assert_allclose(projected.force[:, 1], 3 * projected.force[:, 0])
    if family == "ns_incom":
        assert data.force is not None and np.allclose(
            data.force[:, 1], 3.0 * data.force[:, 0]
        )
    elif family == "swe":
        assert data.state is not None and np.all(data.state[:, 1:] == 0.0)
    elif family == "darcy":
        assert data.state is None and data.permeability is not None
    with pytest.raises(IndexError):
        read_frame(path, sample=2)
    with pytest.raises(IndexError):
        read_frame(path, frame=frame.frames)
    downsampled = read_frame(path, sample=1, stride=2)
    assert downsampled.fields[p.equation.fields[0]].shape == tuple(
        (j + 1) // 2 for j in shape
    )
    with pytest.raises(ValueError):
        read_frame(path, family="unknown")


def test_inputs_are_separate_from_targets(tmp_path: Path) -> None:
    file = tmp_path / "2D_DarcyFlow_beta1.0_Train.hdf5"
    with h5py.File(file, "w") as f:
        f["nu"] = np.ones((2, 6, 6))
        f["x-coordinate"] = f["y-coordinate"] = np.linspace(0.0, 1.0, 6)
        # No pressure target or time axis exists in this file.
    p = Problem.from_filename(file.name)
    m = make_mesh(p.bounds, 6)
    coeff = read_inputs(file, p, m, sample=1).permeability
    assert coeff is not None and np.array_equal(coeff, np.ones(len(m.cells)))
    probe = measure_transfer(file, p, m, sample=1)
    assert probe["errors"] == {
        "permeability": {"rmse": 0.0, "relative_l2": 0.0, "reference_rms": 1.0}
    }
    with pytest.raises(KeyError):
        read_frame(file)
    with pytest.raises(ValueError, match="preset"):
        read_inputs(file, Problem.from_filename("2D_DarcyFlow_beta10.0_Train.hdf5"), m)


def test_periodic_centers_and_frame_zero_only(tmp_path: Path) -> None:
    path = tmp_path / "advection.h5"
    with h5py.File(path, "w") as f:
        f["x-coordinate"] = [0.125, 0.375, 0.625, 0.875]
        f["t-coordinate"] = [0.0, 0.5, 1.0]
        f["tensor"] = np.array([[[1.0, 2.0, 3.0, 5.0], [np.nan] * 4]])
    p = Problem("advection")
    m = make_mesh(p.bounds, 4)
    state = read_inputs(path, p, m).state
    assert state is not None and np.allclose(state[:, 0], [3.0, 1.5, 2.5, 4.0, 3.0])
    with pytest.raises(ValueError):
        read_frame(path)
    with pytest.raises(ValueError, match="finite"):
        read_frame(path, family=p.family, frame=1)
    with h5py.File(path, "r+") as f:
        f["t-coordinate"][0] = 0.2
    with pytest.raises(ValueError, match="time zero"):
        read_inputs(path, p, m)
    with pytest.raises(ValueError, match="time zero"):
        measure_transfer(path, p, m)


def test_single_shock_run_without_batch_axis(tmp_path: Path) -> None:
    path = tmp_path / "Sod6.hdf5"
    with h5py.File(path, "w") as f:
        f["x-coordinate"] = np.linspace(-1.0, 1.0, 8)
        f["t-coordinate"] = [0.0, 0.01, 0.02]
        for k in ("Vx", "pressure", "density"):
            f[k] = np.ones((2, 8))
    assert read_frame(path, frame=1).fields["density"].shape == (8,)
    assert read_frame(path, frame=-1).index == 1
    with pytest.raises(IndexError):
        read_frame(path, sample=1)


@pytest.mark.parametrize("method", ["cg", "dg", "noem"])
def test_observation_errors_use_matching_fields_and_time(
    method: str, tmp_path: Path
) -> None:
    from dataclasses import replace

    from scientific_solvers import Inputs, fit_element, solve
    from scientific_solvers.comparison import compare_frame

    p = Problem("swe", profile="uniform")
    mesh = make_mesh(p.bounds, 4, kind="unstructured")
    state = np.zeros((len(mesh.points), 3))
    state[:, 0] = 2.0
    s = solve(
        p,
        mesh,
        inputs=Inputs(state),
        method=method,
        frames=2,
        operator=fit_element() if method == "noem" else None,
    )
    path = tmp_path / "2D_rdb_NA_NA.h5"
    with h5py.File(path, "w") as f:
        f["0000/grid/t"] = [0.0, 1.0]
        f["0000/grid/x"] = f["0000/grid/y"] = np.linspace(-2.5, 2.5, 5)
        f["0000/data"] = np.ones((2, 5, 5, 1))
    frame = read_frame(path, frame=1)
    errors = compare_frame(s, frame)
    assert list(errors) == ["height"]
    assert errors["height"]["l2"] == pytest.approx(5.0)
    assert errors["height"]["reference_l2"] == pytest.approx(5.0)
    assert errors["height"]["relative_l2"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="time"):
        compare_frame(s, frame, frame=0)
    with pytest.raises(ValueError, match="family"):
        compare_frame(s, replace(frame, family="2d_cfd"))
    with pytest.raises(ValueError, match="matching"):
        compare_frame(s, replace(frame, fields={}))
    with pytest.raises(ValueError, match="domain"):
        compare_frame(s, replace(frame, axes=(np.arange(5.0) + 20, np.arange(5.0))))


def test_period_uses_physical_width_for_strided_data(tmp_path: Path) -> None:
    path = tmp_path / "1D_Advection_Sols_beta0.1.hdf5"
    with h5py.File(path, "w") as f:
        f["t-coordinate"] = [0.0]
        f["x-coordinate"] = (np.arange(10) + 0.5) / 10
        f["tensor"] = np.arange(10)[None, None, :]
    snapshot = read_frame(path, stride=3)
    y = snapshot.interpolate(
        "u", np.array([[0.0], [1.0]]), periodic=(0,), bounds=((0.0, 1.0),)
    )
    np.testing.assert_allclose(y, [4.5, 4.5])


@pytest.mark.parametrize("method", ("cg", "dg"))
def test_interpolate_solution_only_for_file_observation(
    tmp_path: Path, method: str
) -> None:
    from dataclasses import replace

    from scientific_solvers import Solution
    from scientific_solvers.comparison import compare_file

    name = "1D_Advection_Sols_beta0.1.hdf5"
    file = tmp_path / name
    p = Problem.from_filename(name)
    m = make_mesh(p.bounds, 6)
    count = len(m.points) if method == "cg" else m.cells.size
    values = np.repeat(np.array([1.0, 2.0, 4.0])[:, None, None], count, axis=1)
    sol = Solution(p, m, method, np.array([0.0, 1.0, 2.0]), values, {})
    with h5py.File(file, "w") as data:
        data["x-coordinate"] = [0.0, 0.5, 1.0]
        data["t-coordinate"] = [0.0, 1.75, 2.10]
        data["tensor"] = [[[1.0] * 3, [3.5] * 3]]
    report = compare_file(sol, file)
    assert report["time"] == 1.75 and report["interpolation_weight"] == 0.75
    assert report["errors"] == {
        "u": {"l2": 0.0, "relative_l2": 0.0, "reference_l2": pytest.approx(3.5)}
    }
    assert report["archive_grid"] == [3]
    assert report["archive_errors"] == {
        "u": {"rmse": 0.0, "relative_l2": 0.0, "reference_rms": pytest.approx(3.5)}
    }
    with pytest.raises(ValueError, match="physical"):
        compare_file(replace(sol, problem=replace(p, parameters={"beta": 7})), file)
    with pytest.raises(ValueError, match="match"):
        compare_file(sol, tmp_path / "Sod1.hdf5")
    with h5py.File(file, "r+") as data:
        data["t-coordinate"][1] = 2.1
    with pytest.raises(ValueError, match="outside"):
        compare_file(sol, file)


def test_file_refinement_reads_one_observation_after_solves(tmp_path: Path) -> None:
    from scripts.refinement import file_checks

    name = "ReacDiff_Nu0.5_Rho1.0.hdf5"
    file = tmp_path / name
    with h5py.File(file, "w") as data:
        data["x-coordinate"] = [0.0, 0.5, 1.0]
        data["t-coordinate"] = [0.0, 1.0, 1.01]
        data["tensor"] = [[[0.5] * 3, [1.0 / (1 + np.exp(-1.0))] * 3]]
    rows = file_checks(name, file, [8, 16])
    assert [r["steps"] for r in rows] == [40, 160]
    for r in rows:
        errors = r["errors"]
        assert isinstance(errors, dict) and errors["u"]["relative_l2"] < 1e-12
    with pytest.raises(ValueError, match="increasing"):
        file_checks(name, file, [10, 9])


def test_periodic_mean_diagnostic_and_sampling_allowance() -> None:
    from scripts.check_observations import reaction_bounds

    p = Problem("1d_reacdiff", parameters={"nu": 0.5, "rho": 1.0})
    for value in (0.0, 0.125, 0.5, 1.0):
        x = np.full(32, value)
        exact = value / (value + (1 - value) * np.exp(-1))
        lo, hi, allowance = reaction_bounds(p, x)
        assert allowance == 0.0
        assert lo == pytest.approx(exact) and hi == pytest.approx(exact)
    x = 0.5 + 0.4 * np.sin(np.arange(128) * 2 * np.pi / 128)
    lo, hi, allowance = reaction_bounds(p, x)
    assert 0.7 < lo < 1 / (1 + np.exp(-1)) <= hi < 0.74
    assert 0 < allowance < 1.0e-8
    for value in (np.nan, -0.1, 1.1):
        with pytest.raises(ValueError):
            reaction_bounds(p, np.full(10, value))
    with pytest.raises(ValueError):
        reaction_bounds(Problem("1d_reacdiff", parameters={"nu": 0.0}), x)
    with pytest.raises(ValueError):
        reaction_bounds(Problem("1d_reacdiff", boundary="insulated"), x)


def test_original_grid_catches_subcell_variation(tmp_path: Path) -> None:
    from scientific_solvers import Solution
    from scientific_solvers.comparison import compare_frame, compare_grid

    name = "1D_Advection_Sols_beta0.1.hdf5"
    file = tmp_path / name
    p = Problem.from_filename(name)
    m = make_mesh(p.bounds, 2)
    sol = Solution(p, m, "cg", np.array([0.0, p.end]), np.zeros((2, 3, 1)))
    with h5py.File(file, "w") as data:
        data["x-coordinate"] = np.linspace(0, 1, 5)
        data["t-coordinate"] = [0.0, p.end]
        data["tensor"] = [[[0.0] * 5, [0.0, 1.0, 0.0, -1.0, 0.0]]]
    obs = read_frame(file, frame=-1)
    assert compare_frame(sol, obs)["u"]["l2"] == 0.0
    assert compare_grid(sol, obs)["u"] == {
        "rmse": pytest.approx(np.sqrt(0.4)),
        "reference_rms": pytest.approx(np.sqrt(0.4)),
        "relative_l2": 1.0,
    }
    zero = read_frame(file, frame=0)
    assert compare_grid(sol, zero, frame=0)["u"]["relative_l2"] is None
    with pytest.raises(ValueError, match="time"):
        compare_grid(sol, obs, frame=0)


@pytest.mark.parametrize("kind", ["structured", "unstructured"])
@pytest.mark.parametrize("d", [1, 2, 3])
def test_lumped_projection_preserves_moments_and_avoids_aliasing(
    d: int, kind: str
) -> None:
    from scientific_solvers.pdebench import Frame
    from scientific_solvers.sampling import grid_values, project_to_nodes

    box = ((0.0, 1.0),) * d
    periodic = tuple(range(d))
    m = make_mesh(box, 4, kind=kind, seed=12)
    axis = (np.arange(24) + 0.5) / 24
    grid = (axis,) * d
    x = np.meshgrid(*grid, indexing="ij")[0]
    mode = np.cos(2 * np.pi * 4 * x)
    values = np.column_stack((mode.ravel(), np.ones(mode.size)))
    projected = project_to_nodes(m, grid, values, periodic)
    frame = Frame(f"{d}d_cfd", 0, 0, 1, 0.0, grid, {"u": mode})
    sampled = frame.interpolate("u", m.points, periodic=periodic, bounds=box)
    assert np.linalg.norm(projected[:, 0]) < 0.4 * np.linalg.norm(sampled)
    np.testing.assert_allclose(projected[:, 1], 1.0)
    # Integrate the projected field with the same file quadrature.
    restored = grid_values(m, projected[m.cells], grid).reshape(-1, 2)
    np.testing.assert_allclose(
        restored.sum(axis=0) / len(x.ravel()), values.mean(axis=0), atol=1.0e-13
    )


def test_lumped_hdf5_gas_moments_and_uncovered_vertices(tmp_path: Path) -> None:
    from scientific_solvers.inputs import conserved

    file = tmp_path / "test.hdf5"
    p = Problem("1d_cfd", bounds=((0.0, 1.0),), boundary="periodic")
    m = make_mesh(p.bounds, 4)
    density = np.array([1.0, 2.0, 3.0, 1.0, 2.0, 1.0, 1.0, 2.0])
    u = np.array([2.0, -1.0, 1.0, -2.0, 1.0, 1.0, 1.0, 1.0])
    pressure = np.ones(8)
    with h5py.File(file, "w") as data:
        data["x-coordinate"] = (np.arange(8) + 0.5) / 8
        data["t-coordinate"] = [0.0, 1.0]
        for k, f in zip(
            ("density", "Vx", "pressure"), (density, u, pressure), strict=True
        ):
            data[k] = np.stack((f, np.full(8, np.nan)))[None, :, :]
    y = read_inputs(file, p, m, project=True)
    assert y.state is not None and np.max(y.state[:, -1]) > 1
    assert np.all(y.state[:, [0, -1]] > 0)
    np.testing.assert_array_equal(y.state[0], y.state[-1])
    q = conserved(p, y.state)
    initial = conserved(p, np.column_stack((density, u, pressure)))
    np.testing.assert_allclose(q[:-1].mean(axis=0), initial.mean(axis=0))
    with pytest.raises(ValueError, match="vertices"):
        read_inputs(file, p, make_mesh(p.bounds, 32), project=True)
    with h5py.File(file, "r+") as data:
        data["pressure"][0, 0, 0] = -0.1
    with pytest.raises(ValueError, match="positive"):
        read_inputs(file, p, m, project=True)


def test_lumped_projection_nonuniform_quadrature_shared_samples() -> None:
    from scientific_solvers.sampling import grid_values, project_to_nodes

    m = make_mesh(((0.0, 1.0), (0.0, 1.0)), 2)
    x = np.array([0.0, 0.1, 0.5, 0.6, 1.0])
    y = np.array([0.0, 0.1, 0.25, 0.5, 1.0])
    v = np.arange(25.0)[:, None] ** 2
    z = project_to_nodes(m, (x, y), v, ())
    sampled = grid_values(m, z[m.cells], (x, y))[..., 0]
    # Endpoints and the diagonal sample belong to several cells. Each point
    # still has one tensor trapezoid weight, independent of face valence.
    from scientific_solvers.mesh import Array

    def total(u: Array) -> float:
        return float(np.trapezoid(np.trapezoid(u, x=y, axis=1), x=x))

    assert total(sampled) == pytest.approx(total(v.reshape(5, 5)))


@pytest.mark.parametrize("method", ["cg", "dg", "neural", "noem"])
def test_offline_observation_rechecks_original_query(
    tmp_path: Path, method: str
) -> None:
    from scientific_solvers import (
        FieldNetwork,
        Solution,
        fit_element,
        fit_operator,
        solve,
    )
    from scientific_solvers.comparison import compare_file, compare_frame, compare_grid
    from scientific_solvers.neural.simplex import ElementOperator

    name = "1D_Advection_Sols_beta0.1.hdf5"
    file = tmp_path / name
    p = Problem.from_filename(name)
    m = make_mesh(p.bounds, 8)
    with h5py.File(file, "w") as data:
        data["x-coordinate"] = np.linspace(0.0, 1.0, 65)
        data["t-coordinate"] = [0.0, p.end]
        data["tensor"] = np.ones((2, 2, 65))
    inputs = read_inputs(file, p, m, sample=1, project=method == "noem")

    network: FieldNetwork | ElementOperator | None = None
    if method == "neural":
        pytest.importorskip("torch")
        network = fit_operator(p, m, iterations=2, samples=2)
    if method == "noem":
        network = fit_element()
    sol = solve(p, m, method=method, operator=network, inputs=inputs)
    out = tmp_path / "field.npz"
    sol.save(out)
    restored = Solution.load(out)
    assert restored.diagnostics["input_sample"] == 1
    assert restored.diagnostics["input_transfer"] == (
        "lumped_p1" if method == "noem" else "nodal"
    )
    assert len(str(restored.diagnostics["input_sha256"])) == 64
    with pytest.raises(ValueError, match="original input sample"):
        compare_file(restored, file, sample=0)
    other = read_frame(file, frame=-1, sample=0)
    for check in (compare_frame, compare_grid):
        with pytest.raises(ValueError, match="sample"):
            check(restored, other)
    # A target is never included in the hash. A changed input away from the
    # solver nodes must still invalidate the association after reloading.
    with h5py.File(file, "r+") as data:
        data["tensor"][1, 1, :] = 2.0
    assert compare_file(restored, file, sample=1)["sample"] == 1
    with h5py.File(file, "r+") as data:
        data["tensor"][1, 0, 1] = 0.5
    with pytest.raises(ValueError, match="changed"):
        compare_file(restored, file, sample=1)


@pytest.mark.parametrize("kind", ["structured", "unstructured"])
@pytest.mark.parametrize("project", [True, False])
def test_input_transfer_is_independent_of_future_fields(
    tmp_path: Path, kind: str, project: bool
) -> None:
    p = Problem("advection")
    m = make_mesh(p.bounds, 2, kind=kind)
    path = tmp_path / "input.hdf5"
    axis = np.linspace(0.0, 1.0, 5)
    signal = np.array([0.0, 1.0, 0.0, -1.0, 0.0])
    with h5py.File(path, "w") as f:
        f["x-coordinate"] = axis
        f["t-coordinate"] = [0.0, 1.0]
        f["tensor"] = [[signal, [np.nan] * 5], [np.zeros(5), [np.nan] * 5]]
    data = read_inputs(path, p, m, project=project)
    assert data.state is not None
    diff = np.interp(axis, m.points[:, 0], data.state[:, 0]) - signal
    report = measure_transfer(path, p, m, project=project)
    assert report["errors"] == {
        "u": {
            "rmse": pytest.approx(np.sqrt(np.mean(diff**2))),
            "reference_rms": pytest.approx(np.sqrt(0.4)),
            "relative_l2": pytest.approx(np.linalg.norm(diff) / np.sqrt(2.0)),
        }
    }
    assert measure_transfer(path, p, m, sample=1, project=project)["errors"] == {
        "u": {"rmse": 0.0, "reference_rms": 0.0, "relative_l2": None}
    }
    if kind == "structured" and not project:
        assert np.array_equal(data.state[:, 0], np.zeros(3))


def test_permeability_transfer_averages_traces_before_evaluation(
    tmp_path: Path,
) -> None:
    p = Problem("darcy")
    m = make_mesh(p.bounds, 2)
    path = tmp_path / "coefficient.hdf5"
    with h5py.File(path, "w") as f:
        f["x-coordinate"] = f["y-coordinate"] = np.linspace(0.0, 1.0, 5)
        f["nu"] = np.broadcast_to(
            np.array([1.0, 1.0, 2.0, 3.0, 3.0])[None, :, None], (1, 5, 5)
        )
    # On the shared vertical line, one-sided cells have different constant values.
    data = read_inputs(path, p, m)
    assert data.permeability is not None
    assert set(np.unique(data.permeability)) == {1.0, 3.0}
    report = measure_transfer(path, p, m)
    errors = report["errors"]
    assert isinstance(errors, dict)
    # Only the two endpoints have unequal incident counts (2 to 1).
    # Each endpoint differs by 1/3 and the reference sum of squares is 120.
    assert errors["permeability"]["relative_l2"] == pytest.approx(
        np.sqrt(2.0 / (9.0 * 120.0))
    )
