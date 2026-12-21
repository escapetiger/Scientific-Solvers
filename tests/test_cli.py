"""Command-line round trips and explicit failures."""

import json
import sys
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import pytest

from scientific_solvers import (
    ALL_EQUATIONS,
    BASIC_EQUATIONS,
    EQUATIONS,
    PRESETS,
    Solution,
    make_mesh,
    methods_for,
)
from scientific_solvers.__main__ import main


def cli(*args: str) -> int:
    with patch.object(sys, "argv", ["scientific-solvers", *args]):
        return main()


def test_cli_catalog(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli("list") == 0
    lines = capsys.readouterr().out.splitlines()
    assert {line.split("\t")[0] for line in lines} == set(ALL_EQUATIONS)
    for line in lines:
        k, _, _, collection, methods, count = line.split("\t")
        assert collection == ("Basics" if k in BASIC_EQUATIONS else "PDEBench")
        assert tuple(methods.split(", ")) == methods_for(k)
        assert int(count) == sum(v.family == k for v in PRESETS.values())
    assert cli("list", "--pdebench") == 0
    assert {
        line.split("\t")[0] for line in capsys.readouterr().out.splitlines()
    } == set(EQUATIONS)
    for k in ("advection_1d", "burgers_1d", "wave_3d", "darcy", "burgers"):
        assert cli("list", "--methods", k) == 0
        assert tuple(
            line.split("\t")[0] for line in capsys.readouterr().out.splitlines()
        ) == methods_for(k)
    for k in EQUATIONS:
        assert cli("list", k) == 0
        names = [line.split("\t")[0] for line in capsys.readouterr().out.splitlines()]
        assert names == [
            name for name, example in PRESETS.items() if example.family == k
        ]


def test_workspace_catalog(capsys: pytest.CaptureFixture[str]) -> None:
    from scientific_solvers.studies import catalog

    data = catalog(None)
    equations = data["basics"] + data["equations"]
    for name in ("schemes", "operators", "orchestrators", "benchmarks"):
        assert cli("list", "--workspace", name) == 0
        rows = dict(line.split("\t") for line in capsys.readouterr().out.splitlines())
        expected = {
            item["id"]: ", ".join(item["workspaces"][name])
            for item in equations
            if item["workspaces"][name]
        }
        assert rows == expected
        if name in ("operators", "orchestrators"):
            assert set(rows) == set(EQUATIONS)
        else:
            assert set(rows) == set(ALL_EQUATIONS)
    for item in equations:
        ws = item["workspaces"]
        assert set(ws["schemes"]) <= item["fem"].keys()
        assert set(ws["benchmarks"]) == set(
            ws["schemes"] + ws["operators"] + ws["orchestrators"]
        )
    assert cli("list", "advection", "--workspace", "orchestrators") == 0
    assert (
        capsys.readouterr().out.strip() == "advection\tinput_gate, agreement_gate, noem"
    )
    assert cli("list", "poisson_2d", "--workspace", "operators") != 0


def test_cli_noem_report_and_exports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    archive = tmp_path / "a.npz"
    vtu = tmp_path / "a.vtu"
    args = (
        "solve",
        "1d_cfd",
        "--preset",
        "Sod6.hdf5",
        "--resolution",
        "24",
        "--mesh",
        "unstructured",
        "--method",
        "noem",
        "--elements",
        "4",
        "5",
        "7",
        "--compare",
        "--output",
        str(archive),
        "--vtu",
        str(vtu),
        "--end",
        "0.005",
    )
    assert cli(*args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["execution"] == "success" and report["validation"] == "unverified"
    assert report["method"] == "noem" and report["cg_control"]["density"]["l2"] < 1e-7
    solution = Solution.load(archive)
    assert solution.problem.profile == "sod6" and len(solution.mesh.points) == 31
    assert b"UnstructuredGrid" in vtu.read_bytes()
    before = archive.read_bytes()
    assert cli(*args) == 2
    assert (
        "already exists" in capsys.readouterr().err and archive.read_bytes() == before
    )


def test_cli_no_implicit_model_or_solver(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for args, why in [
        (
            ["--method", "neural", "--model", str(tmp_path / "missing")],
            "Missing operator",
        ),
        (["--model", "anything"], "Only a neural solve"),
        (["--param", "beta=1", "--param", "beta=2"], "unique"),
        (["--sample", "1"], "input file"),
        (["--compare"], "against CG"),
        (["--bounds", "0"], "both ends"),
        (
            [
                "--input",
                "1D_Advection_Sols_beta0.1.hdf5",
                "--preset",
                "1D_Advection_Sols_beta1.0.hdf5",
            ],
            "differs",
        ),
        (
            ["--output", str(tmp_path / "a.vtu"), "--vtu", str(tmp_path / "a.vtu")],
            "distinct",
        ),
    ]:
        assert cli("solve", "advection", *args) == 2
        assert why in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        cli("solve", "advection", "--method", "fd")
    assert exc.value.code == 2


def test_cli_train_predict(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("torch")
    model = tmp_path / "saved" / "model.npz"
    args = (
        "burgers",
        "--param",
        "nu=0.2",
        "--resolution",
        "10",
        "--end",
        "0.01",
        "--model",
        str(model),
    )
    assert cli("train", *args, "--samples", "3", "--iterations", "2") == 0
    artifact = json.loads(capsys.readouterr().out)
    assert cli("solve", *args, "--method", "neural", "--frames", "3", "--compare") == 0
    report = json.loads(capsys.readouterr().out)
    assert report["diagnostics"]["operator"] == artifact["fingerprint"]
    assert "cg_control" in report
    saved = tmp_path / "predicted.npz"
    assert (
        cli(
            "solve",
            *args,
            "--method",
            "neural",
            "--compare",
            "--frames",
            "3",
            "--max-steps",
            "1",
            "--output",
            str(saved),
        )
        == 0
    )
    limited = json.loads(capsys.readouterr().out)
    assert "budget" in limited["cg_control_unavailable"]
    assert "cg_control" not in limited and limited["execution"] == "success"
    assert Solution.load(saved).method == "neural"
    assert cli("train", *args, "--samples", "3", "--iterations", "2") == 2
    assert "exists" in capsys.readouterr().err


def test_cli_explicit_after_solve_observations(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    h5 = pytest.importorskip("h5py")
    name = "1D_Advection_Sols_beta0.1.hdf5"
    file = tmp_path / name
    with h5.File(file, "w") as data:
        data["x-coordinate"] = [0.0, 0.5, 1.0]
        data["t-coordinate"] = [0.0, 1.5, 2.1]
        data["tensor"] = [[[3.0, 3.0, 3.0], [4.0, 4.0, 4.0]]]
    base = ("solve", "advection", "--input", str(file), "--frames", "3", "--observe")
    assert cli(*base) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["validation"] == "unverified"
    report = result["observation"]
    assert report["frame"] == 1 and report["solution_frames"] == [1, 2]
    assert report["interpolation_weight"] == pytest.approx(0.5)
    assert report["errors"]["u"]["l2"] == pytest.approx(1.0)
    assert report["archive_errors"]["u"]["rmse"] == pytest.approx(1.0)
    assert cli(*base, "5") == 0
    result = json.loads(capsys.readouterr().out)
    assert result["execution"] == "success" and "unavailable" in result["observation"]
    assert cli("solve", "advection", "--observe") != 0
    assert cli("solve", "advection", "--project-input") != 0
    capsys.readouterr()
    assert cli(*base, "--project-input", "--resolution", "2") == 0
    projected = json.loads(capsys.readouterr().out)
    assert projected["input"] == {"sample": 0, "transfer": "lumped_p1"}
    assert projected["observation"]["archive_errors"]["u"]["rmse"] == pytest.approx(1.0)


def test_cli_import_workbench_mesh(tmp_path: Path) -> None:
    geometry = make_mesh(((0.0, 1.0),) * 2, (6, 8), kind="unstructured", seed=20)
    mesh_file = tmp_path / "mesh.json"
    output = tmp_path / "pressure.npz"
    geometry.write(mesh_file)
    assert (
        cli(
            "solve",
            "darcy",
            "--mesh-file",
            str(mesh_file),
            "--method",
            "dg",
            "--output",
            str(output),
        )
        == 0
    )
    result = Solution.load(output)
    assert result.mesh.fingerprint == geometry.fingerprint and result.method == "dg"


def test_fem_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from scientific_solvers import BASIC_EQUATIONS, FEM_METHODS, formulations_for

    assert cli("list", "--basics") == 0
    assert {
        line.split("\t")[0] for line in capsys.readouterr().out.splitlines()
    } == set(BASIC_EQUATIONS)
    for family in ("poisson_2d", "advection", "darcy"):
        assert cli("list", family, "--fem") == 0
        methods = [line.split("\t")[0] for line in capsys.readouterr().out.splitlines()]
        assert methods == [m for m in formulations_for(family) if m in FEM_METHODS]
    assert cli("solve", "poisson_1d", "--resolution", "2", "--profile", "uniform") == 0
    info = json.loads(capsys.readouterr().out)
    assert info["method"] == "cg" and info["range"]["u"] == pytest.approx([0.0, 0.125])
    archive = tmp_path / "dpg.npz"
    assert (
        cli(
            "solve",
            "poisson_2d",
            "--method",
            "dpg",
            "--degree",
            "2",
            "--enrichment",
            "2",
            "--resolution",
            "3",
            "--solver",
            "cg",
            "--output",
            str(archive),
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["method"] == "dpg" and report["validation"] == "unverified"
    assert report["diagnostics"]["test_residual"] > 0
    assert report["analytic"]["u"]["l2"] > 0
    assert (
        cli(
            "solve",
            "poisson_2d",
            "--method",
            "h1",
            "--assembly",
            "partial",
            "--refine",
            "2",
            "--fraction",
            "0.5",
            "--resolution",
            "3",
        )
        == 0
    )
    adapted = json.loads(capsys.readouterr().out)
    assert adapted["diagnostics"]["solver"] == "cg"
    assert len(adapted["refinements"]) == 3 and adapted["refinements"][-1] > 18
    result = Solution.load(archive)
    assert result.native and result.native.trace
    assert (
        cli(
            "solve",
            "darcy",
            "--method",
            "sipg",
            "--penalty",
            "6",
            "--resolution",
            "4",
            "--compare",
        )
        == 0
    )
    data = json.loads(capsys.readouterr().out)
    assert data["diagnostics"]["penalty"] == 6 and "cg_control" in data
    for args, why in (
        (["--method", "mixed", "--solver", "cg"], "positive definite"),
        (["--method", "q_h1", "--mesh", "unstructured"], "structured"),
        (["--method", "cr", "--degree", "4"], "degree one"),
        (["--method", "q_h1", "--refine", "2"], "simplex"),
        (["--method", "h1", "--fraction", "0.5"], "--refine"),
        (["--method", "h1", "--assembly", "partial", "--solver", "direct"], "Krylov"),
        (["--method", "h1", "--enrichment", "2"], "enrichment"),
        (["--method", "neural"], "Choose a method"),
        (["--compare"], "PDEBench"),
    ):
        assert cli("solve", "poisson_2d", *args) == 2
        assert why in capsys.readouterr().err


def test_cli_study(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from zipfile import ZipFile

    setup = Path(__file__).parents[1] / "examples" / "burgers-convergence.json"
    target = tmp_path / "results.zip"
    assert cli("study", str(setup), "--output", str(target), "--progress") == 0
    log = capsys.readouterr()
    assert "100%" in log.err
    meta = json.loads(log.out)
    assert meta["status"] == "success" and meta["validation"] == "unverified"
    assert len(meta["results"]) == 16 and meta["total"] == 4
    with ZipFile(target) as bundle:
        assert json.loads(bundle.read("summary.json"))["results"] == meta["results"]
        assert json.loads(bundle.read("setup.json")) == json.loads(setup.read_text())
        assert len(bundle.read("convergence.csv").splitlines()) == 17
        archive = tmp_path / "last.npz"
        archive.write_bytes(bundle.read("case-04-dg@4.npz"))
        result = Solution.load(archive)
        assert result.diagnostics["scheme"] == "galerkin"
        assert len(result.mesh.cells) == 32
    before = target.read_bytes()
    assert cli("study", str(setup), "--output", str(target)) == 2
    assert "already exists" in capsys.readouterr().err and before == target.read_bytes()


def test_failed_study_keeps_successful_siblings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan = tmp_path / "sweep.json"
    target = tmp_path / "sweep.zip"
    # The neural predictor is unavailable. Rejection precedes execution.
    plan.write_text(
        json.dumps({"problem": {"family": "advection"}, "methods": ["cg", "neural"]})
    )
    assert (
        cli(
            "study",
            str(plan),
            "--output",
            str(target),
            "--models",
            str(tmp_path / "models"),
        )
        == 2
    )
    assert "Train" in capsys.readouterr().err and not target.exists()
    plan.write_text('{"problem":{"family":"advection_1d","family":"poisson_1d"}}')
    assert cli("study", str(plan), "--output", str(target)) == 2
    assert "Duplicate" in capsys.readouterr().err and not target.exists()
    plan.write_text(
        json.dumps(
            {
                "problem": {"family": "advection_1d", "end": 20.0},
                "mesh": {"resolution": 8},
                "methods": ["dg@1", "dg@20"],
            }
        )
    )
    assert cli("study", str(plan), "--output", str(target)) == 2
    state = json.loads(capsys.readouterr().out)
    assert state["status"] == "failed" and len(state["results"]) == 1
    assert state["results"][0]["method"] == "dg@1"
    assert state["failures"][0]["method"] == "dg@20"
    from zipfile import ZipFile

    with ZipFile(target) as bundle:
        assert "case-01-dg@1.npz" in bundle.namelist()
        assert "case-01-dg@20.npz" not in bundle.namelist()


def test_inline_progress_and_failure(tmp_path: Path) -> None:
    from scientific_solvers.studies import run_study

    fractions: list[float] = []
    target = tmp_path / "report.zip"
    result = run_study(
        {
            "problem": {"family": "advection"},
            "mesh": {"resolution": 8},
            "method": "cg",
            "sweep": {"parameter": "beta", "values": [0.1, 0.2]},
        },
        target,
        progress=lambda phase, fraction, steps: fractions.append(fraction),
    )
    assert (
        fractions == sorted(fractions) and fractions[0] == 0.0 and fractions[-1] == 1.0
    )
    assert len(result["results"]) == 2 and target.is_file()
    target = tmp_path / "missing.zip"
    result = run_study({"problem": {"family": "advection_1d"}, "dt": 1.0e-10}, target)
    assert result["status"] == "failed" and result["error"] and not target.exists()
    with pytest.raises(ValueError, match="directory"):
        run_study(
            {"problem": {"family": "heat_1d"}}, tmp_path / "absent" / "missing.zip"
        )


def test_cli_paired_study(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from zipfile import ZipFile

    plan = tmp_path / "study.json"
    plan.write_text(
        json.dumps(
            {
                "problem": {"family": "advection_1d"},
                "methods": ["cg", "dg"],
                "mesh": {"resolution": 8},
                "convergence": 3,
            }
        )
    )
    for i, source in enumerate(
        [[], [next(f for f, p in PRESETS.items() if p.family == "advection")]]
    ):
        out = tmp_path / f"{i}.zip"
        assert cli("study", str(plan), "--output", str(out), "--paired", *source) == 0
        data = json.loads(capsys.readouterr().out)
        assert data["family"] == "advection" and data["total_runs"] == 2
        with ZipFile(out) as bundle:
            applied = json.loads(bundle.read("setup.json"))
            assert "convergence" not in applied
            assert applied["problem"]["preset"] == (source[0] if source else None)
            assert applied["fem"]["dg"]["degree"] == 2


@pytest.mark.parametrize(
    ("family", "method", "degree"),
    [
        ("poisson_1d", "dg", 96),
        ("heat_2d", "cg", 3),
        ("darcy", "q_mixed", 2),
        ("burgers", "dg", 1),
    ],
)
def test_cli_portable_json_view_and_python_export(
    tmp_path: Path, family: str, method: str, degree: int
) -> None:
    from scientific_solvers.workbench import save_view

    archive = tmp_path / "field.npz"
    target = tmp_path / "view" / "result.json"
    args = (
        "solve",
        family,
        "--method",
        method,
        "--degree",
        str(degree),
        "--resolution",
        "3",
        "--frames",
        "3",
    )
    assert cli(*args, "--output", str(archive), "--view", str(target)) == 0
    data = json.loads(target.read_bytes())
    field = Solution.load(archive)
    assert data["method"] == method and data["diagnostics"]["degree"] == degree
    assert data["problem"]["family"] == family and data["times"] == field.times.tolist()
    assert ("reference" in data) == (family in BASIC_EQUATIONS)
    assert ("auxiliary" in data) == (method == "q_mixed")
    if degree == 96:
        assert data["format"].endswith("/3") and len(data["probe"]["nodes"]) == 97
    other = tmp_path / "copy.json"
    save_view(field, other)
    assert other.read_bytes() == target.read_bytes()
    with pytest.raises(FileExistsError):
        save_view(field, other)
    with pytest.raises(ValueError, match="json"):
        save_view(field, archive)
    assert cli(*args, "--view", str(other)) == 2
    assert cli(*args, "--view", str(tmp_path / "view.npz")) == 2
    assert other.read_bytes() == target.read_bytes()


def test_cli_oversized_portable_view_leaves_no_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "too-large.json"
    assert (
        cli(
            "solve",
            "heat_1d",
            "--frames",
            "202",
            "--resolution",
            "3",
            "--view",
            str(target),
        )
        == 2
    )
    assert "saved frames" in capsys.readouterr().err and not target.exists()
    assert (
        cli(
            "solve",
            "poisson_2d",
            "--resolution",
            "3",
            "--degree",
            "11",
            "--view",
            str(target),
        )
        == 2
    )
    assert "degree" in capsys.readouterr().err and not target.exists()


def test_operator_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("torch")
    plan = tmp_path / "operator.json"
    plan.write_text(
        json.dumps({"data": {"source": "translation"}, "training": {"epochs": 2}})
    )
    archive = tmp_path / "experiment.zip"
    args = ("operator", "--models", str(tmp_path / "models"))
    assert cli(*args, str(plan), "--preview") == 0
    assert json.loads(capsys.readouterr().out)["summary"]["ticks"] == 5
    assert cli(*args, str(plan), "--output", str(archive)) == 0
    task = json.loads(capsys.readouterr().out)
    assert task["status"] == "success" and task["epoch"] == 2
    assert archive.read_bytes().startswith(b"PK")
    assert cli(*args, "--list") == 0
    assert json.loads(capsys.readouterr().out)["runs"][0]["id"] == task["id"]
    copy = tmp_path / "trial.npz"
    with ZipFile(archive) as result:
        copy.write_bytes(result.read("best.npz"))
    assert cli(*args, "--import-model", str(copy)) == 0
    imported = json.loads(capsys.readouterr().out)
    assert imported["imported"] and imported["target"]["model"] == task["fingerprint"]
    assert cli(*args, str(plan), "--output", str(archive)) == 2
    assert cli(*args, "--resume", task["id"]) == 2
    assert cli(*args) == 2
