"""One-off local FNO preparation for the PDEBench presets. No official labels."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from scientific_solvers import (
    EQUATIONS,
    PRESETS,
    FieldNetwork,
    Inputs,
    Mesh,
    Problem,
    fit_pairs,
    make_mesh,
    solve,
)
from scientific_solvers._codec import encode
from scientific_solvers.mesh import Array
from scientific_solvers.neural.field import signature
from scientific_solvers.studies import DEFAULT_MODELS, local_model, model_path
from scientific_solvers.training import _example

DEFAULT_PAIRS = {
    "burgers": 1024,
    "2d_reacdiff": 1024,
    "advection": 512,
    "ns_incom": 1024,
    "1d_cfd": 768,
    "2d_cfd": 768,
    "swe": 256,
    "diff_sorp": 192,
    "1d_reacdiff": 384,
    "3d_cfd": 512,
    "darcy": 1024,
}
BATCH = 64


def configurations(all_presets: bool) -> dict[str, Problem]:
    jobs = {signature(Problem(k)): Problem(k) for k in EQUATIONS}
    if all_presets:
        for name in PRESETS:
            p = Problem.from_filename(name)
            jobs.setdefault(signature(p), replace(p, preset=None))
    return jobs


def pairs_needed(p: Problem) -> int:
    if signature(p) == signature(Problem(p.family)):
        return DEFAULT_PAIRS[p.family]
    if p.profile in (
        "kelvin_helmholtz",
        "quadrants",
        "blast",
        "orszag_tang",
    ) or p.profile.startswith("sod"):
        return 128
    return {
        "darcy": 768,
        "1d_reacdiff": 256,
        "advection": 384,
        "burgers": 768,
        "1d_cfd": 512,
        "2d_cfd": 384,
        "3d_cfd": 256,
    }[p.family]


# (intervals per axis, extra structured batches, perturbed batches).
# All perturbations below are independent of the verification meshes.
EXTRA = {
    "swe": ((12, 0, 16), (24, 8, 16)),
    "ns_incom": ((12, 16, 24), (16, 16, 24)),
    "2d_cfd": ((12, 12, 24),),
    "3d_cfd": ((6, 16, 16), (4, 8, 16)),
}


@dataclass(frozen=True)
class Chunk:
    resolution: int
    index: int
    variant: int | None = None

    @property
    def tag(self) -> str:
        if self.variant is None:
            return str(self.index)
        return f"m{self.resolution}-{self.variant}-{self.index}"

    def mesh(self, p: Problem) -> Mesh:
        if not self.variant:
            return make_mesh(p.bounds, self.resolution)
        return make_mesh(
            p.bounds, self.resolution, kind="unstructured", seed=320 + self.variant
        )

    @property
    def size(self) -> int:
        return BATCH if self.variant is None else 32

    def generator(self) -> np.random.Generator:
        if self.variant is None:
            return np.random.default_rng([1702, self.index])
        return np.random.default_rng([27613, self.resolution, self.variant, self.index])


def chunks(p: Problem) -> list[Chunk]:
    n = (48, 12, 6)[p.equation.dimension - 1]
    # Keep the more viscous and long-duration cases on their default
    # interactive grid. The other cases use the finer training resolution.
    if p.family in ("1d_cfd", "2d_cfd"):
        n = min(p.resolution, n)
    result = [Chunk(n, i) for i in range(0, pairs_needed(p), BATCH)]
    if signature(p) == signature(Problem(p.family)):
        for r, structured, perturbed in sorted(EXTRA.get(p.family, ())):
            result.extend(Chunk(r, i, 0) for i in range(structured))
            for variant in range(1, 9):
                result.extend(Chunk(r, i, variant) for i in range(perturbed // 8))
    return result


# Bump this identity when the realization stream, CG discretization or
# training observation schedule changes. The model key alone describes physics.
# v2 uses the common Galerkin kernels for transport and Darcy.
# Never mix newly generated targets with the previous training blocks.
LABEL_RECIPE = "scientific-solvers/cg-block/2"


def _stamp(
    p: Problem, chunk: Chunk, mesh: Mesh, fields: Array, labels: Array, forces: Array
) -> str:
    size, nodes, channels = chunk.size, len(mesh.points), len(p.equation.fields)
    ns = p.family == "ns_incom"
    expected = (
        (size, nodes, channels - int(ns)) if p.end else (size, len(mesh.cells)),
        (size, 11 if p.end else 1, nodes, channels),
        (size, nodes, 2) if ns else (0,),
    )
    identity = {
        "recipe": LABEL_RECIPE,
        "signature": signature(p),
        "index": chunk.tag,
        "resolution": chunk.resolution,
        "mesh": mesh.fingerprint,
    }
    checksum = sha256(encode(identity))
    for value, shape in zip((fields, labels, forces), expected, strict=True):
        if (
            value.shape != shape
            or value.dtype != np.float64
            or not np.isfinite(value).all()
        ):
            raise ValueError("Invalid training block shape, dtype or values.")
        checksum.update(str(value.shape).encode("ascii"))
        checksum.update(value.astype("<f8", copy=False).tobytes())
    return encode({**identity, "sha256": checksum.hexdigest()}).decode("ascii")


def _load_block(
    path: Path, p: Problem, chunk: Chunk, mesh: Mesh
) -> tuple[Array, Array, Array]:
    with np.load(path, allow_pickle=False) as archive:
        if sorted(archive.files) != ["fields", "forces", "labels", "stamp"]:
            raise ValueError(f"Unknown training block in {path}. Choose a fresh cache.")
        arrays = (archive["fields"], archive["labels"], archive["forces"])
        if str(archive["stamp"]) != _stamp(p, chunk, mesh, *arrays):
            raise ValueError(f"Training block identity or contents differ in {path}.")
        return arrays


def _save_block(
    path: Path,
    p: Problem,
    chunk: Chunk,
    mesh: Mesh,
    fields: Array,
    labels: Array,
    forces: Array,
) -> None:
    stamp = _stamp(p, chunk, mesh, fields, labels, forces)
    with TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder) / "block.npz"
        np.savez(temp, stamp=stamp, fields=fields, labels=labels, forces=forces)
        path.hardlink_to(temp)


def _shard(payload: str, chunk: Chunk, path: Path) -> None:
    p = Problem(**json.loads(payload))
    mesh = chunk.mesh(p)
    if path.is_symlink():
        raise ValueError(f"Expected a regular training block at {path}.")
    if path.is_file():
        _load_block(path, p, chunk, mesh)
        return
    rng = chunk.generator()
    fields = []
    labels = []
    forces = []
    for _ in range(chunk.size):
        data = _example(p, mesh, rng)
        result = solve(p, mesh, inputs=data, method="cg", frames=11)
        values = data.state if data.state is not None else data.permeability
        assert values is not None
        fields.append(values)
        if data.force is not None:
            forces.append(data.force)
        labels.append(result.values)
    _save_block(
        path, p, chunk, mesh, np.stack(fields), np.stack(labels), np.asarray(forces)
    )


def _train(
    p: Problem,
    paths: list[tuple[Chunk, Path]],
    dest: Path,
    device: str,
    iterations: int | None,
) -> None:
    tic = perf_counter()
    groups: dict[tuple[int, int], tuple[Mesh, list[tuple[Inputs, Array]]]] = {}
    for chunk, path in paths:
        key = (chunk.resolution, chunk.variant or 0)
        if key not in groups:
            groups[key] = (chunk.mesh(p), [])
        pairs = groups[key][1]
        fields, labels, forces = _load_block(path, p, chunk, groups[key][0])
        for j, (x, y) in enumerate(zip(fields, labels, strict=True)):
            data = (
                Inputs(permeability=x)
                if p.family == "darcy"
                else Inputs(x, force=forces[j] if len(forces) else None)
            )
            pairs.append((data, y))
    (mesh, pairs), *additional = groups.values()
    if iterations is None:
        iterations = 2800 if additional else 1800
    net = fit_pairs(
        p,
        mesh,
        pairs,
        additional=additional,
        device=device,
        iterations=iterations,
        width=32 if additional else 24,
    )
    with TemporaryDirectory(dir=dest.parent) as folder:
        temporary = Path(folder) / "model.npz"
        net.save(temporary)
        FieldNetwork.load(temporary, expected=net.fingerprint)
        dest.hardlink_to(temporary)
    print(
        "FIT",
        p.family,
        p.profile,
        net.samples,
        dest.stem,
        net.fingerprint,
        round(perf_counter() - tic, 2),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all-presets",
        action="store_true",
        help="Include every distinct physical file configuration.",
    )
    parser.add_argument(
        "--families",
        nargs="+",
        choices=tuple(EQUATIONS),
        help="Limit model preparation to selected equation families.",
    )
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument(
        "--cache", type=Path, default=Path(".local/scientific-solvers/training")
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--iterations",
        type=int,
        help="Override the 1800 single-mesh or 2800 multi-mesh optimizer steps.",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.workers < 1 or (args.iterations is not None and args.iterations < 1):
        parser.error("Use positive worker and training step counts.")
    args.models.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    jobs = configurations(args.all_presets)
    if args.families:
        jobs = {k: p for k, p in jobs.items() if p.family in args.families}
    paths: dict[str, list[tuple[Chunk, Path]]] = {}
    remaining: dict[str, int] = {}
    failures = 0
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=get_context("spawn")
    ) as workers:
        tasks = {}
        for key, p in jobs.items():
            if local_model(args.models, p) is not None:
                print("READY", p.family, key, flush=True)
                continue
            paths[key] = []
            for chunk in chunks(p):
                path = args.cache / f"{key}-{chunk.tag}.npz"
                paths[key].append((chunk, path))
                tasks[workers.submit(_shard, json.dumps(p.to_dict()), chunk, path)] = (
                    key
                )
            remaining[key] = len(paths[key])
        for task in as_completed(tasks):
            key = tasks[task]
            p = jobs[key]
            try:
                task.result()
                remaining[key] -= 1
                if remaining[key] == 0:
                    _train(
                        p,
                        paths[key],
                        model_path(args.models, p),
                        args.device,
                        args.iterations,
                    )
            except Exception as exc:
                failures += 1
                print("FAILED", p.family, key, type(exc).__name__, str(exc), flush=True)
    if failures:
        raise SystemExit(
            f"{failures} tasks failed. Successful models and chunks are reusable."
        )
    print("Prepared", len(jobs), "distinct models.")


if __name__ == "__main__":
    main()
