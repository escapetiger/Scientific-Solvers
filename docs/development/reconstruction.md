# T008 isolated reconstruction plan and evidence

Owner authorization: 2026-10-22 request to resolve clean-environment reproduction
using a new isolated environment. This does not authorize modifications to the
working scientific-solvers environment, old snapshots, accepted ADRs, model/policy
tuning, publication or rights decisions. Evidence root is the new ignored private
directory `.local/t008-reconstruction-01/`; every output is new.

## Plan recorded before installation

The broad `environments/environment.yml` declares Python3.14 and DOLFINx but not
exact native versions/builds, PyTorch or Hatchling. The original Linux64 explicit
snapshot specifies425 exact Conda artifacts including Python3.14.8, DOLFINx0.11.0,
real PETSc3.25.6/petsc4py, OpenMPI5.0.11, mpi4py4.1.2 and NumPy2.5.4. It omits
pip-installed PyTorch and build backend Hatchling. Neither file alone reconstructs
the complete project. Neither existing file will be rewritten by this experiment.

1. Preserve hashes of the active environment's Conda metadata and installed
   distribution metadata, environment declarations and all existing private
   snapshot files. Preserve the previously validated source/model/criterion.
2. Use a fresh absolute prefix under `.local/t008-reconstruction-01/env`, separate
   private package/cache/build/JIT/home directories and copied packages, not a
   clone or system-site-packages environment. No activation or inherited Python
   import paths. Confirm all transaction targets differ from the protected prefix.
3. Native package sources are exactly the URLs in the public explicit snapshot
   (conda-forge and any recorded Anaconda public URLs), with MD5 checksums from the
   matching425 existing package records added to a private derived lock. Retain
   original lock untouched. Inspect a Conda dry-run and a425-record transaction
   inventory before installation. Never proceed on an empty unverified plan.
4. Neural CPU source is the official PyTorch CPU index:
   `https://download.pytorch.org/whl/cpu/torch/`. Pin
   `torch==2.14.1+cpu`, CPython3.14/non-free-threaded Linux x86_64 wheel, published
   SHA256 `35103e180214793207f95d7e12e100ecba3ace6f5fb37e1fcefbb07e096ed180`.
   This deliberately verifies CPU inference rather than reconstructing CUDA13.2.
   Build backend `hatchling==1.32.4` comes from `https://pypi.org/simple` with its
   resolved dependencies; capture exact wheel sources/hashes in a pip dry-run
   report, then download and install only that reviewed wheel set. Reject any
   replacement of native Conda dependencies; inspect Torch requirements first.
5. Copy current dirty source/tests/scripts/docs/configuration to a new non-Git
   source directory, hash it, build a wheel using the isolated interpreter and
   reviewed Hatchling without implicit build dependency resolution, and install
   that wheel without dependencies. Test imports must resolve to this wheel,
   not the working checkout's src path or original environment.
6. Run core and numerical integration tests in the copied tree with pytest's
   pythonpath override cleared, and verify installed package origin explicitly.
   CUDA-only tests may skip in this CPU reconstruction and must be recorded.
   Run fresh-process selected checkpoint inference on the existing training query
   and the query-only hybrid example with the frozen criterion. No calibration,
   final-ID or OOD labels are copied/read for tuning. Numerical tests may create
   their own small declared synthetic/native fixtures; no production dataset.
7. Predeclared comparisons: CPU neural max absolute nodal difference<=1e-12;
   legacy T002 four-grid relative errors within absolute1e-10 of saved values and
   unchanged last-two rate gate[1.7,2.3]; hybrid identical action sequence/statuses
   and final nodal absolute difference<=1e-10. Check model/criterion/query hashes;
   numerical byte identity is reported only if observed. Timings need not match.
8. Record commands, exit codes, wall/RSS where available, versions, failures and
   limitations; rehash protected environment metadata and snapshots. T008's
   license/rights and final owner review remain separate acceptance gates.

Installation and result records will be appended only after execution. A failed
package source or transaction is retained; propose the smallest correction without
silently changing the active environment, numerical targets or accepted decisions.

## Reviewed native transaction

The explicit Conda CLI dry-run returned0 in5.99s but exited before artifact
resolution. Inspection of installed Conda's get_package_records_from_explicit
confirmed its deliberate early DryRunExit. Its empty transaction output was not
accepted as installation evidence. A private native_transaction.py instead used
Conda's exact artifact fetch and UnlinkLinkTransaction.verify, without execute.
It verified425 versions/builds/MD5s against the snapshot inventory in135.14s;
237 checksum-verified cached public archives were copied into the private cache,
and missing archives were fetched from their declared sources. No installed
libraries or existing environment were cloned. Native transaction review lists
425 exact links, zero unlinks and only the new prefix with copy semantics.
Verification prepares the new prefix directory; it does not install packages.
Review passed before the separately recorded offline CLI installation command.

The all-dependencies PyPI preflight returned0 and proposed mpmath1.3.0 using
PyPI SymPy metadata. Crucially, the actual new-prefix preflight shows the Conda
SymPy build permits mpmath<1.5; installed1.4.1 satisfies it. The earlier apparent
conflict was a cross-source metadata difference, not evidence of a broken current
environment. No mpmath correction is needed or authorized by this result.
The actual new-prefix plan adds missing filelock/networkx/fsspec as well as Torch
and Hatchling/build helpers. Runtime helper versions will match the existing
environment: filelock3.32.3, networkx3.6.1, fsspec2026.7.0. No Conda dependency
needs replacing. Pin and review the final pip plan before its separate installation.

## Installation and first checks

The reviewed offline Conda installation returned0:88.73s, peak RSS386388KiB.
Pinned target-prefix pip dry-run returned0 in1.87s: exactly seven additions,
zero existing Conda/native replacements. Hash-checked wheel download returned0
in3.98s; offline no-dependency installation returned0 in16.78s, peak160156KiB.
`pip check` returned0. The tested seven-wheel supplement is now recorded in
the new [CPU pip supplement](../../environments/reconstruction-cpu-pip.txt),
without altering either original declaration or snapshot.

Repository wheel build with isolated Hatchling returned0 in.77s; install returned0
in.92s. Wheel SHA256 is
`371ac855c8252954be8770b8177461a8f9b09feda008cd27aa48febd2d98e7d6`.
All16 package Python files match the captured source bytes. Copied src was moved
outside the test working directory after build; pytest pythonpath is overridden
empty. Thus test subprocesses that set PYTHONPATH=src cannot accidentally bypass
the installed wheel. Original working-tree source is never moved.

The first origin audit returned1 because static ldd reported unresolved library
names for import-loaded extensions. Imports actually succeeded. The revised audit
checks `/proc/self/maps`: loaded dolfinx/PETSc/MPI/Basix libraries all originate
in the new prefix, with no protected-prefix library/import path. It returned0;
both audit scripts/logs remain. No LD_LIBRARY_PATH workaround or library change.

The first installed-wheel core run returned1:125 pass/1 failure. The missing-
backend test re-added site-packages as its package root, exposing FEniCSx despite
-S. A minimal test-only correction copies just scientific_solvers into a temporary
subprocess path, valid for both src and installed-wheel layouts. Production code,
wheel and numerical targets are unchanged. Original failing evidence remains.
A single-file mypy invocation also returned1 because it omitted src from its
analysis roots; the documented full `python -m mypy` command passed33 files.
Corrected full core and numerical replay results are recorded after execution.

## Exact command recipe and retained records

These are the executed command vectors with the absolute evidence-root/interpreter
prefix factored into variables to avoid publishing a machine-specific home path.
The corresponding result JSON files contain the literal executed vectors, status
and process wall time. Private scripts/logs remain under the evidence root. Paths
already exist and output creation is exclusive; repeat only in a new directory.
The native transaction review script runs with the existing Conda manager's own
Python, not a package installation into the protected scientific environment.

```sh
reconstruction_root="$PWD/.local/t008-reconstruction-01"
reconstruction_python="$reconstruction_root/env/bin/python"

# Native fetch/transaction review, before applying the reviewed transaction:
timeout --signal=KILL 900s "$(dirname "$CONDA_EXE")/python" -u "$reconstruction_root/native_transaction.py"
python "$reconstruction_root/run_isolated.py" conda-install "$(command -v conda)" create --prefix "$reconstruction_root/env" --file "$reconstruction_root/conda-explicit-md5.txt" --format explicit --copy --no-default-packages --offline --yes

# Pip source/hash plan is frozen in pip-pinned-plan.json and pip-transaction-review.json:
python "$reconstruction_root/run_isolated.py" pip-download "$reconstruction_python" -I -m pip --isolated download --no-deps --require-hashes --only-binary=:all: --cache-dir "$reconstruction_root/pip-cache" --dest "$reconstruction_root/wheels" -r "$reconstruction_root/pip-sources.lock"
python "$reconstruction_root/run_isolated.py" pip-install "$reconstruction_python" -I -m pip --isolated install --no-index --no-deps --require-hashes --find-links "$reconstruction_root/wheels" --report "$reconstruction_root/pip-installed.json" -r "$reconstruction_root/pip-offline.lock"
python "$reconstruction_root/run_isolated.py" pip-check "$reconstruction_python" -I -m pip --isolated check
python "$reconstruction_root/run_isolated.py" wheel-build "$reconstruction_python" -I -m pip --isolated wheel --no-index --no-deps --no-build-isolation --wheel-dir "$reconstruction_root/project-wheel" .
python "$reconstruction_root/run_isolated.py" wheel-install "$reconstruction_python" -I -m pip --isolated install --no-index --no-deps "$reconstruction_root/project-wheel/scientific_solvers-0.1.0.dev0-py3-none-any.whl"

# Copied source/src is moved outside the working directory before these checks:
python "$reconstruction_root/run_isolated.py" environment-probe-v2 "$reconstruction_python" -I "$reconstruction_root/environment_probe_v2.py"
python "$reconstruction_root/run_isolated.py" core-tests-fixed "$reconstruction_python" -I -m pytest -q -p no:cacheprovider -o pythonpath=
python "$reconstruction_root/run_isolated.py" numerical-tests "$reconstruction_python" -I -m pytest -q -p no:cacheprovider -o pythonpath= -m 'integration and numerical' -s
python "$reconstruction_root/run_isolated.py" fresh-inference-complete "$reconstruction_python" -I scripts/t005_deeponet.py infer --checkpoint .local/t005-autonomous-01/selected.pt --query .local/t005-cpu-01/training-01/query-8.json --output .local/reconstructed-inference.json
python "$reconstruction_root/run_isolated.py" hybrid-inference "$reconstruction_python" -I examples/hybrid_poisson.py --checkpoint .local/t005-autonomous-01/selected.pt --criterion .local/t006-autonomous-03/criterion.json --output .local/reconstructed-hybrid
python "$reconstruction_root/run_isolated.py" poisson-example "$reconstruction_python" -I examples/poisson.py
python "$reconstruction_root/run_isolated.py" output-comparison "$reconstruction_python" -I "$reconstruction_root/compare_replay.py"
```

All final commands above returned0. Wrapper uses source as its working directory,
an isolated PATH/prefix, no user site/PYTHONPATH/PYTHONHOME, private XDG config/JIT
caches and a900s command cap; `/usr/bin/time` records wall/RSS per command.
Installed-wheel core:126 passed/32 deselected in2.40s (2.83s process,55612KiB).
Numerical:31 passed/1 skipped/126 deselected in19.16s (20.70s process,685308KiB).
Only skip is actual CUDA test: CPU wheel has no CUDA support. Real native solver,
retry/failure, heat/transport, checkpoint/resume and CPU neural tests ran.

The first fresh-inference command returned1 because the reconstruction copy omitted
the selected.json checkpoint integrity sidecar. Copying that existing hash-only
metadata sidecar, not a label, fixed the input omission. Original checkpoint files
were never overwritten. Final fresh-inference process3.28s/407500KiB; hybrid
5.34s/646616KiB; Poisson example2.53s. No saved-experiment retraining or threshold
selection; regression tests exercise their existing tiny synthetic training fits.

## Output comparisons and acceptance gates

`output-comparison.json` is PASS. Neural and hybrid max absolute nodal differences
are both exactly0 against saved outputs, below predeclared1e-12 and1e-10. Their
canonical sorted compact JSON field SHA256s respectively match:

- Neural: `4db5c6050f66fcbd6b96862c3bbe346b654ef0ca1d54fcb9ca9c5f0b6bb5d5e5`.
- Hybrid: `82c8ca13739f8fb105298235b9ec6446f40c476e4d49be16d06a630a46042fa5`.

Hybrid remains PREDICT/ACCEPT, execution SUCCESS, runtime PASS, reference UNVERIFIED.
The four relative Poisson errors are exactly
[.04226554694879725,.010754870020024348,.0027008724971006475,
.0006759846696736724], rates[1.9744920307163027,1.993492649147392,
1.9983631008333633]. Error comparison difference0 is within1e-10; positive PETSc
reasons, boundary tolerance and unchanged last-two[1.7,2.3] convergence gate pass.
Checkpoint/query/criterion hashes match; comparison does not equate timing fields.

`preservation-verification.json` confirms1793 protected environment metadata files,
11 original declaration/snapshot files and both original backup archives unchanged.
All425 installed native package names/versions/builds/MD5s equal the inventory.
This is targeted metadata/integrity evidence, not a claimed hash of every original
environment file. Same host/system libraries and verified cached public archives
are reused; no installed environment is cloned, and no cross-machine/cold-network
throughput or portability claim follows. Snapshot microarchitecture/builds limit
the supported reconstruction platform to the one actually tested.

Additional host audit: after NumPy import no libcudart is mapped; after DOLFINx
import the process maps the host CUDA runtime13.3.29 under `/usr/local/cuda-13.3/`.
Torch's CPU wheel reports torch.version.cuda=None. All other recorded mappings
are in the new prefix or standard system library directories; no protected-prefix
library is loaded. host-runtime-dependencies.json records that library's SHA256;
host-runtime-import-probe.json records the observed import sequence. Whether this
native runtime lookup is optional on a CUDA-free host has NOT BEEN TESTED. The
declaration plus pip supplement therefore is not a certificate for a CUDA-free
machine, and this observation is not GPU-computation verification. The tested
platform includes this host runtime; its installation source/rights are unverified.

| Gate | Current result |
|---|---|
| Reviewed isolated installation, original environment preserved | PASS |
| Wheel built/installed from captured dirty repository source | PASS |
| Core/native/CPU neural/hybrid replay with documented comparisons | PASS |
| Complete original declarations alone | FAIL as standalone; new optional seven-wheel supplement supplies missing pip runtime/build packages |
| CUDA reconstruction, CUDA-free-host replay, other OS/architecture, multi-rank MPI, remote CI | NOT RUN |
| T005 development mean<=5% | UNMET; original6.2319% result unchanged |
| Rights/provenance approval and final owner review/limitations acceptance | PENDING; T008 remains Blocked |

The reconstruction blocker is resolved for declared serial real-float64 Linux
x86_64 CPU use. No accepted ADR, approved benchmark, split, threshold, production
solver/model code or rights decision was changed. New public changes are this
record, the pip supplement, one test-only portability correction and owning
task/status/command/report updates. All original evidence is preserved.
