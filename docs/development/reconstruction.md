# Isolated CPU reconstruction evidence

The [December review](../reports/2026-12-08-acceptance.md) verified same-host Linux x86_64 serial CPU replay with Python 3.14.8, DOLFINx 0.11.0, PETSc 3.25.6, OpenMPI 5.0.11, NumPy 2.5.4 and PyTorch 2.14.1+cpu. The isolated prefix used 425 verified native artifacts and seven hash-pinned supplementary wheels. The original Conda declarations alone did not provide the full runtime.

## Reuse conditions

- Follow the [environment policy](environment.md). Reconstruct only in a new authorized prefix. Preserve the existing environment, declarations and private snapshots.
- Verify artifact origins and hashes against the [native snapshot](../../environments/conda-linux-64-explicit.txt) and [CPU supplement](../../environments/reconstruction-cpu-pip.txt). Inspect the host libraries separately.
- Test the installed wheel independently of the source path, then replay core, native, neural and hybrid examples with the recorded settings. Compare fields independently of timings.
- DOLFINx mapped the host CUDA runtime 13.3.29 even during CPU replay. CUDA-free machines, GPU environment reconstruction, other platforms and multi-rank MPI remain unverified.

## Recorded comparisons

`output-comparison.json` is PASS. Neural and hybrid max absolute nodal differences
are both exactly 0 against saved outputs, below predeclared 1e-12 and 1e-10. Their
canonical sorted compact JSON field SHA256s respectively match:

- Neural: `4db5c6050f66fcbd6b96862c3bbe346b654ef0ca1d54fcb9ca9c5f0b6bb5d5e5`.
- Hybrid: `82c8ca13739f8fb105298235b9ec6446f40c476e4d49be16d06a630a46042fa5`.

Hybrid remains PREDICT/ACCEPT, execution SUCCESS, runtime PASS, reference UNVERIFIED.
The four relative Poisson errors are exactly
[.04226554694879725,.010754870020024348,.0027008724971006475,
.0006759846696736724], rates [1.9744920307163027,1.993492649147392,
1.9983631008333633]. Error comparison difference 0 is within 1e-10; positive PETSc
reasons, boundary tolerance and unchanged last-two [1.7,2.3] convergence gate pass.
Checkpoint/query/criterion hashes match; comparison does not equate timing fields.

The original installation commands, failure investigation and measurements are preserved at `ed9c229:docs/development/reconstruction.md`. These results do not authorize a new installation or establish client reproduction.
