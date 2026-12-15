# Stage 1 reference data

S10 implements the [S09 allocation](../project/sampling-plan.md) under the 14 December 2026 delegated local allocation. Keep the [bounded pilot](../benchmarks/dataset-protocol.md) unchanged. The new roster uses `stage1-design-v1` and the [reference data manifest](../../research/contracts/stage1-datasets.json) binds its identities. All stored labels are qualified numerical fields. The manifest provides no final evaluation authority.

## Per-family contract

The [generator](../../scripts/stage1_datasets.py) writes the roster and producer identities before the first solve. It uses serial float64 and strict JSON. The [benchmarks](../project/benchmark-cards.md) define physical coordinates, domains, parameters and analytic assessment. One independent group has one role across all times, meshes and retries.

| Family | Field | Reference producer |
|---|---|---|
| Poisson | P1 vertex values and physical triangular mesh | DOLFINx, 64 subdivisions per axis |
| Heat | P1 vertex values on the same mesh at 0, 1/16, 1/8, 1/4 | DOLFINx, 32 subdivisions per axis, 128 backward Euler steps, 512 only after a failed accuracy check |
| Transport | P0 cell averages on 512 cells with physical edges at the same four times | `transport-analytic-translated-p0-n512-v2`, analytic translation then projection |

For transport, multiply each translated sine at the cell center by the corresponding sinc factor. The third coefficient is additive. Integrate the squared discrepancy from the continuous profile with 8- and 12-point Gauss rules and check the analytic norm. The [upwind solver](../../research/contracts/transport-v1.json) remains available for comparisons. Its rejected S08 label remains rejected. Projection is an offline reference operation.

Require successful execution, verified quadrature, finite shape-correct fields and continuous relative spatial L2 at most 0.005 in distribution or 0.01 for a shifted population. Use the maximum over positive observation times for trajectories. Keep initial measurements. A missing metric, failed execution, invalid field or exhausted retry ends generation. Never substitute another group. Under each family and role the index binds descriptors in fixed order. Group and attempt number identify each disposition, measured solver and validation time, raw report and assessment. File writes use exclusive creation. Missing or corrupt completion data invalidate the store.

## Reproduction and isolation

Run only within a recorded allocation in the inspected scientific environment. The command below uses fresh destinations. Keep private directories outside Git and preserve interrupted attempts. After the pilot, verify eight training groups per family, the source identities, timings and storage. The full command rechecks the memberships and projected limits. Local generation has a two-hour allowance and a 4 GiB total storage ceiling including a replica. The writer reserves space for the replica and small probes. Check free disk and other runs separately.

```sh
PYTHONPATH=src python -B scripts/runtime_isolation.py
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /usr/bin/time -v timeout 120s python -B scripts/stage1_datasets.py --output .local/s10-replay-pilot
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /usr/bin/time -v timeout 7050s python -B scripts/stage1_datasets.py --output .local/s10-replay --full-from .local/s10-replay-pilot
```

Record a new digest after each run. Attempt costs and completion metadata vary. Compare the roster, index digests, fields and normalization separately. Inspect all attempt dispositions offline and retain complete process timing independently. The [reader](../../src/scientific_solvers/stage1.py) takes the trusted completion SHA-256 from the manifest.

```python
from pathlib import Path
import json
from scientific_solvers.stage1 import read_fields, normalization

root = Path(".local/s10-01")
manifest = json.loads(Path("research/contracts/stage1-datasets.json").read_bytes())
sha = manifest["complete_sha256"]
stats = normalization(root, "heat", complete_sha256=sha)
train = read_fields(root, "heat", "train", complete_sha256=sha)
group, field = next(train)
```

Train alone supplies equal-instance physical-volume and trapezoidal-time moments. Validation selects weights. Calibration requires a selection record with family, dataset, model and criterion digests. The caller must enforce selection provenance. The reader denies all final roles. Each field is detached CPU data. The generator and offline integrity auditor can inspect reference quality. No final field or measured error enters training, selection, calibration or online decisions.

The [Linux query launcher](../../scripts/runtime_isolation.py) uses Bubblewrap with private namespaces and a cleared environment. It binds one verified physical input file read-only, plus system software, the environment and package source. No reference directory is mounted. The launcher fails if the prerequisite is missing. Bind only the required training and validation roles in a training process. Direct access as the local file owner remains possible outside that namespace. Keep external assessment arrangements open. A same-disk private replica protects against some local damage only.
