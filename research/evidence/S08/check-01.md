# S08 · Development pilot and neural replay

14 December 2026 · main ed9c229 with local edits · Linux x86_64, Python 3.14.8, DOLFINx 0.11.0, PETSc 3.25.6 real float64 on one rank. PyTorch 2.14.1+cu132 used the CPU. Pre-check `88eb6bdd9552c6f0c4772b84f079cb943e0039056d50a984d53ed99296d50eda`. The [training identity](../../contracts/pilot-training-source.json) binds a separate historical Poisson training and validation fixture. All groups here remain excluded from confirmatory testing. No new final sets were generated.

## Measurements

| Family | Grid | Attempts | External seconds | Maximum RSS KiB | Retained bytes | Label disposition |
|---|---|---:|---:|---:|---:|---|
| Poisson | 64 | 1 | 2.77 | 200396 | 650258 | QUALIFIED at 0.07025% |
| Heat | 32, 128 steps | 2 | 2.54 | 195712 | 417054 | Forced failure at 65, retry QUALIFIED at 0.24497% |
| Transport | 512 | 1 | 0.20 | 43028 | 311727 | ACCURACY_FAILED at 0.63345% |

- C1 · Each probe ran in a separate process within its development cap. The 0.5% ID label limit is unchanged. Stop the affected transport generation at this resolution. Do not feed this trajectory to training. A different reference strategy needs a separate bounded verification before production.
- C2 · Development group IDs were checked at readback. Two tests covering windows, meshes and checksum rejection passed in 0.27 s. Seed 20261021, 8 training and 4 validation groups, three updates. Four fresh-process predictions equalled in-process values exactly. Checkpoint SHA-256 `7aa43f4e62b77cdd3d4a98df7bcfe340d64d39ac3956de19fd5e1cd955fade47`. Mean development relative error **65.33%** missed the 5% development target. This checks integration only.
- C3 · The failed heat attempt took 2.11913 s and wrote 203 bytes of attempt data. The retry took 0.11935 s and wrote 150095 bytes. Both contribute to the totals. Outer process time includes startup, input checks, generation and readback. Peak process RSS is a high-water mark. The training, assessment and reload command took 21.57 s with maximum RSS 974304 KiB. Total retained size was 3644617 bytes including reports and network files. Single cold samples cannot estimate variability or sustained throughput.

## Commands

All returned 0. The output root was a new private directory created with `mkdir -m 700 .local/s08-01`. Use a fresh root for a repeat. The original development data, local outputs and model stay outside version control.

```sh
set -eo pipefail
export PYTHONPATH=src
root=.local/s08-01
training=.local/t005-cpu-01
python -B - <<'PY'
from pathlib import Path
import json, hashlib
plan=json.loads(Path("research/contracts/pilot-training-source.json").read_bytes())
for name,key in [("memberships.json","memberships_sha256"),("data/catalog.json","catalog_sha256")]:
    assert hashlib.sha256((Path(".local/t005-cpu-01")/name).read_bytes()).hexdigest()==plan[key]
print("development identities verified")
PY
for family in poisson heat transport; do
    cap=60
    if [ "$family" = transport ]; then cap=10; fi
    /usr/bin/time -f "%e s, %M KiB" timeout "$cap" python -B scripts/pilot_probe.py "$family" --output "$root/$family" | tee "$root/$family.json"
done
/usr/bin/time -f "%e s, %M KiB" timeout 120s python -B scripts/t005_deeponet.py train --data "$training/data" --memberships "$training/memberships.json" --steps 3 --output "$root/network"
python -B - <<'PY'
import json
from pathlib import Path
root=Path(".local/s08-01")
r=json.loads((root/"network/report.json").read_bytes())
assert r["training"]["completed_steps"] == 3 and r["status"]=="SUCCESS"
print("checkpoint",r["artifacts"]["checkpoint.pt"])
errors=[c["fresh_process_max_abs_difference"] for c in r["reports"] if c["role"]=="validation"]
assert len(errors)==4 and max(errors)<=1e-12
print("fresh",errors)
size=sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
assert size<=64*1024**2
print("total retained bytes",size)
PY
python -m pytest -q -p no:cacheprovider tests/test_dataset.py -k 'hash_paths or window_and_mesh'
ruff format --check scripts/pilot_probe.py
ruff check scripts/pilot_probe.py
tools/ss-os validate
```

## Probe identities and measured costs

```json
[
  {
    "attempts": [
      {
        "configuration": {
          "n": 64
        },
        "cost": {
          "bytes_written": 384730,
          "peak_rss_kib": 197580,
          "quality_seconds": 0.11295393299951684,
          "solver_assessment_seconds": 2.230732264011749,
          "storage_seconds": 0.04364000500936527,
          "wall_seconds": 2.3873350270005176
        },
        "errors": [
          0.000702509534868187
        ],
        "status": "QUALIFIED"
      }
    ],
    "catalog_sha256": "baf90c726249c3bb0f0d97d533a8a42ef3dc76b845c4315df7008a4fac72428b",
    "family": "poisson",
    "group_id": "a920fcf35bc74ee7d693b6c41ba8434fae66f2ebeb2c677af0df9d59764c2714",
    "label": "QUALIFIED",
    "manifest_sha256": "74e105e5d5a34a72799290f2434a4ed85698a2c7927eecc3e8be14fd5f84c6ae",
    "peak_rss_kib": 200396,
    "scope": "development-only generation and readback",
    "stored_bytes": 650258,
    "wall_seconds": 2.6035191229893826
  },
  {
    "attempts": [
      {
        "configuration": {
          "fail_step": 65,
          "n": 32,
          "steps": 128
        },
        "cost": {
          "bytes_written": 203,
          "peak_rss_kib": 191532,
          "quality_seconds": 0.00008923000132199377,
          "solver_assessment_seconds": 2.118826657999307,
          "storage_seconds": 0.00021173400455154479,
          "wall_seconds": 2.1191299089987297
        },
        "errors": [],
        "status": "EXECUTION_FAILED"
      },
      {
        "configuration": {
          "n": 32,
          "steps": 128
        },
        "cost": {
          "bytes_written": 150095,
          "peak_rss_kib": 192940,
          "quality_seconds": 0.02661378899938427,
          "solver_assessment_seconds": 0.08390858600614592,
          "storage_seconds": 0.00881829000718426,
          "wall_seconds": 0.11934918900078628
        },
        "errors": [
          0.0021114344260685833,
          0.0022065389953193995,
          0.002292412060490901,
          0.0024496507192885335
        ],
        "status": "QUALIFIED"
      }
    ],
    "catalog_sha256": "3e7812802ce00707e2b130cbf88874e3f190013d870397c55b38f088fbb43977",
    "family": "heat",
    "group_id": "065b8f516d34c20980c8f3e937bd0d40caadbd7db56c6b710fec7da4984fee42",
    "label": "QUALIFIED",
    "manifest_sha256": "3bcda64b8a6142357d440cb6ac3cea87c1ec9e3a39b91a46b2e0a66e97246850",
    "peak_rss_kib": 193836,
    "scope": "development-only generation and readback",
    "stored_bytes": 417054,
    "wall_seconds": 2.359144407004351
  },
  {
    "attempts": [
      {
        "configuration": {
          "n": 512
        },
        "cost": {
          "bytes_written": 46930,
          "peak_rss_kib": 42380,
          "quality_seconds": 0.0035787150118267164,
          "solver_assessment_seconds": 0.058717096006148495,
          "storage_seconds": 0.001723282999591902,
          "wall_seconds": 0.06402310500561725
        },
        "errors": [
          0.0035821749791998796,
          0.0038139588276647177,
          0.0044359835345165795,
          0.00633453158257714
        ],
        "status": "ACCURACY_FAILED"
      }
    ],
    "catalog_sha256": "1e0d330daf7d049761f57aa0faa460be45b919f61364baef5e90baee6cd79e09",
    "family": "transport",
    "group_id": "a104d07909ea1381a23ca86eda22a391c2ff1326960852017d3189eed3263e5b",
    "label": "ACCURACY_FAILED",
    "manifest_sha256": "a026f2b21e4e20e183ffe2cb00c05117d874c806cdb9f5a6a91f1a98004bb69f",
    "peak_rss_kib": 43020,
    "scope": "development-only generation and readback",
    "stored_bytes": 311727,
    "wall_seconds": 0.12003552900569048
  }
]
```

Next size workloads conservatively, resolve transfer of the transport reference to a qualified representation, and preserve the failed attempts.
