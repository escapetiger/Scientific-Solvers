# Three-family technical demonstration

The [interim report](../reports/interim-2.md) describes the methods. The [toolbox guide](toolbox.md) gives individual, configurable queries. This demonstration uses six existing development IDs, two per family. No held-out query or client artifact is needed.

## Expected paths

| Intervention | Poisson | Heat and signed transport | Complete field |
|---|---|---|---|
| None | ACCEPT | ACCEPT | Yes |
| Unavailable proposal | ADAPT, CORRECT, ACCEPT | CORRECT, ACCEPT | Yes |
| Loss during correction | ADAPT, CORRECT, FALLBACK, ACCEPT | CORRECT, FALLBACK, ACCEPT | Yes |
| Exhausted safety path | ADAPT, CORRECT, FALLBACK | CORRECT, FALLBACK | No |

The intervention forces a provider outage before retry. In Poisson the controller adapts to a boundary lift and then attempts Schwarz. In the transient examples failure at the first step leaves the initial state untouched. For later rollback, see [heat at step 33](../../research/evidence/S21/check-01.md) and [transport at steps 71 and 113](../../research/evidence/S22/check-01.md). Keep the execution report and reference validation separate. Exactly 18 returned fields should measure within the proposed ID limit, with six failed executions unverified and no returned solution.

## Isolated local replay

From the checkout, activate the existing scientific environment. The Linux demonstration requires Bubblewrap, the matching installed prefix and the three private model files. The query has no mounted reference store. The host then validates the four time rows or steady P1 row, decisions, execution, continuous errors, field hashes and report evidence. The signature comparison is exact on this development host. Cross-environment tolerances require separate review. Use a fresh private destination each time.


```sh
set -e
mkdir -m 700 .local/stage2-local-demo
prefix=$(python -B -c 'import sys; print(sys.prefix)')
timeout 600s bwrap --unshare-all --die-with-parent --clearenv \
 --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --proc /proc --dev /dev --tmpfs /tmp \
 --ro-bind "$prefix" "$prefix" --ro-bind /sys/devices/system /sys/devices/system \
 --ro-bind /sys/class/net /sys/class/net --ro-bind /sys/devices/virtual/net /sys/devices/virtual/net \
 --ro-bind "$PWD/src" /src --ro-bind "$PWD/scripts/stage2_review.py" /query.py \
 --ro-bind "$PWD/research/contracts/stage1-models.json" /research/contracts/stage1-models.json \
 --ro-bind "$PWD/research/contracts/poisson-calibration.json" /research/contracts/poisson-calibration.json \
 --ro-bind "$PWD/research/contracts/heat-calibration.json" /research/contracts/heat-calibration.json \
 --ro-bind "$PWD/research/contracts/transport-calibration.json" /research/contracts/transport-calibration.json \
 --ro-bind "$PWD/research/contracts/hybrid-policy.json" /research/contracts/hybrid-policy.json \
 --ro-bind "$PWD/.local/s11-poisson-01/selected.pt" /models/poisson.pt \
 --ro-bind "$PWD/.local/s11-heat-01/selected.pt" /models/heat.pt \
 --ro-bind "$PWD/.local/s11-transport-01/selected.pt" /models/transport.pt \
 --bind "$PWD/.local/stage2-local-demo" /out \
 --setenv PYTHONPATH /src --setenv HOME /tmp --setenv PATH "$prefix/bin:/usr/bin" \
 --setenv OMP_NUM_THREADS 1 --setenv OPENBLAS_NUM_THREADS 1 --chdir / \
 "$prefix/bin/python" -B /query.py demo /out/demo.json --models /models
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B scripts/stage2_review.py replay .local/stage2-local-demo/demo.json
```

The [inspection script](../../scripts/stage2_review.py) checks all three report tables against their source manifests. Its check mode additionally binds the original raw demonstration including times. Replay mode allows different measured times and raw record identities while requiring the same ordered field, decision, status and error signature. A hash mismatch must be investigated before reusing a result. The demo supplies no external witness, delivery, receipt or license.
