# S07 · Codex self-review

Subject: 70855584295453869295c65371e20213ffa634ab88401587fd455c33df65d2f8

14 December 2026 · Separate review under the internal delegation.

Reviewed the [verification](check-01.md), face indexing and independent reference formulas. Four generator and protocol hashes matched. C1 · Fluxes are formed from old values before any cell update. The negative speed fixture crosses the periodic seam in the correct direction. Joint convergence to cell averages supplements separate semi-discrete and fixed-grid time studies. Invalid CFL and malformed inputs are rejected. No blocking findings or long-time claim.

Post-submission check, exit 0.

```sh
python -B - <<'PY'
import hashlib,json
from pathlib import Path
p=json.loads(Path("research/contracts/transport-v1.json").read_text())
assert p["family"]=="transport" and p["coordinates"]=="physical"
for file, digest in p["sha256"].items():
    assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==digest
print(p["producer"], "four source and specification digests match")
PY
```

Verdict: accept
