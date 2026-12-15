# S05 · Codex self-review

Subject: 02f7c3af9e36481056a64516ae1861c379455fdbb1937acb7ed444abdd4b9d5e

14 December 2026 · Separate review under the internal delegation.

Compared [the results](check-01.md) with the four-grid gate and label admission logic. The four manifest digests matched.

- C1 · Both rectangle widths and a nonzero lift are represented. The last two rates fall inside [1.7, 2.3]. The repeat concerns field bytes only.
- C2 · Failed execution and insufficient accuracy have different dispositions. Neither qualifies a training label.

No blocking findings. Production throughput and full populations remain outside this check.

Post-submission check, exit 0.

```sh
python -B - <<'PY'
import hashlib,json
from pathlib import Path
p=json.loads(Path("research/contracts/poisson-v1.json").read_text())
assert p["family"]=="poisson" and p["coordinates"]=="physical"
for file, digest in p["sha256"].items():
    assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==digest
print(p["producer"], "four source and specification digests match")
PY
```

Verdict: accept
