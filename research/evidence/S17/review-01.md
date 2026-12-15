# S17 · Codex self-review

Subject: aaf2a8b8ecce63a3c6f14d28e52bb5af69d5166ac1924eb9637833bdaeea89b2

14 December 2026 · Separate review under the internal delegation.

C1 verified event 92, role order, offline rank, timing and both denominators. C2 inspected the query inputs and accepted set computation. Nine focused checks passed again and the retained offline summary matched the contract. The first-use cost belongs to validation. Zero observed bad proposals precludes a nominal detection claim.

```sh
set -e
python -m pytest -q -p no:cacheprovider tests/test_poisson_indicators.py
python -B - <<'PY'
import json
from pathlib import Path
assert json.loads(Path(".local/s17-01/summary.json").read_bytes())==json.loads(Path("research/contracts/poisson-calibration.json").read_bytes())
PY
```

All exited 0. Preserve the assembled primary and separate calibration from future evaluation.

Verdict: accept
