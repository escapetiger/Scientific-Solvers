# S24 · Codex self-review

Subject: b329ba743077ad53cda5fe6217eb02ccf9aea200b1b4870748c9d4c8a201c3a4

14 December 2026 · Separate review under the internal delegation.

Inspected the second interim report, bounded review disposition, demonstrator, evidence manifest and verification script. Post-submission check follows.

```sh
set -e
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B scripts/stage2_review.py replay .local/stage2-local-demo/demo.json
python -B - <<'PY'
from pathlib import Path
import json
index=json.loads(Path("research/contracts/interim-2.json").read_bytes())
assert index['final_access'] is False
assert all(index[k] is None for k in ('written_conditions','transfer','client_witness'))
assert (index['demo']['attempts'],index['demo']['successes'],index['demo']['exhausted'])==(24,18,6)
assert "UNSIGNED" in Path("docs/project/test-schedule-v2.md").read_text()
PY
tools/ss-os cover G1
python3 -B scripts/check_context.py
git diff --check
```

Exit 0. C1. The repeated demonstration matched the recorded numerical signature over 24 attempts, retaining six exhausted paths and three complete family examples with correction and fallback. The tables track the integration, calibration and timing ledgers. C2. Reviewed negative and inconclusive findings, client and host limitations, unchanged test conditions and the status of the draft. The review remains internal. The release prerequisite for S25 is absent.

Verdict: accept
