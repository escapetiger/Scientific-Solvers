# S11 · Codex self-review

Subject: e9b2794fbfd2738a224a6dfd05e5d5642ac9dd04103ab3a6b589f110d02ab0e1

14 December 2026 · Separate review under the internal delegation.

C1 and C4 verified against the complete validation histories, strict earliest-minimum selection, train and validation digests, mount list and the three saved trials. C2 verified on unchanged checkpoints in fresh processes and compared replica hashes after submission. C3 covered geometry, physical times, periodic averages, corrupt states and family mismatch. The documented physical heat example produced three times, two points and an exact zero trace. Four focused tests passed again.

```sh
set -e
python -m pytest -q -p no:cacheprovider -m 'integration and numerical' tests/test_spectral_torch.py
sha256sum .local/s11-*-01/selected.pt .local/s11-backup-01/*/selected.pt
PYTHONPATH=src python -B - <<'PY'
from pathlib import Path
code=Path("docs/development/stage1-models.md").read_text().split("```python\n")[1].split("```")[0]
exec(code)
assert values.shape==(3,2) and (values[:,0]==0).all()
PY
```

All exited 0. Preserve the transport miss, the loader fix and the distinction between validation against numerical fields and future continuous assessment. These restricted spectral models carry no OOD or performance guarantee.

Verdict: accept
