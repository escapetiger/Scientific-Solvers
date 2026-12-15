# S20 · Codex self-review

Subject: b3f45df820f89f2a3c9fb4bd3945933b11ac018ed39fc403f4edf3a72e9af325

14 December 2026 · Separate review under the internal delegation.

Reviewed all six outputs and rechecked the first pair and tests after submission.

```sh
set -e
PYTHONPATH=src python -B scripts/poisson_comparison.py --score .local/s20-01/records.json .local/s20-02/records.json >/dev/null
python -m pytest -q -p no:cacheprovider tests/test_coordinated_poisson.py -m ''
python3 -B scripts/check_context.py
git diff --check
```

Exit 0. Ten focused tests passed. C1 uses eight physical groups shared by four controls and routes in rotating order. C2 recomputes continuous errors from exported fields and checks mutually exclusive clocks. The nominal hybrid did no numerical correction and showed no latency advantage over CG. C3 includes two failed local attempts followed by different recovery outcomes across interventions. All three raw archives agree by the declared signature. The documentation-only failure was retained and resolved. No test-release or population claim. The transient contract preserves recovery times, failed prefixes and independent trajectory units.

Verdict: accept
