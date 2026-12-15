# S09 · Codex self-review

Subject: 0f9ccba6c55a2a022e0b32bc98e227e92b84e473d67756cb2f3fd640001e0312

14 December 2026 · Separate review under the internal delegation.

Reviewed the [audit](check-01.md), sampling code and planning assumptions. Repeated `python -m pytest -q -p no:cacheprovider tests/test_splits.py` with four passes, exit 0.

- C1 · Totals include rejected work. A separate reserve and forecast keep the low sample count visible.
- C2 · The design separates physical groups before derivatives, retains both signs and never replaces an outcome. The historical audit adds early groups beyond the current roster.
- C3 · Conditional risk depends on the accepted count. The projection estimate addresses analytic cell averages only and cannot rescue the failed upwind field.

No blocking findings for design. Full generation is a separate decision and needs a tested store and reference implementation.

Verdict: accept
