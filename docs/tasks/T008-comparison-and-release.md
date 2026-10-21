# T008: Scientific comparison, reproduction and delivery

- Progress: Not started
- Requirement IDs: R01–R12
- Entry: preceding requirements have linked evidence; final protocol frozen

## Goal / read set
Deliver the methods, artifacts and reproducible conclusions. Read [requirements](../project/requirements.md), [scope](../project/scope-and-deliverables.md), [evidence](../context/experiments-and-evidence.md), [workflow](../development/workflow.md), approved specifications and actual task evidence.

## Experiments
Run classical-only, neural-only, neural plus adaptation/correction, and the full hybrid policy on equivalent tasks and predefined quality targets. Account for tuning a credible classical baseline, warm/cold state, hardware, synchronization and transfer boundaries. Report paired samples, repeats, variability/intervals, failures, timeouts and ablations; do not selectively drop poor cases.

Separate data generation, training/tuning, load/compile, inference, diagnostics, adaptation, correction, fallback and total latency. Plot amortized lifecycle cost as a function of query count with assumptions; no finite break-even claim when hybrid online cost is not lower. Model/environment differences and task coverage must be disclosed.

Final ID/OOD tests remain untouched until the protocol freezes. Findings that inspire a new method require a new protocol/test arrangement, not retuning while calling the original test held out. Link tables/figures to scripts and raw recorded results.

## Reproduction and release
Reconstruct in an authorized clean environment and replay representative core/FEM/neural/hybrid workflows. Audit package/data/model provenance and distribution permissions. Hash and inventory source/config, weights, data/generators, technical/user documentation, examples and English report. Explicitly state unsupported platforms, MPI/GPU modes and unmet targets.

Owner authorization is required before public repository changes, package publication or artifact uploads. Finish a backup/restore exercise for irreplaceable artifacts. Do not include secrets, raw private URLs or local prefixes in delivery.

## Acceptance
Every requirement links to real evidence or an explicitly accepted limitation; clean reproduction succeeds on the declared platform; deliverables load and run from documented steps; no unsupported accuracy/speed claims; final owner/client review recorded as applicable.

## Stop
Unreproducible headline results, missing licenses/provenance, final-test leakage, hidden failed cases, or unapproved publication. An honest negative result is preferable to a fabricated successful benchmark.

## Evidence and handoff
- Base revision / branch / dirty state: not yet recorded
- Changed files: not yet recorded
- Commands, return codes and artifact paths: not yet recorded
- Review findings and disposition: not yet recorded
- Limits/blockers: not yet recorded
- Next safe action: execute only after entry conditions and owner assignment
- Owner completion acceptance: not yet recorded
