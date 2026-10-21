# T005: One reproducible neural-operator baseline

- Progress: Not started
- Requirement IDs: R04, R05, R10, R11, R12
- Entry: tiny validated data and manifests; approved backend trial

## Goal / read set
A trained model that loads independently and produces evaluated outputs through the shared contract. Read [neural](../context/neural-workflows.md), [adapters](../context/backends-and-adapters.md), [evidence](../context/experiments-and-evidence.md), dataset specifications and the accepted API decision.

## Plan
Use the source plan's PyTorch/DeepONet direction as the first candidate; evaluate DeepXDE reuse rather than presuming it is installed or writing every architecture. Record the selected implementation and tested versions. Stage CPU smoke training first; GPU work requires actual hardware/driver validation and authorized installation. JAX/FNO/GNO remain alternatives, not a simultaneous install requirement.

Separate model, training state, inference, normalization, checkpoint and PDE result. Record architecture, loss, optimizer, seeds, splits, dtype/device and training budget. Train only on training references, select with validation, keep calibration/final test roles distinct.

Exercise save/load in a fresh process and compare inference within declared tolerance. Produce offline metrics from untouched test data only after selection freezes. Capture data/training/model-load/compile/inference/transfer costs and memory; never claim speed from iterations alone. For recurrent/transient predictions, define rollout horizon and evaluation times, not just one-step error.

## Acceptance
Small reproducible training run; finite and shape-correct output; checkpoint/config/normalization round-trip; independent load/evaluate; split audit; cost/environment record; artifact hashes. A pretrained model or stub is labeled honestly. Store only reviewed small fixtures in Git; trained weights follow the artifact policy.

## Stop
GPU/native-library upgrade would alter the protected baseline without approval, data leakage, unsupported operator geometry/input mapping, or resource budget exceeded. Report the observed dependency conflict rather than silently switching backends.

## Evidence and handoff
- Base revision / branch / dirty state: not yet recorded
- Changed files: not yet recorded
- Commands, return codes and artifact paths: not yet recorded
- Review findings and disposition: not yet recorded
- Limits/blockers: not yet recorded
- Next safe action: execute only after entry conditions and owner assignment
- Owner completion acceptance: not yet recorded
