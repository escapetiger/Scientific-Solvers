# Scope and deliverables

The [December brief](../references/sources.md) defines the planning scope. The owner approved a [six-month solo schedule](roadmap.md) with early completion where feasible. The brief retains three reviews over eight months. Record any agreed changes separately.

Build a Python research toolbox for parameterised Poisson, heat and transport problems. Evaluate accuracy, latency and reliability under common conditions. Use the [approved pilot benchmarks](../benchmarks/README.md) within their documented limits. Confirm the final populations, reference budgets and evaluation conditions in Stage 1.

## Research and delivery obligations
- Common problem/result and experiment contracts for independently usable classical and neural routes.
- Numerically justified reference solutions, reproducible data generators and benchmark datasets for the three agreed classes.
- A reproducible neural-operator training, checkpoint, loading, inference and evaluation path for each family, with trained weights and configurations as deliverables.
- Reliability assessment and accept/adapt/correct/fallback behavior, with explicit failures and controlled costs.
- Investigation of domain-decomposition hybrid computation, interface coupling and strategy scheduling; start with the elliptic pilot and extend the complete workflow to heat and transport.
- Four-way comparisons: classical-only, neural-only, neural plus correction/adaptation, and the complete hybrid strategy; include ablations, repetitions, OOD tests, and cost accounting.
- Source, environments, examples, technical documentation, trained models, data/generators, automated validation, two interim reports, client reproduction and an English research report describing findings and limits.

The Statement of Work proposes ID error no more than 5% and agreed OOD error no more than 10% as reference targets, with test conditions finalized after baseline experiments. Define the norm, near-zero-reference handling, time checkpoints, aggregation, and failure treatment before evaluation. Never loosen an agreed criterion unilaterally or claim uniform acceleration/certified error bounds without evidence.

## Implementation priorities
The existing Poisson pilot uses optional FEniCSx and PyTorch DeepONet integrations. Recheck them against the current requirements before extending them. Additional model families and accelerator work depend on a measured need and available time.

## Governance boundary
Repository hosting under a personal account does not decide IP, licensing, publication, budget, or contracting rights. Keep those materials outside agent startup context. Scope changes require owner/client confirmation as applicable; this package itself changes no contract.

Use the [requirement matrix](requirements.md) for evidence and the [roadmap](roadmap.md) for sequencing.
