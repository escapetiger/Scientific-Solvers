# Scope and deliverables

## Purpose
Develop a research-grade Python PDE toolbox combining classical numerical solvers and neural operators, with reliability assessment, strategy scheduling, and hybrid computation. Deliver working methods and reproducible evidence rather than a full production platform.

## Current source basis
The supplied **15 October 2026 Statement of Work** specifies **three representative parameterized PDE classes: elliptic, parabolic, and hyperbolic**. Earlier target/clarification documents and v10-v13 used two or two-to-three classes. This development baseline uses the later supplied three-class plan; it does not assert that a signed contract has been inspected. See [source register](../references/sources.md).

Representative candidates in that plan are Poisson, heat conduction, and transport. First validate Poisson, then add the other classes incrementally. Do not reduce the delivery scope to the first pilot or implement all three at once. Final equations, parameter ranges, boundary/initial conditions, and dataset sizes require benchmark specifications.

## Research and delivery obligations
- Common problem/result and experiment contracts for independently usable classical and neural routes.
- Numerically justified reference solutions, reproducible data generators and benchmark datasets for the three agreed classes.
- A representative neural-operator training, checkpoint, loading, inference, and evaluation path, with trained weights and configurations as deliverables.
- Reliability assessment and accept/adapt/correct/fallback behavior, with explicit failures and controlled costs.
- Investigation of domain-decomposition hybrid computation, interface coupling and strategy scheduling; start with the elliptic pilot and extend to time-dependent cases where specified.
- Four-way comparisons: classical-only, neural-only, neural plus correction/adaptation, and the complete hybrid strategy; include ablations, repetitions, OOD tests, and cost accounting.
- Source, environments, examples, technical documentation, trained models, data/generators, and an English research report describing findings and limits.

The Statement of Work proposes ID error no more than 5% and agreed OOD error no more than 10% as reference targets, with test conditions finalized after baseline experiments. Define the norm, near-zero-reference handling, time checkpoints, aggregation, and failure treatment before evaluation. Never loosen an agreed criterion unilaterally or claim uniform acceleration/certified error bounds without evidence.

## Implementation priorities
FEniCSx is the first classical integration, already smoke-tested locally. The source plan favors PyTorch and DeepONet/DeepXDE for neural work; these remain to be installed/validated for this project, not mandatory core imports. FNO/GNO, JAX, PyMFEM and other alternatives are added only when a task justifies them.

No mandatory full AutoML/NAS system, autonomous scientific agent, broad production deployment, public leaderboard, or universal PDE coverage. Optional capabilities must not displace the scientific checks and deliverables above.

## Governance boundary
Repository hosting under a personal account does not decide IP, licensing, publication, budget, or contracting rights. Keep those materials outside agent startup context. Scope changes require owner/client confirmation as applicable; this package itself changes no contract.

Use the [requirement matrix](requirements.md) for evidence and the [roadmap](roadmap.md) for sequencing.
