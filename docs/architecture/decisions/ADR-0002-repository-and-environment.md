# ADR-0002: Standalone repository and current environment

- Status: Accepted (confirmed scope only)
- Decision date: 2026-10-20
- Decision owner: project owner
- Approval evidence: explicit owner instructions for personal-account standalone development; existing Conda environment and successful local FEniCSx checks reported in the conversation.
- Supersedes: the v13 proposed worksheet's obsolete requirement to recreate or inventory unrelated repositories. Unresolved worksheet fields are not retroactively accepted.

## Confirmed scope
Scientific Solvers is an independent repository under the owner's personal GitHub account. Do not inspect, copy, depend on or reorganize `asc-*` repositories or the `AI4SciComp` environment for this project. No fixed home directory or account login is assumed.

Codex and Claude Code alternate in the same repository with one shared `AGENTS.md`; `CLAUDE.md` imports it. Their memories and sessions are not a separate source of project decisions.

Continue with the existing `scientific-solvers` Conda environment and Python 3.14 series. FEniCSx/DOLFINx 0.11.0 is the first classical integration. Do not revert to Python 3.12, introduce uv, split the environment, or reinstall working libraries merely because an earlier plan suggested it.

## Evidence, not broader certification
The owner reports successful imports, mesh/function-space construction and single-process Poisson assembly/solve. The supplied installation log shows conda-forge and defaults in the channel list. Exact package versions/builds must be captured locally; this package contains no authentic lockfile or full environment export from the machine.

The observations do not establish multi-process MPI, GPU support, clean-machine reconstruction, neural framework compatibility, or a general Python-version support range. Different Python-looking build strings alone were not a sufficient basis for the earlier downgrade suggestion; use declared package constraints and execution tests.

## Still open / delegated to bounded tasks
The exact personal remote URL and visibility; distribution/import names; supported Python range beyond the working version; type checker/build backend; CI realization; license/IP/publication; GPU hardware/framework versions; official benchmark details and storage policy.

T000 inspects current files and records these questions. T001 may propose `scientific-solvers` / `scientific_solvers` as local package names, but must not claim that a PyPI name is owned or available. Public publication remains unauthorized.

## Environment-change procedure
Capture the current environment before dependency changes. Review a dry-run plan, protect known-working native libraries, and obtain approval for real modifications. Optional native-solver environments or process boundaries may be considered only when evidence shows they are necessary. Keep users' core installation independent of optional FEM/ML packages.
