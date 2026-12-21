# Context map

Start with the [current software task](tasks/accuracy.md), [toolbox guide](../README.md), [finite element library](finite-elements.md), [PDEBench catalogue](pdebench.md), [commands](COMMANDS.md), [operator guide](operators.md) and [verification record](reports/workspaces.md). The root package is the only supported installation. Use `methods_for(family)` for method groups and `formulations_for(family)` for their configurations.

## Product development

- Version 0.8.0.dev0 adds [learned spectral responses](response.md). See the [experiment](../research/response/README.md), [decision](architecture/decisions/ADR-0013-spectral-responses.md) and [review](tasks/accuracy.md).
- Version 0.7.0.dev2 shows [one language at a time](workspaces.md#language-and-search). See the [display decision](architecture/decisions/ADR-0012-language-switch.md) and [checks](tasks/language.md).
- Version 0.7.0.dev1 introduced [English and Simplified Chinese in every workspace](workspaces.md#language-and-search). See the [display decision](architecture/decisions/ADR-0011-bilingual-workbench.md) and [checks](tasks/bilingual.md).
- Version 0.7.0.dev0 separates [Schemes, Operators, Orchestrators and Benchmarks](workspaces.md). See the [workflow and numerical checks](reports/workspaces.md) and [architecture decision](architecture/decisions/ADR-0010-workspaces.md).
- Version 0.6.0.dev0 adds [Operators](operators.md), a composable training, inference and evaluation workspace with [verified examples](reports/operators.md) and a shared model library.
- Version 0.5.0.dev0 unifies [Basics and PDEBench](tasks/basics.md) through common solver settings, high-order spaces and [measured convergence](reports/basics.md).
- Version 0.4.0.dev0 adds the [finite element methods and interactive plots](tasks/fem-zoom.md). The [comparison workbench](tasks/method-comparison.md) and its [checks](reports/pdebench-comparison.md) describe 0.3.0.dev1.
- The [PDEBench baseline](tasks/pdebench.md) and its [numerical evidence](reports/pdebench.md) describe version 0.3.0.dev0.
- The [architecture](architecture/overview.md) describes the active model, mesh, weak forms, trained operators and workbench. The [motif guide](architecture/noem.md) covers the earlier reusable NOEM elements and the [historical measurements](reports/noem.md) from that release.
- Use the [architecture decisions](architecture/decisions/README.md), [workflow](development/workflow.md), [environment](development/environment.md) and [evidence rules](context/experiments-and-evidence.md). Treat client and approval records separately from product experiments.
- Follow the [development queue](tasks/README.md). Code lives in [src/scientific_solvers](../src/scientific_solvers/), with [examples](../examples/), [tests](../tests/) and [verification scripts](../scripts/).

## Historical study

The [status](STATUS.md), [study cards](tasks/solo-work.md), [research plan](../research/plan.toml) and [OS](OS.md) track the previously reviewed study. Its recorded requirements, benchmarks, reports, project decisions, delivery notes and original environments describe that specific study. Historical source links point to the reviewed revision when files have left the product. Use [the study restoration procedure](delivery/restoration.md) in a separate checkout for reproduction. These sources confer no product accuracy or acceptance claims.

The original study remains blocked at S25. Its sealed samples do not participate in this product's testing or model preparation.
