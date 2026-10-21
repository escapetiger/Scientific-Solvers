# Coding and API standards

## Readability and mathematical meaning
Use English repository prose and descriptive English names for public concepts. Quoted original source titles and genuine data/fixture identifiers may retain their source spelling. Short mathematical names are appropriate in small numerical kernels when equations and units are clear. Keep `parameters` as the general term; use `coefficients`, `weights`, or `degrees_of_freedom` only for their specific meanings. Do not rename all parameters to coefficients.

Prefer composition, narrow structural protocols, functions and small data classes over deep inheritance. Declare shapes, dtype/device behavior, mutability, ownership and supported capabilities. Do not promise derivatives, adjoints, matrices, GPU or JIT support merely because an object is called Function or Operator.

Use four-space indentation, standard import grouping and Ruff-managed formatting. The initial formatting default is 88 columns unless an existing approved configuration differs. Use NumPy-style docstrings for public numerical APIs, with Parameters/Returns and meaningful shape/units/raises details where needed. Avoid elaborate documentation for trivial internal helpers.

## Behavior and error contracts
Constructors validate and store descriptions; expensive assembly, training, download, solve and accelerator allocation are explicit operations. No hidden global backend switching, side effects on import, arbitrary host copies, silently detached gradients, or silent dtype changes. Treat random state explicitly.

Validate cheap shape/domain requirements at boundaries. Use clear exceptions for invalid input; use a documented execution result for expected solver non-convergence. Do not swallow exceptions and return zeros, NaNs presented as success, or an unmarked classical fallback. Avoid broad `Any`, wildcard imports and `except Exception: pass`; deliberate third-party boundaries need narrow adapters and tests.

A frozen data class is not a deep-copy or ownership guarantee for arrays. Document aliasing and cache lifetime. Keep native mesh, communicator, model and solver ownership explicit.

## Tooling and compatibility
`pyproject.toml` owns Python package/tool metadata. Conda owns the native environment specification. Use Ruff and pytest initially; choose one static type checker based on the actual setup during T001 (Pyright is a candidate, not a claimed installed dependency). Do not add mypy and Pyright together by default. Pre-commit and import-graph tooling are optional until they solve an observed need.

The installed developer environment is not the package's mandatory dependency list. Keep NumPy as the baseline array dependency when implementation needs it; SciPy belongs where an algorithm needs it; FEM, ML and plotting integrations are optional and lazy. Do not promise untested Python versions in CI/classifiers.

## Required checks for a change
Behavioral changes need regression tests; numerical methods need method-specific verification; public API changes need caller/example updates and compatibility notes. Add failure/non-finite/shape cases. A third-party integration must be tested where the dependency is actually installed; an optional skip is not integration success.

Keep generated data, large arrays/models and machine-specific exports out of Git unless they are deliberately small, licensed fixtures. Code review follows [the workflow](workflow.md). Exact commands live in [the registry](../COMMANDS.md).
