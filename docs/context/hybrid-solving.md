# Context: reliable hybrid computation

[ADR-0001](../architecture/decisions/ADR-0001-baseline-decisions.md) owns actions/statuses. Analysis computes evidence; policy chooses actions; orchestration executes within budgets. Residual computation is supplied by an appropriate numerical/physics provider, not hidden inside a policy or coupled to one training loss.

Runtime evidence can include residuals, constraints, uncertainty, input-distribution scores, solver status and cost estimates. It cannot include the query's withheld reference, realized error or test label. Low residual/uncertainty alone is not a universal error bound. Calibration is offline on designated non-test data.

Use ACCEPT, ADAPT, CORRECT and FALLBACK. Stop with an explicit execution outcome on failure, cancellation, timeout or exhausted budget; FAIL is not an additional policy action. An accepted candidate can have unknown true error. Report the tested runtime criterion without asserting offline error compliance.

Test acceptance, correction success/failure, fallback success/failure, missing/non-finite diagnostics, incompatible backends, repeated correction, timeout and cancellation. Reassess corrected/fallback outputs using the same available criterion. Never hide a full classical solve as a cheap diagnostic or discard its cost.

For domain decomposition define subdomains, interface values/fluxes, overlap or variational coupling, conservation/consistency, termination and recovery explicitly. Local reliability does not establish global convergence. Begin with one controllable partition; automated partition generation and long-time claims need separate evidence.

Record actual action sequence, reasons, calibrated-policy version and stage/end-to-end costs. Budgets prevent loops. Offline error evaluation and its cost remain separate from the production runtime path.
