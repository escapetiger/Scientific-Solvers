# ADR-0003: Compatible Poisson generation, offline assessment and run records

- Status: Accepted
- Date: 2026-10-21
- Decision owner: project owner
- Approval evidence: the owner's explicit 2026-10-21 request to finalize the latest reviewed ADR-0003 and implement its five bounded T003 increments. Numerical candidates remain subject to tests and owner review.
- Related: T002, T003, ADR-0001, ADR-0002

## Compatibility and scope
This records the final reviewed proposal in the owner conversation. It does not
supersede ADR-0001/0002 or authorize a universal Solver hierarchy, policy engine,
neural framework or scientific-environment changes.

Preserve PoissonProblem(cells_per_axis), solve_poisson(problem, *,
max_iterations=1000), its three-element result, observable report fields,
documented exceptions, failed/no-solution behavior, boundary-only validation,
legacy timing scope and decreasing-error/last-two-rate [1.7,2.3] gate.
Boundary PASS does not imply an L2 accuracy bound or convergence certificate.

Reference-free generation may share a private execution primitive with the
legacy wrapper. It must not call the combined function, access references,
evaluate analytical solution values or calculate reference error. Computing
prescribed forcing is legitimate runtime work. The legacy wrapper retains UFL
assessment and its existing error behavior.

## Outcomes and representations
Returned generation outcomes are a finite structurally valid candidate plus
SUCCESS, or no candidate plus explicit unsuccessful execution and diagnostic
reason. Usable does not mean accurate: finite boundary-invalid fields may have
SUCCESS execution and FAIL validation. Documented precondition exceptions are
not returned outcomes. Failed execution cannot yield an acceptable final field;
missing references cannot repair it or produce validation success.

Retain Solution's immutable owned coordinates (N,2), values (N,) and triangles
(T,3), without native aliases or execution/validation status. Preserve legacy
reports; shared interchange uses small typed mappings for execution (status,
producer, elapsed time/scope, message, backend diagnostics) and assessment
(status, scope/criterion, available measurements, threshold, reference identity).
Project legacy reports without mutation; the stub invents no PETSc diagnostics.

Keep Action (ACCEPT/ADAPT/CORRECT/FALLBACK), ExecutionStatus
(SUCCESS/FAILED/TIMED_OUT/CANCELLED) and ValidationStatus
(PASS/FAIL/UNVERIFIED) independent. Missing reference data gives UNVERIFIED and
absent reference-dependent measurements, never fabricated zero values.

## Canonical supplied-grid stub
Accept geometry-only immutable tuples, independently constructed without a
reference or solver result. For n in [2,256], require (n+1)^2 row-major nodes
j*(n+1)+i at (i/n,j/n), and exactly 2*n^2 triangles. Split every square
southwest-to-northeast: counterclockwise (v00,v10,v11), (v00,v11,v01).
Check finite canonical coordinates, integer in-range distinct indices and finite
positive areas. Every expected indexed triangle occurs exactly once: no gaps,
duplicates or extra cells. Coverage follows from canonical geometry and exact
expected connectivity, not total area alone. Do not build a generic validator.

Generate nodal values 16*x*(1-x)*y*(1-y), labelled
deterministic-polynomial-stub. The result is their P1 interpolant, not the
continuous polynomial, a trained prediction or an exact PDE solution.

## Continuous-reference assessment
For triangle (a,b,c), F(xi,eta)=a+xi*(b-a)+eta*(c-a) and
u_h(F)=(1-xi-eta)*u_a+xi*u_b+eta*u_c. Integrate squared error against the
continuous reference and divide by its integrated squared norm before the
square root. Nodal RMSE and an interpolated reference are different metrics.

Reference-triangle weights summing to 1/2 multiply abs(det[b-a,c-a]), with no
additional area factor. Reversing orientation must not change the integral.
Check finite fields, valid connectivity, nondegenerate cells and supported
unit-square triangulations. Stub validation remains canonical, not general.

Degree-8 quadrature is a candidate; compare with higher quadrature and existing
UFL assessment. Absolute agreement within 1e-10 in relative L2 error is proposed,
not pre-certified. The proposed new-evaluator reference-norm floor is 1e-12:
relative error is absent/UNVERIFIED at or below it; finite absolute error may be
recorded separately. Preserve the legacy squared-norm exception at <=1e-24.
Non-finite inputs/measurements are errors, not missing-data replacements.

## Version-1 manifest safety
Use a plain JSON mapping with exact integer schema_version=1, configuration,
producer, revision/dirty state, versions, elapsed time/scope, seeds where used,
artifact identity/hash, execution and separate assessments. No native objects
or raw environment exports. Optional action records must obey execution/final
acceptance invariants; no policy engine is introduced.

Recursively validate types, required fields, status invariants and finite
numbers, then serialize completely with allow_nan=False before file creation.
Readers reject unsupported versions, nonstandard constants and overflowed
numbers such as 1e999; parse_constant alone is insufficient. Unknown values may
be null, but invalid numbers are never silently replaced with null.

Create output exclusively, e.g. open(path, 'x', encoding='utf-8'). This prevents
race-time overwrite but is NOT crash-atomic publication. Interrupted or failed
I/O may leave an incomplete file and cannot be reported as success. Retain this
simple approach; durability, atomic publication and recovery are outside scope.

## Verification and unresolved numerical choices
Test legacy compatibility, both producers, status combinations, reference spies
and label perturbation, field/grid validity, affine P1 and quadrature/Jacobian
identities, degree/higher-degree/UFL agreement, JSON round-trips and rejection,
unsupported versions and exclusive existing-path refusal. Keep standard-library
core imports independent of scientific frameworks.

The rule/comparison evidence, proposed 1e-10 tolerance and reference-norm floor,
and application-specific thresholds need recorded tests and owner review.
No broader PDE, MPI, GPU, neural or remote CI support is established. Review
T003 results before completing that task or broadening this bounded decision.
