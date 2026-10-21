# Context: array and external-solver adapters

Read [environment policy](../development/environment.md) before changing dependencies. Current FEniCSx imports and a serial solve have been reported working; no reinstall or downgrade is needed by default.

Keep adapters at framework boundaries. Specify native mesh/function lifetime, MPI communicator ownership, local/ghost/global degrees of freedom, sampling/projection semantics, dtype, device and copies. PETSc/DOLFINx object handling follows the installed version; consult [official sources](../references/sources.md), not legacy FEniCS APIs.

For DOLFINx 0.11 linear problems use an explicit options prefix and check PETSc's converged reason (or error-on-nonconvergence). Imported solver classes do not prove a solve converged. Native objects may remain inside an adapter; persisted data should be stable arrays/metadata rather than opaque object pickles.

Do not pass Python objects between independent Conda processes as if they shared memory. Do not introduce this boundary unless needed. A neural path in the same process still needs explicit field transfer and synchronization accounting.

Verify actual computation, optional-import behavior, shape/dtype/device preservation, conversion and failed-backend behavior. MPI/GPU tests are separate capabilities. Preserve arrays' gradient semantics where supported; reject unsupported conversions rather than hiding a host fallback.
