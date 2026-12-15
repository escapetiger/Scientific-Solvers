"""Private serial CPU DOLFINx kernel for the P1 backward Euler comparison."""

import math
from contextlib import ExitStack
from typing import Any
from uuid import uuid4

from scientific_solvers import dataset as ds
from scientific_solvers.schwarz import _limits, _strips

N = 32
STEPS = 64
DT = 0.25 / STEPS


class ImplicitHeat:
    """M and K act on the fluctuation u-b. All work vectors are privately owned."""

    def __init__(self, p: dict[str, float], owners: ExitStack) -> None:
        import dolfinx
        import numpy as np
        import ufl
        from dolfinx import fem, mesh
        from dolfinx.fem import petsc
        from mpi4py import MPI
        from petsc4py import PETSc

        self.comm: Any = MPI.COMM_WORLD
        if (
            dolfinx.__version__ != "0.11.0"
            or self.comm.size != 1
            or np.dtype(PETSc.ScalarType) != np.dtype(np.float64)
        ):
            raise RuntimeError("Need serial DOLFINx 0.11.0 with real float64 PETSc")
        self.P = PETSc
        self.np = np
        self.owners = owners
        self.p = p
        domain = mesh.create_unit_square(
            self.comm, N, N, cell_type=mesh.CellType.triangle
        )
        space = fem.functionspace(domain, ("Lagrange", 1))
        facets = mesh.locate_entities_boundary(
            domain, 1, lambda x: np.ones(x.shape[1], bool)
        )
        self.boundary = fem.locate_dofs_topological(space, 1, facets)
        bc = fem.dirichletbc(np.float64(0), self.boundary, space)
        length = fem.Constant(domain, np.float64(p["L"]))
        kappa = fem.Constant(domain, np.float64(p["kappa"]))
        u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
        m = fem.form(length * u * v * ufl.dx)
        k = fem.form(
            kappa * (u.dx(0) * v.dx(0) / length + length * u.dx(1) * v.dx(1)) * ufl.dx
        )

        # Keep the borrowed index map alive even on partial construction.
        def retain(*native: object) -> None:
            """Release the references only after all PETSc resources close."""

        owners.callback(retain, domain, space, bc, length, kappa, m, k)
        self.mass = self._own(petsc.assemble_matrix(m, bcs=[bc]))
        self.stiffness = self._own(petsc.assemble_matrix(k, bcs=[bc]))
        self.mass.assemble()
        self.stiffness.assemble()
        self.matrix = self._own(self.mass.copy())
        self.matrix.axpy(DT, self.stiffness)
        self.matrix.assemble()
        self.xy = tuple(
            (float(x), float(y)) for x, y in space.tabulate_dof_coordinates()[:, :2]
        )
        self.cells = tuple(
            (int(ids[0]), int(ids[1]), int(ids[2]))
            for ids in (
                space.dofmap.cell_dofs(i)
                for i in range(domain.topology.index_map(2).size_local)
            )
        )
        self.old, self.trial, self.rhs, self.work, self.residual, self.delta = (
            self._own(self.mass.createVecRight()) for _ in range(6)
        )
        xy = np.array(self.xy)
        self.old.array[:] = (
            p["A"]
            * (np.sin(np.pi * xy[:, 0]) + p["beta"] * np.sin(2 * np.pi * xy[:, 0]))
            * np.sin(np.pi * xy[:, 1])
        )
        self.old.array[self.boundary] = 0.0
        self.mass.mult(self.old, self.rhs)
        self.energy = float(self.old.dot(self.rhs))
        self.cg: Any = None
        self.blocks: list[tuple[Any, Any, Any, Any]] = []
        self.shared: Any = None
        self.halves = _strips(self.xy, _limits(N, 4))
        self.norm = 0.0

    def _own(self, native: Any) -> Any:
        self.owners.callback(native.destroy)
        return native

    def _ksp(self, matrix: Any, local: bool) -> Any:
        ksp = self._own(self.P.KSP().create(self.comm))
        ksp.setOptionsPrefix(f"ss_heat_{uuid4().hex}_")
        ksp.setOperators(matrix)
        ksp.setType("preonly" if local else "cg")
        ksp.getPC().setType("lu" if local else "jacobi")
        return ksp

    def prepare(self) -> None:
        """Freeze the last committed state and the right hand side across retries."""
        self.mass.mult(self.old, self.rhs)
        self.rhs.array[self.boundary] = 0.0
        self.norm = float(self.rhs.norm())
        if self.norm <= 1e-14 or not math.isfinite(self.norm):
            raise ArithmeticError("Degenerate heat right hand side")

    def guess(self, values: Any) -> None:
        self.trial.array[:] = values - self.p["b"]
        self.trial.array[self.boundary] = 0.0

    def project(self) -> float | None:
        """One Galerkin scalar along the proposed direction enforces energy balance."""
        self.matrix.mult(self.trial, self.work)
        denominator = float(self.trial.dot(self.work))
        if not math.isfinite(denominator) or denominator <= 1e-24:
            return None
        alpha = float(self.trial.dot(self.rhs)) / denominator
        if not math.isfinite(alpha) or alpha <= 0:
            return None
        self.trial.scale(alpha)
        return alpha

    def global_step(self, initial: Any, iterations: int) -> ds.Record:
        if self.cg is None:
            self.cg = self._ksp(self.matrix, False)
        self.cg.setInitialGuessNonzero(initial is not None)
        if initial is None:
            self.trial.set(0.0)
        else:
            self.guess(initial)
        self.cg.setTolerances(rtol=1e-12, atol=1e-14, max_it=iterations)
        self.cg.solve(self.rhs, self.trial)
        return {
            "iterations": int(self.cg.getIterationNumber()),
            "ksp_reason": int(self.cg.getConvergedReason()),
            "max_iterations": iterations,
        }

    def _setup_strips(self) -> None:
        for indices in self.halves:
            ix = self.np.asarray(indices, dtype=self.P.IntType)
            subset = self._own(self.P.IS().createGeneral(ix, comm=self.comm))
            block = self._own(self.matrix.createSubMatrix(subset, subset))
            solver = self._ksp(block, True)
            self.blocks.append(
                (
                    ix,
                    solver,
                    self._own(block.createVecRight()),
                    self._own(block.createVecRight()),
                )
            )
        self.shared = self.np.intersect1d(self.blocks[0][0], self.blocks[1][0])

    def defect(self) -> float:
        self.matrix.mult(self.trial, self.residual)
        self.residual.aypx(-1.0, self.rhs)
        return float(self.residual.norm()) / self.norm

    def strip_step(self, initial: Any, *, fail: bool) -> ds.Record:
        """Reuse both principal LU factorizations throughout the correction suffix."""
        if not self.blocks:
            self._setup_strips()
        if initial is None:
            self.old.copy(self.trial)
        else:
            self.guess(initial)
        attempts = 0
        min_reason = None
        exchanges: list[float] = []
        for _ in range(12):
            change = 0.0
            for j, (ix, ksp, local, increment) in enumerate(self.blocks):
                self.defect()
                local.array[:] = self.residual.array[ix]
                attempts += 1
                if fail and j == 1:
                    return {
                        "attempts": attempts,
                        "converged": False,
                        "exchanges": exchanges,
                        "reason": "Injected loss of right strip",
                        "min_reason": min_reason,
                    }
                before = self.trial.array[self.shared].copy()
                ksp.solve(local, increment)
                reason = int(ksp.getConvergedReason())
                min_reason = reason if min_reason is None else min(min_reason, reason)
                if reason <= 0 or not self.np.isfinite(increment.array).all():
                    return {
                        "attempts": attempts,
                        "converged": False,
                        "exchanges": exchanges,
                        "reason": "Local solve failed",
                        "min_reason": min_reason,
                    }
                self.trial.array[ix] += increment.array
                change = max(
                    change,
                    float(
                        self.np.max(self.np.abs(self.trial.array[self.shared] - before))
                    ),
                )
            exchanges.append(change)
            if self.defect() <= 1e-12 and change <= 1e-10:
                return {
                    "attempts": attempts,
                    "converged": True,
                    "exchanges": exchanges,
                    "shared_nodes": int(self.shared.size),
                    "min_reason": min_reason,
                }
        return {
            "attempts": attempts,
            "converged": False,
            "exchanges": exchanges,
            "reason": "Sweep limit",
            "min_reason": min_reason,
        }

    def diagnostic(self) -> ds.Record:
        if not self.np.isfinite(self.trial.array).all():
            return {"valid": False}
        defect = self.defect()
        self.mass.mult(self.trial, self.work)
        energy = float(self.trial.dot(self.work))
        self.trial.copy(self.delta)
        self.delta.axpy(-1.0, self.old)
        self.mass.mult(self.delta, self.work)
        difference = float(self.delta.dot(self.work))
        self.stiffness.mult(self.trial, self.work)
        diffusion = 2 * DT * float(self.trial.dot(self.work))
        balance = energy - self.energy + difference + diffusion
        boundary = float(self.np.max(self.np.abs(self.trial.array[self.boundary])))
        if not all(map(math.isfinite, (defect, energy, balance, boundary))):
            return {"valid": False}
        return {
            "valid": 0 <= energy <= self.energy + 1e-12
            and abs(balance) <= 1e-10
            and boundary <= 1e-10,
            "defect": defect,
            "energy": energy,
            "balance": balance,
            "boundary": boundary,
        }

    def commit(self, energy: float) -> None:
        self.old, self.trial = self.trial, self.old
        self.energy = energy

    def snapshot(self) -> list[float]:
        return [float(v) for v in self.old.array + self.p["b"]]
