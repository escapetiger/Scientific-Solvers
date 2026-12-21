"""A single method catalogue for controlled models and benchmark applications."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from ._checks import count, polynomial_degree, positive
from .catalog import ALL_EQUATIONS, BASIC_EQUATIONS, EQUATIONS, model_id


@dataclass(frozen=True, slots=True)
class Method:
    name: str
    description: str
    default: int = 2


FEM_METHODS: Mapping[str, Method] = MappingProxyType(
    {
        "cg": Method(
            "Continuous FEM",
            "Share the field across element interfaces. Set the polynomial degree for this formulation.",
        ),
        "condensed": Method(
            "Static condensation",
            "Eliminate interior degrees of freedom before the global solve.",
        ),
        "cr": Method(
            "Crouzeix–Raviart",
            "Nonconforming linear functions with shared facet means.",
            1,
        ),
        "dg": Method(
            "Discontinuous FEM",
            "Keep separate traces on each cell and couple them with numerical fluxes.",
        ),
        "iipg": Method(
            "Incomplete IP",
            "Omit the adjoint consistency term in the interior penalty form.",
        ),
        "nipg": Method(
            "Nonsymmetric IP", "Reverse the adjoint term in the interior penalty form."
        ),
        "mixed": Method(
            "Mixed RT–L²",
            "Solve for a normal-continuous flux and a discontinuous scalar field.",
            1,
        ),
        "hybrid": Method(
            "Hybridized mixed",
            "Solve for a facet pressure and recover local RT flux and pressure.",
            1,
        ),
        "hdg": Method(
            "Hybridizable DG",
            "Couple broken polynomials through a single-valued facet unknown.",
        ),
        "dpg": Method(
            "Primal DPG",
            "Use enriched broken test functions and an independent normal flux trace.",
            1,
        ),
        "iga": Method(
            "Isogeometric", "Use a tensor-product spline patch on the structured grid."
        ),
        "q_h1": Method(
            "Tensor H¹",
            "Continuous tensor-product polynomials on quadrilaterals or hexahedra.",
        ),
        "q_dg": Method(
            "Tensor DG",
            "Discontinuous tensor polynomials with face fluxes on a box mesh.",
        ),
        "q_mixed": Method(
            "Tensor RT–L²",
            "Pair a tensor-product RT flux with discontinuous box pressure.",
            1,
        ),
        "q_nd": Method(
            "Tensor Nédélec",
            "Preserve tangential continuity across Cartesian faces.",
            1,
        ),
        "q_rt": Method(
            "Tensor RT", "Preserve normal continuity across Cartesian faces.", 1
        ),
        "nd": Method(
            "Nédélec", "H(curl) edge elements with continuous tangential traces.", 1
        ),
        "rt": Method(
            "Raviart–Thomas", "H(div) elements with continuous normal traces.", 1
        ),
        "supg": Method(
            "SUPG", "Stabilize Galerkin transport with a streamline test perturbation."
        ),
        "q_central": Method(
            "Tensor central DG",
            "Use averaged traces on Cartesian box faces.",
        ),
        "q_supg": Method(
            "Tensor SUPG",
            "Use streamline tests on Cartesian boxes.",
        ),
        "central": Method(
            "Central DG", "Use the mean interior flux without upwind dissipation."
        ),
    }
)


def is_transport(family: str) -> bool:
    return model_id(family) == "advection"


def uses_balance_law(family: str, options: Mapping[str, object] | None = None) -> bool:
    """Whether the multiphysics time stepper is available or selected."""
    if model_id(family) == "burgers":
        return options is None or options.get("scheme") != "galerkin"
    return family in EQUATIONS and family not in ("darcy", "advection")


def method_groups(family: str) -> dict[str, tuple[str, ...]]:
    """One user-facing method per space or variational approach.

    The first entry in each group gives the default formulation. Variants
    use the same degree control, and never encode a specific order.
    """
    if family not in ALL_EQUATIONS:
        raise ValueError(f"Unknown equation {family!r}.")
    model = model_id(family)
    multi = ALL_EQUATIONS[family].dimension > 1
    groups: dict[str, tuple[str, ...]]
    if model == "advection":
        groups = {
            "cg": ("cg", "supg", *(("q_h1", "q_supg") if multi else ())),
            "dg": ("dg", "central", *(("q_dg", "q_central") if multi else ())),
        }
    elif model in ("heat", "wave"):
        groups = {
            "cg": ("cg", "q_h1") if multi else ("cg",),
            "dg": ("dg", "q_dg") if multi else ("dg",),
        }
    elif model in ("poisson", "elasticity", "darcy"):
        groups = {
            "cg": ("cg", "condensed", *(("q_h1",) if multi else ())),
            "dg": ("dg", "iipg", "nipg", *(("q_dg",) if multi else ())),
        }
        if model != "elasticity":
            if multi:
                groups.update(cr=("cr",), mixed=("mixed", "hybrid", "q_mixed"))
            groups.update(hdg=("hdg",), dpg=("dpg",), iga=("iga",))
    elif model == "maxwell":
        groups = {"nd": ("nd", "condensed", "q_nd")}
    elif model == "grad_div":
        groups = {"rt": ("rt", "condensed", "q_rt")}
    else:
        groups = {"cg": ("cg",), "dg": ("dg",)}
    if family in EQUATIONS:
        groups.update(neural=("neural",), noem=("noem",))
    return groups


def methods_for(family: str) -> tuple[str, ...]:
    """Selectable solver families in catalogue order."""
    return tuple(method_groups(family))


def formulations_for(family: str) -> tuple[str, ...]:
    """Every explicit solver configuration, including alternate fluxes and bases."""
    return tuple(m for choices in method_groups(family).values() for m in choices)


def requires_grid(method: str) -> bool:
    """Whether a formulation needs a structured Cartesian mesh."""
    return method == "iga" or method.startswith("q_")


def primary_family(family: str, method: str) -> str:
    """Native polynomial space for the primary unknown of a formulation."""
    if method not in FEM_METHODS:
        raise ValueError("Incompatible finite element method and equation.")
    if method == "iga":
        return "NURBS"
    if method == "cr":
        return "CR"
    if method in (
        "dg",
        "iipg",
        "nipg",
        "central",
        "hdg",
        "q_dg",
        "q_central",
        "mixed",
        "hybrid",
        "q_mixed",
    ):
        return "L2"
    return {"maxwell": "ND", "grad_div": "RT"}.get(model_id(family), "H1")


def canonical_method(family: str, method: str) -> str:
    """Read previous studies without maintaining duplicate implementations."""
    available = formulations_for(family)
    if method in available:
        return method
    if isinstance(method, str) and not uses_balance_law(family):
        alias = {"h1": "cg", "upwind" if is_transport(family) else "sipg": "dg"}.get(
            method
        )
        if alias and alias in available:
            return alias
    raise ValueError(f"Choose a method for {family} from {', '.join(available)}.")


_BROKEN_TRANSPORT = ("dg", "central", "q_dg", "q_central")


def series_method(name: str) -> tuple[str, int | None]:
    """Decode an optional study label such as dg@3 into solver and degree.

    Labels distinguish orders in comparisons. They are never solver IDs
    stored in native fields or passed to the mathematical kernels.
    """
    if not isinstance(name, str):
        raise ValueError("Choose a method identifier.")
    method, sep, suffix = name.partition("@")
    if not sep:
        return method, None
    if (
        method not in FEM_METHODS
        or not suffix.isascii()
        or not suffix.isdecimal()
        or len(suffix) > 4
        or (
            suffix.startswith("0")
            and (suffix != "0" or method not in _BROKEN_TRANSPORT)
        )
    ):
        raise ValueError("Use a finite element method and degree such as dg@3.")
    return method, polynomial_degree(int(suffix), 0, lobatto=True)


def degree_minimum(family: str, method: str) -> int:
    if is_transport(family) and method in _BROKEN_TRANSPORT:
        return 0
    if method != "condensed":
        return 1
    d = ALL_EQUATIONS[family].dimension
    if model_id(family) == "grad_div":
        return 2
    if model_id(family) == "maxwell":
        return d
    return d + 1


def settings(
    family: str,
    method: str,
    *,
    degree: int | None = None,
    solver: str | None = None,
    assembly: str | None = None,
    penalty: float | None = None,
    integrator: str | None = None,
    scheme: str | None = None,
    enrichment: int | None = None,
) -> dict[str, int | float | str]:
    """Resolve and validate only controls used by this formulation."""
    original = method
    method = canonical_method(family, method)
    if method not in FEM_METHODS:
        if any(
            v is not None
            for v in (degree, solver, assembly, penalty, enrichment, integrator, scheme)
        ):
            raise ValueError(
                "Select a finite element library method to configure its basis or solver."
            )
        return {}
    minimum = degree_minimum(family, method)
    default = (
        1
        if original in ("cg", "dg") and family not in BASIC_EQUATIONS
        else FEM_METHODS[method].default
    )
    p = count(
        max(minimum, default) if degree is None else degree,
        "degree",
        minimum,
    )
    polynomial_degree(
        p,
        lobatto=(
            ALL_EQUATIONS[family].dimension == 1
            and not uses_balance_law(family)
            and method in ("cg", "dg", "central", "supg", "iipg", "nipg", "condensed")
        ),
    )
    if method == "cr" and p != 1:
        raise ValueError("Crouzeix–Raviart requires degree one.")
    result: dict[str, int | float | str] = {"degree": p}
    if model_id(family) == "burgers":
        scheme = (
            scheme
            if scheme is not None
            else ("graph" if family in EQUATIONS else "galerkin")
        )
        if scheme not in ("graph", "galerkin"):
            raise ValueError(
                "Choose graph stabilization or the smooth Galerkin scheme."
            )
        result["scheme"] = scheme
    elif scheme is not None:
        raise ValueError("The nonlinear scheme setting applies to Burgers only.")
    if is_transport(family):
        if integrator is None:
            integrator = (
                "midpoint"
                if family == "advection" and original in ("h1", "upwind")
                else "taylor"
            )
        if integrator not in ("midpoint", "taylor"):
            raise ValueError("Choose midpoint or taylor for linear transport.")
        result["integrator"] = integrator
    elif model_id(family) in ("heat", "wave"):
        default_time = "newmark" if model_id(family) == "wave" else "crank_nicolson"
        if integrator not in (None, default_time, "radau"):
            raise ValueError(f"Choose {default_time} or radau for this equation.")
        result["integrator"] = default_time if integrator is None else integrator
    elif integrator is not None:
        raise ValueError("Select time integration on advection, heat or waves.")
    if not ALL_EQUATIONS[family].end and method in (
        "cg",
        "q_h1",
        "nd",
        "rt",
        "q_nd",
        "q_rt",
    ):
        if assembly is not None and assembly not in ("full", "partial"):
            raise ValueError("Choose full or partial assembly.")
        result["assembly"] = "full" if assembly is None else assembly
        if assembly == "partial":
            if solver == "direct":
                raise ValueError("Choose a Krylov solver for partial assembly.")
            if solver is None:
                solver = "cg"
    elif assembly is not None:
        raise ValueError("Assembly is fixed for this formulation.")
    if ALL_EQUATIONS[family].end:
        if solver is not None:
            raise ValueError("The selected time integrator controls the linear solver.")
    else:
        sol = "direct" if solver is None else solver
        if sol not in ("direct", "cg", "gmres", "minres", "bicgstab"):
            raise ValueError("Choose direct, cg, gmres, minres or bicgstab.")
        if method in ("mixed", "q_mixed") and sol == "cg":
            raise ValueError("CG requires a positive definite system.")
        if method in ("iipg", "nipg") and sol in ("cg", "minres"):
            raise ValueError("Use direct, gmres or bicgstab for a nonsymmetric system.")
        result["solver"] = sol
    if method in ("iipg", "nipg", "hdg") or (
        method in ("dg", "q_dg")
        and not is_transport(family)
        and not uses_balance_law(family)
    ):
        result["penalty"] = positive(4.0 if penalty is None else penalty, "penalty")
    elif penalty is not None:
        raise ValueError("This formulation does not use a penalty.")
    if method == "dpg":
        least = max(1, ALL_EQUATIONS[family].dimension - 1)
        result["enrichment"] = count(
            least if enrichment is None else enrichment, "enrichment", least
        )
        polynomial_degree(p + int(result["enrichment"]))
    elif enrichment is not None:
        raise ValueError("Only DPG accepts test enrichment.")
    return result
