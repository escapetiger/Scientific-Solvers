"""Basic models and the independent, pinned PDEBench catalogue. No I/O at import."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

UPSTREAM = "4ff3e3a4aa1561721b5571fa3a048a0a463e0568"
INDEX_BLOB = "3332b679127a6db3059243983a237332273483e7"
METHODS = ("cg", "dg", "neural", "noem")
# Composition names label runs, never individual discretizations.
GATES = ("input_gate", "agreement_gate")
MESHES = ("structured", "unstructured")
type Bounds = tuple[tuple[float, float], ...]


def participant_method(label: str) -> str:
    """Decode a repeatable benchmark participant without changing any solver IDs."""
    name, sep, index = label.partition("~")
    if sep and (name not in ("neural", *GATES) or index not in ("2", "3", "4")):
        raise ValueError(
            "Only operator and gate comparisons support numbered variants."
        )
    return name


@dataclass(frozen=True, slots=True)
class Equation:
    name: str
    dimension: int
    fields: tuple[str, ...]
    boundaries: tuple[str, ...]
    profiles: tuple[str, ...]
    defaults: tuple[tuple[str, float], ...]
    interval: tuple[float, float] = (0.0, 1.0)
    end: float = 1.0
    expression: str = field(kw_only=True)
    description: str = field(kw_only=True)


def _gas(dim: int, *profiles: str) -> Equation:
    return Equation(
        "Compressible Navier–Stokes",
        dim,
        ("density", *("vx", "vy", "vz")[:dim], "pressure"),
        ("periodic", "outflow") + (("shear",) if dim == 2 else ()),
        ("random", *profiles, "uniform"),
        (("gamma", 5 / 3), ("eta", 1e-8), ("zeta", 1e-8), ("mach", 1.0))
        + ((("ratio", 1.0),) if dim == 2 else ()),
        (-1.0, 1.0) if dim == 1 else (0.0, 1.0),
        expression="ρₜ + ∇ · (ρ v) = 0",
        description="Mass, momentum and energy",
    )


EQUATIONS: Mapping[str, Equation] = MappingProxyType(
    {
        "advection": Equation(
            "Advection",
            1,
            ("u",),
            ("periodic", "outflow"),
            ("waves", "sine", "gaussian", "uniform"),
            (("beta", 1.0), ("amplitude", 1.0), ("phase", 0.0)),
            end=2.0,
            expression="uₜ + β uₓ = 0",
            description="Linear transport",
        ),
        "burgers": Equation(
            "Burgers",
            1,
            ("u",),
            ("periodic", "outflow"),
            ("waves", "sine", "gaussian", "uniform"),
            (("nu", 0.01), ("amplitude", 1.0), ("phase", 0.0)),
            end=2.0,
            expression="uₜ + u uₓ = (ν/π) uₓₓ",
            description="Nonlinear transport",
        ),
        "1d_reacdiff": Equation(
            "Reaction–diffusion",
            1,
            ("u",),
            ("periodic", "insulated"),
            ("positive", "gaussian", "uniform"),
            (("nu", 0.5), ("rho", 1.0), ("amplitude", 0.5)),
            expression="uₜ = ν uₓₓ + ρ u(1 − u)",
            description="Fisher–KPP",
        ),
        "diff_sorp": Equation(
            "Diffusion–sorption",
            1,
            ("concentration",),
            ("sorption",),
            ("constant", "uniform"),
            (
                ("diffusion", 0.0005),
                ("porosity", 0.29),
                ("density", 2880.0),
                ("k_f", 0.00035),
                ("n_f", 0.874),
                ("inlet", 1.0),
                ("concentration", 0.1),
            ),
            end=500.0,
            expression="R(c) cₜ = D cₓₓ",
            description="Freundlich isotherm",
        ),
        "1d_cfd": _gas(1, "shock", *(f"sod{i}" for i in range(1, 8))),
        "darcy": Equation(
            "Darcy flow",
            2,
            ("pressure",),
            ("dirichlet",),
            ("binary", "layers", "uniform"),
            (("beta", 1.0), ("low", 0.1), ("high", 1.0), ("boundary_value", 0.0)),
            end=0.0,
            expression="−∇ · (a ∇p) = β",
            description="Pressure and permeability",
        ),
        "2d_reacdiff": Equation(
            "FitzHugh–Nagumo",
            2,
            ("u", "v"),
            ("insulated", "periodic"),
            ("noise", "spots", "uniform"),
            (("du", 0.001), ("dv", 0.005), ("k", 0.005), ("amplitude", 1.0)),
            (-1.0, 1.0),
            5.0,
            expression="uₜ = Dᵤ Δu + u − u³ − v − k",
            description="Two reacting species",
        ),
        "swe": Equation(
            "Shallow water",
            2,
            ("height", "vx", "vy"),
            ("outflow", "periodic", "wall"),
            ("radial", "uniform"),
            (("gravity", 1.0), ("radius", 0.5), ("inner", 2.0), ("outer", 1.0)),
            (-2.5, 2.5),
            1.0,
            expression="hₜ + ∇ · (h v) = 0",
            description="Depth and momentum",
        ),
        "ns_incom": Equation(
            "Incompressible Navier–Stokes",
            2,
            ("vx", "vy", "tracer", "pressure"),
            ("no_slip", "periodic"),
            ("random", "vortex", "uniform"),
            (("nu", 0.01), ("speed", 0.4), ("force", 0.15)),
            end=5.0,
            expression="vₜ + (v · ∇)v = −∇p + ν Δv + c f",
            description="Velocity and passive tracer",
        ),
        "2d_cfd": _gas(2, "turbulence", "quadrants", "kelvin_helmholtz", "orszag_tang"),
        "3d_cfd": _gas(3, "turbulence", "blast"),
    }
)


def _basics() -> dict[str, Equation]:
    examples = {}
    profiles = ("sine", "uniform", "gaussian")
    for d in (1, 2, 3):
        examples[f"advection_{d}d"] = Equation(
            "Linear advection",
            d,
            ("u",),
            ("periodic",),
            ("sine", "gaussian", "waves", "uniform"),
            tuple(
                ("v" + axis, speed) for axis, speed in zip("xyz"[:d], (1.0, 0.5, -0.25))
            )
            + (("amplitude", 1.0), ("phase", 0.7853981633974483)),
            end=0.25,
            expression="uₜ + v · ∇u = 0",
            description="Periodic translation",
        )
        examples[f"poisson_{d}d"] = Equation(
            "Poisson",
            d,
            ("u",),
            ("fixed_value",),
            profiles,
            (("conductivity", 1.0), ("source", 1.0), ("boundary_value", 0.0)),
            end=0.0,
            expression="−∇ · (k ∇u) = f",
            description="Scalar diffusion",
        )
        examples[f"heat_{d}d"] = Equation(
            "Heat equation",
            d,
            ("u",),
            ("zero_value",),
            ("sine", "gaussian", "second_mode"),
            (("conductivity", 0.1), ("amplitude", 1.0), ("source", 0.0)),
            end=0.25,
            expression="uₜ − ∇ · (k ∇u) = f",
            description="Temperature with prescribed boundary values",
        )
        examples[f"wave_{d}d"] = Equation(
            "Wave equation",
            d,
            ("u", "velocity"),
            ("zero_value",),
            ("sine", "gaussian", "second_mode"),
            (("speed", 1.0), ("amplitude", 1.0), ("source", 0.0)),
            end=1.0,
            expression="uₜₜ − c² Δu = f",
            description="Displacement and velocity · starts at rest",
        )
        if d == 1:
            continue
        force = tuple(
            ("f" + axis, 1.0 if i == 0 else 0.25) for i, axis in enumerate("xyz"[:d])
        )
        examples[f"elasticity_{d}d"] = Equation(
            "Linear elasticity",
            d,
            tuple("u" + axis for axis in "xyz"[:d]),
            ("clamped",),
            ("manufactured", *profiles),
            (("lame_lambda", 1.0), ("shear_modulus", 1.0), *force),
            end=0.0,
            expression="−∇ · (2μ ε(u) + λ div(u) I) = f",
            description="Displacement under a body force",
        )
        examples[f"maxwell_{d}d"] = Equation(
            "Definite Maxwell",
            d,
            tuple("e" + axis for axis in "xyz"[:d]),
            ("zero_tangent",),
            ("eigenmode", *profiles),
            (("curl_weight", 1.0), ("mass_weight", 1.0), *force),
            end=0.0,
            expression="curl (α curl E) + β E = f",
            description="Tangential continuity · H(curl)",
        )
        examples[f"grad_div_{d}d"] = Equation(
            "Grad-div",
            d,
            tuple("q" + axis for axis in "xyz"[:d]),
            ("zero_normal",),
            ("eigenmode", *profiles),
            (("div_weight", 1.0), ("mass_weight", 1.0), *force),
            end=0.0,
            expression="−∇ (α div q) + β q = f",
            description="Normal continuity · H(div)",
        )
    examples["burgers_1d"] = Equation(
        "Viscous Burgers",
        1,
        ("u",),
        ("periodic",),
        ("cole_hopf",),
        (("nu", 0.02), ("mean", 0.3), ("contrast", 0.45), ("phase", 0.0)),
        end=0.1,
        expression="uₜ + u uₓ = ν uₓₓ",
        description="Periodic Cole–Hopf solution",
    )
    return examples


BASIC_EQUATIONS: Mapping[str, Equation] = MappingProxyType(_basics())


def model_id(family: str) -> str:
    """Group dimensional variants without conflating their model with a preset."""
    return family.rsplit("_", 1)[0] if family in BASIC_EQUATIONS else family


PDEBENCH_EQUATIONS = EQUATIONS
ALL_EQUATIONS: Mapping[str, Equation] = MappingProxyType(
    {**BASIC_EQUATIONS, **PDEBENCH_EQUATIONS}
)


@dataclass(frozen=True, slots=True)
class Preset:
    filename: str
    family: str
    profile: str
    boundary: str
    parameters: tuple[tuple[str, float], ...] = ()
    end: float | None = None
    interval: tuple[float, float] | None = None
    split: str = "unspecified"

    @property
    def relative_path(self) -> str:
        """POSIX path under the original PDEBench download root."""
        if self.family == "1d_cfd":
            directory = f"1D/CFD/{self.split.title()}"
            if self.profile.startswith("sod"):
                directory += "/ShockTube"
        elif self.family == "2d_cfd":
            directory = (
                "2D/CFD/"
                + {
                    "random": "2D_Train_Rand",
                    "turbulence": "2D_Train_Turb",
                    "quadrants": "Test/2DShock",
                    "kelvin_helmholtz": "Test/KH",
                    "orszag_tang": "Test/TOV",
                }[self.profile]
            )
        elif self.family == "3d_cfd":
            if self.split == "train":
                directory = "3D/Train"
            else:
                directory = "3D/Test/" + (
                    "BlastWave" if self.profile == "blast" else "Turbulence"
                )
        else:
            directory = {
                "advection": "1D/Advection/Train",
                "burgers": "1D/Burgers/Train",
                "1d_reacdiff": f"1D/ReactionDiffusion/{self.split.title()}",
                "diff_sorp": "1D/diffusion-sorption",
                "darcy": "2D/DarcyFlow",
                "2d_reacdiff": "2D/diffusion-reaction",
                "swe": "2D/shallow-water",
                "ns_incom": "2D/NS_incom",
            }[self.family]
        return directory + "/" + self.filename


def _gas_files() -> Iterator[Preset]:
    for nu in ("0.01", "0.1", "1.e-8"):
        for bc in ("periodic", "trans") if nu == "1.e-8" else ("periodic",):
            yield Preset(
                f"1D_CFD_Rand_Eta{nu}_Zeta{nu}_{bc}_Train.hdf5",
                "1d_cfd",
                "random",
                "periodic" if bc == "periodic" else "outflow",
                (("eta", float(nu)), ("zeta", float(nu))),
                split="train",
            )
    yield Preset(
        "1D_CFD_Shock_Eta1.e-8_Zeta1.e-8_trans_Train.hdf5",
        "1d_cfd",
        "shock",
        "outflow",
        end=0.4,
        split="train",
    )
    for i, end in enumerate((0.4, 0.15, 0.012, 0.035, 0.012, 2.0, 2.0), 1):
        yield Preset(
            f"Sod{i}.hdf5",
            "1d_cfd",
            f"sod{i}",
            "outflow",
            end=end,
            split="train" if i == 6 else "test",
        )
    for family, dim in (("2d_cfd", 2), ("3d_cfd", 3)):
        for mode, profile in (("Rand", "random"), ("Turb", "turbulence")):
            for mach in (0.1, 1.0) if dim == 2 else (1.0,):
                for value in (
                    ("0.01", "0.1", "1e-08")
                    if mode == "Rand" and dim == 2
                    else ("1e-08",)
                ):
                    size = "" if dim == 3 else ("512_" if value == "1e-08" else "128_")
                    name = f"{dim}D_CFD_{mode}_M{mach}_Eta{value}_Zeta{value}_periodic_{size}Train.hdf5"
                    yield Preset(
                        name,
                        family,
                        profile,
                        "periodic",
                        (("mach", mach), ("eta", float(value)), ("zeta", float(value))),
                        split="train",
                    )
    yield Preset("2D_shock.hdf5", "2d_cfd", "quadrants", "outflow", split="test")
    yield Preset("OTVortex.hdf5", "2d_cfd", "orszag_tang", "periodic", split="test")
    for label, mach in (("01", 0.1), ("02", 0.2), ("04", 0.4), ("1", 1.0)):
        for ratio in (1, 2, 5, 10) if label == "01" else (1,):
            yield Preset(
                f"KH_M{label}_dk{ratio}_Re1e3.hdf5",
                "2d_cfd",
                "kelvin_helmholtz",
                "shear",
                (("mach", mach), ("ratio", float(ratio)), ("eta", 0.001)),
                5.0,
                split="test",
            )
    yield Preset(
        "BlastWave.hdf5",
        "3d_cfd",
        "blast",
        "outflow",
        end=0.5,
        interval=(-1.0, 1.0),
        split="test",
    )
    for label, mach in (("01", 0.1), ("05", 0.5), ("1", 1.0), ("2", 2.0), ("4", 4.0)):
        yield Preset(
            f"Turb_M{label}.hdf5",
            "3d_cfd",
            "turbulence",
            "periodic",
            (("mach", mach),),
            split="test",
        )


def _files() -> Iterator[Preset]:
    for beta in (0.1, 0.2, 0.4, 0.7, 1.0, 2.0, 4.0, 7.0):
        yield Preset(
            f"1D_Advection_Sols_beta{beta}.hdf5",
            "advection",
            "waves",
            "periodic",
            (("beta", beta),),
            split="train",
        )
    for nu in (0.001, 0.002, 0.004, 0.01, 0.02, 0.04, 0.1, 0.2, 0.4, 1.0, 2.0, 4.0):
        yield Preset(
            f"1D_Burgers_Sols_Nu{nu}.hdf5",
            "burgers",
            "waves",
            "periodic",
            (("nu", nu),),
            split="train",
        )
    for split, prefix in (("train", ""), ("test", "react_")):
        for nu in (
            (0.5, 1.0, 2.0, 5.0) if split == "train" else (0.5, 1.0, 2.0, 5.0, 10.0)
        ):
            for rho in (1.0, 2.0, 5.0, 10.0):
                yield Preset(
                    f"ReacDiff_{prefix}Nu{nu}_Rho{rho}.hdf5",
                    "1d_reacdiff",
                    "positive",
                    "periodic",
                    (("nu", nu), ("rho", rho)),
                    split=split,
                )
    yield Preset("1D_diff-sorp_NA_NA.h5", "diff_sorp", "constant", "sorption")
    for beta in (0.01, 0.1, 1.0, 10.0, 100.0):
        yield Preset(
            f"2D_DarcyFlow_beta{beta}_Train.hdf5",
            "darcy",
            "binary",
            "dirichlet",
            (("beta", beta),),
            split="train",
        )
    yield Preset("2D_diff-react_NA_NA.h5", "2d_reacdiff", "noise", "insulated")
    yield Preset("2D_rdb_NA_NA.h5", "swe", "radial", "outflow")
    for i in range(275):
        if i != 49:  # This shard is absent from the upstream URL index.
            yield Preset(
                f"ns_incom_inhom_2d_512-{i}.h5", "ns_incom", "random", "no_slip"
            )
    yield from _gas_files()


PRESETS: Mapping[str, Preset] = MappingProxyType({p.filename: p for p in _files()})
