"""Finite elements and neural operators on simplex meshes."""

from . import fem
from .benchmarks import Protocol
from .catalog import (
    ALL_EQUATIONS,
    BASIC_EQUATIONS,
    EQUATIONS,
    MESHES,
    METHODS,
    PDEBENCH_EQUATIONS,
    PRESETS,
)
from .comparison import MatchedFields, compare_analytic, observed_order
from .discretizations import FEM_METHODS, formulations_for, method_groups, methods_for
from .estimates import transport_bounds
from .inputs import Inputs, initial_fields
from .mesh import Mesh, make_mesh
from .neural.architecture import Architecture, Block
from .neural.epochs import Checkpoint, Training, fit_epochs
from .neural.field import FieldNetwork
from .neural.fit import fit_pairs
from .neural.propagation import PeriodicP1
from .neural.response import SpectralResponse, fit_response
from .neural.simplex import fit_element
from .orchestrators import Route, guard_transport, transport_resolution
from .problems import Problem
from .schemes import Scheme, nodal_observations
from .solution import Solution
from .solve import solve
from .training import fit_operator

# Earlier scripts used this name for the teaching examples.
FEM_EQUATIONS = BASIC_EQUATIONS
__version__ = "0.8.0.dev0"
__all__ = [
    "EQUATIONS",
    "ALL_EQUATIONS",
    "BASIC_EQUATIONS",
    "PDEBENCH_EQUATIONS",
    "FEM_EQUATIONS",
    "FEM_METHODS",
    "fem",
    "methods_for",
    "formulations_for",
    "method_groups",
    "MESHES",
    "METHODS",
    "PRESETS",
    "Inputs",
    "Mesh",
    "MatchedFields",
    "compare_analytic",
    "observed_order",
    "Problem",
    "Solution",
    "Scheme",
    "Route",
    "Protocol",
    "nodal_observations",
    "fit_element",
    "SpectralResponse",
    "PeriodicP1",
    "fit_response",
    "transport_resolution",
    "transport_bounds",
    "guard_transport",
    "FieldNetwork",
    "Architecture",
    "Training",
    "Checkpoint",
    "fit_epochs",
    "Block",
    "fit_operator",
    "fit_pairs",
    "initial_fields",
    "make_mesh",
    "solve",
]
