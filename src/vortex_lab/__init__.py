"""vortex-lab: Vectorized 2D Lattice Boltzmann Method (LBM) CFD core."""

from vortex_lab.geometry import (
    ObstacleGeometry,
    cylinder,
    naca4,
    square,
    twin_cylinder,
)
from vortex_lab.metrics import (
    AerodynamicCoefficients,
    FlowSnapshot,
    FlowTelemetry,
    compute_aerodynamic_coefficients,
    compute_pressure,
    compute_velocity_magnitude,
    compute_vorticity,
    get_snapshot,
)
from vortex_lab.solver import (
    LBMConfig,
    LBMSolver,
    SolverDivergenceError,
)

__all__ = [
    "AerodynamicCoefficients",
    "FlowSnapshot",
    "FlowTelemetry",
    "LBMConfig",
    "LBMSolver",
    "ObstacleGeometry",
    "SolverDivergenceError",
    "compute_aerodynamic_coefficients",
    "compute_pressure",
    "compute_velocity_magnitude",
    "compute_vorticity",
    "cylinder",
    "get_snapshot",
    "naca4",
    "square",
    "twin_cylinder",
]

__version__ = "0.1.0"
