"""Real-time CFD field diagnostics, aerodynamic force evaluation, and snapshots."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from vortex_lab.solver import CS2, LBMSolver

FloatArray = NDArray[np.float64]
Float32Array = NDArray[np.float32]
BoolMask = NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class AerodynamicCoefficients:
    """Instantaneous obstacle forces and dimensionless aerodynamic coefficients."""

    drag_force: float
    lift_force: float
    cd: float
    cl: float


@dataclass(frozen=True, slots=True)
class FlowTelemetry:
    """Scalar real-time telemetry emitted alongside each flow field snapshot."""

    step: int
    reynolds_target: float
    reynolds_effective: float
    tau: float
    tau_clamped: bool
    mach_number: float
    cd: float
    cl: float
    drag_force: float
    lift_force: float
    max_velocity: float
    max_vorticity: float
    mean_density: float
    total_mass: float


@dataclass(frozen=True, slots=True)
class FlowSnapshot:
    """Downsampled ``float32`` flow fields and scalar telemetry for visualization streaming."""

    step: int
    nx: int
    ny: int
    downsample: int
    velocity_magnitude: Float32Array
    vorticity: Float32Array
    pressure: Float32Array
    solid_mask: BoolMask
    telemetry: FlowTelemetry

    def to_dict(self, *, include_arrays: bool = True) -> dict[str, Any]:
        """Convert snapshot metadata, telemetry, and optionally field arrays to a dictionary."""
        payload: dict[str, Any] = {
            "step": self.step,
            "nx": self.nx,
            "ny": self.ny,
            "downsample": self.downsample,
            "telemetry": asdict(self.telemetry),
        }
        if include_arrays:
            payload["fields"] = {
                "velocity_magnitude": self.velocity_magnitude,
                "vorticity": self.vorticity,
                "pressure": self.pressure,
                "solid_mask": self.solid_mask,
            }
        return payload


def compute_velocity_magnitude(
    ux: FloatArray,
    uy: FloatArray,
    solid_mask: BoolMask | None = None,
) -> FloatArray:
    """Compute 2D Euclidean velocity magnitude ``|u| = sqrt(ux^2 + uy^2)``."""
    speed = np.hypot(ux, uy)
    if solid_mask is not None and np.any(solid_mask):
        speed[solid_mask] = 0.0
    return speed


def compute_vorticity(
    ux: FloatArray,
    uy: FloatArray,
    solid_mask: BoolMask | None = None,
) -> FloatArray:
    """Compute 2D scalar curl (z-vorticity) ``duy/dx - dux/dy`` via central differences."""
    duy_dx = np.gradient(uy, axis=1)
    dux_dy = np.gradient(ux, axis=0)
    vorticity = duy_dx - dux_dy
    if solid_mask is not None and np.any(solid_mask):
        vorticity[solid_mask] = 0.0
    return vorticity


def compute_pressure(
    rho: FloatArray,
    solid_mask: BoolMask | None = None,
    reference_density: float = 1.0,
) -> FloatArray:
    """Compute approximate lattice gauge pressure ``p' = c_s^2 * (rho - rho_0)``."""
    pressure = CS2 * (rho - reference_density)
    if solid_mask is not None and np.any(solid_mask):
        pressure[solid_mask] = 0.0
    return pressure


def compute_aerodynamic_coefficients(
    solver: LBMSolver,
    reference_density: float = 1.0,
    *,
    time_average: bool = True,
) -> AerodynamicCoefficients:
    """Evaluate drag (``C_D``) and lift (``C_L``) via half-way bounce-back momentum exchange.

    For every fluid-to-solid boundary link ``(y, x) -> (y + cy_i, x + cx_i)``,
    the momentum transferred from fluid to obstacle over ``dt = 1`` is
    ``2 * f_post[i, y, x] * c_i``. When ``time_average=True`` and at least two
    steps have elapsed, forces are averaged over steps ``t`` and ``t - 1``
    (Ladd 1994) to cancel the odd-even BGK bounce-back parity oscillation.
    """
    links = solver.boundary_links
    bounced = solver.last_bounced_populations
    if links.count == 0 or bounced is None:
        return AerodynamicCoefficients(drag_force=0.0, lift_force=0.0, cd=0.0, cl=0.0)

    prev_bounced = solver.prev_bounced_populations
    if time_average and prev_bounced is not None:
        eff_bounced = 0.5 * (bounced + prev_bounced)
    else:
        eff_bounced = bounced

    drag_force = 2.0 * float(np.dot(eff_bounced, links.cx))
    lift_force = 2.0 * float(np.dot(eff_bounced, links.cy))

    u0 = solver.config.inlet_velocity
    dynamic_scale = 0.5 * reference_density * (u0**2) * solver.characteristic_length
    cd = drag_force / dynamic_scale
    cl = lift_force / dynamic_scale

    return AerodynamicCoefficients(
        drag_force=drag_force,
        lift_force=lift_force,
        cd=cd,
        cl=cl,
    )


def _downsample_field(field: FloatArray, factor: int) -> Float32Array:
    """Downsample a 2D scalar field by block-averaging (when divisible) or strided slicing."""
    if factor == 1:
        return field.astype(np.float32, copy=True)

    ny, nx = field.shape
    if ny % factor == 0 and nx % factor == 0:
        reduced = field.reshape(ny // factor, factor, nx // factor, factor).mean(axis=(1, 3))
        return reduced.astype(np.float32, copy=False)
    return field[::factor, ::factor].astype(np.float32, copy=True)


def _downsample_mask(mask: BoolMask, factor: int) -> BoolMask:
    """Downsample a boolean solid mask conservatively."""
    if factor == 1:
        return mask.copy()

    ny, nx = mask.shape
    if ny % factor == 0 and nx % factor == 0:
        return mask.reshape(ny // factor, factor, nx // factor, factor).any(axis=(1, 3))
    return mask[::factor, ::factor].copy()


def get_snapshot(
    solver: LBMSolver,
    downsample: int = 1,
    reference_density: float = 1.0,
) -> FlowSnapshot:
    """Compute a real-time ``FlowSnapshot`` with downsampled ``float32`` fields and telemetry.

    Args:
        solver: Active ``LBMSolver`` instance.
        downsample: Positive integer spatial decimation factor (1 = native grid).
        reference_density: Reference lattice density ``rho_0`` for gauge pressure
            and aerodynamic coefficient normalization.
    """
    if downsample < 1:
        raise ValueError(f"downsample factor must be >= 1, got {downsample}.")

    solid_mask = solver.solid_mask
    speed = compute_velocity_magnitude(solver.ux, solver.uy, solid_mask)
    vorticity = compute_vorticity(solver.ux, solver.uy, solid_mask)
    pressure = compute_pressure(solver.rho, solid_mask, reference_density=reference_density)
    aero = compute_aerodynamic_coefficients(solver, reference_density=reference_density)

    fluid_mask = ~solid_mask
    has_fluid = bool(np.any(fluid_mask))
    mean_density = float(np.mean(solver.rho[fluid_mask])) if has_fluid else 1.0
    total_mass = solver.total_fluid_mass()
    max_velocity = float(np.max(speed))
    max_vorticity = float(np.max(np.abs(vorticity)))

    speed_f32 = _downsample_field(speed, downsample)
    vorticity_f32 = _downsample_field(vorticity, downsample)
    pressure_f32 = _downsample_field(pressure, downsample)
    mask_ds = _downsample_mask(solid_mask, downsample)
    ny_ds, nx_ds = speed_f32.shape

    telemetry = FlowTelemetry(
        step=solver.step_count,
        reynolds_target=solver.config.reynolds,
        reynolds_effective=solver.effective_reynolds,
        tau=solver.tau,
        tau_clamped=solver.tau_clamped,
        mach_number=solver.mach_number,
        cd=aero.cd,
        cl=aero.cl,
        drag_force=aero.drag_force,
        lift_force=aero.lift_force,
        max_velocity=max_velocity,
        max_vorticity=max_vorticity,
        mean_density=mean_density,
        total_mass=total_mass,
    )

    return FlowSnapshot(
        step=solver.step_count,
        nx=nx_ds,
        ny=ny_ds,
        downsample=downsample,
        velocity_magnitude=speed_f32,
        vorticity=vorticity_f32,
        pressure=pressure_f32,
        solid_mask=mask_ds,
        telemetry=telemetry,
    )
