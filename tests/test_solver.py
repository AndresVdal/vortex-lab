"""Unit and numerical-stability tests for the D2Q9 BGK LBM solver."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from vortex_lab.geometry import cylinder
from vortex_lab.metrics import compute_velocity_magnitude, compute_vorticity
from vortex_lab.solver import LBMConfig, LBMSolver, SolverDivergenceError


class TestOpenChannelConservation:
    """Mass conservation and exact uniform-flow invariance on an open channel."""

    @pytest.mark.parametrize("outlet_bc", ["convective", "zero_gradient"])
    def test_open_channel_mass_conservation_free_slip(self, outlet_bc: str) -> None:
        config = LBMConfig(
            nx=120,
            ny=40,
            reynolds=100.0,
            inlet_velocity=0.08,
            wall_bc="free_slip",
            outlet_bc=outlet_bc,  # type: ignore[arg-type]
        )
        solver = LBMSolver(config=config, obstacle=None)
        initial_mass = solver.total_fluid_mass()

        solver.step(200)
        final_mass = solver.total_fluid_mass()

        relative_mass_error = abs(final_mass - initial_mass) / initial_mass
        assert relative_mass_error < 1e-12
        assert np.allclose(solver.ux, config.inlet_velocity, atol=1e-12)
        assert np.allclose(solver.uy, 0.0, atol=1e-12)
        assert np.allclose(solver.rho, 1.0, atol=1e-12)

    def test_open_channel_no_slip_wall_profile_and_bounded_mass(self) -> None:
        config = LBMConfig(
            nx=96,
            ny=32,
            reynolds=60.0,
            inlet_velocity=0.06,
            wall_bc="no_slip",
            outlet_bc="convective",
        )
        solver = LBMSolver(config=config, obstacle=None)
        initial_mass = solver.total_fluid_mass()

        solver.step(200)
        final_mass = solver.total_fluid_mass()

        assert np.all(np.isfinite(solver.rho))
        # Poiseuille boundary layers accelerate centerline velocity above near-wall velocity.
        mid_x = config.nx // 2
        centerline_u = float(solver.ux[config.ny // 2, mid_x])
        near_wall_u = float(solver.ux[0, mid_x])
        assert centerline_u > near_wall_u > 0.0

        # Weakly compressible open channel keeps total mass within O(Ma^2) of initial mass.
        assert abs(final_mass - initial_mass) / initial_mass < 0.02


class TestCylinderFlowStability:
    """Numerical stability and wake development for Re=150 flow past a cylinder."""

    def test_cylinder_re150_250_steps_stability_and_wake_vorticity(self) -> None:
        nx, ny = 240, 80
        obs = cylinder(nx, ny, center=(60.0, 40.0), radius=8.0)
        config = LBMConfig(
            nx=nx,
            ny=ny,
            reynolds=150.0,
            inlet_velocity=0.08,
            wall_bc="free_slip",
            outlet_bc="convective",
        )
        solver = LBMSolver(config=config, obstacle=obs)

        assert solver.tau >= 0.525
        assert solver.step_count == 0

        steps = solver.step(250)
        assert steps == 250

        # Zero NaNs or Infs across all macroscopic and kinetic fields.
        assert np.all(np.isfinite(solver.populations))
        assert np.all(np.isfinite(solver.rho))
        assert np.all(np.isfinite(solver.ux))
        assert np.all(np.isfinite(solver.uy))

        # Velocities and densities remain bounded inside the low-Mach incompressible regime.
        speed = compute_velocity_magnitude(solver.ux, solver.uy, solver.solid_mask)
        assert float(np.max(speed)) < 0.30
        assert float(np.max(speed)) > config.inlet_velocity
        assert float(np.min(solver.rho)) > 0.7
        assert float(np.max(solver.rho)) < 1.3

        # Solid interior enforces zero velocity.
        assert np.all(solver.ux[solver.solid_mask] == 0.0)
        assert np.all(solver.uy[solver.solid_mask] == 0.0)

        # Wake downstream of cylinder (x > 68) must exhibit strong non-zero vorticity.
        vorticity = compute_vorticity(solver.ux, solver.uy, solver.solid_mask)
        wake_region = vorticity[:, 70:150]
        wake_max_vorticity = float(np.max(np.abs(wake_region)))
        wake_rms_vorticity = float(np.sqrt(np.mean(wake_region**2)))
        assert wake_max_vorticity > 1e-3
        assert wake_rms_vorticity > 1e-4

        # Counter-rotating shear layers develop opposite-sign vorticity across the wake.
        assert float(np.max(wake_region)) > 1e-3
        assert float(np.min(wake_region)) < -1e-3


class TestStabilityGuards:
    """Validation of relaxation-time clamping, config constraints, and divergence detection."""

    def test_tau_clamp_enforced_at_high_reynolds(self) -> None:
        obs = cylinder(120, 40, center=(30.0, 20.0), radius=5.0)
        config = LBMConfig(nx=120, ny=40, reynolds=50000.0, inlet_velocity=0.08, min_tau=0.525)
        solver = LBMSolver(config=config, obstacle=obs)

        assert solver.tau == pytest.approx(0.525)
        assert solver.tau_clamped is True
        assert solver.effective_reynolds < config.reynolds

    def test_inlet_velocity_low_mach_guard_rejects_high_mach(self) -> None:
        with pytest.raises(ValidationError):
            LBMConfig(inlet_velocity=0.25)

    def test_divergence_detector_catches_nan_injection(self) -> None:
        solver = LBMSolver(LBMConfig(nx=48, ny=24))
        solver.populations[0, 10, 10] = np.nan

        with pytest.raises(SolverDivergenceError):
            solver.step(1)

    def test_obstacle_blocking_inlet_is_rejected(self) -> None:
        obs = cylinder(64, 32, center=(1.0, 16.0), radius=5.0)
        with pytest.raises(ValueError, match="inlet"):
            LBMSolver(LBMConfig(nx=64, ny=32), obstacle=obs)
