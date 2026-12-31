"""Unit tests for real-time CFD metrics, aerodynamic coefficients, and snapshots."""

from __future__ import annotations

import numpy as np
import pytest

from vortex_lab.geometry import cylinder, naca4
from vortex_lab.metrics import (
    compute_aerodynamic_coefficients,
    compute_pressure,
    compute_velocity_magnitude,
    compute_vorticity,
    get_snapshot,
)
from vortex_lab.solver import CS2, LBMConfig, LBMSolver


class TestFieldDiagnostics:
    """Analytical verification of velocity magnitude, vorticity, and gauge pressure."""

    def test_vorticity_solid_body_rotation(self) -> None:
        ny, nx = 20, 30
        x = np.arange(nx, dtype=np.float64)
        y = np.arange(ny, dtype=np.float64)
        X, Y = np.meshgrid(x, y, indexing="xy")

        # Solid-body rotation with angular speed omega = 1 => curl = 2 * omega = 2.0.
        ux = -Y
        uy = X
        vorticity = compute_vorticity(ux, uy)
        assert np.allclose(vorticity, 2.0, atol=1e-12)

    def test_velocity_magnitude_and_pressure_masking(self) -> None:
        ux = np.full((8, 12), 3.0)
        uy = np.full((8, 12), 4.0)
        rho = np.full((8, 12), 1.03)
        mask = np.zeros((8, 12), dtype=np.bool_)
        mask[2:5, 3:6] = True

        speed = compute_velocity_magnitude(ux, uy, solid_mask=mask)
        pressure = compute_pressure(rho, solid_mask=mask, reference_density=1.0)

        assert np.allclose(speed[~mask], 5.0)
        assert np.all(speed[mask] == 0.0)
        assert np.allclose(pressure[~mask], 0.03 * CS2)
        assert np.all(pressure[mask] == 0.0)


class TestAerodynamicForcesAndSnapshots:
    """Sanity checks on momentum-exchange drag/lift coefficients and float32 snapshots."""

    def test_cylinder_positive_drag_and_symmetric_lift(self) -> None:
        nx, ny = 240, 80
        obs = cylinder(nx, ny, center=(60.0, 40.0), radius=8.0)
        config = LBMConfig(nx=nx, ny=ny, reynolds=150.0, inlet_velocity=0.08)
        solver = LBMSolver(config=config, obstacle=obs)

        # Before stepping, forces default cleanly to zero.
        initial_aero = compute_aerodynamic_coefficients(solver)
        assert initial_aero.cd == 0.0
        assert initial_aero.cl == 0.0

        solver.step(250)
        aero = compute_aerodynamic_coefficients(solver)

        # Positive streamwise drag in a physically realistic 2D cylinder range.
        assert aero.drag_force > 0.0
        assert 0.5 < aero.cd < 4.0
        # Vertically symmetric cylinder at centerline exhibits near-zero lift before shedding.
        assert abs(aero.cl) < 1e-6

    def test_cambered_airfoil_positive_aoa_produces_positive_lift_and_drag(self) -> None:
        nx, ny = 200, 80
        obs = naca4(nx, ny, code="2412", chord=40.0, center=(60.0, 40.0), aoa_deg=8.0)
        config = LBMConfig(nx=nx, ny=ny, reynolds=150.0, inlet_velocity=0.08)
        solver = LBMSolver(config=config, obstacle=obs)
        solver.step(200)

        aero = compute_aerodynamic_coefficients(solver)
        assert aero.cd > 0.0
        assert aero.cl > 0.0

    def test_get_snapshot_downsampling_and_float32_fields(self) -> None:
        nx, ny = 240, 80
        obs = cylinder(nx, ny, center=(60.0, 40.0), radius=8.0)
        solver = LBMSolver(LBMConfig(nx=nx, ny=ny, reynolds=150.0), obstacle=obs)
        solver.step(30)

        snap_full = get_snapshot(solver, downsample=1)
        assert snap_full.nx == 240 and snap_full.ny == 80
        assert snap_full.velocity_magnitude.dtype == np.float32
        assert snap_full.vorticity.dtype == np.float32
        assert snap_full.pressure.dtype == np.float32
        assert snap_full.solid_mask.dtype == np.bool_
        assert snap_full.telemetry.step == 30
        assert snap_full.telemetry.cd > 0.0

        snap_ds2 = solver.get_snapshot(downsample=2)
        assert snap_ds2.nx == 120 and snap_ds2.ny == 40
        assert snap_ds2.velocity_magnitude.shape == (40, 120)
        assert snap_ds2.vorticity.shape == (40, 120)
        assert snap_ds2.pressure.shape == (40, 120)
        assert snap_ds2.velocity_magnitude.dtype == np.float32

        payload = snap_ds2.to_dict()
        assert payload["step"] == 30
        assert payload["telemetry"]["cd"] == pytest.approx(snap_ds2.telemetry.cd)
        assert set(payload["fields"].keys()) == {
            "velocity_magnitude",
            "vorticity",
            "pressure",
            "solid_mask",
        }
