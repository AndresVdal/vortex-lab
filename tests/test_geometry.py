"""Unit tests for parametric 2D obstacle geometry and contour generation."""

from __future__ import annotations

import numpy as np
import pytest

from vortex_lab.geometry import cylinder, naca4, square, twin_cylinder


class TestNaca4Airfoil:
    """Validation of 4-digit NACA airfoil symmetry, camber, and AoA transformations."""

    @pytest.mark.parametrize("ny", [80, 81])
    def test_naca0012_vertical_symmetry_at_zero_aoa(self, ny: int) -> None:
        nx = 240
        geom = naca4(nx, ny, code="0012", chord=60.0, center=(80.0, ny / 2.0), aoa_deg=0.0)

        assert geom.mask.shape == (ny, nx)
        assert geom.mask.dtype == np.bool_
        assert int(np.count_nonzero(geom.mask)) > 100
        assert geom.characteristic_length == pytest.approx(60.0)

        # Bit-exact vertical reflection symmetry for symmetric NACA 0012 at domain centerline.
        assert np.array_equal(geom.mask, geom.mask[::-1, :])

        assert len(geom.contours) == 1
        contour = geom.contours[0]
        assert contour.ndim == 2 and contour.shape[1] == 2
        assert np.allclose(contour[0], contour[-1])
        assert np.all((contour >= 0.0) & (contour <= 1.0))

        # Contour upper and lower surfaces must be symmetric about y_norm = 0.5.
        assert np.min(contour[:, 1]) + np.max(contour[:, 1]) == pytest.approx(1.0, abs=1e-12)
        assert float(np.mean(contour[:, 1])) == pytest.approx(0.5, abs=1e-12)

    def test_naca0012_opposite_aoa_mirror_symmetry(self) -> None:
        nx, ny = 240, 80
        pos = naca4(nx, ny, code="0012", chord=48.0, center=(72.0, 40.0), aoa_deg=12.0)
        neg = naca4(nx, ny, code="0012", chord=48.0, center=(72.0, 40.0), aoa_deg=-12.0)

        assert np.array_equal(pos.mask, neg.mask[::-1, :])

    def test_naca4_aoa_rotation_bounds_and_pitch_direction(self) -> None:
        nx, ny = 240, 120
        chord = 48.0
        cx, cy = 90.0, 60.0
        base = naca4(nx, ny, code="0012", chord=chord, center=(cx, cy), aoa_deg=0.0)
        base_xy = base.contours[0] * np.array([nx, ny])
        base_max_radius = float(np.max(np.hypot(base_xy[:, 0] - cx, base_xy[:, 1] - cy)))

        previous_y_span = float(np.ptp(base_xy[:, 1]))
        for aoa in (5.0, 15.0, 30.0):
            rotated = naca4(nx, ny, code="0012", chord=chord, center=(cx, cy), aoa_deg=aoa)
            contour = rotated.contours[0]
            assert np.all((contour >= 0.0) & (contour <= 1.0))

            pts_xy = contour * np.array([nx, ny])
            # Rigid rotation must preserve maximum radial distance from mid-chord pivot.
            max_radius = float(np.max(np.hypot(pts_xy[:, 0] - cx, pts_xy[:, 1] - cy)))
            assert max_radius == pytest.approx(base_max_radius, rel=1e-12, abs=1e-12)

            # Vertical span grows with positive AoA and stays bounded by chord & thickness envelope.
            y_span = float(np.ptp(pts_xy[:, 1]))
            assert y_span > previous_y_span
            alpha = np.deg2rad(aoa)
            max_envelope = chord * np.sin(alpha) + 0.12 * chord * np.cos(alpha) + 1e-6
            assert y_span <= max_envelope
            previous_y_span = y_span

            # Positive AoA pitches leading edge (min x) UP and trailing edge (max x) DOWN.
            le_idx = int(np.argmin(pts_xy[:, 0]))
            te_idx = int(np.argmax(pts_xy[:, 0]))
            assert pts_xy[le_idx, 1] > cy
            assert pts_xy[te_idx, 1] < cy

    def test_naca2412_camber_breaks_symmetry(self) -> None:
        nx, ny = 240, 80
        geom = naca4(nx, ny, code="2412", chord=60.0, center=(80.0, 40.0), aoa_deg=0.0)

        assert geom.name == "naca2412"
        assert not np.array_equal(geom.mask, geom.mask[::-1, :])

        # Positive camber shifts the solid centroid upward above mid-chord y = 40.
        y_indices, _ = np.nonzero(geom.mask)
        centroid_y = float(np.mean(y_indices + 0.5))
        assert centroid_y > 40.0

    @pytest.mark.parametrize("bad_code", ["2012", "0000", "241", "24120", "abcd"])
    def test_invalid_naca_code_raises(self, bad_code: str) -> None:
        with pytest.raises(ValueError):
            naca4(100, 50, code=bad_code)


class TestBasicObstacles:
    """Validation of cylinder, square, and twin_cylinder obstacle generators."""

    def test_cylinder_mask_area_and_contour(self) -> None:
        nx, ny, radius = 240, 80, 10.0
        geom = cylinder(nx, ny, center=(60.0, 40.0), radius=radius)

        assert geom.name == "cylinder"
        assert geom.characteristic_length == pytest.approx(20.0)
        assert np.array_equal(geom.mask, geom.mask[::-1, :])

        # Rasterized area should approximate pi * r^2 closely.
        expected_area = np.pi * radius**2
        actual_area = float(np.count_nonzero(geom.mask))
        assert actual_area == pytest.approx(expected_area, rel=0.05)

        assert len(geom.contours) == 1
        c = geom.contours[0]
        assert np.allclose(c[0], c[-1])
        assert np.all((c >= 0.0) & (c <= 1.0))

    def test_square_unrotated_and_rotated(self) -> None:
        nx, ny = 240, 80
        sq0 = square(nx, ny, center=(60.0, 40.0), size=16.0, rotation_deg=0.0)
        sq45 = square(nx, ny, center=(60.0, 40.0), size=16.0, rotation_deg=45.0)

        assert int(np.count_nonzero(sq0.mask)) == 16 * 16
        assert np.array_equal(sq0.mask, sq0.mask[::-1, :])
        assert np.array_equal(sq45.mask, sq45.mask[::-1, :])

        # 45-degree diamond has wider vertical extent than axis-aligned square.
        c0_y = float(np.ptp(sq0.contours[0][:, 1]))
        c45_y = float(np.ptp(sq45.contours[0][:, 1]))
        assert c45_y == pytest.approx(c0_y * np.sqrt(2.0), rel=1e-12)

    def test_twin_cylinder_tandem_and_staggered(self) -> None:
        nx, ny, r = 240, 80, 6.0
        tandem = twin_cylinder(nx, ny, center=(70.0, 40.0), radius=r, spacing_x=24.0, spacing_y=0.0)
        staggered = twin_cylinder(
            nx, ny, center=(70.0, 40.0), radius=r, spacing_x=20.0, spacing_y=12.0
        )

        assert len(tandem.contours) == 2
        assert len(staggered.contours) == 2
        assert tandem.metadata["arrangement"] == "tandem"
        assert staggered.metadata["arrangement"] == "staggered"
        assert np.array_equal(tandem.mask, tandem.mask[::-1, :])
        assert not np.array_equal(staggered.mask, staggered.mask[::-1, :])

        single_area = np.pi * r**2
        assert float(np.count_nonzero(tandem.mask)) == pytest.approx(2.0 * single_area, rel=0.08)
        assert tandem.to_dict()["solid_cells"] == int(np.count_nonzero(tandem.mask))
