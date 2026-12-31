"""Parametric 2D obstacle mask and normalized contour generators.

Grid convention:
- Arrays use shape ``(ny, nx)`` where axis 0 is the cross-stream coordinate ``y``
  and axis 1 is the streamwise coordinate ``x``.
- Lattice node ``(j, i)`` is located at cell center ``(x = i + 0.5, y = j + 0.5)``
  within the physical domain ``[0, nx] x [0, ny]``. Placing an obstacle at
  ``y = ny / 2`` therefore preserves exact vertical symmetry for both even and
  odd ``ny``.
- Contour polygons are returned in normalized domain coordinates
  ``(x / nx, y / ny)`` spanning ``[0.0, 1.0] x [0.0, 1.0]`` for direct rendering
  in the WebGL/Three.js frontend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

BoolMask = NDArray[np.bool_]
FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class ObstacleGeometry:
    """Rasterized lattice obstacle mask paired with analytical vector contours.

    Attributes:
        name: Human-readable obstacle identifier (e.g. ``"cylinder"``, ``"naca2412"``).
        nx: Streamwise lattice dimension.
        ny: Cross-stream lattice dimension.
        mask: Boolean solid mask of shape ``(ny, nx)`` (``True`` indicates solid).
        contours: List of closed polygon contours, each of shape ``(N, 2)`` in
            normalized ``[0, 1]`` domain coordinates ``(x_norm, y_norm)``.
        characteristic_length: Reference length ``L`` in lattice units used for
            Reynolds number and aerodynamic coefficient normalization.
        metadata: Optional dictionary describing the generator parameters.
    """

    name: str
    nx: int
    ny: int
    mask: BoolMask
    contours: list[FloatArray]
    characteristic_length: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata and normalized contours for JSON transport."""
        return {
            "name": self.name,
            "nx": self.nx,
            "ny": self.ny,
            "characteristic_length": self.characteristic_length,
            "solid_cells": int(np.count_nonzero(self.mask)),
            "contours": [contour.tolist() for contour in self.contours],
            "metadata": dict(self.metadata),
        }


def _validate_grid(nx: int, ny: int) -> None:
    if nx < 2 or ny < 2:
        raise ValueError(f"Grid dimensions must satisfy nx >= 2 and ny >= 2, got ({nx}, {ny}).")


def _grid_coordinates(nx: int, ny: int) -> tuple[FloatArray, FloatArray]:
    """Return cell-center coordinate meshes ``(X, Y)`` of shape ``(ny, nx)``."""
    _validate_grid(nx, ny)
    x = np.arange(nx, dtype=np.float64) + 0.5
    y = np.arange(ny, dtype=np.float64) + 0.5
    return np.meshgrid(x, y, indexing="xy")


def _normalize_contour(points_xy: FloatArray, nx: int, ny: int) -> FloatArray:
    """Normalize lattice coordinates ``(x, y)`` into ``[0, 1]`` domain units."""
    normalized = np.empty_like(points_xy, dtype=np.float64)
    normalized[:, 0] = points_xy[:, 0] / float(nx)
    normalized[:, 1] = points_xy[:, 1] / float(ny)
    return normalized


def _circle_contour(cx: float, cy: float, radius: float, n_points: int) -> FloatArray:
    """Build a closed circular contour in lattice coordinates."""
    if n_points < 8:
        raise ValueError(f"n_contour_points must be >= 8, got {n_points}.")
    theta = np.linspace(0.0, 2.0 * np.pi, n_points + 1, dtype=np.float64)
    pts = np.column_stack((cx + radius * np.cos(theta), cy + radius * np.sin(theta)))
    pts[-1] = pts[0]
    return pts


def _points_in_polygon(px: FloatArray, py: FloatArray, polygon: FloatArray) -> BoolMask:
    """Vectorized even-odd ray-casting test for 1D query points inside a closed polygon."""
    x0 = polygon[:-1, 0]
    y0 = polygon[:-1, 1]
    x1 = polygon[1:, 0]
    y1 = polygon[1:, 1]

    py_col = py[:, np.newaxis]
    px_col = px[:, np.newaxis]

    straddles = (y0 > py_col) != (y1 > py_col)
    dy = np.where(y1 != y0, y1 - y0, 1.0)
    x_intersect = x0 + (py_col - y0) * (x1 - x0) / dy
    crossings = straddles & (px_col < x_intersect)
    return (np.sum(crossings, axis=1) & 1) == 1


def cylinder(
    nx: int,
    ny: int,
    center: tuple[float, float] | None = None,
    radius: float | None = None,
    n_contour_points: int = 128,
) -> ObstacleGeometry:
    """Generate a circular cylinder obstacle mask and normalized contour.

    Args:
        nx: Streamwise grid size.
        ny: Cross-stream grid size.
        center: Cylinder center ``(cx, cy)`` in lattice units. Defaults to
            ``(0.25 * nx, 0.5 * ny)``.
        radius: Cylinder radius in lattice units. Defaults to ``ny / 10.0``.
        n_contour_points: Number of segments in the returned closed contour.
    """
    X, Y = _grid_coordinates(nx, ny)
    cx, cy = (0.25 * nx, 0.5 * ny) if center is None else (float(center[0]), float(center[1]))
    r = (ny / 10.0) if radius is None else float(radius)
    if r <= 0.0:
        raise ValueError(f"Cylinder radius must be positive, got {r}.")

    mask = (X - cx) ** 2 + (Y - cy) ** 2 <= r**2
    contour = _normalize_contour(_circle_contour(cx, cy, r, n_contour_points), nx, ny)

    return ObstacleGeometry(
        name="cylinder",
        nx=nx,
        ny=ny,
        mask=mask,
        contours=[contour],
        characteristic_length=2.0 * r,
        metadata={"center": (cx, cy), "radius": r},
    )


def square(
    nx: int,
    ny: int,
    center: tuple[float, float] | None = None,
    size: float | None = None,
    rotation_deg: float = 0.0,
) -> ObstacleGeometry:
    """Generate a square cylinder obstacle with optional counter-clockwise rotation.

    Args:
        nx: Streamwise grid size.
        ny: Cross-stream grid size.
        center: Square center ``(cx, cy)`` in lattice units. Defaults to
            ``(0.25 * nx, 0.5 * ny)``.
        size: Side length in lattice units. Defaults to ``ny / 5.0``.
        rotation_deg: Counter-clockwise rotation angle in degrees.
    """
    X, Y = _grid_coordinates(nx, ny)
    cx, cy = (0.25 * nx, 0.5 * ny) if center is None else (float(center[0]), float(center[1]))
    side = (ny / 5.0) if size is None else float(size)
    if side <= 0.0:
        raise ValueError(f"Square size must be positive, got {side}.")

    half = 0.5 * side
    theta = np.deg2rad(float(rotation_deg))
    cos_t = float(np.cos(theta))
    sin_t = float(np.sin(theta))

    # Map lattice points from world frame to square body frame (inverse CCW rotation).
    dx = X - cx
    dy = Y - cy
    bx = dx * cos_t + dy * sin_t
    by = -dx * sin_t + dy * cos_t
    mask = (np.abs(bx) <= half) & (np.abs(by) <= half)

    # Closed polygon corners transformed from body frame to world frame (forward CCW rotation).
    local_corners = np.array(
        [
            [-half, -half],
            [half, -half],
            [half, half],
            [-half, half],
            [-half, -half],
        ],
        dtype=np.float64,
    )
    world_corners = np.empty_like(local_corners)
    world_corners[:, 0] = cx + local_corners[:, 0] * cos_t - local_corners[:, 1] * sin_t
    world_corners[:, 1] = cy + local_corners[:, 0] * sin_t + local_corners[:, 1] * cos_t
    contour = _normalize_contour(world_corners, nx, ny)

    return ObstacleGeometry(
        name="square",
        nx=nx,
        ny=ny,
        mask=mask,
        contours=[contour],
        characteristic_length=side,
        metadata={"center": (cx, cy), "size": side, "rotation_deg": float(rotation_deg)},
    )


def _naca4_half_thickness(s: FloatArray, thickness: float) -> FloatArray:
    """Standard NACA 4-digit closed-trailing-edge thickness distribution y_t(s)."""
    return (
        5.0
        * thickness
        * (
            0.2969 * np.sqrt(s)
            - 0.1260 * s
            - 0.3516 * s**2
            + 0.2843 * s**3
            - 0.1036 * s**4
        )
    )


def _parse_naca4_code(code: str) -> tuple[float, float, float]:
    """Parse a 4-digit NACA designation into ``(m, p, t)`` fractions of chord."""
    cleaned = code.strip()
    if len(cleaned) != 4 or not cleaned.isdigit():
        raise ValueError(f"NACA code must be a 4-digit string (e.g. '2412'), got {code!r}.")

    m = int(cleaned[0]) / 100.0
    p = int(cleaned[1]) / 10.0
    t = int(cleaned[2:]) / 100.0

    if t <= 0.0:
        raise ValueError(f"NACA airfoil thickness must be positive, got code {code!r}.")
    if m > 0.0 and p == 0.0:
        raise ValueError(
            f"Invalid NACA code {code!r}: non-zero camber requires non-zero camber position."
        )
    return m, p, t


def naca4(
    nx: int,
    ny: int,
    code: str = "2412",
    chord: float | None = None,
    center: tuple[float, float] | None = None,
    aoa_deg: float = 0.0,
    n_surface_points: int = 120,
) -> ObstacleGeometry:
    """Generate a 4-digit NACA airfoil obstacle mask and normalized contour.

    Aerodynamic angle-of-attack convention:
    - Flow travels left-to-right (``+x``) with lift directed upward (``+y``).
    - Positive ``aoa_deg`` pitches the leading edge upward and the trailing edge
      downward (clockwise rotation around the mid-chord ``center``).

    Args:
        nx: Streamwise grid size.
        ny: Cross-stream grid size.
        code: Four-digit NACA designation (e.g. ``"0012"``, ``"2412"``).
        chord: Airfoil chord length in lattice units. Defaults to ``0.20 * nx``.
        center: Mid-chord pivot ``(cx, cy)`` in lattice units. Defaults to
            ``(0.30 * nx, 0.50 * ny)``.
        aoa_deg: Angle of attack in degrees.
        n_surface_points: Cosine-spaced points per upper/lower surface.
    """
    X, Y = _grid_coordinates(nx, ny)
    m, p, t = _parse_naca4_code(code)
    c = (0.20 * nx) if chord is None else float(chord)
    if c <= 0.0:
        raise ValueError(f"Airfoil chord must be positive, got {c}.")
    if n_surface_points < 16:
        raise ValueError(f"n_surface_points must be >= 16, got {n_surface_points}.")

    cx, cy = (0.30 * nx, 0.50 * ny) if center is None else (float(center[0]), float(center[1]))

    # Cosine clustering concentrates resolution near leading and trailing edges.
    beta = np.linspace(0.0, np.pi, n_surface_points, dtype=np.float64)
    s = 0.5 * (1.0 - np.cos(beta))
    yt = _naca4_half_thickness(s, t)

    is_symmetric = (m == 0.0) or (p == 0.0)
    if is_symmetric:
        xu = s
        yu = yt
        xl = s
        yl = -yt
    else:
        yc = np.where(
            s < p,
            (m / (p**2)) * (2.0 * p * s - s**2),
            (m / ((1.0 - p) ** 2)) * ((1.0 - 2.0 * p) + 2.0 * p * s - s**2),
        )
        dyc_ds = np.where(
            s < p,
            (2.0 * m / (p**2)) * (p - s),
            (2.0 * m / ((1.0 - p) ** 2)) * (p - s),
        )
        theta_c = np.arctan(dyc_ds)
        sin_tc = np.sin(theta_c)
        cos_tc = np.cos(theta_c)
        xu = s - yt * sin_tc
        yu = yc + yt * cos_tc
        xl = s + yt * sin_tc
        yl = yc - yt * cos_tc

    # Closed body-frame contour centered at mid-chord (0.5 * c, 0): TE -> upper -> LE -> lower -> TE.
    body_x = np.concatenate((xu[::-1], xl[1:])) * c - 0.5 * c
    body_y = np.concatenate((yu[::-1], yl[1:])) * c
    body_polygon = np.column_stack((body_x, body_y))
    body_polygon[-1] = body_polygon[0]

    # Clockwise rotation by alpha for positive nose-up Angle of Attack.
    alpha = np.deg2rad(float(aoa_deg))
    cos_a = float(np.cos(alpha))
    sin_a = float(np.sin(alpha))

    # World -> body frame (inverse of clockwise rotation).
    dx = X - cx
    dy = Y - cy
    bx = dx * cos_a - dy * sin_a
    by = dx * sin_a + dy * cos_a

    if is_symmetric:
        # Analytical inclusion guarantees bit-exact symmetry for symmetric sections (e.g. NACA 0012).
        s_grid = (bx + 0.5 * c) / c
        in_chord = (s_grid >= 0.0) & (s_grid <= 1.0)
        s_safe = np.where(in_chord, s_grid, 0.0)
        half_thick_grid = c * _naca4_half_thickness(s_safe, t)
        mask = in_chord & (np.abs(by) <= half_thick_grid)
    else:
        min_x = float(np.min(body_polygon[:, 0]))
        max_x = float(np.max(body_polygon[:, 0]))
        min_y = float(np.min(body_polygon[:, 1]))
        max_y = float(np.max(body_polygon[:, 1]))
        bbox = (bx >= min_x) & (bx <= max_x) & (by >= min_y) & (by <= max_y)
        mask = np.zeros((ny, nx), dtype=np.bool_)
        if np.any(bbox):
            mask[bbox] = _points_in_polygon(bx[bbox], by[bbox], body_polygon)

    # Body -> world frame for the vector contour.
    world_polygon = np.empty_like(body_polygon)
    world_polygon[:, 0] = cx + body_polygon[:, 0] * cos_a + body_polygon[:, 1] * sin_a
    world_polygon[:, 1] = cy - body_polygon[:, 0] * sin_a + body_polygon[:, 1] * cos_a
    contour = _normalize_contour(world_polygon, nx, ny)

    return ObstacleGeometry(
        name=f"naca{code.strip()}",
        nx=nx,
        ny=ny,
        mask=mask,
        contours=[contour],
        characteristic_length=c,
        metadata={
            "code": code.strip(),
            "chord": c,
            "center": (cx, cy),
            "aoa_deg": float(aoa_deg),
        },
    )


def twin_cylinder(
    nx: int,
    ny: int,
    center: tuple[float, float] | None = None,
    radius: float | None = None,
    spacing_x: float | None = None,
    spacing_y: float = 0.0,
    n_contour_points: int = 128,
) -> ObstacleGeometry:
    """Generate a tandem or staggered pair of cylinders for wake-interaction studies.

    Setting ``spacing_y = 0.0`` produces a tandem arrangement; non-zero
    ``spacing_x`` and ``spacing_y`` produce a staggered arrangement.

    Args:
        nx: Streamwise grid size.
        ny: Cross-stream grid size.
        center: Pair midpoint ``(cx, cy)`` in lattice units. Defaults to
            ``(0.25 * nx, 0.50 * ny)``.
        radius: Radius of each cylinder in lattice units. Defaults to ``ny / 12.0``.
        spacing_x: Streamwise center-to-center distance. Defaults to ``3.5 * radius``.
        spacing_y: Cross-stream center-to-center offset. Defaults to ``0.0`` (tandem).
        n_contour_points: Number of segments per cylinder contour.
    """
    X, Y = _grid_coordinates(nx, ny)
    cx, cy = (0.25 * nx, 0.5 * ny) if center is None else (float(center[0]), float(center[1]))
    r = (ny / 12.0) if radius is None else float(radius)
    if r <= 0.0:
        raise ValueError(f"Cylinder radius must be positive, got {r}.")

    sx = (3.5 * r) if spacing_x is None else float(spacing_x)
    sy = float(spacing_y)
    if sx == 0.0 and sy == 0.0:
        raise ValueError("Twin cylinders require non-zero center separation (spacing_x or spacing_y).")

    c1 = (cx - 0.5 * sx, cy - 0.5 * sy)
    c2 = (cx + 0.5 * sx, cy + 0.5 * sy)

    mask1 = (X - c1[0]) ** 2 + (Y - c1[1]) ** 2 <= r**2
    mask2 = (X - c2[0]) ** 2 + (Y - c2[1]) ** 2 <= r**2
    mask = mask1 | mask2

    contour1 = _normalize_contour(_circle_contour(c1[0], c1[1], r, n_contour_points), nx, ny)
    contour2 = _normalize_contour(_circle_contour(c2[0], c2[1], r, n_contour_points), nx, ny)

    arrangement = "tandem" if sy == 0.0 else ("side_by_side" if sx == 0.0 else "staggered")
    return ObstacleGeometry(
        name="twin_cylinder",
        nx=nx,
        ny=ny,
        mask=mask,
        contours=[contour1, contour2],
        characteristic_length=2.0 * r,
        metadata={
            "center": (cx, cy),
            "centers": (c1, c2),
            "radius": r,
            "spacing_x": sx,
            "spacing_y": sy,
            "arrangement": arrangement,
        },
    )
