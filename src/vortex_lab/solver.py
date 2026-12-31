"""Vectorized 2D D2Q9 BGK Lattice Boltzmann Method (LBM) solver.

Lattice velocity set (D2Q9):
    Index:  0      1      2      3      4      5      6      7      8
    (cx,cy):(0,0) (1,0)  (0,1) (-1,0) (0,-1) (1,1) (-1,1)(-1,-1)(1,-1)

Array layout:
    - Macroscopic fields ``rho``, ``ux``, ``uy`` have shape ``(ny, nx)`` with
      axis 0 corresponding to ``y`` (cross-stream) and axis 1 to ``x`` (streamwise).
    - Distribution tensor ``f`` has shape ``(9, ny, nx)`` in C-contiguous float64
      so streamwise streaming slices are contiguous in memory.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
from scipy import sparse
from scipy.sparse.linalg import spsolve

from vortex_lab.geometry import ObstacleGeometry

if TYPE_CHECKING:
    from vortex_lab.metrics import FlowSnapshot

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]
BoolMask = NDArray[np.bool_]

# D2Q9 discrete velocities, weights, and opposite-link lookup table.
CX: NDArray[np.int64] = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.int64)
CY: NDArray[np.int64] = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.int64)
WEIGHTS: FloatArray = np.array(
    [
        4.0 / 9.0,
        1.0 / 9.0,
        1.0 / 9.0,
        1.0 / 9.0,
        1.0 / 9.0,
        1.0 / 36.0,
        1.0 / 36.0,
        1.0 / 36.0,
        1.0 / 36.0,
    ],
    dtype=np.float64,
)
OPPOSITE: NDArray[np.int64] = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.int64)
CS2: float = 1.0 / 3.0
CS: float = float(np.sqrt(CS2))

# Precomputed projection weights (w_i / (2 c_s^4)) * Q_{i,alpha,beta} for regularized BCs.
_REG_QXX: FloatArray = (4.5 * WEIGHTS * (CX * CX - CS2))[:, np.newaxis]
_REG_QYY: FloatArray = (4.5 * WEIGHTS * (CY * CY - CS2))[:, np.newaxis]
_REG_QXY: FloatArray = (9.0 * WEIGHTS * (CX * CY))[:, np.newaxis]


class SolverDivergenceError(RuntimeError):
    """Raised when the LBM solver encounters NaN, Inf, non-positive density, or velocity blow-up."""


class LBMConfig(BaseModel):
    """Validated configuration parameters for the D2Q9 BGK wind-tunnel solver."""

    model_config = ConfigDict(frozen=True)

    nx: int = Field(default=240, ge=16, le=2048, description="Streamwise lattice resolution.")
    ny: int = Field(default=80, ge=16, le=1024, description="Cross-stream lattice resolution.")
    reynolds: float = Field(default=150.0, gt=0.0, description="Target Reynolds number.")
    inlet_velocity: float = Field(
        default=0.08,
        ge=0.01,
        le=0.12,
        description="Inlet velocity u0 in lattice units (low-Mach incompressible regime).",
    )
    characteristic_length: float | None = Field(
        default=None,
        gt=0.0,
        description="Optional override for reference length L (defaults to obstacle L or ny).",
    )
    min_tau: float = Field(
        default=0.525,
        ge=0.505,
        le=2.0,
        description="Lower stability clamp on BGK relaxation time tau.",
    )
    wall_bc: Literal["free_slip", "no_slip"] = Field(
        default="free_slip",
        description="Top and bottom channel wall boundary condition.",
    )
    outlet_bc: Literal["convective", "zero_gradient"] = Field(
        default="convective",
        description="Right-boundary outflow condition.",
    )
    potential_flow_init: bool = Field(
        default=True,
        description="Initialize obstacle flows from a divergence-free potential solution to suppress startup shocks.",
    )
    divergence_velocity_limit: float = Field(
        default=0.5,
        gt=0.0,
        le=1.0,
        description="Upper bound on lattice speed |u| before flagging numerical divergence.",
    )
    check_interval: int = Field(
        default=10,
        ge=1,
        description="Step cadence for intermediate stability checks inside step(n_steps).",
    )


@dataclass(frozen=True, slots=True)
class BoundaryLinks:
    """Precomputed fluid-to-solid lattice links for half-way bounce-back and force evaluation."""

    dir_idx: IntArray
    opp_idx: IntArray
    y: IntArray
    x: IntArray
    cx: FloatArray
    cy: FloatArray

    @property
    def count(self) -> int:
        return int(self.dir_idx.size)


def _build_boundary_links(solid_mask: BoolMask) -> BoundaryLinks:
    """Identify all directed links from fluid nodes into adjacent solid nodes."""
    ny, nx = solid_mask.shape
    fluid_mask = ~solid_mask

    dir_list: list[IntArray] = []
    opp_list: list[IntArray] = []
    y_list: list[IntArray] = []
    x_list: list[IntArray] = []
    cx_list: list[FloatArray] = []
    cy_list: list[FloatArray] = []

    for i in range(1, 9):
        cx_i = int(CX[i])
        cy_i = int(CY[i])

        y_src = slice(1 if cy_i == -1 else 0, ny - 1 if cy_i == 1 else ny)
        y_dst = slice(1 if cy_i == 1 else 0, ny - 1 if cy_i == -1 else ny)
        x_src = slice(1 if cx_i == -1 else 0, nx - 1 if cx_i == 1 else nx)
        x_dst = slice(1 if cx_i == 1 else 0, nx - 1 if cx_i == -1 else nx)

        link_mask = fluid_mask[y_src, x_src] & solid_mask[y_dst, x_dst]
        ly, lx = np.nonzero(link_mask)
        if ly.size == 0:
            continue

        ly = ly + y_src.start
        lx = lx + x_src.start
        count = ly.size

        dir_list.append(np.full(count, i, dtype=np.intp))
        opp_list.append(np.full(count, int(OPPOSITE[i]), dtype=np.intp))
        y_list.append(ly.astype(np.intp, copy=False))
        x_list.append(lx.astype(np.intp, copy=False))
        cx_list.append(np.full(count, float(cx_i), dtype=np.float64))
        cy_list.append(np.full(count, float(cy_i), dtype=np.float64))

    if not dir_list:
        empty_i = np.empty(0, dtype=np.intp)
        empty_f = np.empty(0, dtype=np.float64)
        return BoundaryLinks(empty_i, empty_i, empty_i, empty_i, empty_f, empty_f)

    return BoundaryLinks(
        dir_idx=np.concatenate(dir_list),
        opp_idx=np.concatenate(opp_list),
        y=np.concatenate(y_list),
        x=np.concatenate(x_list),
        cx=np.concatenate(cx_list),
        cy=np.concatenate(cy_list),
    )


def _solve_potential_flow(
    solid_mask: BoolMask,
    u0: float,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Compute a divergence-free potential-flow initial condition ``(rho, ux, uy)``.

    Solves discrete Laplace's equation ``nabla^2 phi = 0`` on fluid cells with
    impermeability ``dphi/dn = 0`` on obstacle surfaces and top/bottom walls,
    prescribed inflow ``dphi/dx = u0`` at ``x = 0``, and reference potential
    ``phi = u0 * (nx - 1)`` at ``x = nx - 1``. Density is initialized via
    incompressible Bernoulli scaling ``rho = 1 + (u0^2 - |u|^2) / (2 c_s^2)``.
    """
    ny, nx = solid_mask.shape
    fluid = ~solid_mask
    idx = np.full((ny, nx), -1, dtype=np.int32)
    n_fluid = int(np.count_nonzero(fluid))
    idx[fluid] = np.arange(n_fluid, dtype=np.int32)

    outlet_mask = np.zeros((ny, nx), dtype=np.bool_)
    outlet_mask[:, -1] = True

    rows: list[NDArray[np.int32]] = []
    cols: list[NDArray[np.int32]] = []
    vals: list[FloatArray] = []
    diag = np.zeros(n_fluid, dtype=np.float64)
    rhs = np.zeros(n_fluid, dtype=np.float64)

    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        y_src = slice(1 if dy == -1 else 0, ny - 1 if dy == 1 else ny)
        y_dst = slice(1 if dy == 1 else 0, ny - 1 if dy == -1 else ny)
        x_src = slice(1 if dx == -1 else 0, nx - 1 if dx == 1 else nx)
        x_dst = slice(1 if dx == 1 else 0, nx - 1 if dx == -1 else nx)

        src_i = idx[y_src, x_src]
        dst_i = idx[y_dst, x_dst]
        valid = (src_i >= 0) & (dst_i >= 0) & (~outlet_mask[y_src, x_src])
        s = src_i[valid]
        d = dst_i[valid]
        rows.append(s)
        cols.append(d)
        vals.append(np.full(s.size, -1.0, dtype=np.float64))
        np.add.at(diag, s, 1.0)

    # Prescribed inlet gradient dphi/dx = u0 at x = 0.
    inlet_i = idx[:, 0]
    rhs[inlet_i] -= u0

    # Reference Dirichlet potential at x = nx - 1.
    outlet_i = idx[:, -1]
    diag[outlet_i] = 1.0
    rhs[outlet_i] = u0 * float(nx - 1)

    diag_idx = np.arange(n_fluid, dtype=np.int32)
    matrix = sparse.csr_matrix(
        (
            np.concatenate(vals + [diag]),
            (np.concatenate(rows + [diag_idx]), np.concatenate(cols + [diag_idx])),
        ),
        shape=(n_fluid, n_fluid),
    )

    phi_flat = spsolve(matrix, rhs)
    if not np.all(np.isfinite(phi_flat)):
        rho_fallback = np.ones((ny, nx), dtype=np.float64)
        ux_fallback = np.where(solid_mask, 0.0, u0)
        uy_fallback = np.zeros((ny, nx), dtype=np.float64)
        return rho_fallback, ux_fallback, uy_fallback

    phi = np.zeros((ny, nx), dtype=np.float64)
    phi[fluid] = phi_flat

    ux = np.zeros((ny, nx), dtype=np.float64)
    uy = np.zeros((ny, nx), dtype=np.float64)

    has_l = np.zeros((ny, nx), dtype=np.bool_)
    has_l[:, 1:] = fluid[:, :-1]
    has_r = np.zeros((ny, nx), dtype=np.bool_)
    has_r[:, :-1] = fluid[:, 1:]
    phi_l = np.zeros((ny, nx), dtype=np.float64)
    phi_l[:, 1:] = phi[:, :-1]
    phi_r = np.zeros((ny, nx), dtype=np.float64)
    phi_r[:, :-1] = phi[:, 1:]

    both_x = fluid & has_l & has_r
    only_r = fluid & (~has_l) & has_r
    only_l = fluid & has_l & (~has_r)
    ux[both_x] = 0.5 * (phi_r[both_x] - phi_l[both_x])
    ux[only_r] = phi_r[only_r] - phi[only_r]
    ux[only_l] = phi[only_l] - phi_l[only_l]
    ux[:, 0] = u0

    has_d = np.zeros((ny, nx), dtype=np.bool_)
    has_d[1:, :] = fluid[:-1, :]
    has_u = np.zeros((ny, nx), dtype=np.bool_)
    has_u[:-1, :] = fluid[1:, :]
    phi_d = np.zeros((ny, nx), dtype=np.float64)
    phi_d[1:, :] = phi[:-1, :]
    phi_u = np.zeros((ny, nx), dtype=np.float64)
    phi_u[:-1, :] = phi[1:, :]

    both_y = fluid & has_d & has_u
    only_u = fluid & (~has_d) & has_u
    only_d = fluid & has_d & (~has_u)
    uy[both_y] = 0.5 * (phi_u[both_y] - phi_d[both_y])
    uy[only_u] = phi_u[only_u] - phi[only_u]
    uy[only_d] = phi[only_d] - phi_d[only_d]
    uy[:, 0] = 0.0

    # Cap corner velocity spikes safely within the low-Mach regime.
    speed = np.hypot(ux, uy)
    max_init_u = 2.0 * u0
    scale = np.where(speed > max_init_u, max_init_u / np.maximum(speed, 1e-12), 1.0)
    ux *= scale
    uy *= scale

    rho = np.where(solid_mask, 1.0, 1.0 + (0.5 / CS2) * (u0**2 - (ux * ux + uy * uy)))
    return rho, ux, uy


def compute_equilibrium(
    rho: FloatArray,
    ux: FloatArray,
    uy: FloatArray,
    out: FloatArray | None = None,
) -> FloatArray:
    """Evaluate D2Q9 Maxwell-Boltzmann equilibrium populations ``f_eq(rho, u)``."""
    if out is None:
        out = np.empty((9, *rho.shape), dtype=np.float64)

    u2 = ux * ux + uy * uy
    base = 1.0 - 1.5 * u2
    ux3 = 3.0 * ux
    uy3 = 3.0 * uy
    ux2 = 4.5 * ux * ux
    uy2 = 4.5 * uy * uy

    w1_rho = (1.0 / 9.0) * rho
    w2_rho = (1.0 / 36.0) * rho

    out[0] = (4.0 / 9.0) * rho * base
    out[1] = w1_rho * (base + ux3 + ux2)
    out[3] = w1_rho * (base - ux3 + ux2)
    out[2] = w1_rho * (base + uy3 + uy2)
    out[4] = w1_rho * (base - uy3 + uy2)

    u5 = ux + uy
    u5_3 = 3.0 * u5
    u5_2 = 4.5 * u5 * u5
    out[5] = w2_rho * (base + u5_3 + u5_2)
    out[7] = w2_rho * (base - u5_3 + u5_2)

    u6 = -ux + uy
    u6_3 = 3.0 * u6
    u6_2 = 4.5 * u6 * u6
    out[6] = w2_rho * (base + u6_3 + u6_2)
    out[8] = w2_rho * (base - u6_3 + u6_2)
    return out


class LBMSolver:
    """Vectorized D2Q9 BGK Lattice Boltzmann wind-tunnel solver.

    Boundary conditions:
        - Left boundary (``x = 0``): Zou-He constant-velocity inlet ``(u0, 0)``.
        - Right boundary (``x = nx - 1``): convective (Orlanski) or zero-gradient outlet.
        - Top/bottom walls (``y = 0, ny - 1``): half-way ``free_slip`` or ``no_slip``.
        - Solid obstacle nodes: half-way bounce-back on precomputed boundary links.
    """

    def __init__(
        self,
        config: LBMConfig | None = None,
        obstacle: ObstacleGeometry | None = None,
    ) -> None:
        self.config: LBMConfig = config if config is not None else LBMConfig()
        self.nx: int = self.config.nx
        self.ny: int = self.config.ny

        self._obstacle: ObstacleGeometry | None = None
        self._solid_mask: BoolMask = np.zeros((self.ny, self.nx), dtype=np.bool_)
        self._has_obstacle: bool = False
        self._links: BoundaryLinks = _build_boundary_links(self._solid_mask)
        self._characteristic_length: float = float(self.ny)

        # Preallocated state and scratch buffers to minimize per-step allocations.
        self._f: FloatArray = np.empty((9, self.ny, self.nx), dtype=np.float64)
        self._f_next: FloatArray = np.empty((9, self.ny, self.nx), dtype=np.float64)
        self._feq: FloatArray = np.empty((9, self.ny, self.nx), dtype=np.float64)
        self._rho: FloatArray = np.ones((self.ny, self.nx), dtype=np.float64)
        self._ux: FloatArray = np.zeros((self.ny, self.nx), dtype=np.float64)
        self._uy: FloatArray = np.zeros((self.ny, self.nx), dtype=np.float64)
        self._outlet_prev: FloatArray = np.empty((3, self.ny), dtype=np.float64)
        self._feq_in: FloatArray = np.empty((9, self.ny), dtype=np.float64)
        self._ux_in: FloatArray = np.full(self.ny, self.config.inlet_velocity, dtype=np.float64)
        self._uy_in: FloatArray = np.zeros(self.ny, dtype=np.float64)
        self._last_bounced: FloatArray | None = None
        self._prev_bounced: FloatArray | None = None

        self._step_count: int = 0
        self._tau: float = 0.6
        self._omega: float = 1.0 / 0.6
        self._tau_clamped: bool = False

        self.set_obstacle(obstacle, reset_flow=True)

    @property
    def obstacle(self) -> ObstacleGeometry | None:
        """Currently installed obstacle geometry, if any."""
        return self._obstacle

    @property
    def solid_mask(self) -> BoolMask:
        """Boolean solid mask of shape ``(ny, nx)``."""
        return self._solid_mask

    @property
    def boundary_links(self) -> BoundaryLinks:
        """Precomputed fluid-to-solid boundary links."""
        return self._links

    @property
    def last_bounced_populations(self) -> FloatArray | None:
        """Post-collision populations bounced on obstacle boundary links at the latest step."""
        return self._last_bounced

    @property
    def prev_bounced_populations(self) -> FloatArray | None:
        """Post-collision populations bounced on obstacle boundary links at the preceding step."""
        return self._prev_bounced

    @property
    def characteristic_length(self) -> float:
        """Reference length L in lattice units."""
        return self._characteristic_length

    @property
    def tau(self) -> float:
        """Active BGK relaxation time (clamped to ``>= config.min_tau``)."""
        return self._tau

    @property
    def tau_clamped(self) -> bool:
        """Whether ``tau`` was clamped by ``config.min_tau`` for numerical stability."""
        return self._tau_clamped

    @property
    def nu(self) -> float:
        """Active lattice kinematic viscosity ``(tau - 0.5) / 3``."""
        return (self._tau - 0.5) * CS2

    @property
    def effective_reynolds(self) -> float:
        """Effective Reynolds number corresponding to the active (possibly clamped) ``tau``."""
        return (self.config.inlet_velocity * self._characteristic_length) / self.nu

    @property
    def mach_number(self) -> float:
        """Inlet lattice Mach number ``u0 / c_s``."""
        return self.config.inlet_velocity / CS

    @property
    def step_count(self) -> int:
        """Total number of elapsed LBM time steps."""
        return self._step_count

    @property
    def rho(self) -> FloatArray:
        """Macroscopic lattice density field of shape ``(ny, nx)``."""
        return self._rho

    @property
    def ux(self) -> FloatArray:
        """Streamwise velocity component field of shape ``(ny, nx)``."""
        return self._ux

    @property
    def uy(self) -> FloatArray:
        """Cross-stream velocity component field of shape ``(ny, nx)``."""
        return self._uy

    @property
    def populations(self) -> FloatArray:
        """Current D2Q9 distribution tensor of shape ``(9, ny, nx)``."""
        return self._f

    def _update_relaxation(self) -> None:
        """Derive ``tau`` from target Reynolds number and enforce ``tau >= min_tau``."""
        if self.config.characteristic_length is not None:
            self._characteristic_length = float(self.config.characteristic_length)
        elif self._obstacle is not None:
            self._characteristic_length = float(self._obstacle.characteristic_length)
        else:
            self._characteristic_length = float(self.ny)

        nu_target = (self.config.inlet_velocity * self._characteristic_length) / self.config.reynolds
        tau_raw = 3.0 * nu_target + 0.5
        if tau_raw < self.config.min_tau:
            self._tau = float(self.config.min_tau)
            self._tau_clamped = True
        else:
            self._tau = float(tau_raw)
            self._tau_clamped = False
        self._omega = 1.0 / self._tau

    def set_obstacle(
        self,
        obstacle: ObstacleGeometry | None,
        *,
        reset_flow: bool = True,
    ) -> None:
        """Install or replace the solid obstacle mask and update boundary links."""
        if obstacle is None:
            self._obstacle = None
            self._solid_mask = np.zeros((self.ny, self.nx), dtype=np.bool_)
        else:
            if obstacle.nx != self.nx or obstacle.ny != self.ny:
                raise ValueError(
                    f"Obstacle grid ({obstacle.nx}, {obstacle.ny}) does not match "
                    f"solver grid ({self.nx}, {self.ny})."
                )
            if np.any(obstacle.mask[:, 0]) or np.any(obstacle.mask[:, -1]):
                raise ValueError(
                    "Obstacle solid nodes must not intersect the inlet (x=0) or outlet (x=nx-1)."
                )
            self._obstacle = obstacle
            self._solid_mask = obstacle.mask.astype(np.bool_, copy=True)

        self._has_obstacle = bool(np.any(self._solid_mask))
        self._links = _build_boundary_links(self._solid_mask)
        self._update_relaxation()

        if reset_flow:
            self.reset()
        else:
            if self._has_obstacle:
                self._ux[self._solid_mask] = 0.0
                self._uy[self._solid_mask] = 0.0
                self._rho[self._solid_mask] = 1.0
                self._f[:, self._solid_mask] = WEIGHTS[:, np.newaxis]
            self._last_bounced = None
            self._prev_bounced = None

    def reset(self) -> None:
        """Initialize the flow field cleanly (potential-flow Bernoulli init when obstacle present)."""
        if self._has_obstacle and self.config.potential_flow_init:
            rho0, ux0, uy0 = _solve_potential_flow(self._solid_mask, self.config.inlet_velocity)
            self._rho[:] = rho0
            self._ux[:] = ux0
            self._uy[:] = uy0
        else:
            self._rho.fill(1.0)
            self._ux.fill(self.config.inlet_velocity)
            self._uy.fill(0.0)
            if self._has_obstacle:
                self._ux[self._solid_mask] = 0.0
                self._uy[self._solid_mask] = 0.0

        compute_equilibrium(self._rho, self._ux, self._uy, out=self._f)
        self._outlet_prev[0] = self._f[3, :, -1]
        self._outlet_prev[1] = self._f[6, :, -1]
        self._outlet_prev[2] = self._f[7, :, -1]
        self._last_bounced = None
        self._prev_bounced = None
        self._step_count = 0

    def _check_stability(self) -> None:
        """Detect NaN/Inf, negative density, or unphysical velocity blow-up."""
        rho_min = float(np.min(self._rho))
        rho_max = float(np.max(self._rho))
        max_u = float(max(np.max(np.abs(self._ux)), np.max(np.abs(self._uy))))

        if not (np.isfinite(rho_min) and np.isfinite(rho_max) and np.isfinite(max_u)):
            raise SolverDivergenceError(
                f"Non-finite values detected at step {self._step_count} "
                f"(rho_min={rho_min}, rho_max={rho_max}, max_|u|={max_u})."
            )
        if rho_min <= 0.0:
            raise SolverDivergenceError(
                f"Non-positive density detected at step {self._step_count} (rho_min={rho_min:.6e})."
            )
        if max_u > self.config.divergence_velocity_limit:
            raise SolverDivergenceError(
                f"Velocity divergence at step {self._step_count}: "
                f"max(|u|)={max_u:.4f} exceeds limit {self.config.divergence_velocity_limit:.4f}."
            )

    def _step_once(self) -> None:
        """Advance the lattice by a single collide-stream-BC iteration."""
        f = self._f
        f_next = self._f_next
        feq = self._feq
        omega = self._omega
        u0 = self.config.inlet_velocity

        # 1. BGK collision (in-place into f, which becomes f_post).
        compute_equilibrium(self._rho, self._ux, self._uy, out=feq)
        f += omega * (feq - f)

        # 2. Interior streaming from f (f_post) into f_next without wrap-around.
        f_next[0] = f[0]
        f_next[1, :, 1:] = f[1, :, :-1]
        f_next[2, 1:, :] = f[2, :-1, :]
        f_next[3, :, :-1] = f[3, :, 1:]
        f_next[4, :-1, :] = f[4, 1:, :]
        f_next[5, 1:, 1:] = f[5, :-1, :-1]
        f_next[6, 1:, :-1] = f[6, :-1, 1:]
        f_next[7, :-1, :-1] = f[7, 1:, 1:]
        f_next[8, :-1, 1:] = f[8, 1:, :-1]

        # 3. Top and bottom wall boundary conditions.
        if self.config.wall_bc == "free_slip":
            # Half-way specular reflection on y = -0.5 and y = ny - 0.5.
            f_next[2, 0, :] = f[4, 0, :]
            f_next[5, 0, 1:] = f[8, 0, :-1]
            f_next[6, 0, :-1] = f[7, 0, 1:]

            f_next[4, -1, :] = f[2, -1, :]
            f_next[8, -1, 1:] = f[5, -1, :-1]
            f_next[7, -1, :-1] = f[6, -1, 1:]
        else:
            # Half-way no-slip bounce-back on y = -0.5 and y = ny - 0.5.
            f_next[2, 0, :] = f[4, 0, :]
            f_next[5, 0, :] = f[7, 0, :]
            f_next[6, 0, :] = f[8, 0, :]

            f_next[4, -1, :] = f[2, -1, :]
            f_next[7, -1, :] = f[5, -1, :]
            f_next[8, -1, :] = f[6, -1, :]

        # 4. Left boundary: regularized Zou-He velocity inlet u = (u0, 0).
        f0_in = f_next[0, :, 0]
        f2_in = f_next[2, :, 0]
        f4_in = f_next[4, :, 0]
        f3_in = f_next[3, :, 0]
        f6_in = f_next[6, :, 0]
        f7_in = f_next[7, :, 0]

        rho_in = (f0_in + f2_in + f4_in + 2.0 * (f3_in + f6_in + f7_in)) / (1.0 - u0)
        ru_in = rho_in * u0
        half_diff = 0.5 * (f2_in - f4_in)

        f_next[1, :, 0] = f3_in + (2.0 / 3.0) * ru_in
        f_next[5, :, 0] = f7_in - half_diff + (1.0 / 6.0) * ru_in
        f_next[8, :, 0] = f6_in + half_diff + (1.0 / 6.0) * ru_in

        # Project non-equilibrium inlet populations onto Pi^(1) to suppress corner ghost modes.
        feq_in = compute_equilibrium(rho_in, self._ux_in, self._uy_in, out=self._feq_in)
        fneq_in = f_next[:, :, 0] - feq_in
        pxx = fneq_in[1] + fneq_in[3] + fneq_in[5] + fneq_in[6] + fneq_in[7] + fneq_in[8]
        pyy = fneq_in[2] + fneq_in[4] + fneq_in[5] + fneq_in[6] + fneq_in[7] + fneq_in[8]
        pxy = fneq_in[5] - fneq_in[6] + fneq_in[7] - fneq_in[8]
        f_next[:, :, 0] = feq_in + _REG_QXX * pxx + _REG_QXY * pxy + _REG_QYY * pyy

        # 5. Right boundary: convective or zero-gradient outlet.
        if self.config.outlet_bc == "convective":
            u_conv = max(float(np.mean(self._ux[:, -2])), u0)
            inv_denom = 1.0 / (1.0 + u_conv)
            f_next[3, :, -1] = (self._outlet_prev[0] + u_conv * f_next[3, :, -2]) * inv_denom
            f_next[6, :, -1] = (self._outlet_prev[1] + u_conv * f_next[6, :, -2]) * inv_denom
            f_next[7, :, -1] = (self._outlet_prev[2] + u_conv * f_next[7, :, -2]) * inv_denom
            self._outlet_prev[0] = f_next[3, :, -1]
            self._outlet_prev[1] = f_next[6, :, -1]
            self._outlet_prev[2] = f_next[7, :, -1]
        else:
            f_next[3, :, -1] = f_next[3, :, -2]
            f_next[6, :, -1] = f_next[6, :, -2]
            f_next[7, :, -1] = f_next[7, :, -2]

        # 6. Obstacle half-way bounce-back on precomputed boundary links.
        links = self._links
        if links.count > 0:
            bounced = f[links.dir_idx, links.y, links.x]
            f_next[links.opp_idx, links.y, links.x] = bounced
            self._prev_bounced = self._last_bounced
            self._last_bounced = bounced

        # 7. Swap double buffers and update macroscopic density and velocity.
        self._f, self._f_next = f_next, f
        f_cur = self._f

        np.sum(f_cur, axis=0, out=self._rho)
        inv_rho = 1.0 / self._rho
        self._ux[:] = (
            f_cur[1] + f_cur[5] + f_cur[8] - (f_cur[3] + f_cur[6] + f_cur[7])
        ) * inv_rho
        self._uy[:] = (
            f_cur[2] + f_cur[5] + f_cur[6] - (f_cur[4] + f_cur[7] + f_cur[8])
        ) * inv_rho

        if self._has_obstacle:
            self._ux[self._solid_mask] = 0.0
            self._uy[self._solid_mask] = 0.0
            self._rho[self._solid_mask] = 1.0

        self._step_count += 1

    def step(self, n_steps: int = 1) -> int:
        """Advance the simulation by ``n_steps`` lattice time steps.

        Args:
            n_steps: Number of time steps to execute (must be >= 0).

        Returns:
            Updated cumulative step count.

        Raises:
            ValueError: If ``n_steps < 0``.
            SolverDivergenceError: If non-finite or divergent states occur.
        """
        if n_steps < 0:
            raise ValueError(f"n_steps must be non-negative, got {n_steps}.")
        if n_steps == 0:
            return self._step_count

        interval = self.config.check_interval
        for i in range(1, n_steps + 1):
            self._step_once()
            if i % interval == 0:
                self._check_stability()

        if n_steps % interval != 0:
            self._check_stability()

        return self._step_count

    def total_fluid_mass(self) -> float:
        """Return total integrated lattice mass over all fluid cells."""
        if self._has_obstacle:
            return float(np.sum(self._rho[~self._solid_mask]))
        return float(np.sum(self._rho))

    def get_snapshot(self, downsample: int = 1) -> FlowSnapshot:
        """Build a downsampled ``float32`` field and scalar telemetry snapshot."""
        from vortex_lab.metrics import get_snapshot

        return get_snapshot(self, downsample=downsample)
