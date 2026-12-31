# vortex-lab

**vortex-lab** is a real-time interactive 2D/2.5D Computational Fluid Dynamics (CFD) wind-tunnel studio built around a vectorized Python Lattice Boltzmann Method (LBM) solver and a planned WebGL/Three.js GPU visualization frontend.

Phase 1 delivers the verified numerical CFD core, parametric 2D obstacle geometry engine, real-time flow diagnostics, and automated test suite.

---

## Physics & Numerical Method (D2Q9 LBM)

`vortex-lab` solves the weakly compressible, isothermal Navier-Stokes equations in the low-Mach limit using the **D2Q9 Lattice Boltzmann Method** with the **Bhatnagar-Gross-Krook (BGK)** single-relaxation-time collision operator.

### Discrete Velocity Set

On a uniform 2D Cartesian lattice `(ny, nx)`, each node stores nine particle distribution populations `f_i(x, t)` (`i = 0..8`):

```text
  6 (-1,+1)   2 (0,+1)   5 (+1,+1)
        \        |        /
         \       |       /
  3 (-1,0) -- 0 (0,0) -- 1 (+1,0)
         /       |       \
        /        |        \
  7 (-1,-1)   4 (0,-1)   8 (+1,-1)
```

- Lattice weights: `w_0 = 4/9`, `w_{1..4} = 1/9`, `w_{5..8} = 1/36`
- Speed of sound squared: `c_s^2 = 1/3`
- Macroscopic moments:
  - Density: `rho = sum_i f_i`
  - Momentum: `rho * u = sum_i c_i * f_i`
  - Gauge pressure: `p' = c_s^2 * (rho - rho_0)`

### Collide-Stream Evolution

Each time step advances `f_i` in two vectorized operations:

1. **BGK Collision**:
   `f_i*(x, t) = f_i(x, t) - (1 / tau) * (f_i(x, t) - f_i^eq(rho, u))`
   where
   `f_i^eq = w_i * rho * (1 + 3 (c_i . u) + 4.5 (c_i . u)^2 - 1.5 |u|^2)`
2. **Exact Streaming**:
   `f_i(x + c_i, t + 1) = f_i*(x, t)`

### Boundary Conditions, Initialization & Stability Guards

- **Inlet (`x = 0`)**: Regularized Zou-He constant-velocity boundary condition enforcing `u = (u0, 0)` while projecting non-equilibrium populations onto the viscous stress tensor `Pi^(1)` to eliminate low-`tau` corner ghost-mode instabilities.
- **Outlet (`x = nx - 1`)**: Convective (Orlanski) or zero-gradient outflow condition to allow vortices to exit with minimal acoustic reflection.
- **Top & Bottom Walls (`y = 0, ny - 1`)**: Configurable half-way `free_slip` (specular reflection) or `no_slip` (bounce-back).
- **Obstacles**: Half-way bounce-back on precomputed fluid-to-solid boundary links, paired with two-step time-averaged Ladd momentum exchange for drag (`C_D`) and lift (`C_L`) evaluation:
  `F = sum_{links} 2 * f_post[i, y, x] * c_i`
- **Divergence-Free Potential Initialization**: When an obstacle is present, initial `(rho, ux, uy)` is solved from discrete Laplace potential flow (`nabla^2 phi = 0`) with Bernoulli density scaling to eliminate impulsive-start acoustic shocks.
- **Stability Guards**:
  - Low-Mach incompressible inlet velocity (`u0` validated in `[0.01, 0.12]`, default `0.08`, `Ma ~ 0.139`).
  - Relaxation time `tau = 3 * (u0 * L / Re) + 0.5` clamped to `tau >= 0.525`, exposing both target and effective Reynolds numbers.
  - Built-in `NaN`/`Inf`, non-positive density, and velocity-divergence detection (`SolverDivergenceError`).

---

## Planned Real-Time Streaming Architecture

```text
+-----------------------------------------------------------------------------+
|                         Python Backend (Phase 1 & 2)                        |
|                                                                             |
|  +-----------------------+    +----------------------+    +--------------+  |
|  |   geometry.py         |--->|     solver.py        |--->|  metrics.py  |  |
|  | - cylinder / square   |    | - D2Q9 BGK (NumPy)   |    | - |u|, curl  |  |
|  | - NACA 4-digit        |    | - Zou-He / Conv BC   |    | - p', Cd, Cl |  |
|  | - twin_cylinder       |    | - Bounce-back links  |    | - float32    |  |
|  | - normalized contours |    | - Stability guards   |    |   snapshots  |  |
|  +-----------------------+    +----------------------+    +------+-------+  |
|                                                                  |          |
|                                   [Phase 2: FastAPI + WebSocket] v          |
+------------------------------------------------------------------+----------+
                                                                   |
                   Binary float32 field frames + JSON telemetry    |
                   & control commands (Re, AoA, geometry swap)     |
                                                                   v
+------------------------------------------------------------------+----------+
|                    WebGL / Three.js Studio (Phase 3 & 4)                    |
|                                                                             |
|  +---------------------------+      +------------------------------------+  |
|  |   GPU DataTexture Upload  |----->|   Custom GLSL Fragment Shaders     |  |
|  |   (velocity, curl, p')    |      |   - Colormaps & LIC / Streamlines  |  |
|  +---------------------------+      |   - 2.5D height-field extrusion    |  |
|                                     |   - Crisp vector obstacle outlines |  |
|  +---------------------------+      +------------------------------------+  |
|  |   Interactive Controls    |                                              |
|  |   (Re, AoA, probes, HUD)  |                                              |
|  +---------------------------+                                              |
+-----------------------------------------------------------------------------+
```

---

## Local Installation

Requires **Python 3.11+**.

```bash
git clone https://github.com/AndresVdal/vortex-lab.git
cd vortex-lab

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -e ".[dev]"
```

Run the verification suite:

```bash
pytest
```

---

## Quickstart (Phase 1 Core API)

```python
from vortex_lab import LBMConfig, LBMSolver, naca4

# Generate a NACA 2412 airfoil at 8 degrees Angle of Attack on a 240x80 lattice
obstacle = naca4(nx=240, ny=80, code="2412", chord=48.0, aoa_deg=8.0)

# Configure and run the vectorized D2Q9 BGK solver
config = LBMConfig(nx=240, ny=80, reynolds=150.0, inlet_velocity=0.08)
solver = LBMSolver(config=config, obstacle=obstacle)
solver.step(250)

# Extract float32 flow fields and scalar telemetry
snapshot = solver.get_snapshot(downsample=1)
print(
    f"step={snapshot.telemetry.step} "
    f"Re_eff={snapshot.telemetry.reynolds_effective:.1f} "
    f"Cd={snapshot.telemetry.cd:.3f} "
    f"Cl={snapshot.telemetry.cl:.3f}"
)
```

---

## Package Layout

```text
src/vortex_lab/
├── __init__.py    # Public exports
├── geometry.py    # Parametric 2D obstacle masks and normalized vector contours
├── solver.py      # Vectorized D2Q9 BGK LBM solver, BCs, and stability guards
└── metrics.py     # |u|, vorticity, gauge pressure, momentum-exchange Cd/Cl, FlowSnapshot

tests/
├── test_geometry.py
├── test_solver.py
└── test_metrics.py
```

---

## Roadmap

- **Phase 1 — Numerical CFD Core & Geometry Engine** `[Completed]`
  - Parametric 2D obstacle masks and normalized vector contours (`cylinder`, `square`, `naca4`, `twin_cylinder`).
  - Fully vectorized NumPy D2Q9 BGK solver with Zou-He inlet, convective/zero-gradient outlet, free-slip/no-slip walls, half-way obstacle bounce-back, and stability guards.
  - Real-time velocity magnitude, vorticity, gauge pressure, momentum-exchange `C_D`/`C_L`, and downsampled `float32` snapshots.
  - Automated `pytest` verification suite covering geometry symmetry, open-channel mass conservation, `Re=150` cylinder stability, and aerodynamic force validation.

- **Phase 2 — Asynchronous Simulation Server & Binary Streaming API** `[Planned]`
  - FastAPI + WebSocket server streaming packed binary `float32` field textures and JSON telemetry at interactive frame rates.
  - Live runtime parameter mutation (Reynolds number, inlet velocity, obstacle preset, NACA code, Angle of Attack) and pause/reset controls.

- **Phase 3 — Interactive WebGL / Three.js 2.5D Wind-Tunnel Studio** `[Planned]`
  - GPU-accelerated shader pipeline for velocity magnitude, signed vorticity, and pressure visualization with crisp obstacle contour overlays.
  - 2.5D extruded vorticity/pressure topography mode, tracer particle advection, and live `C_D`/`C_L` time-series telemetry HUD.

- **Phase 4 — Aerodynamic Analysis Tooling & Performance Acceleration** `[Planned]`
  - Interactive velocity/pressure rake probes, Strouhal number (`St`) FFT wake frequency extraction, and CSV/PNG data export.
  - Optional multi-relaxation-time (MRT) collision operator and Numba/Cython acceleration backend for high-resolution grids (`>= 600x200`).

---

## License

MIT License. See [LICENSE](LICENSE).
