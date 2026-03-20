# Oven Thermal Simulator

3D numerical simulation of heat distribution inside an industrial convection oven using Computational Fluid Dynamics (CFD) principles.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![GPU](https://img.shields.io/badge/GPU-CuPy%20%2F%20NumPy-green)

---

## Overview

This simulator models the thermal behavior of an industrial oven with:

- **Bottom serpentine heating elements** (electric resistance wire, 550 °C surface temperature)
- **Natural convection** driven by buoyancy (Boussinesq approximation)
- **Bang-bang thermostat** with hysteresis band
- **Real-time visualization** of temperature field and heater state

The output is an MP4 animation showing two synchronized views:
- **Left panel** — XZ cross-section (side view) of the temperature field
- **Right panel** — XY top-down view of the serpentine heater (red = ON, dark = OFF)

---

## Physics Model

### Governing Equation

```
∂T/∂t = α∇²T − v⃗ · ∇T
```

| Term | Description |
|---|---|
| `α∇²T` | Thermal diffusion (temperature-dependent conductivity) |
| `v⃗ · ∇T` | Convective heat transport (fan + buoyancy) |

### Numerical Method

| Aspect | Method |
|---|---|
| Spatial discretization | Explicit Finite Difference Method (FDM) |
| Diffusion | Central difference (2nd order) |
| Convection | Upwind scheme (1st order, stable) |
| Time integration | Forward Euler |
| Boundary (walls) | Newton cooling (convective heat loss) |
| Boundary (heater) | Dirichlet (fixed surface temperature) |
| Stability | CFL condition checked at startup |

### Natural Convection

Buoyancy-driven vertical velocity is estimated via the Boussinesq approximation:

```
Uz_buoy = sqrt(2 · g · β · |∂T/∂z⁻| · dx · H)
```

Only triggered in thermally unstable layers (hot bottom → cold top). Capped at 0.3 m/s.

### Temperature-Dependent Air Properties

| Property | Formula |
|---|---|
| Density | `ρ = 1.293 × (273.15 / T_K)` kg/m³ |
| Thermal conductivity | `k = 0.0241 + 7.18×10⁻⁵ × T_C` W/(m·K) |
| Specific heat | `c_p = 1006 + 0.0346 × T_C` J/(kg·K) |
| Diffusivity | `α = k / (ρ · c_p)` m²/s |

---

## Oven Configuration

Default configuration (`config.yaml`):

| Parameter | Value |
|---|---|
| Oven dimensions | 500 × 500 × 1000 mm |
| Grid spacing | 10 mm (50 × 50 × 100 cells) |
| Wall heat loss | 0.3 W/(m²·K) |
| Ambient temperature | 25 °C |
| Heater layout | Serpentine, 9 segments at z = 20 mm |
| Heater surface temperature | 550 °C |
| Total heater power | ~2,000 W |
| Thermostat setpoint | 200 °C |
| Thermostat hysteresis | 10 °C |
| Simulation duration | 600 s (10 min) |
| Time step (dt) | ~0.013 s (CFL-adjusted) |
| Output frame rate | 30 fps |

---

## Heater Layout

The bottom serpentine heater consists of 9 segments forming a back-and-forth pattern at z = 20 mm:

```
Y=450  ●━━━━━━━━━━━━━━━━━━━━━━━━●
                                  |
Y=350  ●━━━━━━━━━━━━━━━━━━━━━━━━●
        |
Y=250  ●━━━━━━━━━━━━━━━━━━━━━━━━●
                                  |
Y=150  ●━━━━━━━━━━━━━━━━━━━━━━━━●
        |
Y= 50  ●━━━━━━━━━━━━━━━━━━━━━━━━●
       X=20                    X=480
```

---

## Project Structure

```
oven-thermal-sim/
├── run_sim.py          # Main entry point
├── config.yaml         # Simulation parameters
├── src/
│   ├── physics.py      # Air thermophysical properties, fan velocity model
│   ├── solver.py       # 3D FDM solver with GPU acceleration
│   └── visualizer.py   # Dual-panel matplotlib animation renderer
└── output/             # Simulation snapshots (.npz) and MP4 output
```

---

## Requirements

```
python >= 3.8
numpy
cupy          # Optional, GPU acceleration (falls back to NumPy)
pyvista
imageio[ffmpeg]
matplotlib
pillow
tqdm
pyyaml
```

Install dependencies:

```bash
pip install numpy cupy-cuda12x pyvista imageio[ffmpeg] matplotlib pillow tqdm pyyaml
```

> **Note:** Omit `cupy-cuda12x` if no NVIDIA GPU is available. The simulator automatically falls back to CPU (NumPy).

---

## Usage

### Full simulation + render

```bash
python3 run_sim.py
```

### Simulation only (no render)

```bash
python3 run_sim.py --sim-only
```

### Render only (from existing snapshots)

```bash
python3 run_sim.py --render-only
```

### Custom config file

```bash
python3 run_sim.py --config my_config.yaml
```

---

## Output

| File | Description |
|---|---|
| `output/snap_XXXX.npz` | Compressed temperature snapshots (float32) |
| `output/velocity.npz` | Static fan velocity field |
| `output/oven_simulation.mp4` | 30 fps animation, dual-panel view |

### Simulation Performance (default config)

| Metric | Value |
|---|---|
| Grid cells | 250,000 (50×50×100) |
| Time steps | ~45,000 |
| Snapshots | ~22,500 frames |
| Wall-clock time (GPU) | ~10 min |
| Output file size | ~33 MB |

---

## Simulation Results

Typical thermal behavior with bottom serpentine heater (no forced convection):

- **0–8 s**: Rapid heating phase, average temperature rises from 25 °C → 200 °C
- **8 s**: Thermostat cuts heater power (bang-bang OFF)
- **Steady state**: ~210 °C average, with ~70 °C vertical gradient (bottom hotter than top)
- **Max hotspot**: ~276 °C near the heater surface

The significant vertical temperature gradient is expected without forced air circulation. Adding a fan would greatly improve uniformity.

---

## Configuration Reference

```yaml
oven:
  size: [500, 500, 1000]   # mm [X, Y, Z]
  grid_spacing: 10          # mm
  wall_temp_loss: 0.3       # W/(m²·K)
  ambient_temp: 25.0        # °C

heaters:
  - {id: bot_h1, start: [20, 50, 20], end: [480, 50, 20],
     max_power: 333, surface_temp: 550}
  # ... 9 segments total

thermostat:
  setpoint: 200.0     # °C
  hysteresis: 10.0    # °C

fans: []   # empty = natural convection only

simulation:
  duration: 600        # seconds
  dt: 0.05             # seconds (CFL may reduce this)
  save_interval: 0.0333  # seconds between snapshots (= 1/30 s for 30 fps)

output:
  path: ./output
  animation_fps: 30
  animation_file: oven_simulation.mp4
```

---

## License

MIT
