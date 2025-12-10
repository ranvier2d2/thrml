# AoC Day 9 Geomagnetic Physics Mapping

## Overview

This document describes a physics visualization that reinterprets the Advent of Code Day 9 "Movie Theater" rectangle problem through the lens of geomagnetic dipole physics and Laplace transform analysis.

**Purpose**: This is NOT the primary AoC solver - it's an educational/physics visualization that uses the AoC maximum-area answer as a parameter for geomagnetic mapping.

## Physics Mapping

| AoC Concept | Physics Analog |
|-------------|----------------|
| Red tiles | Magnetic poles (North/South) |
| Rectangle area | Magnetic flux Φ = ∫∫ B·dA |
| Coordinates | Equirectangular projection |
| Width/Height | Laplace time constants τ₁, τ₂ |

## Results

### AoC Solution

- **Maximum Rectangle Area**: 4,754,955,192
- **Corner 1**: (84879, 84065)
- **Corner 2**: (14147, 16842)
- **Width**: 70,733 tiles
- **Height**: 67,224 tiles

### Physics Parameters

- **Time Constant τ₁** (from width): 707,330 s (~8.2 days)
- **Time Constant τ₂** (from height): 672,240 s (~7.8 days)
- **Magnetic Flux Φ**: 1.31 × 10¹⁶ Wb
- **Transfer Function**: H(s) = K/[(s + 1.41×10⁻⁶)(s + 1.49×10⁻⁶)]

## Mathematical Framework

### Geomagnetic Dipole Field

The Earth's magnetic field is approximated using the dipole formula:

```
B = (μ₀/4π) × (m/R³) × √(1 + 3sin²(λ))
```

Where:
- μ₀ = 4π × 10⁻⁷ H/m (permeability of free space)
- m ≈ 8 × 10²² A·m² (Earth's magnetic dipole moment)
- R = 6.371 × 10⁶ m (Earth's radius)
- λ = latitude

### Magnetic Flux (Area Analog)

The magnetic flux through the AoC rectangle serves as the physics analog to the discrete area:

```
Φ = ∫∫ B · dA
```

Where dA = R² cos(λ) dλ dφ in spherical coordinates.

### Laplace Transform Analysis

The geomagnetic response is modeled as a second-order system:

```
H(s) = K / [(s + 1/τ₁)(s + 1/τ₂)]
```

The inverse Laplace transform gives the impulse response:

```
h(t) = K × (τ₁τ₂)/(τ₁-τ₂) × [exp(-t/τ₁) - exp(-t/τ₂)]
```

This represents how geomagnetic disturbances decay with two characteristic time constants derived from the AoC rectangle dimensions.

## Visualizations

Three visualizations are generated:

1. **aoc_day9_geomag_field.png** - Dipolar magnetic field with AoC rectangle overlay
   - Shows the equirectangular projection of Earth's dipole field
   - Rectangle corners marked as "magnetic poles" (red tiles)
   - Field strength ranges from ~31 μT (equator) to ~62 μT (poles)

2. **aoc_day9_s_plane_poles.png** - Laplace s-plane pole locations
   - Two real poles in the left half-plane (stable system)
   - Poles at s = -1/τ₁ and s = -1/τ₂
   - Stable region shaded green

3. **aoc_day9_geomag_response.png** - Temporal response h(t)
   - Impulse response showing characteristic decay
   - Step response showing cumulative flux buildup
   - Time constants marked with vertical lines

## Usage

```bash
cd ~/repos/thrml
python experiments/physics/aoc_day9_geomagnetism.py
```

Visualizations are saved to `/home/ubuntu/screenshots/`.

## File Checksums (SHA256)

| File | SHA256 |
|------|--------|
| aoc_day9_geomag_field.png | 43d4aa870123705f8dddb4b809f1945e97d8266472f7f2fc37d1f4893a5144da |
| aoc_day9_s_plane_poles.png | d08b57b68ecbbeb5164b7692e806d136bd5505a615355636e3fd8e57ecc65bb3 |
| aoc_day9_geomag_response.png | 2bf782b0370918136a395d0624c682f0ccb671dc776f70fadcf298aa09ecd0b6 |

## Dependencies

- numpy
- scipy
- matplotlib (with Agg backend for headless rendering)

## References

- [Earth's Magnetic Field - Wikipedia](https://en.wikipedia.org/wiki/Earth%27s_magnetic_field)
- [Laplace Transform - Wikipedia](https://en.wikipedia.org/wiki/Laplace_transform)
- [Advent of Code 2024 - Day 9](https://adventofcode.com/2024/day/9)
