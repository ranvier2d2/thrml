# AoC Day 9 Geomagnetic Physics Mapping

This document describes an educational physics visualization that reinterprets the Advent of Code 2025 Day 9 "Movie Theater" problem through the lens of geomagnetic dipole physics and Laplace transform analysis.

## Purpose

This is NOT the primary AoC solver - it's a physics visualization that uses the AoC maximum-area answer as a parameter for geomagnetic mapping. The goal is to demonstrate how discrete combinatorial problems can be mapped to continuous physical systems for educational purposes.

## Physics Analog Mapping

| AoC Concept | Physics Analog | Mathematical Representation |
|-------------|----------------|----------------------------|
| Red tiles | Magnetic poles (North/South) | Point sources in equirectangular projection |
| Rectangle area | Magnetic flux | Phi = integral integral B dot dA |
| Coordinates | Geographic projection | (x,y) -> (longitude, latitude) |
| Width | Time constant tau_1 | tau_1 = width * scale_factor |
| Height | Time constant tau_2 | tau_2 = height * scale_factor |

## AoC Day 9 Solution

The AoC problem asks: "Using two red tiles as opposite corners, what is the largest area of any rectangle you can make?"

**Answer: 4,754,817,236**

- Width: 70,732
- Height: 67,223
- Corner 1: (84879, 84065)
- Corner 2: (14147, 16842)

## Geomagnetic Dipole Model

### Field Magnitude

The Earth's magnetic field can be approximated as a dipole. The field magnitude at the surface varies with latitude:

```
B = (mu_0 / 4*pi) * (m / R^3) * sqrt(1 + 3*sin^2(lat))
```

Where:
- mu_0 = 4*pi*10^-7 T*m/A (permeability of free space)
- m = 8.0*10^22 A*m^2 (Earth's magnetic dipole moment)
- R = 6.371*10^6 m (Earth's radius)

This gives field strengths of approximately 30 uT at the equator and 60 uT at the poles.

### Magnetic Flux

The magnetic flux through the AoC rectangle (mapped to geographic coordinates) is:

```
Phi = integral integral B dot dA
```

For the maximum rectangle, this yields approximately 1.34*10^10 Wb.

## Laplace Transform Analysis

### Transfer Function

The rectangle dimensions define a second-order system with transfer function:

```
H(s) = K / [(s + 1/tau_1)(s + 1/tau_2)]
```

Where:
- tau_1 = 707,320 s (derived from width = 70,732)
- tau_2 = 672,230 s (derived from height = 67,223)

### Pole Locations

The system has two real poles in the left half-plane:
- s_1 = -1/tau_1 = -1.41*10^-6
- s_2 = -1/tau_2 = -1.49*10^-6

Both poles are in the stable region (Re(s) < 0), indicating a stable, overdamped system.

### Impulse Response

The inverse Laplace transform gives the impulse response:

```
h(t) = K * tau_1 * tau_2 / (tau_1 - tau_2) * [exp(-t/tau_1) - exp(-t/tau_2)]
```

This represents the characteristic response of an overdamped second-order system.

## Visualizations

The script generates three visualizations:

### 1. Geomagnetic Dipole Field (`aoc_day9_geomag_field.png`)

A contour plot showing Earth's dipolar magnetic field strength (30-62 uT) with the AoC maximum rectangle overlaid. The corners are marked as magnetic poles, demonstrating the mapping from discrete tile coordinates to geographic positions.

### 2. Laplace s-Plane Poles (`aoc_day9_s_plane_poles.png`)

The complex s-plane showing the two system poles on the negative real axis. The stable region (left half-plane) is shaded, confirming system stability.

### 3. Temporal Response (`aoc_day9_geomag_response.png`)

Two subplots showing:
- **Impulse response h(t)**: Rises to a peak then decays exponentially
- **Step response y(t)**: Monotonically approaches steady state tau_1 * tau_2

## Usage

```bash
cd ~/repos/thrml
python experiments/physics/aoc_day9_geomagnetism.py \
    --input examples/My-problems/AOC9-2025/puzzle_input.txt \
    --out /home/ubuntu/screenshots/
```

## Educational Value

This visualization demonstrates several physics and engineering concepts:

1. **Equirectangular projection**: Mapping discrete coordinates to spherical geometry
2. **Dipole fields**: Understanding how magnetic field strength varies with position
3. **Laplace transforms**: Converting time-domain responses to frequency-domain analysis
4. **System stability**: Interpreting pole locations in the s-plane
5. **Second-order systems**: Characteristic responses of overdamped systems

## References

- Earth's magnetic field: https://en.wikipedia.org/wiki/Earth%27s_magnetic_field
- Laplace transform: https://en.wikipedia.org/wiki/Laplace_transform
- Advent of Code 2025 Day 9: https://adventofcode.com/2025/day/9
