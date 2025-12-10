#!/usr/bin/env python3
"""
AoC Day 9 "Movie Theater" - Geomagnetic Physics Visualization

This is NOT the primary AoC solver - it's an educational/physics visualization
that uses the AoC maximum-area answer as a parameter for geomagnetic mapping.

Physics Analog Mapping:
| AoC Concept    | Physics Analog                        |
|----------------|---------------------------------------|
| Red tiles      | Magnetic poles (North/South)          |
| Rectangle area | Magnetic flux Phi = integral B dot dA |
| Coordinates    | Equirectangular projection            |
| Width/Height   | Laplace time constants tau_1, tau_2   |

Usage:
    python aoc_day9_geomagnetism.py --input puzzle_input.txt
    python aoc_day9_geomagnetism.py --input puzzle_input.txt --out /home/ubuntu/screenshots/
"""

import argparse
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class Point:
    """A red tile coordinate (magnetic pole location)."""

    x: int
    y: int

    def __hash__(self):
        return hash((self.x, self.y))

    def __eq__(self, other):
        return self.x == other.x and self.y == other.y


def parse_input(filepath: Path) -> list[Point]:
    """Parse coordinate pairs from input file."""
    points = []
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if line and "," in line:
                parts = line.split(",")
                if len(parts) == 2:
                    x, y = int(parts[0]), int(parts[1])
                    points.append(Point(x, y))
    return points


def max_rectangle(points: list[Point]) -> tuple[int, tuple[Point, Point] | None]:
    """
    O(n^2) brute force to get AoC answer.

    Returns the maximum rectangle area and the pair of corner points.
    """
    best_area = 0
    best_pair = None

    for p1, p2 in combinations(points, 2):
        # Area includes both endpoints: (|dx| + 1) * (|dy| + 1)
        # But for physics mapping, we use the raw dimensions
        width = abs(p1.x - p2.x)
        height = abs(p1.y - p2.y)
        area = width * height

        if area > best_area:
            best_area = area
            best_pair = (p1, p2)

    return best_area, best_pair


def campo_dipolar(lon: np.ndarray, lat: np.ndarray, m: float = 8.0e22, R: float = 6.371e6) -> np.ndarray:
    """
    Dipolar magnetic field magnitude at Earth's surface.

    The geomagnetic field can be approximated as a dipole with moment m.
    Field magnitude varies with latitude according to:
        B = (mu_0 / 4*pi) * (m / R^3) * sqrt(1 + 3*sin^2(lat))

    Parameters:
        lon: Longitude array (degrees) - not used in dipole model but kept for grid
        lat: Latitude array (degrees)
        m: Magnetic dipole moment (A*m^2), default ~8e22 for Earth
        R: Radius (m), default Earth radius

    Returns:
        B field magnitude in microteslas
    """
    mu_0 = 4 * np.pi * 1e-7  # Permeability of free space (T*m/A)
    lat_rad = np.radians(lat)

    # Dipole field magnitude formula
    B = (mu_0 / (4 * np.pi)) * (m / R**3) * np.sqrt(1 + 3 * np.sin(lat_rad) ** 2)

    return B * 1e6  # Convert to microteslas


def flujo_magnetico_rectangular(
    lon1: float,
    lat1: float,
    lon2: float,
    lat2: float,
    B_grid: np.ndarray,
    lons: np.ndarray,
    lats: np.ndarray,
    R: float = 6.371e6,
) -> float:
    """
    Magnetic flux through a rectangular region (analog to AoC area).

    Phi = integral integral B dot dA

    The flux through a surface element on a sphere is:
        dA = R^2 * cos(lat) * d_lon * d_lat

    Parameters:
        lon1, lat1: First corner (degrees)
        lon2, lat2: Second corner (degrees)
        B_grid: 2D array of B field values
        lons, lats: 1D arrays of longitude and latitude values
        R: Radius (m)

    Returns:
        Magnetic flux in Webers (Wb)
    """
    # Create masks for the rectangular region
    lon_mask = (lons >= min(lon1, lon2)) & (lons <= max(lon1, lon2))
    lat_mask = (lats >= min(lat1, lat2)) & (lats <= max(lat1, lat2))

    # Extract B values in the rectangle
    B_rect = B_grid[np.ix_(lat_mask, lon_mask)]

    # Grid spacing
    delta_lon = np.radians(lons[1] - lons[0]) if len(lons) > 1 else 0
    delta_lat = np.radians(lats[1] - lats[0]) if len(lats) > 1 else 0

    # Integrate: sum B * dA over the rectangle
    flujo = 0.0
    lats_in_rect = lats[lat_mask]
    for i, lat in enumerate(lats_in_rect):
        # Surface element area at this latitude
        dA = R**2 * np.cos(np.radians(lat)) * delta_lon * delta_lat
        flujo += np.sum(B_rect[i, :]) * dA

    return flujo * 1e-6  # Convert from uT*m^2 to Wb


def respuesta_geomagnetica(t: np.ndarray, tau1: float, tau2: float, K: float = 1.0) -> np.ndarray:
    """
    Inverse Laplace transform of geomagnetic response function.

    Transfer function: H(s) = K / [(s + 1/tau_1)(s + 1/tau_2)]

    This represents a second-order system with two time constants,
    analogous to how the AoC rectangle's width and height define
    characteristic scales.

    Inverse Laplace transform:
        If tau_1 != tau_2:
            h(t) = K * tau_1 * tau_2 / (tau_1 - tau_2) * [exp(-t/tau_1) - exp(-t/tau_2)]
        If tau_1 == tau_2:
            h(t) = K * t * exp(-t/tau_1) / tau_1^2

    Parameters:
        t: Time array
        tau1, tau2: Time constants (derived from AoC width/height)
        K: Gain constant

    Returns:
        Impulse response h(t)
    """
    # Handle the case where tau1 == tau2 (repeated poles)
    if np.isclose(tau1, tau2, rtol=1e-6):
        return K * t * np.exp(-t / tau1) / tau1**2

    # General case: distinct poles
    coef = K * tau1 * tau2 / (tau1 - tau2)
    return coef * (np.exp(-t / tau1) - np.exp(-t / tau2))


def map_aoc_to_geo(x: int, y: int, bounds: dict) -> tuple[float, float]:
    """
    Map AoC coordinates to geographic coordinates (equirectangular projection).

    AoC grid -> [-180, 180] longitude, [-90, 90] latitude
    """
    x_range = bounds["max_x"] - bounds["min_x"]
    y_range = bounds["max_y"] - bounds["min_y"]

    lon = -180 + 360 * (x - bounds["min_x"]) / x_range if x_range > 0 else 0
    lat = -90 + 180 * (y - bounds["min_y"]) / y_range if y_range > 0 else 0

    return lon, lat


def plot_dipolar_field(
    B_grid: np.ndarray,
    lons: np.ndarray,
    lats: np.ndarray,
    rect_corners_geo: tuple[tuple[float, float], tuple[float, float]] | None,
    aoc_answer: int,
    output_path: Path,
) -> None:
    """
    Plot the dipolar magnetic field with the AoC rectangle overlaid.
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    LON, LAT = np.meshgrid(lons, lats)

    # Contour plot of B field
    levels = np.linspace(B_grid.min(), B_grid.max(), 20)
    cf = ax.contourf(LON, LAT, B_grid, levels=levels, cmap="viridis")
    plt.colorbar(cf, ax=ax, label="B field magnitude (uT)")

    # Overlay the AoC rectangle
    if rect_corners_geo:
        (lon1, lat1), (lon2, lat2) = rect_corners_geo
        rect_lons = [lon1, lon2, lon2, lon1, lon1]
        rect_lats = [lat1, lat1, lat2, lat2, lat1]
        ax.plot(rect_lons, rect_lats, "r-", linewidth=2, label="AoC Max Rectangle")
        ax.scatter(
            [lon1, lon2],
            [lat1, lat2],
            c="red",
            s=100,
            marker="o",
            edgecolors="white",
            linewidths=2,
            zorder=5,
            label="Red Tiles (Poles)",
        )

    ax.set_xlabel("Longitude (degrees)")
    ax.set_ylabel("Latitude (degrees)")
    ax.set_title(
        f"Geomagnetic Dipole Field with AoC Rectangle\n" f"(AoC Answer: {aoc_answer:,} -> Magnetic Flux Analog)"
    )
    ax.legend(loc="lower left")
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


def plot_s_plane_poles(tau1: float, tau2: float, aoc_width: int, aoc_height: int, output_path: Path) -> None:
    """
    Plot the Laplace s-plane with poles from the geomagnetic response function.

    H(s) = K / [(s + 1/tau_1)(s + 1/tau_2)]
    Poles at s = -1/tau_1 and s = -1/tau_2
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    # Calculate pole locations
    pole1 = -1 / tau1
    pole2 = -1 / tau2

    # Plot poles
    ax.scatter(
        [pole1, pole2], [0, 0], marker="x", s=200, c="red", linewidths=3, label=f"Poles: s = {pole1:.2e}, {pole2:.2e}"
    )

    # Draw axes
    ax.axhline(y=0, color="k", linewidth=0.5)
    ax.axvline(x=0, color="k", linewidth=0.5)

    # Shade stable region (left half-plane)
    xlim_left = min(pole1, pole2) * 1.5
    ax.axvspan(xlim_left, 0, alpha=0.1, color="green", label="Stable Region (Re(s) < 0)")

    # Annotations
    ax.annotate(
        f"tau_1 = {tau1:.1f}s\n(from width={aoc_width:,})",
        xy=(pole1, 0),
        xytext=(pole1, 0.5e-7),
        fontsize=10,
        ha="center",
        arrowprops=dict(arrowstyle="->", color="blue"),
    )
    ax.annotate(
        f"tau_2 = {tau2:.1f}s\n(from height={aoc_height:,})",
        xy=(pole2, 0),
        xytext=(pole2, -0.5e-7),
        fontsize=10,
        ha="center",
        arrowprops=dict(arrowstyle="->", color="blue"),
    )

    ax.set_xlabel("Real(s) [1/s]")
    ax.set_ylabel("Imag(s) [1/s]")
    ax.set_title("Laplace s-Plane: Geomagnetic Response Poles\n" "H(s) = K / [(s + 1/tau_1)(s + 1/tau_2)]")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    # Set reasonable axis limits
    ax.set_xlim(xlim_left, abs(xlim_left) * 0.2)
    ax.set_ylim(-1e-7, 1e-7)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


def plot_temporal_response(tau1: float, tau2: float, aoc_width: int, aoc_height: int, output_path: Path) -> None:
    """
    Plot the temporal impulse response h(t) of the geomagnetic system.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

    # Time array - span several time constants
    t_max = max(tau1, tau2) * 5
    t = np.linspace(0, t_max, 1000)

    # Compute impulse response
    h_t = respuesta_geomagnetica(t, tau1, tau2)

    # Plot impulse response
    ax1.plot(t, h_t, "b-", linewidth=2, label="h(t) - Impulse Response")
    ax1.axhline(y=0, color="k", linewidth=0.5)

    # Mark time constants
    ax1.axvline(x=tau1, color="r", linestyle="--", alpha=0.7, label=f"tau_1 = {tau1:.1f}s")
    ax1.axvline(x=tau2, color="g", linestyle="--", alpha=0.7, label=f"tau_2 = {tau2:.1f}s")

    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("h(t)")
    ax1.set_title(
        f"Geomagnetic Impulse Response\n"
        f"tau_1 = {tau1:.1f}s (width={aoc_width:,}), tau_2 = {tau2:.1f}s (height={aoc_height:,})"
    )
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Step response (integral of impulse response)
    # For H(s) = K/[(s+a)(s+b)], step response is H(s)/s
    # Analytical: y(t) = K*tau1*tau2 * [1 - (tau1*exp(-t/tau1) - tau2*exp(-t/tau2))/(tau1-tau2)]
    if not np.isclose(tau1, tau2, rtol=1e-6):
        y_t = tau1 * tau2 * (1 - (tau1 * np.exp(-t / tau1) - tau2 * np.exp(-t / tau2)) / (tau1 - tau2))
    else:
        y_t = tau1**2 * (1 - (1 + t / tau1) * np.exp(-t / tau1))

    ax2.plot(t, y_t, "b-", linewidth=2, label="y(t) - Step Response")
    ax2.axhline(
        y=tau1 * tau2, color="orange", linestyle=":", alpha=0.7, label=f"Steady State = tau_1 * tau_2 = {tau1*tau2:.1f}"
    )
    ax2.axvline(x=tau1, color="r", linestyle="--", alpha=0.7, label=f"tau_1 = {tau1:.1f}s")
    ax2.axvline(x=tau2, color="g", linestyle="--", alpha=0.7, label=f"tau_2 = {tau2:.1f}s")

    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("y(t)")
    ax2.set_title("Geomagnetic Step Response")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="AoC Day 9 Geomagnetic Physics Visualization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--input", "-i", type=Path, required=True, help="Path to puzzle input file")
    parser.add_argument(
        "--out", "-o", type=Path, default=Path("/home/ubuntu/screenshots"), help="Output directory for visualizations"
    )
    parser.add_argument("--scale", "-s", type=float, default=10.0, help="Scale factor for time constants (default: 10)")

    args = parser.parse_args()

    # Ensure output directory exists
    args.out.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("AoC Day 9 'Movie Theater' - Geomagnetic Physics Visualization")
    print("=" * 70)

    # 1. Parse input and compute AoC answer
    print("\n[1] Parsing puzzle input...")
    points = parse_input(args.input)
    print(f"    Loaded {len(points)} red tile coordinates")

    # Compute bounds
    xs = [p.x for p in points]
    ys = [p.y for p in points]
    bounds = {"min_x": min(xs), "max_x": max(xs), "min_y": min(ys), "max_y": max(ys)}
    print(f"    Grid bounds: x=[{bounds['min_x']}, {bounds['max_x']}], " f"y=[{bounds['min_y']}, {bounds['max_y']}]")

    # 2. Compute maximum rectangle (AoC answer)
    print("\n[2] Computing maximum rectangle area...")
    best_area, best_pair = max_rectangle(points)

    if best_pair is None:
        print("ERROR: Could not find rectangle pair")
        return

    p1, p2 = best_pair
    width = abs(p1.x - p2.x)
    height = abs(p1.y - p2.y)

    print(f"\n    *** AoC ANSWER: {best_area:,} ***")
    print(f"    Width:   {width:,}")
    print(f"    Height:  {height:,}")
    print(f"    Corner 1: ({p1.x}, {p1.y})")
    print(f"    Corner 2: ({p2.x}, {p2.y})")

    # 3. Derive physics parameters from AoC solution
    print("\n[3] Mapping AoC solution to physics parameters...")

    # Time constants derived from rectangle dimensions
    tau1 = width * args.scale  # seconds
    tau2 = height * args.scale  # seconds
    print(f"    tau_1 = width * {args.scale} = {tau1:,.1f} s")
    print(f"    tau_2 = height * {args.scale} = {tau2:,.1f} s")

    # Map corners to geographic coordinates
    lon1, lat1 = map_aoc_to_geo(p1.x, p1.y, bounds)
    lon2, lat2 = map_aoc_to_geo(p2.x, p2.y, bounds)
    print(f"    Corner 1 geo: ({lon1:.2f} deg, {lat1:.2f} deg)")
    print(f"    Corner 2 geo: ({lon2:.2f} deg, {lat2:.2f} deg)")

    # 4. Generate geomagnetic field grid
    print("\n[4] Generating geomagnetic dipole field grid...")
    lons = np.linspace(-180, 180, 361)
    lats = np.linspace(-90, 90, 181)
    LON, LAT = np.meshgrid(lons, lats)
    B_field = campo_dipolar(LON, LAT)
    print(f"    B field range: {B_field.min():.2f} - {B_field.max():.2f} uT")

    # 5. Calculate magnetic flux through rectangle
    print("\n[5] Calculating magnetic flux through AoC rectangle...")
    flux = flujo_magnetico_rectangular(lon1, lat1, lon2, lat2, B_field, lons, lats)
    print(f"    Magnetic flux Phi = {flux:.4e} Wb")
    print(f"    (Analog to AoC area: {best_area:,})")

    # 6. Generate visualizations
    print("\n[6] Generating visualizations...")

    # Plot 1: Dipolar field with AoC rectangle
    plot_dipolar_field(
        B_field,
        lons,
        lats,
        rect_corners_geo=((lon1, lat1), (lon2, lat2)),
        aoc_answer=best_area,
        output_path=args.out / "aoc_day9_geomag_field.png",
    )

    # Plot 2: Laplace s-plane poles
    plot_s_plane_poles(tau1, tau2, width, height, args.out / "aoc_day9_s_plane_poles.png")

    # Plot 3: Temporal response
    plot_temporal_response(tau1, tau2, width, height, args.out / "aoc_day9_geomag_response.png")

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"\nAoC Day 9 Answer: {best_area:,}")
    print("\nPhysics Mapping:")
    print("  - Red tiles -> Magnetic poles")
    print(f"  - Rectangle area ({best_area:,}) -> Magnetic flux ({flux:.4e} Wb)")
    print(f"  - Width ({width:,}) -> tau_1 = {tau1:,.1f} s")
    print(f"  - Height ({height:,}) -> tau_2 = {tau2:,.1f} s")
    print(f"\nVisualizations saved to: {args.out}")
    print("  - aoc_day9_geomag_field.png   : Dipolar field with AoC rectangle")
    print("  - aoc_day9_s_plane_poles.png  : Laplace s-plane poles")
    print("  - aoc_day9_geomag_response.png: Temporal response h(t)")


if __name__ == "__main__":
    main()
