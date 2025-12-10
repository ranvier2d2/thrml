#!/usr/bin/env python3
"""
AoC Day 9 "Movie Theater" - Geomagnetic Dipole Physics Visualization

Educational visualization interpreting the rectangle-finding problem through
the lens of geomagnetic dipole physics and Laplace transforms.

This module provides a physics-inspired interpretation of the problem:
- Red tiles as magnetic poles/charged particles on an equirectangular projection
- Rectangle area as magnetic flux: Phi = integral(B dot dA)
- Width/Height as Laplace time constants tau_1, tau_2

This is an EDUCATIONAL visualization, not a primary solver.
The actual optimization is done by the THRML thermodynamic solver.

Physics Mapping:
| AoC Concept     | Physics Analog                        |
|-----------------|---------------------------------------|
| Red tiles       | Magnetic poles / Charged particles    |
| Rectangle area  | Magnetic flux Phi = integral(B dot dA)|
| Coordinates     | Equirectangular projection            |
| Width/Height    | Laplace time constants tau_1, tau_2   |

Usage:
    python aoc_day9_physics_viz.py --help
    python aoc_day9_physics_viz.py --input puzzle_input.txt --output physics_viz.png
"""

import argparse
from pathlib import Path
from dataclasses import dataclass
from typing import List
import numpy as np

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Warning: matplotlib not available for visualization")


@dataclass
class RedTile:
    """A red tile coordinate (magnetic pole)"""

    x: int
    y: int

    def __hash__(self):
        return hash((self.x, self.y))

    def __eq__(self, other):
        return self.x == other.x and self.y == other.y


@dataclass
class Rectangle:
    """A rectangle defined by two opposite corners"""

    corner1: RedTile
    corner2: RedTile

    @property
    def width(self) -> int:
        return abs(self.corner2.x - self.corner1.x)

    @property
    def height(self) -> int:
        return abs(self.corner2.y - self.corner1.y)

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def tau_1(self) -> float:
        """Laplace time constant for horizontal dimension"""
        return float(self.width)

    @property
    def tau_2(self) -> float:
        """Laplace time constant for vertical dimension"""
        return float(self.height)

    @property
    def magnetic_flux(self) -> float:
        """
        Magnetic flux through the rectangle.
        For a uniform field B, flux Phi = B * A = B * width * height
        We normalize B=1 for simplicity, so flux = area
        """
        return float(self.area)


def parse_coordinates(input_file: Path) -> List[RedTile]:
    """Parse coordinates from input file"""
    tiles = []
    with open(input_file, "r") as f:
        for line in f:
            line = line.strip()
            if line and "," in line:
                parts = line.split(",")
                if len(parts) == 2:
                    try:
                        x, y = int(parts[0]), int(parts[1])
                        tiles.append(RedTile(x, y))
                    except ValueError:
                        continue
    return tiles


def find_optimal_rectangle(tiles: List[RedTile]) -> Rectangle:
    """Find the rectangle with maximum area (brute force for verification)"""
    max_area = 0
    best_rect = None

    for i, t1 in enumerate(tiles):
        for t2 in tiles[i + 1 :]:
            rect = Rectangle(t1, t2)
            if rect.area > max_area:
                max_area = rect.area
                best_rect = rect

    return best_rect


def laplace_step_response(t: np.ndarray, tau: float) -> np.ndarray:
    """
    First-order Laplace step response: y(t) = 1 - exp(-t/tau)

    This represents how a system with time constant tau responds to a step input.
    Larger tau = slower response = wider/taller rectangle dimension.
    """
    return 1 - np.exp(-t / tau)


def laplace_impulse_response(t: np.ndarray, tau: float) -> np.ndarray:
    """
    First-order Laplace impulse response: y(t) = (1/tau) * exp(-t/tau)

    This represents the natural decay of the system.
    """
    return (1 / tau) * np.exp(-t / tau)


def create_flux_field(width: int, height: int, resolution: int = 100) -> np.ndarray:
    """
    Create a 2D flux field visualization.

    The flux through a rectangular loop in a uniform magnetic field
    is proportional to the area of the loop.
    """
    x = np.linspace(0, 1, resolution)
    y = np.linspace(0, 1, resolution)
    X, Y = np.meshgrid(x, y)

    # Uniform field with slight gradient for visual interest
    B = 1.0 + 0.1 * np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)

    return B


def create_physics_visualization(
    tiles: List[RedTile], optimal_rect: Rectangle, output_path: Path, show_laplace: bool = True, explain: bool = False
) -> None:
    """
    Create a comprehensive physics visualization showing:
    1. Red tiles as magnetic poles on an equirectangular grid
    2. The optimal rectangle as a flux-capturing loop
    3. Laplace time constant interpretation
    """
    if not HAS_MATPLOTLIB:
        print("Error: matplotlib required for visualization")
        return

    if explain:
        print("[PHYSICS] Creating geomagnetic dipole visualization...")
        print(f"[PHYSICS] Optimal rectangle: {optimal_rect.width} x {optimal_rect.height}")
        print(f"[PHYSICS] Magnetic flux (area): {optimal_rect.magnetic_flux:,.0f}")
        print(f"[PHYSICS] Time constants: tau_1={optimal_rect.tau_1:.0f}, tau_2={optimal_rect.tau_2:.0f}")

    # Get bounds
    xs = [t.x for t in tiles]
    ys = [t.y for t in tiles]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    # Create figure with subplots
    if show_laplace:
        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(2, 2, height_ratios=[2, 1], width_ratios=[2, 1])
        ax_main = fig.add_subplot(gs[0, 0])
        ax_laplace_h = fig.add_subplot(gs[1, 0])
        ax_laplace_v = fig.add_subplot(gs[0, 1])
        ax_info = fig.add_subplot(gs[1, 1])
    else:
        fig, ax_main = plt.subplots(figsize=(12, 10))

    # Main plot: Equirectangular projection with magnetic poles
    ax_main.set_facecolor("#0a0a1a")  # Dark space-like background

    # Draw graticule (grid lines like a map projection)
    for lon in np.linspace(min_x, max_x, 10):
        ax_main.axvline(lon, color="#1a1a3a", linewidth=0.5, alpha=0.5)
    for lat in np.linspace(min_y, max_y, 10):
        ax_main.axhline(lat, color="#1a1a3a", linewidth=0.5, alpha=0.5)

    # Draw red tiles as glowing magnetic poles
    tile_xs = [t.x for t in tiles]
    tile_ys = [t.y for t in tiles]

    # Glow effect (larger, transparent circles behind)
    ax_main.scatter(tile_xs, tile_ys, c="red", s=100, alpha=0.3, edgecolors="none")
    ax_main.scatter(tile_xs, tile_ys, c="red", s=50, alpha=0.5, edgecolors="none")
    ax_main.scatter(tile_xs, tile_ys, c="#ff4444", s=20, alpha=1.0, edgecolors="white", linewidths=0.5)

    # Draw optimal rectangle with flux visualization
    rect_x = min(optimal_rect.corner1.x, optimal_rect.corner2.x)
    rect_y = min(optimal_rect.corner1.y, optimal_rect.corner2.y)

    # Draw rectangle outline with glow
    rect_patch = mpatches.Rectangle(
        (rect_x, rect_y),
        optimal_rect.width,
        optimal_rect.height,
        linewidth=3,
        edgecolor="#00ffff",
        facecolor="#0066ff",
        alpha=0.2,
    )
    ax_main.add_patch(rect_patch)

    # Draw field lines inside rectangle
    n_lines = 15
    for i in range(n_lines):
        line_x = rect_x + (i + 0.5) * optimal_rect.width / n_lines
        ax_main.plot([line_x, line_x], [rect_y, rect_y + optimal_rect.height], color="#00ffff", alpha=0.3, linewidth=1)

    # Mark corners
    ax_main.scatter(
        [optimal_rect.corner1.x, optimal_rect.corner2.x],
        [optimal_rect.corner1.y, optimal_rect.corner2.y],
        c="#00ff00",
        s=150,
        marker="*",
        zorder=10,
        edgecolors="white",
        linewidths=1,
    )

    ax_main.set_xlabel("Longitude (x) - Equirectangular Projection", fontsize=12, color="white")
    ax_main.set_ylabel("Latitude (y) - Equirectangular Projection", fontsize=12, color="white")
    ax_main.set_title(
        "Geomagnetic Dipole Field: Red Tiles as Magnetic Poles\n"
        f"Optimal Flux Loop: {optimal_rect.magnetic_flux:,.0f} (Area)",
        fontsize=14,
        color="white",
        pad=20,
    )
    ax_main.tick_params(colors="white")
    for spine in ax_main.spines.values():
        spine.set_color("#333366")

    if show_laplace:
        # Horizontal Laplace response (tau_1 = width)
        t = np.linspace(0, 5 * optimal_rect.tau_1, 500)
        y_step = laplace_step_response(t, optimal_rect.tau_1)
        y_impulse = laplace_impulse_response(t, optimal_rect.tau_1) * optimal_rect.tau_1

        ax_laplace_h.set_facecolor("#0a0a1a")
        ax_laplace_h.plot(t, y_step, "c-", linewidth=2, label=f"Step Response (tau_1={optimal_rect.tau_1:.0f})")
        ax_laplace_h.plot(t, y_impulse, "m--", linewidth=2, label="Impulse Response (scaled)")
        ax_laplace_h.axhline(0.632, color="yellow", linestyle=":", alpha=0.5, label="63.2% (1-1/e)")
        ax_laplace_h.axvline(optimal_rect.tau_1, color="yellow", linestyle=":", alpha=0.5)
        ax_laplace_h.set_xlabel("Time", fontsize=10, color="white")
        ax_laplace_h.set_ylabel("Response", fontsize=10, color="white")
        ax_laplace_h.set_title(f"Horizontal Mode: tau_1 = Width = {optimal_rect.width:,}", fontsize=11, color="white")
        ax_laplace_h.legend(loc="right", fontsize=8)
        ax_laplace_h.tick_params(colors="white")
        ax_laplace_h.set_xlim(0, 5 * optimal_rect.tau_1)
        for spine in ax_laplace_h.spines.values():
            spine.set_color("#333366")

        # Vertical Laplace response (tau_2 = height)
        t = np.linspace(0, 5 * optimal_rect.tau_2, 500)
        y_step = laplace_step_response(t, optimal_rect.tau_2)
        y_impulse = laplace_impulse_response(t, optimal_rect.tau_2) * optimal_rect.tau_2

        ax_laplace_v.set_facecolor("#0a0a1a")
        ax_laplace_v.plot(y_step, t, "c-", linewidth=2, label=f"Step Response (tau_2={optimal_rect.tau_2:.0f})")
        ax_laplace_v.plot(y_impulse, t, "m--", linewidth=2, label="Impulse Response (scaled)")
        ax_laplace_v.axvline(0.632, color="yellow", linestyle=":", alpha=0.5)
        ax_laplace_v.axhline(optimal_rect.tau_2, color="yellow", linestyle=":", alpha=0.5)
        ax_laplace_v.set_ylabel("Time", fontsize=10, color="white")
        ax_laplace_v.set_xlabel("Response", fontsize=10, color="white")
        ax_laplace_v.set_title(f"Vertical Mode: tau_2 = Height = {optimal_rect.height:,}", fontsize=11, color="white")
        ax_laplace_v.legend(loc="upper right", fontsize=8)
        ax_laplace_v.tick_params(colors="white")
        ax_laplace_v.set_ylim(0, 5 * optimal_rect.tau_2)
        for spine in ax_laplace_v.spines.values():
            spine.set_color("#333366")

        # Info panel
        ax_info.set_facecolor("#0a0a1a")
        ax_info.axis("off")

        info_text = f"""
PHYSICS INTERPRETATION

Magnetic Flux Analogy:
  Phi = integral(B dot dA)
  For uniform B: Phi = B * Area
  
Optimal Rectangle:
  Width (tau_1):  {optimal_rect.width:,}
  Height (tau_2): {optimal_rect.height:,}
  Area (Flux):    {optimal_rect.area:,}
  
Laplace Transform View:
  H(s) = 1 / (1 + s*tau)
  
  Horizontal mode: tau_1 = {optimal_rect.tau_1:.0f}
  Vertical mode:   tau_2 = {optimal_rect.tau_2:.0f}
  
  Product tau_1 * tau_2 = {optimal_rect.tau_1 * optimal_rect.tau_2:,.0f}
  (Maximizing this = maximizing area)

Corner Coordinates:
  ({optimal_rect.corner1.x}, {optimal_rect.corner1.y})
  ({optimal_rect.corner2.x}, {optimal_rect.corner2.y})
"""
        ax_info.text(
            0.05,
            0.95,
            info_text,
            transform=ax_info.transAxes,
            fontsize=9,
            color="white",
            family="monospace",
            verticalalignment="top",
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, facecolor="#0a0a1a", edgecolor="none")
    plt.close()

    if explain:
        print(f"[PHYSICS] Visualization saved to {output_path}")


def create_field_lines_animation_frames(
    tiles: List[RedTile], optimal_rect: Rectangle, output_dir: Path, n_frames: int = 10, explain: bool = False
) -> List[Path]:
    """
    Create frames showing magnetic field lines converging on the optimal rectangle.
    This is for educational purposes to show how the flux maximization works.
    """
    if not HAS_MATPLOTLIB:
        print("Error: matplotlib required for visualization")
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    frame_paths = []

    if explain:
        print(f"[PHYSICS] Creating {n_frames} animation frames...")

    for frame in range(n_frames):
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.set_facecolor("#0a0a1a")

        # Get bounds
        xs = [t.x for t in tiles]
        ys = [t.y for t in tiles]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)

        # Draw tiles
        ax.scatter(xs, ys, c="red", s=30, alpha=0.7, edgecolors="white", linewidths=0.5)

        # Animate field lines converging
        progress = frame / (n_frames - 1)
        rect_x = min(optimal_rect.corner1.x, optimal_rect.corner2.x)
        rect_y = min(optimal_rect.corner1.y, optimal_rect.corner2.y)

        # Draw expanding/contracting field lines
        n_lines = 20
        for i in range(n_lines):
            angle = 2 * np.pi * i / n_lines
            # Lines start from edges and converge to rectangle
            start_x = (min_x + max_x) / 2 + (max_x - min_x) * 0.6 * np.cos(angle)
            start_y = (min_y + max_y) / 2 + (max_y - min_y) * 0.6 * np.sin(angle)

            end_x = rect_x + optimal_rect.width / 2 + optimal_rect.width * 0.5 * np.cos(angle)
            end_y = rect_y + optimal_rect.height / 2 + optimal_rect.height * 0.5 * np.sin(angle)

            # Interpolate based on progress
            curr_x = start_x + progress * (end_x - start_x)
            curr_y = start_y + progress * (end_y - start_y)

            ax.plot([start_x, curr_x], [start_y, curr_y], color="#00ffff", alpha=0.3 + 0.4 * progress, linewidth=1)

        # Draw rectangle with increasing opacity
        rect_patch = mpatches.Rectangle(
            (rect_x, rect_y),
            optimal_rect.width,
            optimal_rect.height,
            linewidth=2,
            edgecolor="#00ffff",
            facecolor="#0066ff",
            alpha=0.1 + 0.3 * progress,
        )
        ax.add_patch(rect_patch)

        ax.set_xlim(min_x - 5000, max_x + 5000)
        ax.set_ylim(min_y - 5000, max_y + 5000)
        ax.set_title(f"Magnetic Flux Convergence (Frame {frame + 1}/{n_frames})", fontsize=12, color="white")
        ax.tick_params(colors="white")

        frame_path = output_dir / f"frame_{frame:03d}.png"
        plt.savefig(frame_path, dpi=100, facecolor="#0a0a1a")
        plt.close()
        frame_paths.append(frame_path)

    if explain:
        print(f"[PHYSICS] Animation frames saved to {output_dir}")

    return frame_paths


def main():
    parser = argparse.ArgumentParser(
        description="""
Geomagnetic Dipole Physics Visualization for AoC Day 9

This module provides an EDUCATIONAL visualization interpreting the
rectangle-finding problem through geomagnetic dipole physics.

PHYSICS MAPPING:
  Red tiles     -> Magnetic poles / Charged particles
  Rectangle     -> Flux-capturing loop
  Area          -> Magnetic flux Phi = integral(B dot dA)
  Width/Height  -> Laplace time constants tau_1, tau_2

The optimal rectangle maximizes the magnetic flux through the loop,
which in a uniform field is simply proportional to the area.

The Laplace transform interpretation views each dimension as a
first-order system with time constant tau. Maximizing tau_1 * tau_2
is equivalent to maximizing the area.

EXAMPLES:
  # Basic visualization
  python aoc_day9_physics_viz.py --input puzzle_input.txt

  # With verbose output
  python aoc_day9_physics_viz.py --input puzzle_input.txt --explain

  # Custom output path
  python aoc_day9_physics_viz.py --input puzzle_input.txt --output my_viz.png
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--input", "-i", type=Path, required=True, help="Input file with coordinates")
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Output path for visualization (default: physics_visualization.png)",
    )
    parser.add_argument("--no-laplace", action="store_true", help="Skip Laplace transform visualization")
    parser.add_argument("--animation", action="store_true", help="Generate animation frames")
    parser.add_argument("--animation-frames", type=int, default=10, help="Number of animation frames (default: 10)")
    parser.add_argument("--explain", action="store_true", help="Print detailed explanations")

    args = parser.parse_args()

    # Set default output path
    if args.output is None:
        args.output = args.input.parent / "physics_visualization.png"

    # Parse input
    tiles = parse_coordinates(args.input)
    if args.explain:
        print(f"[DATA] Loaded {len(tiles)} red tiles (magnetic poles)")

    # Find optimal rectangle
    optimal_rect = find_optimal_rectangle(tiles)
    if args.explain:
        print("[DATA] Optimal rectangle found:")
        print(f"       Area (Flux): {optimal_rect.area:,}")
        print(f"       Width (tau_1): {optimal_rect.width:,}")
        print(f"       Height (tau_2): {optimal_rect.height:,}")

    # Create visualization
    create_physics_visualization(
        tiles, optimal_rect, args.output, show_laplace=not args.no_laplace, explain=args.explain
    )

    # Create animation if requested
    if args.animation:
        anim_dir = args.output.parent / "animation_frames"
        create_field_lines_animation_frames(
            tiles, optimal_rect, anim_dir, n_frames=args.animation_frames, explain=args.explain
        )

    print("\nPhysics visualization complete!")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
