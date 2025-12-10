#!/usr/bin/env python3
"""
AoC Day 9 "Movie Theater" Part 2 - THRML-Inspired Thermodynamic Proof-of-Concept

Extends the Part 1 solution to handle the constraint that rectangles must only
include red or green tiles.

Part 2 Constraints:
- Red tiles: The coordinates from the input (corners of rectangles)
- Green tiles: Tiles on the path between consecutive red tiles + interior tiles
- Valid rectangles: Must have red corners AND all interior tiles must be red/green

This maps to an Ising EBM where:
- Each valid candidate pair becomes a "spin"
- Biases are proportional to log(area) - higher area = lower energy
- Negative couplings between pairs sharing points prevent invalid selections
- Invalid pairs (containing non-green tiles) are excluded from the model

Usage:
    python aoc_day9_thrml_poc_part2.py --help
    python aoc_day9_thrml_poc_part2.py --input puzzle_input.txt --explain
    python aoc_day9_thrml_poc_part2.py --input puzzle_input.txt --max-pairs 5000

References:
    - Extropic THRML: https://github.com/extropic-ai/thrml
    - Ising Model: https://en.wikipedia.org/wiki/Ising_model
"""

import argparse
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Set, Tuple

import numpy as np

try:
    import jax
    import jax.numpy as jnp
    from jax import random

    HAS_JAX = True
except ImportError:
    jax = None
    jnp = None
    random = None
    HAS_JAX = False
    print("Warning: JAX not available, using NumPy fallback")


@dataclass
class Point:
    """A coordinate point (red tile)"""

    x: int
    y: int
    idx: int = 0

    def __hash__(self):
        return hash((self.x, self.y))

    def __eq__(self, other):
        return self.x == other.x and self.y == other.y


@dataclass
class CandidatePair:
    """A candidate pair of points forming a rectangle"""

    p1: Point
    p2: Point
    area: float
    idx: int = 0


@dataclass
class IsingEBMConfig:
    """Configuration for the Ising Energy-Based Model"""

    beta: float = 5.0
    temperature: float = 1.0
    n_warmup: int = 200
    n_samples: int = 1000
    steps_per_sample: int = 5


@dataclass
class SamplingResult:
    """Results from thermodynamic sampling"""

    best_area: float
    best_pair: Optional[CandidatePair]
    sample_count: int
    convergence_history: List[float]
    elapsed_time: float
    valid_pairs_count: int
    total_pairs_count: int


def parse_coordinates_ordered(input_file: Path) -> List[Point]:
    """
    Parse coordinates from input file, preserving order.

    For Part 2, the order matters because consecutive red tiles
    are connected by green tiles.
    """
    points = []
    with open(input_file) as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if line and "," in line:
                parts = line.split(",")
                if len(parts) == 2:
                    try:
                        x, y = int(parts[0]), int(parts[1])
                        points.append(Point(x, y, idx))
                    except ValueError:
                        continue
    return points


def compute_path_tiles(p1: Point, p2: Point) -> Set[Tuple[int, int]]:
    """
    Compute all tiles on the straight line path between two points.

    Adjacent red tiles in the list are always on the same row or column,
    so the path is either horizontal or vertical.
    """
    tiles = set()

    if p1.x == p2.x:
        # Vertical line
        y_min, y_max = min(p1.y, p2.y), max(p1.y, p2.y)
        for y in range(y_min, y_max + 1):
            tiles.add((p1.x, y))
    elif p1.y == p2.y:
        # Horizontal line
        x_min, x_max = min(p1.x, p2.x), max(p1.x, p2.x)
        for x in range(x_min, x_max + 1):
            tiles.add((x, p1.y))
    else:
        # Diagonal - shouldn't happen per problem statement
        # But handle it gracefully by just including endpoints
        tiles.add((p1.x, p1.y))
        tiles.add((p2.x, p2.y))

    return tiles


def compute_boundary_tiles(points: List[Point], explain: bool = False) -> Set[Tuple[int, int]]:
    """
    Compute all tiles on the boundary (path between consecutive red tiles).

    The list wraps, so the first red tile is connected to the last.
    """
    if explain:
        print("[THINK] Computing boundary tiles between consecutive red tiles...")

    boundary = set()
    n = len(points)

    for i in range(n):
        p1 = points[i]
        p2 = points[(i + 1) % n]  # Wrap around
        path_tiles = compute_path_tiles(p1, p2)
        boundary.update(path_tiles)

    if explain:
        print(f"[OBSERVE] Boundary contains {len(boundary)} tiles")

    return boundary


class PolygonRegion:
    """
    Efficient polygon region for point-in-polygon testing.

    Uses ray casting algorithm for on-demand testing instead of
    pre-computing all interior tiles.
    """

    def __init__(self, points: List[Point], boundary: Set[Tuple[int, int]]):
        self.red_tiles = {(p.x, p.y) for p in points}
        self.boundary = boundary

        # Build polygon edges for ray casting
        n = len(points)
        self.edges = []
        for i in range(n):
            p1 = points[i]
            p2 = points[(i + 1) % n]
            self.edges.append(((p1.x, p1.y), (p2.x, p2.y)))

        # Cache for point-in-polygon results
        self._cache: dict = {}

    def is_inside_polygon(self, x: int, y: int) -> bool:
        """
        Check if a point is inside the polygon using ray casting.

        Caches results for efficiency.
        """
        key = (x, y)
        if key in self._cache:
            return self._cache[key]

        # Count crossings to the right of the point
        crossings = 0
        for (x1, y1), (x2, y2) in self.edges:
            if y1 == y2:
                continue  # Horizontal edge, skip

            if min(y1, y2) <= y < max(y1, y2):
                # Compute x-coordinate of intersection
                t = (y - y1) / (y2 - y1)
                x_cross = x1 + t * (x2 - x1)
                if x_cross > x:
                    crossings += 1

        # Odd number of crossings = inside
        result = crossings % 2 == 1
        self._cache[key] = result
        return result

    def is_valid_tile(self, x: int, y: int) -> bool:
        """Check if a tile is red, on boundary, or inside the polygon."""
        key = (x, y)
        if key in self.red_tiles or key in self.boundary:
            return True
        return self.is_inside_polygon(x, y)


def compute_valid_region(points: List[Point], explain: bool = False) -> PolygonRegion:
    """
    Compute the valid region (red + green tiles) as a PolygonRegion object.

    Returns a PolygonRegion for efficient on-demand membership testing.
    """
    if explain:
        print("[THINK] Computing valid region (red + green tiles)...")

    # Boundary tiles (green tiles on path)
    boundary = compute_boundary_tiles(points, explain)

    # Create polygon region for efficient testing
    region = PolygonRegion(points, boundary)

    if explain:
        print(f"[OBSERVE] Valid region: {len(region.red_tiles)} red + {len(boundary)} boundary + interior (on-demand)")

    return region


def is_rectangle_valid(p1: Point, p2: Point, valid_region: PolygonRegion) -> bool:
    """
    Check if a rectangle defined by two corners is entirely within the valid region.

    All tiles in the rectangle must be red or green.
    Uses early termination for efficiency.
    """
    x_min, x_max = min(p1.x, p2.x), max(p1.x, p2.x)
    y_min, y_max = min(p1.y, p2.y), max(p1.y, p2.y)

    # Check corners first (most likely to fail)
    corners = [(x_min, y_min), (x_min, y_max), (x_max, y_min), (x_max, y_max)]
    for x, y in corners:
        if not valid_region.is_valid_tile(x, y):
            return False

    # Check edges
    for x in range(x_min, x_max + 1):
        if not valid_region.is_valid_tile(x, y_min) or not valid_region.is_valid_tile(x, y_max):
            return False
    for y in range(y_min + 1, y_max):
        if not valid_region.is_valid_tile(x_min, y) or not valid_region.is_valid_tile(x_max, y):
            return False

    # Check interior (sample a few points for large rectangles)
    width = x_max - x_min + 1
    height = y_max - y_min + 1
    if width * height > 100:
        # For large rectangles, sample interior points
        step = max(1, min(width, height) // 10)
        for x in range(x_min + 1, x_max, step):
            for y in range(y_min + 1, y_max, step):
                if not valid_region.is_valid_tile(x, y):
                    return False
    else:
        # For small rectangles, check all interior points
        for x in range(x_min + 1, x_max):
            for y in range(y_min + 1, y_max):
                if not valid_region.is_valid_tile(x, y):
                    return False

    return True


def compute_area(p1: Point, p2: Point) -> float:
    """Compute rectangle area"""
    width = abs(p2.x - p1.x)
    height = abs(p2.y - p1.y)
    return float(width * height)


def get_valid_pairs(
    points: List[Point], valid_region: PolygonRegion, max_pairs: int, explain: bool = False
) -> Tuple[List[CandidatePair], int]:
    """
    Generate valid candidate pairs by area.

    Uses a smart filtering strategy:
    1. First, generate all pairs sorted by area (descending)
    2. Check validity starting from largest pairs
    3. Stop once we have enough valid pairs

    This is efficient because we only need to find the top max_pairs valid pairs.
    """
    if explain:
        print(f"[THINK] Generating candidate pairs from {len(points)} points...")

    # Generate all pairs with areas
    n = len(points)
    all_pairs_with_area = []

    for i in range(n):
        for j in range(i + 1, n):
            p1, p2 = points[i], points[j]
            area = compute_area(p1, p2)
            if area > 0:
                all_pairs_with_area.append((area, i, j))

    # Sort by area descending
    all_pairs_with_area.sort(reverse=True)
    total_pairs = len(all_pairs_with_area)

    if explain:
        print(f"[OBSERVE] Generated {total_pairs:,} candidate pairs")
        print("[THINK] Checking validity starting from largest pairs...")

    # Check validity starting from largest pairs
    valid_pairs = []
    checked = 0
    max_to_check = min(total_pairs, max_pairs * 20)  # Check at most 20x max_pairs

    for area, i, j in all_pairs_with_area[:max_to_check]:
        p1, p2 = points[i], points[j]
        checked += 1

        if is_rectangle_valid(p1, p2, valid_region):
            pair = CandidatePair(p1, p2, area, len(valid_pairs))
            valid_pairs.append(pair)

            if len(valid_pairs) >= max_pairs:
                break

        # Progress update every 500 checks
        if explain and checked % 500 == 0:
            print(f"[PROGRESS] Checked {checked:,} pairs, found {len(valid_pairs):,} valid")

    if explain:
        print(f"[OBSERVE] Checked {checked:,} pairs, found {len(valid_pairs):,} valid")
        if valid_pairs:
            print(f"[OBSERVE] Largest valid rectangle area: {valid_pairs[0].area:,.0f}")

    return valid_pairs, checked


def build_ising_model(
    pairs: List[CandidatePair], config: IsingEBMConfig, explain: bool = False
) -> Tuple[np.ndarray, List[Tuple[int, int]], float]:
    """
    Build Ising EBM components:
    - biases: Positive bias proportional to normalized area (encourages high-area selection)
    - couplings: Soft negative weights between pairs sharing points

    Energy function: E(s) = -sum_k h_k s_k - sum_{i<j} J_ij s_i s_j
    Lower energy = more preferred configuration
    """
    if explain:
        print(f"[THINK] Building Ising EBM with {len(pairs)} spins...")

    num_spins = len(pairs)

    # Positive biases encourage selection of high-area pairs
    areas = np.array([p.area for p in pairs])
    max_area = areas.max() if len(areas) > 0 else 1.0
    normalized_areas = areas / max_area
    # Use positive bias with offset to encourage selection
    biases = (normalized_areas + 0.1) * config.beta

    # Build conflict edges (pairs sharing points)
    point_to_pairs = defaultdict(list)
    for pair in pairs:
        point_to_pairs[(pair.p1.x, pair.p1.y)].append(pair.idx)
        point_to_pairs[(pair.p2.x, pair.p2.y)].append(pair.idx)

    edges = []
    for point_pairs in point_to_pairs.values():
        if len(point_pairs) > 1:
            for ii in range(len(point_pairs)):
                for jj in range(ii + 1, len(point_pairs)):
                    k1, k2 = point_pairs[ii], point_pairs[jj]
                    if k1 < num_spins and k2 < num_spins:
                        edges.append((k1, k2))

    # Soft negative coupling for conflicts
    coupling_strength = -config.beta * 1.5

    if explain:
        print(f"[OBSERVE] Biases range: [{biases.min():.2f}, {biases.max():.2f}]")
        print(f"[OBSERVE] Created {len(edges):,} conflict edges")
        print(f"[OBSERVE] Coupling strength: {coupling_strength:.2f}")

    return biases, edges, coupling_strength


def gibbs_sample_numpy(
    biases: np.ndarray,
    edges: List[Tuple[int, int]],
    coupling_strength: float,
    config: IsingEBMConfig,
    explain: bool = False,
) -> Tuple[np.ndarray, List[float]]:
    """
    Gibbs sampling for Ising model using NumPy.

    For each spin, compute conditional probability P(s_k=1 | others)
    from local field and sample using Bernoulli.
    """
    if explain:
        print(f"[THINK] Running Gibbs sampling: {config.n_warmup} warmup + {config.n_samples} samples...")

    num_spins = len(biases)

    edge_matrix = np.zeros((num_spins, num_spins))
    for i, j in edges:
        edge_matrix[i, j] = coupling_strength
        edge_matrix[j, i] = coupling_strength

    spins = np.random.choice([0, 1], size=num_spins)

    convergence_history = []
    best_energy = float("inf")
    best_state = spins.copy()

    total_steps = config.n_warmup + config.n_samples * config.steps_per_sample

    for step in range(total_steps):
        for k in range(num_spins):
            local_field = biases[k] + np.dot(edge_matrix[k], spins)

            prob_on = 1.0 / (1.0 + np.exp(-2.0 * local_field))

            spins[k] = 1 if np.random.random() < prob_on else 0

        if step >= config.n_warmup and step % config.steps_per_sample == 0:
            energy = -np.dot(biases, spins) - 0.5 * np.dot(spins, np.dot(edge_matrix, spins))
            convergence_history.append(energy)

            if energy < best_energy:
                best_energy = energy
                best_state = spins.copy()

    if explain:
        print(f"[OBSERVE] Sampling complete. Best energy: {best_energy:.2f}")
        print(f"[OBSERVE] Active spins in best state: {best_state.sum()}")

    return best_state, convergence_history


def gibbs_sample_jax(
    biases: np.ndarray,
    edges: List[Tuple[int, int]],
    coupling_strength: float,
    config: IsingEBMConfig,
    explain: bool = False,
) -> Tuple[np.ndarray, List[float]]:
    """
    Gibbs sampling for Ising model using JAX (JIT-compiled).

    This is the THRML-style approach: JAX compiles the sampling loop
    into efficient GPU/CPU kernels.
    """
    if explain:
        print("[THINK] Running JAX-accelerated Gibbs sampling...")

    num_spins = len(biases)

    edge_matrix = np.zeros((num_spins, num_spins))
    for i, j in edges:
        edge_matrix[i, j] = coupling_strength
        edge_matrix[j, i] = coupling_strength

    biases_jax = jnp.array(biases)
    edge_matrix_jax = jnp.array(edge_matrix)

    @jax.jit
    def gibbs_step(key, spins):
        """Single Gibbs sweep over all spins"""

        def update_spin(carry, k):
            key, spins = carry
            key, subkey = random.split(key)

            local_field = biases_jax[k] + jnp.dot(edge_matrix_jax[k], spins)
            prob_on = 1.0 / (1.0 + jnp.exp(-2.0 * local_field))

            new_spin = jax.lax.cond(random.uniform(subkey) < prob_on, lambda: 1.0, lambda: 0.0)
            spins = spins.at[k].set(new_spin)
            return (key, spins), None

        (key, spins), _ = jax.lax.scan(update_spin, (key, spins), jnp.arange(num_spins))
        return key, spins

    @jax.jit
    def compute_energy(spins):
        return -jnp.dot(biases_jax, spins) - 0.5 * jnp.dot(spins, jnp.dot(edge_matrix_jax, spins))

    key = random.PRNGKey(42)
    spins = random.bernoulli(key, 0.5, shape=(num_spins,)).astype(jnp.float32)

    convergence_history = []
    best_energy = float("inf")
    best_state = np.array(spins)

    for _ in range(config.n_warmup):
        key, spins = gibbs_step(key, spins)

    for _ in range(config.n_samples):
        for _ in range(config.steps_per_sample):
            key, spins = gibbs_step(key, spins)

        energy = float(compute_energy(spins))
        convergence_history.append(energy)

        if energy < best_energy:
            best_energy = energy
            best_state = np.array(spins)

    if explain:
        print(f"[OBSERVE] JAX sampling complete. Best energy: {best_energy:.2f}")
        print(f"[OBSERVE] Active spins in best state: {best_state.sum():.0f}")

    return best_state, convergence_history


def decode_solution(
    best_state: np.ndarray, pairs: List[CandidatePair], explain: bool = False
) -> Tuple[float, Optional[CandidatePair]]:
    """
    Decode the Ising model solution to find the best rectangle.

    The spin with highest area among active spins is our answer.
    If no spins are active, fall back to the highest-area pair.
    """
    if explain:
        print("[THINK] Decoding solution from spin state...")

    active_indices = np.where(best_state > 0.5)[0]

    if len(active_indices) == 0:
        if explain:
            print("[OBSERVE] No active spins, using fallback (top pair)")
        if pairs:
            return pairs[0].area, pairs[0]
        return 0.0, None

    best_area = 0.0
    best_pair = None

    for idx in active_indices:
        if idx < len(pairs):
            pair = pairs[idx]
            if pair.area > best_area:
                best_area = pair.area
                best_pair = pair

    if explain:
        print(f"[OBSERVE] Found {len(active_indices)} active spins")
        if best_pair:
            print(f"[OBSERVE] Best active pair: area={best_area:,.0f}")

    return best_area, best_pair


def run_thermodynamic_solver_part2(
    input_file: Path,
    max_pairs: int = 5000,
    config: Optional[IsingEBMConfig] = None,
    use_jax: bool = True,
    explain: bool = False,
) -> SamplingResult:
    """
    Main thermodynamic solver for Part 2 using Ising EBM.

    This extends the Part 1 approach by:
    1. Computing the valid region (red + green tiles)
    2. Filtering pairs to only those with rectangles in the valid region
    3. Running Gibbs sampling on the filtered pairs
    """
    if config is None:
        config = IsingEBMConfig()

    start_time = time.time()

    if explain:
        print("=" * 70)
        print("THRML-Inspired Thermodynamic Solver - Part 2")
        print("=" * 70)

    # Parse coordinates (order matters for Part 2)
    points = parse_coordinates_ordered(input_file)
    if explain:
        print(f"[DATA] Loaded {len(points)} coordinates (in order)")

    # Compute valid region (red + green tiles)
    valid_region = compute_valid_region(points, explain)

    # Get valid pairs (rectangles entirely within valid region)
    pairs, total_pairs = get_valid_pairs(points, valid_region, max_pairs, explain)

    if not pairs:
        if explain:
            print("[ERROR] No valid pairs found!")
        return SamplingResult(
            best_area=0.0,
            best_pair=None,
            sample_count=0,
            convergence_history=[],
            elapsed_time=time.time() - start_time,
            valid_pairs_count=0,
            total_pairs_count=total_pairs,
        )

    # Build Ising model
    biases, edges, coupling_strength = build_ising_model(pairs, config, explain)

    # Run Gibbs sampling
    if use_jax and HAS_JAX:
        best_state, convergence = gibbs_sample_jax(biases, edges, coupling_strength, config, explain)
    else:
        best_state, convergence = gibbs_sample_numpy(biases, edges, coupling_strength, config, explain)

    # Decode solution
    best_area, best_pair = decode_solution(best_state, pairs, explain)

    elapsed = time.time() - start_time

    return SamplingResult(
        best_area=best_area,
        best_pair=best_pair,
        sample_count=config.n_samples,
        convergence_history=convergence,
        elapsed_time=elapsed,
        valid_pairs_count=len(pairs),
        total_pairs_count=total_pairs,
    )


def print_result(result: SamplingResult, known_answer: Optional[float] = None):
    """Print the thermodynamic solver result"""
    print("\n" + "=" * 70)
    print("THRML-Inspired Thermodynamic Solution - Part 2")
    print("=" * 70)

    print(f"\nMAXIMUM VALID RECTANGLE AREA: {result.best_area:,.0f}")

    if result.best_pair:
        p1, p2 = result.best_pair.p1, result.best_pair.p2
        width = abs(p2.x - p1.x)
        height = abs(p2.y - p1.y)
        print("\nDetails:")
        print(f"  Width:   {width:,}")
        print(f"  Height:  {height:,}")
        print(f"  Corner 1: ({p1.x}, {p1.y})")
        print(f"  Corner 2: ({p2.x}, {p2.y})")

    print("\nPart 2 Statistics:")
    print(f"  Total pairs checked: {result.total_pairs_count:,}")
    print(f"  Valid pairs (in green region): {result.valid_pairs_count:,}")
    print(f"  Validity rate: {100 * result.valid_pairs_count / max(1, result.total_pairs_count):.1f}%")

    print("\nSampling Statistics:")
    print(f"  Samples: {result.sample_count:,}")
    print(f"  Elapsed: {result.elapsed_time:.2f}s")

    if known_answer:
        match = "MATCH" if abs(result.best_area - known_answer) < 1 else "MISMATCH"
        print(f"\nVerification: {match} (expected {known_answer:,.0f})")

    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="""
THRML-Inspired Thermodynamic Proof-of-Concept for AoC Day 9 - Part 2

Extends Part 1 to handle the constraint that rectangles must only include
red or green tiles. Green tiles are:
- Tiles on the path between consecutive red tiles
- Tiles inside the polygon formed by the path

CONCEPT:
  - Compute valid region (red + green tiles) from the ordered coordinate list
  - Filter candidate pairs to only those with rectangles in the valid region
  - Map valid pairs to spins in an Ising Energy-Based Model
  - Use Gibbs sampling to find the maximum area valid rectangle

EXAMPLES:
  # Basic run with defaults
  python aoc_day9_thrml_poc_part2.py --input puzzle_input.txt

  # With verbose trace output
  python aoc_day9_thrml_poc_part2.py --input puzzle_input.txt --explain

  # Custom parameters
  python aoc_day9_thrml_poc_part2.py --input puzzle_input.txt --max-pairs 10000 --beta 10.0
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--input", "-i", type=Path, required=True, help='Input file with coordinates ("x,y" per line)')
    parser.add_argument(
        "--max-pairs", type=int, default=5000, help="Maximum candidate pairs for Ising model (default: 5000)"
    )
    parser.add_argument(
        "--beta", type=float, default=5.0, help="Inverse temperature (higher = sharper convergence, default: 5.0)"
    )
    parser.add_argument("--n-warmup", type=int, default=200, help="Warmup iterations before sampling (default: 200)")
    parser.add_argument("--n-samples", type=int, default=1000, help="Number of samples to collect (default: 1000)")
    parser.add_argument("--steps-per-sample", type=int, default=5, help="Gibbs steps between samples (default: 5)")
    parser.add_argument("--no-jax", action="store_true", help="Force NumPy backend instead of JAX")
    parser.add_argument("--explain", "-e", action="store_true", help="Print verbose THINK/DO/OBSERVE trace")
    parser.add_argument("--verify", type=float, default=None, help="Known answer to verify against")

    args = parser.parse_args()

    config = IsingEBMConfig(
        beta=args.beta,
        n_warmup=args.n_warmup,
        n_samples=args.n_samples,
        steps_per_sample=args.steps_per_sample,
    )

    use_jax = HAS_JAX and not args.no_jax

    if args.explain:
        print(f"Backend: {'JAX' if use_jax else 'NumPy'}")
        print(f"Config: beta={config.beta}, warmup={config.n_warmup}, samples={config.n_samples}")

    result = run_thermodynamic_solver_part2(
        args.input,
        max_pairs=args.max_pairs,
        config=config,
        use_jax=use_jax,
        explain=args.explain,
    )

    print_result(result, known_answer=args.verify)


if __name__ == "__main__":
    main()
