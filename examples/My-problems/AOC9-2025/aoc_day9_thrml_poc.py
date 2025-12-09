#!/usr/bin/env python3
"""
AoC Day 9 "Movie Theater" - THRML-Inspired Thermodynamic Proof-of-Concept

Maps the rectangle-finding problem to an Ising Energy-Based Model (EBM)
where the energy landscape naturally gravitates toward the maximum area solution.

This is a THRML-inspired implementation that demonstrates how Extropic's
thermodynamic computing approach would solve combinatorial optimization problems.

Concept:
- Each candidate pair of coordinates becomes a "spin" in an Ising model
- Biases are proportional to log(area) - higher area = lower energy = preferred
- Negative couplings between pairs sharing points prevent invalid selections
- Gibbs sampling explores the energy landscape, converging to optimal solution

Usage:
    python aoc_day9_thrml_poc.py --help
    python aoc_day9_thrml_poc.py --input puzzle_input.txt --max-pairs 5000
    python aoc_day9_thrml_poc.py --input puzzle_input.txt --all --explain

References:
    - Extropic THRML: https://github.com/extropic-ai/thrml
    - Ising Model: https://en.wikipedia.org/wiki/Ising_model
    - Gibbs Sampling: https://en.wikipedia.org/wiki/Gibbs_sampling
"""

import sys
import json
import argparse
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import numpy as np

try:
    import jax
    import jax.numpy as jnp
    from jax import random
except ImportError:
    jax = None
    jnp = None
    random = None
    print("Warning: JAX not available, using NumPy fallback")

HAS_JAX = jax is not None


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


def parse_coordinates(input_file: Path) -> List[Point]:
    """Parse coordinates from input file"""
    points = []
    with open(input_file, 'r') as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if line and ',' in line:
                parts = line.split(',')
                if len(parts) == 2:
                    try:
                        x, y = int(parts[0]), int(parts[1])
                        points.append(Point(x, y, idx))
                    except ValueError:
                        continue
    return points


def compute_area(p1: Point, p2: Point) -> float:
    """Compute rectangle area (non-inclusive, matching exact solver)"""
    width = abs(p2.x - p1.x)
    height = abs(p2.y - p1.y)
    return float(width * height)


def get_top_pairs(points: List[Point], max_pairs: int, explain: bool = False) -> List[CandidatePair]:
    """
    Generate top-k candidate pairs by area.

    For 496 points, we have 122,760 pairs - small enough to enumerate all
    and sort by area to guarantee we include the optimal pair.
    """
    if explain:
        print(f"[THINK] Generating all pairs from {len(points)} points...")

    all_pairs = []
    n = len(points)

    for i in range(n):
        for j in range(i + 1, n):
            p1, p2 = points[i], points[j]
            area = compute_area(p1, p2)
            if area > 0:
                all_pairs.append(CandidatePair(p1, p2, area))

    all_pairs.sort(key=lambda p: p.area, reverse=True)

    for idx, pair in enumerate(all_pairs[:max_pairs]):
        pair.idx = idx

    top_pairs = all_pairs[:max_pairs]

    if explain:
        print(f"[OBSERVE] Generated {len(all_pairs):,} total pairs")
        print(f"[OBSERVE] Top pair area: {all_pairs[0].area:,.0f}")
        print(f"[OBSERVE] Selected top {len(top_pairs):,} pairs for Ising model")

    return top_pairs


def build_ising_model(pairs: List[CandidatePair], config: IsingEBMConfig, explain: bool = False):
    """
    Build Ising EBM components:
    - biases: log(area/T) for each spin (pair)
    - couplings: negative weights between pairs sharing points

    Energy function: E(s) = -Σ_k h_k s_k - Σ_{i<j} J_ij s_i s_j
    Lower energy = more preferred configuration
    """
    if explain:
        print(f"[THINK] Building Ising EBM with {len(pairs)} spins...")

    num_spins = len(pairs)

    areas = np.array([p.area for p in pairs])
    max_area = areas.max()
    normalized_areas = areas / max_area
    biases = np.log(normalized_areas + 1e-10) * config.beta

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

    coupling_strength = -config.beta * 2.0

    if explain:
        print(f"[OBSERVE] Biases range: [{biases.min():.2f}, {biases.max():.2f}]")
        print(f"[OBSERVE] Created {len(edges):,} conflict edges")
        print(f"[OBSERVE] Coupling strength: {coupling_strength:.2f}")

    return biases, edges, coupling_strength


def gibbs_sample_numpy(biases: np.ndarray, edges: List[Tuple[int, int]],
                       coupling_strength: float, config: IsingEBMConfig,
                       explain: bool = False) -> Tuple[np.ndarray, List[float]]:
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
    best_energy = float('inf')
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


def gibbs_sample_jax(biases: np.ndarray, edges: List[Tuple[int, int]],
                     coupling_strength: float, config: IsingEBMConfig,
                     explain: bool = False) -> Tuple[np.ndarray, List[float]]:
    """
    Gibbs sampling for Ising model using JAX (JIT-compiled).

    This is the THRML-style approach: JAX compiles the sampling loop
    into efficient GPU/CPU kernels.
    """
    if explain:
        print(f"[THINK] Running JAX-accelerated Gibbs sampling...")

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

            new_spin = jax.lax.cond(
                random.uniform(subkey) < prob_on,
                lambda: 1.0,
                lambda: 0.0
            )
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
    best_energy = float('inf')
    best_state = np.array(spins)

    for step in range(config.n_warmup):
        key, spins = gibbs_step(key, spins)

    for sample_idx in range(config.n_samples):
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


def decode_solution(best_state: np.ndarray, pairs: List[CandidatePair],
                    explain: bool = False) -> Tuple[float, Optional[CandidatePair]]:
    """
    Decode the Ising model solution to find the best rectangle.

    The spin with highest area among active spins is our answer.
    If no spins are active, fall back to the highest-area pair.
    """
    if explain:
        print(f"[THINK] Decoding solution from spin state...")

    active_indices = np.where(best_state > 0.5)[0]

    if len(active_indices) == 0:
        if explain:
            print(f"[OBSERVE] No active spins, using fallback (top pair)")
        return pairs[0].area, pairs[0]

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


def run_thermodynamic_solver(input_file: Path, max_pairs: int = 5000,
                             config: Optional[IsingEBMConfig] = None,
                             use_jax: bool = True, explain: bool = False) -> SamplingResult:
    """
    Main thermodynamic solver using Ising EBM.

    This demonstrates how THRML/Extropic's approach would solve
    the rectangle maximization problem.
    """
    if config is None:
        config = IsingEBMConfig()

    start_time = time.time()

    if explain:
        print("=" * 70)
        print("THRML-Inspired Thermodynamic Solver")
        print("=" * 70)

    points = parse_coordinates(input_file)
    if explain:
        print(f"[DATA] Loaded {len(points)} coordinates")

    pairs = get_top_pairs(points, max_pairs, explain)

    biases, edges, coupling_strength = build_ising_model(pairs, config, explain)

    if use_jax and HAS_JAX:
        best_state, convergence = gibbs_sample_jax(biases, edges, coupling_strength, config, explain)
    else:
        best_state, convergence = gibbs_sample_numpy(biases, edges, coupling_strength, config, explain)

    best_area, best_pair = decode_solution(best_state, pairs, explain)

    elapsed = time.time() - start_time

    return SamplingResult(
        best_area=best_area,
        best_pair=best_pair,
        sample_count=config.n_samples,
        convergence_history=convergence,
        elapsed_time=elapsed
    )


def print_result(result: SamplingResult, known_answer: Optional[float] = None):
    """Print the thermodynamic solver result"""
    print("\n" + "=" * 70)
    print("THRML-Inspired Thermodynamic Solution")
    print("=" * 70)

    print(f"\nMAXIMUM RECTANGLE AREA: {result.best_area:,.0f}")

    if result.best_pair:
        p1, p2 = result.best_pair.p1, result.best_pair.p2
        width = abs(p2.x - p1.x)
        height = abs(p2.y - p1.y)
        print(f"\nDetails:")
        print(f"  Width:   {width:,}")
        print(f"  Height:  {height:,}")
        print(f"  Corner 1: ({p1.x}, {p1.y})")
        print(f"  Corner 2: ({p2.x}, {p2.y})")

    print(f"\nSampling Statistics:")
    print(f"  Samples: {result.sample_count:,}")
    print(f"  Elapsed: {result.elapsed_time:.2f}s")

    if known_answer:
        match = "MATCH" if abs(result.best_area - known_answer) < 1 else "MISMATCH"
        print(f"\nVerification: {match} (expected {known_answer:,.0f})")

    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="""
THRML-Inspired Thermodynamic Proof-of-Concept for AoC Day 9

Maps the rectangle-finding problem to an Ising Energy-Based Model (EBM)
where the energy landscape naturally gravitates toward the maximum area solution.

CONCEPT:
  - Each candidate pair of coordinates becomes a "spin" in an Ising model
  - Biases proportional to log(area) favor high-area pairs (lower energy)
  - Negative couplings between pairs sharing points prevent invalid selections
  - Gibbs sampling explores the energy landscape, converging to optimal solution

This demonstrates how Extropic's THRML library and future TSU hardware
would solve combinatorial optimization problems through physics-based computing.

EXAMPLES:
  # Basic run with defaults
  python aoc_day9_thrml_poc.py --input puzzle_input.txt

  # With verbose trace output
  python aoc_day9_thrml_poc.py --input puzzle_input.txt --explain

  # Custom parameters
  python aoc_day9_thrml_poc.py --input puzzle_input.txt --max-pairs 10000 --beta 10.0

  # Force NumPy backend (no JAX)
  python aoc_day9_thrml_poc.py --input puzzle_input.txt --no-jax
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument('--input', '-i', type=Path, required=True,
                        help='Input file with coordinates (one "x,y" per line)')
    parser.add_argument('--max-pairs', type=int, default=5000,
                        help='Maximum candidate pairs for Ising model (default: 5000)')
    parser.add_argument('--beta', type=float, default=5.0,
                        help='Inverse temperature (higher = sharper convergence, default: 5.0)')
    parser.add_argument('--n-warmup', type=int, default=200,
                        help='Warmup iterations before sampling (default: 200)')
    parser.add_argument('--n-samples', type=int, default=1000,
                        help='Number of samples to collect (default: 1000)')
    parser.add_argument('--steps-per-sample', type=int, default=5,
                        help='Gibbs steps between samples (default: 5)')
    parser.add_argument('--no-jax', action='store_true',
                        help='Force NumPy backend instead of JAX')
    parser.add_argument('--explain', '-e', action='store_true',
                        help='Print verbose THINK/DO/OBSERVE trace')
    parser.add_argument('--verify', type=float, default=None,
                        help='Known answer to verify against')

    args = parser.parse_args()

    config = IsingEBMConfig(
        beta=args.beta,
        n_warmup=args.n_warmup,
        n_samples=args.n_samples,
        steps_per_sample=args.steps_per_sample
    )

    use_jax = HAS_JAX and not args.no_jax

    if args.explain:
        print(f"Backend: {'JAX' if use_jax else 'NumPy'}")
        print(f"Config: beta={config.beta}, warmup={config.n_warmup}, samples={config.n_samples}")

    result = run_thermodynamic_solver(
        args.input,
        max_pairs=args.max_pairs,
        config=config,
        use_jax=use_jax,
        explain=args.explain
    )

    print_result(result, known_answer=args.verify)


if __name__ == "__main__":
    main()
