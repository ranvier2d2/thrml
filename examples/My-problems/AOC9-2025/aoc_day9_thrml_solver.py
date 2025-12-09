#!/usr/bin/env python3
"""
AoC Day 9 "Movie Theater" - THRML Thermodynamic Solver

Solves the rectangle-finding problem using THRML's IsingEBM and block Gibbs sampling.
This is a true thermodynamic computing approach using Extropic's THRML library.

Problem: Given N red tile coordinates, find two points that form the largest rectangle.
Approach: Map to Ising model where each candidate pair is a spin, with biases favoring
         high-area pairs and negative couplings penalizing conflicting selections.

Energy function: E(s) = -beta * (sum_i b_i s_i + sum_ij J_ij s_i s_j)
- b_i = log(area_i / max_area) - higher area = higher bias = lower energy when selected
- J_ij = -penalty for pairs sharing a point (conflict constraint)

Usage:
    python aoc_day9_thrml_solver.py --input puzzle_input.txt
    python aoc_day9_thrml_solver.py --input puzzle_input.txt --max-pairs 10000 --explain
"""

import argparse
import time
from pathlib import Path
from dataclasses import dataclass
from collections import defaultdict

import jax.numpy as jnp
from jax import random

from thrml.pgm import SpinNode
from thrml.block_management import Block
from thrml.block_sampling import SamplingSchedule, sample_with_observation
from thrml.models.ising import IsingEBM, IsingSamplingProgram, hinton_init
from thrml.observers import StateObserver


@dataclass
class Point:
    """A coordinate point (red tile)"""

    x: int
    y: int
    idx: int = 0


@dataclass
class CandidatePair:
    """A candidate pair of points forming a rectangle"""

    p1: Point
    p2: Point
    area: float
    idx: int = 0


@dataclass
class SamplingConfig:
    """Configuration for THRML sampling"""

    beta: float = 5.0
    n_warmup: int = 500
    n_samples: int = 2000
    steps_per_sample: int = 10
    conflict_penalty: float = 10.0


@dataclass
class SolverResult:
    """Results from thermodynamic sampling"""

    best_area: float
    best_pair: CandidatePair | None
    sample_count: int
    elapsed_time: float
    convergence_rate: float


def parse_coordinates(input_file: Path) -> list[Point]:
    """Parse coordinates from input file"""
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


def compute_area(p1: Point, p2: Point) -> float:
    """Compute rectangle area (non-inclusive, matching exact solver)"""
    width = abs(p2.x - p1.x)
    height = abs(p2.y - p1.y)
    return float(width * height)


def get_top_pairs(points: list[Point], max_pairs: int, explain: bool = False) -> list[CandidatePair]:
    """
    Generate top-k candidate pairs by area.

    For 496 points, we have 122,760 pairs - small enough to enumerate all
    and sort by area to guarantee we include the optimal pair.
    """
    if explain:
        print(f"[THRML] Generating all pairs from {len(points)} points...")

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
        print(f"[THRML] Generated {len(all_pairs):,} total pairs")
        print(f"[THRML] Top pair area: {all_pairs[0].area:,.0f}")
        print(f"[THRML] Selected top {len(top_pairs):,} pairs for Ising model")

    return top_pairs


def build_conflict_edges(
    pairs: list[CandidatePair], nodes: list[SpinNode], explain: bool = False
) -> tuple[list[tuple[SpinNode, SpinNode]], list[int]]:
    """
    Build conflict edges between pairs that share a point.

    Returns list of (node_i, node_j) edges and list of indices for weight lookup.
    """
    point_to_pairs: dict[tuple[int, int], list[int]] = defaultdict(list)
    for pair in pairs:
        point_to_pairs[(pair.p1.x, pair.p1.y)].append(pair.idx)
        point_to_pairs[(pair.p2.x, pair.p2.y)].append(pair.idx)

    edges = []
    edge_indices = []
    num_spins = len(pairs)

    for point_pairs in point_to_pairs.values():
        if len(point_pairs) > 1:
            for ii in range(len(point_pairs)):
                for jj in range(ii + 1, len(point_pairs)):
                    k1, k2 = point_pairs[ii], point_pairs[jj]
                    if k1 < num_spins and k2 < num_spins:
                        edges.append((nodes[k1], nodes[k2]))
                        edge_indices.append(len(edge_indices))

    if explain:
        print(f"[THRML] Created {len(edges):,} conflict edges")

    return edges, edge_indices


def build_thrml_ising_model(
    pairs: list[CandidatePair], config: SamplingConfig, explain: bool = False
) -> tuple[IsingEBM, list[SpinNode], list[Block]]:
    """
    Build THRML IsingEBM for the rectangle problem.

    Energy: E(s) = -beta * (sum_i b_i s_i + sum_ij J_ij s_i s_j)

    For s_i = True (+1): contribution is -beta * b_i (lower energy when b_i > 0)
    For s_i = False (-1): contribution is +beta * b_i (lower energy when b_i < 0)

    So we want POSITIVE biases for high-area pairs to favor them being selected.

    Strategy: Use normalized area directly as bias, shifted to make top pairs strongly positive.
    b_i = normalized_area_i (ranges from ~0.9 to 1.0 for top pairs)

    For conflicts: J_ij < 0 penalizes both spins being +1 (both selected).
    """
    if explain:
        print(f"[THRML] Building IsingEBM with {len(pairs)} spins...")

    num_spins = len(pairs)

    nodes = [SpinNode() for _ in range(num_spins)]

    areas = jnp.array([p.area for p in pairs])
    max_area = areas.max()
    min_area = areas.min()

    normalized_areas = (areas - min_area) / (max_area - min_area + 1e-10)
    biases = normalized_areas + 0.5

    edges, _ = build_conflict_edges(pairs, nodes, explain)

    weights = jnp.full((len(edges),), -config.conflict_penalty)

    beta = jnp.array(config.beta)

    ebm = IsingEBM(nodes, edges, biases, weights, beta)

    free_blocks = [Block(nodes)]

    if explain:
        print(f"[THRML] Biases range: [{float(biases.min()):.2f}, {float(biases.max()):.2f}]")
        print(f"[THRML] Beta: {config.beta}, Conflict penalty: {config.conflict_penalty}")

    return ebm, nodes, free_blocks


def run_thrml_sampling(
    ebm: IsingEBM,
    nodes: list[SpinNode],
    free_blocks: list[Block],
    config: SamplingConfig,
    explain: bool = False,
) -> jnp.ndarray:
    """
    Run THRML block Gibbs sampling on the Ising model.

    Returns array of samples with shape (n_samples, num_spins).
    """
    if explain:
        print("[THRML] Running block Gibbs sampling...")
        print(
            f"[THRML] Warmup: {config.n_warmup}, Samples: {config.n_samples}, Steps/sample: {config.steps_per_sample}"
        )

    key = random.PRNGKey(42)

    program = IsingSamplingProgram(ebm, free_blocks, [])

    schedule = SamplingSchedule(
        n_warmup=config.n_warmup,
        n_samples=config.n_samples,
        steps_per_sample=config.steps_per_sample,
    )

    key, subkey = random.split(key)
    init_state = hinton_init(subkey, ebm, free_blocks, ())

    state_observer = StateObserver([Block(nodes)])
    carry_init = state_observer.init()

    key, subkey = random.split(key)
    _, samples = sample_with_observation(subkey, program, schedule, init_state, [], carry_init, state_observer)

    samples_array = samples[0]

    if explain:
        print(f"[THRML] Collected {samples_array.shape[0]} samples")
        print(f"[THRML] Sample shape: {samples_array.shape}")

    return samples_array


def decode_samples(
    samples: jnp.ndarray, pairs: list[CandidatePair], explain: bool = False
) -> tuple[float, CandidatePair | None, float]:
    """
    Decode THRML samples to find the best rectangle.

    Strategy: For each sample, find active spins (True = +1 = selected) and
    pick the one with highest area. Track convergence across samples.
    """
    if explain:
        print("[THRML] Decoding samples...")

    best_area_global = 0.0
    best_pair_global = None
    optimal_count = 0

    known_optimal = pairs[0].area

    for sample_idx in range(samples.shape[0]):
        sample = samples[sample_idx]

        active_indices = jnp.where(sample)[0]

        if len(active_indices) == 0:
            continue

        best_area_sample = 0.0
        best_pair_sample = None

        for idx in active_indices:
            idx_int = int(idx)
            if idx_int < len(pairs):
                pair = pairs[idx_int]
                if pair.area > best_area_sample:
                    best_area_sample = pair.area
                    best_pair_sample = pair

        if best_area_sample > best_area_global:
            best_area_global = best_area_sample
            best_pair_global = best_pair_sample

        if abs(best_area_sample - known_optimal) < 1:
            optimal_count += 1

    convergence_rate = optimal_count / samples.shape[0] if samples.shape[0] > 0 else 0.0

    if explain:
        print(f"[THRML] Best area found: {best_area_global:,.0f}")
        print(f"[THRML] Convergence rate to optimal: {convergence_rate:.2%}")

    return best_area_global, best_pair_global, convergence_rate


def run_thermodynamic_solver(
    input_file: Path,
    max_pairs: int = 5000,
    config: SamplingConfig | None = None,
    explain: bool = False,
) -> SolverResult:
    """
    Main THRML thermodynamic solver.

    Uses IsingEBM and block Gibbs sampling to find the maximum rectangle.
    """
    if config is None:
        config = SamplingConfig()

    start_time = time.time()

    if explain:
        print("=" * 70)
        print("THRML Thermodynamic Solver for AoC Day 9")
        print("=" * 70)

    points = parse_coordinates(input_file)
    if explain:
        print(f"[DATA] Loaded {len(points)} coordinates")

    pairs = get_top_pairs(points, max_pairs, explain)

    ebm, nodes, free_blocks = build_thrml_ising_model(pairs, config, explain)

    samples = run_thrml_sampling(ebm, nodes, free_blocks, config, explain)

    best_area, best_pair, convergence_rate = decode_samples(samples, pairs, explain)

    elapsed = time.time() - start_time

    return SolverResult(
        best_area=best_area,
        best_pair=best_pair,
        sample_count=config.n_samples,
        elapsed_time=elapsed,
        convergence_rate=convergence_rate,
    )


def print_result(result: SolverResult, known_answer: float | None = None):
    """Print the THRML solver result"""
    print("\n" + "=" * 70)
    print("THRML Thermodynamic Solution")
    print("=" * 70)

    print(f"\nMAXIMUM RECTANGLE AREA: {result.best_area:,.0f}")

    if result.best_pair:
        p1, p2 = result.best_pair.p1, result.best_pair.p2
        width = abs(p2.x - p1.x)
        height = abs(p2.y - p1.y)
        print("\nDetails:")
        print(f"  Width:   {width:,}")
        print(f"  Height:  {height:,}")
        print(f"  Corner 1: ({p1.x}, {p1.y})")
        print(f"  Corner 2: ({p2.x}, {p2.y})")

    print("\nSampling Statistics:")
    print(f"  Samples: {result.sample_count:,}")
    print(f"  Elapsed: {result.elapsed_time:.2f}s")
    print(f"  Convergence Rate: {result.convergence_rate:.2%}")

    if known_answer:
        match = "MATCH" if abs(result.best_area - known_answer) < 1 else "MISMATCH"
        print(f"\nVerification: {match} (expected {known_answer:,.0f})")

    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="THRML Thermodynamic Solver for AoC Day 9 Rectangle Problem",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--input", "-i", type=Path, required=True, help="Input file with coordinates")
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=5000,
        help="Maximum candidate pairs for Ising model (default: 5000)",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=5.0,
        help="Inverse temperature (default: 5.0)",
    )
    parser.add_argument(
        "--n-warmup",
        type=int,
        default=500,
        help="Warmup iterations (default: 500)",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=2000,
        help="Number of samples (default: 2000)",
    )
    parser.add_argument(
        "--steps-per-sample",
        type=int,
        default=10,
        help="Gibbs steps between samples (default: 10)",
    )
    parser.add_argument(
        "--conflict-penalty",
        type=float,
        default=10.0,
        help="Penalty for conflicting pairs (default: 10.0)",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Print detailed trace output",
    )
    parser.add_argument(
        "--verify",
        type=float,
        default=4754817236.0,
        help="Known answer for verification (default: AoC answer)",
    )

    args = parser.parse_args()

    config = SamplingConfig(
        beta=args.beta,
        n_warmup=args.n_warmup,
        n_samples=args.n_samples,
        steps_per_sample=args.steps_per_sample,
        conflict_penalty=args.conflict_penalty,
    )

    result = run_thermodynamic_solver(args.input, args.max_pairs, config, args.explain)

    print_result(result, args.verify)


if __name__ == "__main__":
    main()
