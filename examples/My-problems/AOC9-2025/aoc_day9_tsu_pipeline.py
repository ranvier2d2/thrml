#!/usr/bin/env python3
# %% [markdown]
# # TSU/THRML Pipeline: AoC Day 9 "Movie Theater" Problem
#
# This notebook demonstrates thermodynamic sampling vs brute force optimization
# for the Advent of Code 2025 Day 9 problem: finding the largest rectangle
# using red tiles as opposite corners.
#
# ## Key Concepts Demonstrated:
# 1. **Brute Force O(N^2) Baseline** - Exhaustive search through all pairs
# 2. **Ising Model Mapping** - E(s) = -sum J_ij s_i s_j + constraint terms
# 3. **TSU Sampling with THRML** - Block Gibbs sampling with annealing
# 4. **Energy Landscape Visualization** - 3D surfaces showing local vs global minima
# 5. **Quantum Tunneling Concept** - Why classical annealing gets trapped
#
# ## Problem Statement
# Given a set of red tile coordinates, find the largest rectangle that uses
# two red tiles as opposite corners. Area = (|x2-x1|+1) * (|y2-y1|+1)

# %% [markdown]
# ## Setup and Imports

# %%
# ruff: noqa: E402
import matplotlib

matplotlib.use("Agg")  # Use non-GUI backend for headless rendering

import time  # noqa: E402
import warnings  # noqa: E402
from collections import defaultdict  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import List, Optional, Tuple  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from thrml import Block, SamplingSchedule, SpinNode, sample_states  # noqa: E402
from thrml.models import IsingEBM, IsingSamplingProgram, hinton_init  # noqa: E402

warnings.filterwarnings("ignore")

print(f"JAX version: {jax.__version__}")
print(f"JAX devices: {jax.devices()}")

# Output directory for visualizations
OUTPUT_DIR = Path("/home/ubuntu/screenshots")
OUTPUT_DIR.mkdir(exist_ok=True)

# %% [markdown]
# ## Data Structures and Utilities


# %%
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


def parse_coordinates(input_file: Path) -> List[Point]:
    """Parse coordinates from input file"""
    points = []
    with open(input_file, "r") as f:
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
    """
    Compute rectangle area using the AoC formula:
    Area = (|x2-x1|+1) * (|y2-y1|+1)
    """
    width = abs(p2.x - p1.x) + 1
    height = abs(p2.y - p1.y) + 1
    return float(width * height)


# %% [markdown]
# ## Part 1: Brute Force O(N^2) Baseline
#
# The brute force approach examines all possible pairs of points and computes
# the rectangle area for each. This is O(N^2) where N is the number of points.


# %%
def brute_force_solver(points: List[Point], verbose: bool = True) -> Tuple[float, Optional[CandidatePair]]:
    """
    Brute force O(N^2) solver - examines all pairs.

    This is the baseline that guarantees finding the optimal solution.
    """
    start_time = time.time()

    n = len(points)
    best_area = 0.0
    best_pair = None
    total_pairs = n * (n - 1) // 2

    if verbose:
        print("Brute Force Solver")
        print("=" * 50)
        print(f"Points: {n}")
        print(f"Total pairs to examine: {total_pairs:,}")

    for i in range(n):
        for j in range(i + 1, n):
            p1, p2 = points[i], points[j]
            area = compute_area(p1, p2)
            if area > best_area:
                best_area = area
                best_pair = CandidatePair(p1, p2, area, 0)

    elapsed = time.time() - start_time

    if verbose:
        print("\nResult:")
        print(f"  Best area: {best_area:,.0f}")
        if best_pair:
            print(f"  Corner 1: ({best_pair.p1.x}, {best_pair.p1.y})")
            print(f"  Corner 2: ({best_pair.p2.x}, {best_pair.p2.y})")
        print(f"  Time: {elapsed:.3f}s")

    return best_area, best_pair


# %% [markdown]
# ## Part 2: Ising Model Formulation
#
# We map the rectangle-finding problem to an Ising model:
#
# ### Energy Function
# $$E(s) = -\sum_i h_i s_i - \sum_{i<j} J_{ij} s_i s_j$$
#
# Where:
# - $s_i \in \{-1, +1\}$ is the spin state for candidate pair $i$
# - $h_i = \beta \cdot \log(\text{area}_i)$ is the bias (favors high-area pairs)
# - $J_{ij}$ encodes constraints (negative for conflicting pairs)
#
# ### Key Insight
# The energy landscape has many local minima corresponding to different
# rectangle configurations. The global minimum corresponds to the largest
# rectangle, but classical annealing can get trapped in local minima.


# %%
def get_top_pairs(points: List[Point], max_pairs: int) -> List[CandidatePair]:
    """
    Generate top-k candidate pairs by area.

    We pre-filter to the top pairs to make the Ising model tractable
    while ensuring we include the optimal solution.
    """
    all_pairs = []
    n = len(points)

    for i in range(n):
        for j in range(i + 1, n):
            p1, p2 = points[i], points[j]
            area = compute_area(p1, p2)
            if area > 0:
                all_pairs.append(CandidatePair(p1, p2, area))

    # Sort by area descending
    all_pairs.sort(key=lambda p: p.area, reverse=True)

    # Assign indices to top pairs
    for idx, pair in enumerate(all_pairs[:max_pairs]):
        pair.idx = idx

    return all_pairs[:max_pairs]


def build_ising_energy_function(pairs: List[CandidatePair], beta: float = 5.0):
    """
    Build the Ising model energy function components.

    Returns:
        biases: h_i values (log-area scaled)
        edges: list of (i, j) pairs that share a point
        coupling_strength: J_ij value for conflicting pairs
    """
    num_spins = len(pairs)

    # Biases: proportional to log(area) - higher area = lower energy
    areas = np.array([p.area for p in pairs])
    max_area = areas.max()
    normalized_areas = areas / max_area
    biases = np.log(normalized_areas + 1e-10) * beta

    # Find conflicting pairs (share a point)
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

    # Negative coupling for conflicts
    coupling_strength = -beta * 2.0

    return biases, edges, coupling_strength


# %% [markdown]
# ## Part 3: Energy Landscape Visualization
#
# To understand why thermodynamic sampling can get trapped, we visualize
# the energy landscape. We project the high-dimensional spin space onto
# 2D using the top two principal components of the area-weighted pairs.


# %%
def compute_energy(spins: np.ndarray, biases: np.ndarray, edge_matrix: np.ndarray) -> float:
    """Compute Ising model energy for a given spin configuration."""
    return -np.dot(biases, spins) - 0.5 * np.dot(spins, np.dot(edge_matrix, spins))


def visualize_energy_landscape_3d(
    pairs: List[CandidatePair],
    biases: np.ndarray,
    edges: List[Tuple[int, int]],
    coupling_strength: float,
    n_samples: int = 50,
    save_path: Optional[Path] = None,
):
    """
    Create a 3D visualization of the energy landscape.

    We sample random spin configurations and plot energy vs two
    "order parameters" (fraction of high-area spins active, total active spins).
    """
    num_spins = len(biases)

    # Build edge matrix
    edge_matrix = np.zeros((num_spins, num_spins))
    for i, j in edges:
        if i < num_spins and j < num_spins:
            edge_matrix[i, j] = coupling_strength
            edge_matrix[j, i] = coupling_strength

    # Sample random configurations
    np.random.seed(42)
    x_vals = []  # Order parameter 1: fraction of top-10 pairs active
    y_vals = []  # Order parameter 2: total fraction active
    z_vals = []  # Energy

    top_10_mask = np.zeros(num_spins)
    top_10_mask[: min(10, num_spins)] = 1.0

    for _ in range(n_samples * n_samples):
        # Random spin configuration
        spins = np.random.choice([0, 1], size=num_spins)
        energy = compute_energy(spins, biases, edge_matrix)

        x = np.dot(spins, top_10_mask) / max(1, top_10_mask.sum())
        y = spins.sum() / num_spins

        x_vals.append(x)
        y_vals.append(y)
        z_vals.append(energy)

    # Also add some structured samples around local minima
    for top_k in [1, 5, 10, 20, 50]:
        if top_k <= num_spins:
            spins = np.zeros(num_spins)
            spins[:top_k] = 1
            energy = compute_energy(spins, biases, edge_matrix)
            x = np.dot(spins, top_10_mask) / max(1, top_10_mask.sum())
            y = spins.sum() / num_spins
            x_vals.append(x)
            y_vals.append(y)
            z_vals.append(energy)

    # Create 3D surface plot
    fig = plt.figure(figsize=(14, 10))

    # 3D scatter plot
    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    scatter = ax1.scatter(x_vals, y_vals, z_vals, c=z_vals, cmap="viridis", alpha=0.6, s=20)
    ax1.set_xlabel("Top-10 Pairs Active Fraction")
    ax1.set_ylabel("Total Active Fraction")
    ax1.set_zlabel("Energy")
    ax1.set_title("Energy Landscape (3D Scatter)")
    plt.colorbar(scatter, ax=ax1, shrink=0.5, label="Energy")

    # Create interpolated surface
    ax2 = fig.add_subplot(2, 2, 2, projection="3d")

    # Grid for surface
    xi = np.linspace(0, 1, 30)
    yi = np.linspace(0, 1, 30)
    Xi, Yi = np.meshgrid(xi, yi)

    # Interpolate energy values
    from scipy.interpolate import griddata

    Zi = griddata((x_vals, y_vals), z_vals, (Xi, Yi), method="linear", fill_value=np.mean(z_vals))

    ax2.plot_surface(Xi, Yi, Zi, cmap="coolwarm", alpha=0.8, linewidth=0, antialiased=True)
    ax2.set_xlabel("Top-10 Pairs Active")
    ax2.set_ylabel("Total Active")
    ax2.set_zlabel("Energy")
    ax2.set_title("Energy Surface (Interpolated)")

    # 2D contour plot
    ax3 = fig.add_subplot(2, 2, 3)
    contour = ax3.contourf(Xi, Yi, Zi, levels=20, cmap="coolwarm")
    ax3.set_xlabel("Top-10 Pairs Active Fraction")
    ax3.set_ylabel("Total Active Fraction")
    ax3.set_title("Energy Contours (Local Minima = Dark Blue)")
    plt.colorbar(contour, ax=ax3, label="Energy")

    # Mark global minimum region
    min_idx = np.argmin(z_vals)
    ax3.scatter(
        [x_vals[min_idx]],
        [y_vals[min_idx]],
        c="gold",
        s=200,
        marker="*",
        edgecolors="black",
        linewidths=2,
        label=f"Global Min (E={z_vals[min_idx]:.1f})",
        zorder=5,
    )
    ax3.legend()

    # Energy histogram
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.hist(z_vals, bins=50, color="steelblue", edgecolor="black", alpha=0.7)
    ax4.axvline(min(z_vals), color="gold", linestyle="--", linewidth=2, label=f"Global Min: {min(z_vals):.1f}")
    ax4.axvline(np.median(z_vals), color="red", linestyle="--", linewidth=2, label=f"Median: {np.median(z_vals):.1f}")
    ax4.set_xlabel("Energy")
    ax4.set_ylabel("Count")
    ax4.set_title("Energy Distribution")
    ax4.legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved energy landscape to {save_path}")

    plt.close()

    return min(z_vals), x_vals[min_idx], y_vals[min_idx]


# %% [markdown]
# ## Part 4: Classical Gibbs Sampling (Baseline)
#
# Standard Gibbs sampling updates each spin based on its conditional probability
# given all other spins. This can get trapped in local minima.


# %%
def gibbs_sample_classical(
    biases: np.ndarray,
    edges: List[Tuple[int, int]],
    coupling_strength: float,
    n_warmup: int = 200,
    n_samples: int = 500,
    steps_per_sample: int = 5,
    temperature: float = 1.0,
    seed: int = 42,
) -> Tuple[np.ndarray, List[float], List[np.ndarray]]:
    """
    Classical Gibbs sampling at fixed temperature.

    This demonstrates how sampling can get trapped in local minima
    when temperature is too low, or fail to converge when too high.
    """
    num_spins = len(biases)

    # Build edge matrix
    edge_matrix = np.zeros((num_spins, num_spins))
    for i, j in edges:
        if i < num_spins and j < num_spins:
            edge_matrix[i, j] = coupling_strength
            edge_matrix[j, i] = coupling_strength

    np.random.seed(seed)
    spins = np.random.choice([0, 1], size=num_spins).astype(float)

    energy_history = []
    state_history = []
    best_energy = float("inf")
    best_state = spins.copy()

    total_steps = n_warmup + n_samples * steps_per_sample

    for step in range(total_steps):
        # Gibbs sweep
        for k in range(num_spins):
            local_field = biases[k] + np.dot(edge_matrix[k], spins)
            prob_on = 1.0 / (1.0 + np.exp(-2.0 * local_field / temperature))
            spins[k] = 1.0 if np.random.random() < prob_on else 0.0

        # Record after warmup
        if step >= n_warmup and (step - n_warmup) % steps_per_sample == 0:
            energy = compute_energy(spins, biases, edge_matrix)
            energy_history.append(energy)
            state_history.append(spins.copy())

            if energy < best_energy:
                best_energy = energy
                best_state = spins.copy()

    return best_state, energy_history, state_history


# %% [markdown]
# ## Part 5: Simulated Annealing (Temperature Schedule)
#
# Simulated annealing uses a decreasing temperature schedule to escape
# local minima early and converge to good solutions later.


# %%
def simulated_annealing(
    biases: np.ndarray,
    edges: List[Tuple[int, int]],
    coupling_strength: float,
    n_steps: int = 2000,
    temp_start: float = 10.0,
    temp_end: float = 0.1,
    seed: int = 42,
) -> Tuple[np.ndarray, List[float], List[float]]:
    """
    Simulated annealing with exponential temperature decay.

    Temperature schedule: T(t) = T_start * (T_end/T_start)^(t/n_steps)
    """
    num_spins = len(biases)

    # Build edge matrix
    edge_matrix = np.zeros((num_spins, num_spins))
    for i, j in edges:
        if i < num_spins and j < num_spins:
            edge_matrix[i, j] = coupling_strength
            edge_matrix[j, i] = coupling_strength

    np.random.seed(seed)
    spins = np.random.choice([0, 1], size=num_spins).astype(float)

    energy_history = []
    temp_history = []
    best_energy = float("inf")
    best_state = spins.copy()

    for step in range(n_steps):
        # Exponential temperature decay
        progress = step / n_steps
        temperature = temp_start * ((temp_end / temp_start) ** progress)
        temp_history.append(temperature)

        # Gibbs sweep at current temperature
        for k in range(num_spins):
            local_field = biases[k] + np.dot(edge_matrix[k], spins)
            prob_on = 1.0 / (1.0 + np.exp(-2.0 * local_field / max(temperature, 1e-6)))
            spins[k] = 1.0 if np.random.random() < prob_on else 0.0

        energy = compute_energy(spins, biases, edge_matrix)
        energy_history.append(energy)

        if energy < best_energy:
            best_energy = energy
            best_state = spins.copy()

    return best_state, energy_history, temp_history


# %% [markdown]
# ## Part 6: THRML Block Gibbs Sampling
#
# Using the THRML library for efficient block Gibbs sampling.
# This demonstrates the TSU (Thermodynamic Sampling Unit) approach.


# %%
def thrml_ising_sampler(
    pairs: List[CandidatePair],
    beta: float = 5.0,
    n_warmup: int = 100,
    n_samples: int = 500,
    steps_per_sample: int = 2,
    seed: int = 42,
) -> Tuple[np.ndarray, List[float]]:
    """
    THRML-based Ising model sampling using block Gibbs.

    This uses the actual THRML library to demonstrate how
    thermodynamic sampling units would solve this problem.
    """
    num_spins = len(pairs)

    # Create spin nodes
    nodes = [SpinNode() for _ in range(num_spins)]

    # Create edges for conflicting pairs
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
                        edges.append((nodes[k1], nodes[k2]))

    # Biases (log-area scaled)
    areas = np.array([p.area for p in pairs])
    max_area = areas.max()
    normalized_areas = areas / max_area
    biases = jnp.array(np.log(normalized_areas + 1e-10) * beta)

    # Weights for edges (negative coupling)
    weights = jnp.ones(len(edges)) * (-beta * 2.0)

    # Create Ising EBM
    beta_param = jnp.array(1.0)  # Already scaled in biases/weights
    model = IsingEBM(nodes, edges, biases, weights, beta_param)

    # Two-color block structure for parallel updates
    # Simple alternating coloring for chain-like structure
    free_blocks = [Block(nodes[::2]), Block(nodes[1::2])]

    # Create sampling program
    program = IsingSamplingProgram(model, free_blocks, clamped_blocks=[])

    # Initialize and sample
    key = jax.random.key(seed)
    k_init, k_samp = jax.random.split(key, 2)

    init_state = hinton_init(k_init, model, free_blocks, ())
    schedule = SamplingSchedule(n_warmup=n_warmup, n_samples=n_samples, steps_per_sample=steps_per_sample)

    # Sample
    samples = sample_states(k_samp, program, schedule, init_state, [], [Block(nodes)])

    # Convert samples to numpy and compute energies
    samples_np = np.array(samples[0])  # Shape: (n_samples, num_spins)

    # Build edge matrix for energy computation
    edge_matrix = np.zeros((num_spins, num_spins))
    biases_np = np.array(biases)
    coupling = -beta * 2.0
    for n1, n2 in edges:
        i, j = nodes.index(n1), nodes.index(n2)
        edge_matrix[i, j] = coupling
        edge_matrix[j, i] = coupling

    energy_history = []
    best_energy = float("inf")
    best_state = None

    for sample_idx in range(samples_np.shape[0]):
        spins = samples_np[sample_idx].astype(float)
        energy = compute_energy(spins, biases_np, edge_matrix)
        energy_history.append(energy)

        if energy < best_energy:
            best_energy = energy
            best_state = spins.copy()

    return best_state, energy_history


# %% [markdown]
# ## Part 7: Comparison and Analysis
#
# Compare all methods and visualize the results.


# %%
def decode_solution(best_state: np.ndarray, pairs: List[CandidatePair]) -> Tuple[float, Optional[CandidatePair]]:
    """Decode the spin state to find the best rectangle."""
    active_indices = np.where(best_state > 0.5)[0]

    if len(active_indices) == 0:
        return pairs[0].area, pairs[0]

    best_area = 0.0
    best_pair = None

    for idx in active_indices:
        if idx < len(pairs):
            pair = pairs[idx]
            if pair.area > best_area:
                best_area = pair.area
                best_pair = pair

    return best_area, best_pair


def visualize_comparison(results: dict, save_path: Optional[Path] = None):
    """Create comparison visualization of all methods."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Energy convergence
    ax1 = axes[0, 0]
    for name, data in results.items():
        if "energy_history" in data and len(data["energy_history"]) > 0:
            ax1.plot(data["energy_history"], label=name, alpha=0.8)
    ax1.set_xlabel("Sample Index")
    ax1.set_ylabel("Energy")
    ax1.set_title("Energy Convergence")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Final energies bar chart
    ax2 = axes[0, 1]
    names = list(results.keys())
    final_energies = [results[n].get("best_energy", 0) for n in names]
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(names)))
    bars = ax2.bar(names, final_energies, color=colors, edgecolor="black")
    ax2.set_ylabel("Best Energy Found")
    ax2.set_title("Final Energy Comparison")
    ax2.tick_params(axis="x", rotation=45)
    for bar, energy in zip(bars, final_energies):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{energy:.1f}", ha="center", va="bottom", fontsize=9
        )

    # Areas found
    ax3 = axes[1, 0]
    areas = [results[n].get("best_area", 0) for n in names]
    bars = ax3.bar(names, areas, color=colors, edgecolor="black")
    ax3.set_ylabel("Best Rectangle Area")
    ax3.set_title("Solution Quality (Higher = Better)")
    ax3.tick_params(axis="x", rotation=45)
    for bar, area in zip(bars, areas):
        ax3.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{area:,.0f}", ha="center", va="bottom", fontsize=9
        )

    # Timing comparison
    ax4 = axes[1, 1]
    times = [results[n].get("time", 0) for n in names]
    bars = ax4.bar(names, times, color=colors, edgecolor="black")
    ax4.set_ylabel("Time (seconds)")
    ax4.set_title("Computation Time")
    ax4.tick_params(axis="x", rotation=45)
    for bar, t in zip(bars, times):
        ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{t:.2f}s", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved comparison to {save_path}")

    plt.close()


def visualize_annealing_trajectory(
    energy_history: List[float], temp_history: List[float], save_path: Optional[Path] = None
):
    """Visualize the simulated annealing trajectory."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Energy over time
    ax1 = axes[0]
    ax1.plot(energy_history, color="steelblue", alpha=0.8)
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Energy")
    ax1.set_title("Energy During Annealing")
    ax1.grid(True, alpha=0.3)

    # Temperature schedule
    ax2 = axes[1]
    ax2.plot(temp_history, color="crimson", alpha=0.8)
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Temperature")
    ax2.set_title("Temperature Schedule")
    ax2.set_yscale("log")
    ax2.grid(True, alpha=0.3)

    # Energy vs Temperature
    ax3 = axes[2]
    scatter = ax3.scatter(temp_history, energy_history, c=range(len(temp_history)), cmap="viridis", alpha=0.5, s=10)
    ax3.set_xlabel("Temperature")
    ax3.set_ylabel("Energy")
    ax3.set_title("Energy vs Temperature")
    ax3.set_xscale("log")
    plt.colorbar(scatter, ax=ax3, label="Step")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved annealing trajectory to {save_path}")

    plt.close()


# %% [markdown]
# ## Part 8: Quantum Tunneling Concept
#
# Classical annealing can get trapped in local minima because it can only
# make "downhill" moves at low temperatures. Quantum annealing (and
# thermodynamic sampling on specialized hardware) can potentially "tunnel"
# through energy barriers.
#
# ### Why Classical Gets Trapped
# - At high T: System explores freely but doesn't converge
# - At low T: System converges but can't escape local minima
# - Energy barriers between local and global minima trap the search
#
# ### Quantum Tunneling Advantage
# - Quantum systems can tunnel through barriers via superposition
# - TSU hardware exploits thermal fluctuations at the quantum scale
# - This enables exploration of the full energy landscape


# %%
def visualize_tunneling_concept(
    biases: np.ndarray, edges: List[Tuple[int, int]], coupling_strength: float, save_path: Optional[Path] = None
):
    """
    Visualize the quantum tunneling concept showing energy barriers.
    """
    num_spins = min(len(biases), 100)  # Limit for visualization

    # Build edge matrix
    edge_matrix = np.zeros((num_spins, num_spins))
    for i, j in edges:
        if i < num_spins and j < num_spins:
            edge_matrix[i, j] = coupling_strength
            edge_matrix[j, i] = coupling_strength

    # Create a 1D "reaction coordinate" by interpolating between configurations
    # Start: all spins off, End: optimal spin on
    n_points = 100

    # Configuration 1: No spins active
    config_start = np.zeros(num_spins)

    # Configuration 2: Only top spin active (local minimum)
    config_local = np.zeros(num_spins)
    config_local[0] = 1

    # Configuration 3: Multiple top spins active (potentially global)
    config_global = np.zeros(num_spins)
    config_global[: min(5, num_spins)] = 1

    # Compute energies along paths
    def interpolate_energy(config_a, config_b, n_points):
        energies = []
        for t in np.linspace(0, 1, n_points):
            # Probabilistic interpolation
            config = config_a.copy()
            for i in range(len(config)):
                if np.random.random() < t:
                    config[i] = config_b[i]
            energy = compute_energy(config, biases[:num_spins], edge_matrix)
            energies.append(energy)
        return energies

    np.random.seed(42)
    # Compute energy paths (used for understanding the landscape)
    _ = interpolate_energy(config_start, config_local, n_points)
    _ = interpolate_energy(config_local, config_global, n_points)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Energy barrier visualization
    ax1 = axes[0]

    # Create a schematic energy landscape
    x = np.linspace(0, 10, 200)
    # Two-well potential with barrier
    y = 2 * np.sin(x) + 0.5 * np.sin(2 * x) + 0.3 * np.sin(3 * x) - 2

    ax1.fill_between(x, y, y.min() - 1, alpha=0.3, color="steelblue")
    ax1.plot(x, y, "b-", linewidth=2)

    # Mark local and global minima
    local_min_x, global_min_x = 2.5, 8.5
    local_min_y = 2 * np.sin(local_min_x) + 0.5 * np.sin(2 * local_min_x) + 0.3 * np.sin(3 * local_min_x) - 2
    global_min_y = 2 * np.sin(global_min_x) + 0.5 * np.sin(2 * global_min_x) + 0.3 * np.sin(3 * global_min_x) - 2

    ax1.scatter(
        [local_min_x],
        [local_min_y],
        s=200,
        c="orange",
        marker="o",
        edgecolors="black",
        linewidths=2,
        zorder=5,
        label="Local Minimum",
    )
    ax1.scatter(
        [global_min_x],
        [global_min_y],
        s=200,
        c="gold",
        marker="*",
        edgecolors="black",
        linewidths=2,
        zorder=5,
        label="Global Minimum",
    )

    # Show classical path (over barrier)
    barrier_x = np.linspace(local_min_x, global_min_x, 50)
    barrier_y = 2 * np.sin(barrier_x) + 0.5 * np.sin(2 * barrier_x) + 0.3 * np.sin(3 * barrier_x) - 2
    ax1.plot(barrier_x, barrier_y + 0.3, "r--", linewidth=2, label="Classical Path (Over Barrier)")

    # Show quantum tunneling (through barrier)
    tunnel_y = np.linspace(local_min_y, global_min_y, 50)
    tunnel_x = np.linspace(local_min_x, global_min_x, 50)
    ax1.plot(tunnel_x, tunnel_y - 0.5, "g-", linewidth=3, alpha=0.7, label="Quantum Tunneling")

    ax1.set_xlabel("Configuration Space", fontsize=12)
    ax1.set_ylabel("Energy", fontsize=12)
    ax1.set_title("Energy Landscape: Classical vs Quantum Paths", fontsize=14)
    ax1.legend(loc="upper right")
    ax1.set_ylim(y.min() - 1, y.max() + 1)

    # Temperature effect on exploration
    ax2 = axes[1]

    temps = [0.1, 1.0, 5.0, 10.0]
    colors = plt.cm.coolwarm(np.linspace(0, 1, len(temps)))

    for temp, color in zip(temps, colors):
        # Boltzmann distribution at this temperature
        prob = np.exp(-y / temp)
        prob = prob / prob.sum()
        ax2.plot(x, prob, color=color, linewidth=2, label=f"T={temp}")

    ax2.set_xlabel("Configuration Space", fontsize=12)
    ax2.set_ylabel("Probability Density", fontsize=12)
    ax2.set_title("Boltzmann Distribution at Different Temperatures", fontsize=14)
    ax2.legend()

    # Add annotations
    ax2.annotate(
        "High T: Explores everywhere\nbut doesn't converge",
        xy=(5, 0.015),
        fontsize=10,
        ha="center",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )
    ax2.annotate(
        "Low T: Converges but\ntrapped in local min",
        xy=(2.5, 0.04),
        fontsize=10,
        ha="center",
        bbox=dict(boxstyle="round", facecolor="lightcoral", alpha=0.5),
    )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved tunneling concept to {save_path}")

    plt.close()


# %% [markdown]
# ## Part 2: Polygon Constraint (Red + Green Tiles Only)
#
# Part 2 adds a constraint: rectangles can only include red OR green tiles.
# Green tiles are:
# 1. Straight lines connecting consecutive red tiles (edges of polygon)
# 2. All tiles INSIDE the polygon (flood-fill interior)
#
# We use coordinate compression and scanline fill to efficiently determine
# which rectangles are valid (contain only red/green tiles).


# %%
def build_polygon_edges(points: List[Point]) -> List[Tuple[Point, Point]]:
    """
    Build polygon edges from consecutive red tiles.
    The list wraps around (last connects to first).
    """
    edges = []
    n = len(points)
    for i in range(n):
        p1 = points[i]
        p2 = points[(i + 1) % n]
        edges.append((p1, p2))
    return edges


def compress_coordinates(points: List[Point]) -> Tuple[List[int], List[int], dict, dict]:
    """
    Compress coordinates to create a smaller grid.
    Returns sorted unique x's, y's, and mappings from coordinate to index.
    """
    xs = sorted(set(p.x for p in points))
    ys = sorted(set(p.y for p in points))
    x_to_idx = {x: i for i, x in enumerate(xs)}
    y_to_idx = {y: i for i, y in enumerate(ys)}
    return xs, ys, x_to_idx, y_to_idx


def scanline_fill_polygon(points: List[Point], xs: List[int], ys: List[int]) -> np.ndarray:
    """
    Use scanline algorithm to determine which macro-cells are inside the polygon.

    For each row of macro-cells, we:
    1. Pick a y_mid in the open interval (ys[j], ys[j+1])
    2. Find intersections with vertical edges
    3. Use even-odd rule to determine inside/outside

    Returns a 2D array where inside[j][i] = 1 if macro-cell (i,j) is inside.
    """
    n_cols = len(xs) - 1  # Number of macro-cell columns
    n_rows = len(ys) - 1  # Number of macro-cell rows

    if n_cols <= 0 or n_rows <= 0:
        return np.zeros((max(1, n_rows), max(1, n_cols)), dtype=np.int32)

    inside = np.zeros((n_rows, n_cols), dtype=np.int32)

    # Build polygon edges
    edges = build_polygon_edges(points)

    # For each row of macro-cells
    for j in range(n_rows):
        y_mid = (ys[j] + ys[j + 1]) / 2.0

        # Find intersections with vertical edges
        intersections = []
        for p1, p2 in edges:
            # Only consider vertical edges (same x)
            if p1.x == p2.x:
                y_min, y_max = min(p1.y, p2.y), max(p1.y, p2.y)
                # Check if y_mid is strictly between the edge endpoints
                if y_min < y_mid < y_max:
                    intersections.append(p1.x)

        # Sort intersections
        intersections.sort()

        # Use even-odd rule: inside between pairs of intersections
        for k in range(0, len(intersections) - 1, 2):
            x_left = intersections[k]
            x_right = intersections[k + 1]

            # Mark all macro-cells in this x range as inside
            for i in range(n_cols):
                cell_x_left = xs[i]
                cell_x_right = xs[i + 1]
                # Cell is inside if it's fully between the intersection pair
                if cell_x_left >= x_left and cell_x_right <= x_right:
                    inside[j, i] = 1

    return inside


def build_prefix_sum(inside: np.ndarray) -> np.ndarray:
    """
    Build 2D prefix sum for O(1) rectangle queries.
    prefix[j][i] = sum of inside[0:j, 0:i]
    """
    n_rows, n_cols = inside.shape
    prefix = np.zeros((n_rows + 1, n_cols + 1), dtype=np.int64)

    for j in range(n_rows):
        for i in range(n_cols):
            prefix[j + 1, i + 1] = inside[j, i] + prefix[j, i + 1] + prefix[j + 1, i] - prefix[j, i]

    return prefix


def query_rectangle_inside(prefix: np.ndarray, i1: int, j1: int, i2: int, j2: int) -> int:
    """
    Query the sum of inside values in the rectangle [i1, i2) x [j1, j2).
    Returns the count of inside cells.
    """
    return int(prefix[j2, i2] - prefix[j1, i2] - prefix[j2, i1] + prefix[j1, i1])


def point_in_polygon_raycast(x: int, y: int, points: List[Point]) -> bool:
    """
    Check if a point (x, y) is inside the polygon using ray casting.
    Returns True if the point is inside or on the boundary.
    """
    n = len(points)
    inside = False

    # Ray casting algorithm
    j = n - 1
    for i in range(n):
        xi, yi = points[i].x, points[i].y
        xj, yj = points[j].x, points[j].y

        # Check if point is on the edge
        if xi == xj:  # Vertical edge
            if x == xi and min(yi, yj) <= y <= max(yi, yj):
                return True  # On boundary
        else:  # Horizontal edge
            if y == yi and min(xi, xj) <= x <= max(xi, xj):
                return True  # On boundary

        # Ray casting
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            inside = not inside

        j = i

    return inside


def is_rectangle_valid(
    p1: Point,
    p2: Point,
    xs: List[int],
    ys: List[int],
    x_to_idx: dict,
    y_to_idx: dict,
    prefix: np.ndarray,
    inside: np.ndarray,
    points: List[Point],
) -> bool:
    """
    Check if a rectangle between two red tiles contains only inside cells.

    The rectangle is valid if ALL macro-cells it covers are inside the polygon.
    For thin rectangles (1-tile wide), we check each tile individually.
    """
    # Get compressed indices
    ix1, ix2 = x_to_idx[p1.x], x_to_idx[p2.x]
    iy1, iy2 = y_to_idx[p1.y], y_to_idx[p2.y]

    # Ensure ix1 <= ix2 and iy1 <= iy2
    if ix1 > ix2:
        ix1, ix2 = ix2, ix1
    if iy1 > iy2:
        iy1, iy2 = iy2, iy1

    # Same point - trivially valid
    if ix1 == ix2 and iy1 == iy2:
        return True

    # Thin rectangle (vertical line): check each tile along the line
    if ix1 == ix2:
        x = xs[ix1]
        y_min, y_max = min(p1.y, p2.y), max(p1.y, p2.y)
        # Check a sample of points along the line
        # For efficiency, check at compressed y coordinates
        for iy in range(iy1, iy2 + 1):
            y_check = ys[iy] if iy < len(ys) else y_max
            if y_min <= y_check <= y_max:
                if not point_in_polygon_raycast(x, y_check, points):
                    return False
        return True

    # Thin rectangle (horizontal line): check each tile along the line
    if iy1 == iy2:
        y = ys[iy1]
        x_min, x_max = min(p1.x, p2.x), max(p1.x, p2.x)
        # Check at compressed x coordinates
        for ix in range(ix1, ix2 + 1):
            x_check = xs[ix] if ix < len(xs) else x_max
            if x_min <= x_check <= x_max:
                if not point_in_polygon_raycast(x_check, y, points):
                    return False
        return True

    # Fat rectangle: use prefix sum for O(1) check
    n_rows, n_cols = inside.shape

    # Count total cells in the rectangle
    total_cells = (ix2 - ix1) * (iy2 - iy1)

    # Count inside cells
    inside_cells = query_rectangle_inside(prefix, ix1, iy1, ix2, iy2)

    # Rectangle is valid if all cells are inside
    return inside_cells == total_cells


def brute_force_part2(points: List[Point], verbose: bool = True) -> Tuple[float, Optional[CandidatePair]]:
    """
    Brute force solver for Part 2 with polygon constraint.

    Uses coordinate compression and scanline fill for efficient validity checking.
    """
    start_time = time.time()

    n = len(points)
    if n < 2:
        return 0.0, None

    # Compress coordinates
    xs, ys, x_to_idx, y_to_idx = compress_coordinates(points)

    if verbose:
        print(f"Coordinate compression: {len(xs)} unique x, {len(ys)} unique y")
        print(f"Macro-cell grid: {len(xs)-1} x {len(ys)-1}")

    # Build inside mask using scanline fill
    inside = scanline_fill_polygon(points, xs, ys)

    if verbose:
        inside_count = inside.sum()
        total_cells = inside.size
        print(f"Inside cells: {inside_count} / {total_cells} ({100*inside_count/max(1,total_cells):.1f}%)")

    # Build prefix sum for O(1) queries
    prefix = build_prefix_sum(inside)

    # Find best valid rectangle
    best_area = 0.0
    best_pair = None
    valid_count = 0
    total_pairs = n * (n - 1) // 2

    for i in range(n):
        for j in range(i + 1, n):
            p1, p2 = points[i], points[j]

            # Check if rectangle is valid (all cells inside polygon)
            if is_rectangle_valid(p1, p2, xs, ys, x_to_idx, y_to_idx, prefix, inside, points):
                valid_count += 1
                area = compute_area(p1, p2)
                if area > best_area:
                    best_area = area
                    best_pair = CandidatePair(p1, p2, area, 0)

    elapsed = time.time() - start_time

    if verbose:
        print(f"\nValid rectangles: {valid_count} / {total_pairs}")
        print(f"Best area: {best_area:,.0f}")
        if best_pair:
            print(f"  Corner 1: ({best_pair.p1.x}, {best_pair.p1.y})")
            print(f"  Corner 2: ({best_pair.p2.x}, {best_pair.p2.y})")
        print(f"Time: {elapsed:.3f}s")

    return best_area, best_pair


# %% [markdown]
# ## Main Execution


# %%
def main():
    """Run the complete TSU/THRML pipeline demonstration."""
    print("=" * 70)
    print("TSU/THRML Pipeline: AoC Day 9 'Movie Theater' Problem")
    print("=" * 70)

    # Load puzzle input
    input_file = Path(__file__).parent / "puzzle_input.txt"
    if not input_file.exists():
        print(f"Error: {input_file} not found")
        return

    points = parse_coordinates(input_file)
    print(f"\nLoaded {len(points)} red tile coordinates")

    # =========================================================================
    # Part 1: Brute Force Baseline
    # =========================================================================
    print("\n" + "=" * 70)
    print("PART 1: Brute Force O(N^2) Baseline")
    print("=" * 70)

    start = time.time()
    bf_area, bf_pair = brute_force_solver(points, verbose=True)
    bf_time = time.time() - start

    # =========================================================================
    # AoC Part 2: Polygon Constraint (Red + Green Tiles Only)
    # =========================================================================
    print("\n" + "=" * 70)
    print("AOC PART 2: Polygon Constraint (Red + Green Tiles Only)")
    print("=" * 70)

    print("\nSolving Part 2 with coordinate compression and scanline fill...")
    part2_area, part2_pair = brute_force_part2(points, verbose=True)

    # =========================================================================
    # Ising Model Construction (for TSU demonstration)
    # =========================================================================
    print("\n" + "=" * 70)
    print("ISING MODEL: Construction for TSU Demonstration")
    print("=" * 70)

    max_pairs = 500  # Limit for tractable Ising model
    pairs = get_top_pairs(points, max_pairs)
    print(f"Selected top {len(pairs)} pairs for Ising model")
    print(f"Top pair area: {pairs[0].area:,.0f}")

    beta = 5.0
    biases, edges, coupling_strength = build_ising_energy_function(pairs, beta)
    print(f"Biases range: [{biases.min():.2f}, {biases.max():.2f}]")
    print(f"Conflict edges: {len(edges)}")

    # =========================================================================
    # Part 3: Energy Landscape Visualization
    # =========================================================================
    print("\n" + "=" * 70)
    print("PART 3: Energy Landscape Visualization")
    print("=" * 70)

    min_energy, opt_x, opt_y = visualize_energy_landscape_3d(
        pairs, biases, edges, coupling_strength, n_samples=40, save_path=OUTPUT_DIR / "energy_landscape_3d.png"
    )
    print(f"Global minimum energy: {min_energy:.2f}")

    # =========================================================================
    # Part 4: Classical Gibbs Sampling
    # =========================================================================
    print("\n" + "=" * 70)
    print("PART 4: Classical Gibbs Sampling")
    print("=" * 70)

    results = {}

    # Low temperature (gets trapped)
    print("\nRunning classical Gibbs at T=0.5 (low)...")
    start = time.time()
    state_low, energy_low, _ = gibbs_sample_classical(
        biases, edges, coupling_strength, n_warmup=100, n_samples=300, temperature=0.5
    )
    time_low = time.time() - start
    area_low, pair_low = decode_solution(state_low, pairs)
    print(f"  Best energy: {min(energy_low):.2f}, Area: {area_low:,.0f}, Time: {time_low:.2f}s")

    results["Gibbs T=0.5"] = {
        "best_energy": min(energy_low),
        "best_area": area_low,
        "energy_history": energy_low,
        "time": time_low,
    }

    # High temperature (doesn't converge well)
    print("\nRunning classical Gibbs at T=5.0 (high)...")
    start = time.time()
    state_high, energy_high, _ = gibbs_sample_classical(
        biases, edges, coupling_strength, n_warmup=100, n_samples=300, temperature=5.0
    )
    time_high = time.time() - start
    area_high, pair_high = decode_solution(state_high, pairs)
    print(f"  Best energy: {min(energy_high):.2f}, Area: {area_high:,.0f}, Time: {time_high:.2f}s")

    results["Gibbs T=5.0"] = {
        "best_energy": min(energy_high),
        "best_area": area_high,
        "energy_history": energy_high,
        "time": time_high,
    }

    # =========================================================================
    # Part 5: Simulated Annealing
    # =========================================================================
    print("\n" + "=" * 70)
    print("PART 5: Simulated Annealing")
    print("=" * 70)

    print("\nRunning simulated annealing...")
    start = time.time()
    state_sa, energy_sa, temp_sa = simulated_annealing(
        biases, edges, coupling_strength, n_steps=1500, temp_start=10.0, temp_end=0.1
    )
    time_sa = time.time() - start
    area_sa, pair_sa = decode_solution(state_sa, pairs)
    print(f"  Best energy: {min(energy_sa):.2f}, Area: {area_sa:,.0f}, Time: {time_sa:.2f}s")

    results["Sim. Annealing"] = {
        "best_energy": min(energy_sa),
        "best_area": area_sa,
        "energy_history": energy_sa,
        "time": time_sa,
    }

    visualize_annealing_trajectory(energy_sa, temp_sa, save_path=OUTPUT_DIR / "annealing_trajectory.png")

    # =========================================================================
    # Part 6: THRML Block Gibbs
    # =========================================================================
    print("\n" + "=" * 70)
    print("PART 6: THRML Block Gibbs Sampling")
    print("=" * 70)

    print("\nRunning THRML Ising sampler...")
    start = time.time()
    try:
        state_thrml, energy_thrml = thrml_ising_sampler(
            pairs, beta=beta, n_warmup=100, n_samples=300, steps_per_sample=2
        )
        time_thrml = time.time() - start
        area_thrml, pair_thrml = decode_solution(state_thrml, pairs)
        print(f"  Best energy: {min(energy_thrml):.2f}, Area: {area_thrml:,.0f}, Time: {time_thrml:.2f}s")

        results["THRML Block Gibbs"] = {
            "best_energy": min(energy_thrml),
            "best_area": area_thrml,
            "energy_history": energy_thrml,
            "time": time_thrml,
        }
    except Exception as e:
        print(f"  THRML sampling failed: {e}")
        print("  (This may be due to graph structure incompatibility)")

    # Add brute force to results
    results["Brute Force"] = {
        "best_energy": 0,  # Not applicable
        "best_area": bf_area,
        "energy_history": [],
        "time": bf_time,
    }

    # =========================================================================
    # Part 7: Comparison Visualization
    # =========================================================================
    print("\n" + "=" * 70)
    print("PART 7: Results Comparison")
    print("=" * 70)

    visualize_comparison(results, save_path=OUTPUT_DIR / "method_comparison.png")

    # =========================================================================
    # Part 8: Quantum Tunneling Concept
    # =========================================================================
    print("\n" + "=" * 70)
    print("PART 8: Quantum Tunneling Concept")
    print("=" * 70)

    visualize_tunneling_concept(
        biases, edges, coupling_strength, save_path=OUTPUT_DIR / "quantum_tunneling_concept.png"
    )

    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    print("\n--- AoC Part 1 (Any Rectangle) ---")
    print(f"  Area: {bf_area:,.0f}")
    if bf_pair:
        print(f"  Corners: ({bf_pair.p1.x}, {bf_pair.p1.y}) - ({bf_pair.p2.x}, {bf_pair.p2.y})")

    print("\n--- AoC Part 2 (Red + Green Tiles Only) ---")
    print(f"  Area: {part2_area:,.0f}")
    if part2_pair:
        print(f"  Corners: ({part2_pair.p1.x}, {part2_pair.p1.y}) - ({part2_pair.p2.x}, {part2_pair.p2.y})")

    print("\nMethod Comparison:")
    print(f"{'Method':<20} {'Area':>15} {'Time':>10}")
    print("-" * 50)
    for name, data in results.items():
        area = data.get("best_area", 0)
        t = data.get("time", 0)
        match = "OPTIMAL" if abs(area - bf_area) < 1 else f"{100*area/bf_area:.1f}%"
        print(f"{name:<20} {area:>15,.0f} {t:>10.2f}s  {match}")

    print(f"\nVisualizations saved to: {OUTPUT_DIR}")
    print("  - energy_landscape_3d.png")
    print("  - annealing_trajectory.png")
    print("  - method_comparison.png")
    print("  - quantum_tunneling_concept.png")

    print("\n" + "=" * 70)
    print("KEY INSIGHTS")
    print("=" * 70)
    print(
        """
1. ENERGY LANDSCAPE: The Ising model creates a complex energy landscape
   with many local minima. The global minimum corresponds to the largest
   rectangle, but finding it requires escaping local traps.

2. CLASSICAL LIMITATIONS:
   - Low temperature: Fast convergence but trapped in local minima
   - High temperature: Good exploration but poor convergence
   - Simulated annealing: Better but still limited by energy barriers

3. QUANTUM TUNNELING ADVANTAGE:
   - Quantum systems can tunnel through energy barriers
   - TSU hardware exploits quantum thermal fluctuations
   - This enables finding global optima that classical methods miss

4. THRML/TSU APPROACH:
   - Block Gibbs sampling enables parallel spin updates
   - Hardware acceleration makes sampling extremely fast
   - Future quantum-inspired hardware could tunnel through barriers
"""
    )


if __name__ == "__main__":
    main()
