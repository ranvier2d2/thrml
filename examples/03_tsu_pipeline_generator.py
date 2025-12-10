#!/usr/bin/env python3
"""
Script to generate the TSU Pipeline notebook (03_tsu_pipeline.ipynb).

This script creates a Jupyter notebook that demonstrates a full end-to-end pipeline
leveraging THRML's TSU (Thermodynamic Sampling Unit) framework for probabilistic computing.

Usage:
    python 03_tsu_pipeline_generator.py
"""

import nbformat as nbf


def create_notebook():
    """Create the TSU Pipeline notebook."""
    nb = nbf.v4.new_notebook()

    # Metadata
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    }

    cells = []

    # Title and Introduction
    cells.append(
        nbf.v4.new_markdown_cell(
            """# TSU Pipeline: End-to-End Thermodynamic Computing with THRML

This notebook demonstrates a complete pipeline for thermodynamic probabilistic computing using THRML
(Thermodynamic HypergRaphical Model Library). The pipeline showcases how to leverage THRML's framework
for efficient sampling from probabilistic graphical models, preparing for future TSU (Thermodynamic
Sampling Unit) hardware acceleration.

## Pipeline Overview

The TSU pipeline consists of the following stages:

1. **Model Definition**: Define an Ising/Boltzmann machine with nodes, edges, biases, and weights
2. **Graph Coloring**: Compute optimal block structure for parallel Gibbs sampling
3. **Program Construction**: Build the sampling program with appropriate specifications
4. **Sampling Execution**: Run block Gibbs sampling to generate samples from the model
5. **Training Loop**: Estimate KL-divergence gradients for model training
6. **Analysis & Visualization**: Analyze samples and visualize results

## Why TSU?

Thermodynamic Sampling Units (TSUs) are specialized hardware designed by Extropic for efficient
probabilistic computing. THRML provides the software framework that will interface with TSU hardware,
enabling:

- **~60+ spin flips per nanosecond** on modern GPUs (competitive with FPGA implementations)
- **Block Gibbs sampling** with graph coloring for maximum parallelism
- **JAX/XLA compilation** for GPU optimization
- **Seamless transition** from GPU simulation to future TSU hardware"""
        )
    )

    # Imports
    cells.append(nbf.v4.new_markdown_cell("## Stage 1: Setup and Imports"))

    cells.append(
        nbf.v4.new_code_cell(
            """import time
from typing import List, Tuple

import jax
import jax.numpy as jnp
import jax.random
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

# THRML imports
from thrml import Block, SamplingSchedule, sample_states
from thrml.models.ising import (
    IsingEBM,
    IsingSamplingProgram,
    IsingTrainingSpec,
    estimate_kl_grad,
    hinton_init,
)
from thrml.pgm import SpinNode

print(f"JAX version: {jax.__version__}")
print(f"Available devices: {jax.devices()}")"""
        )
    )

    # Model Definition
    cells.append(
        nbf.v4.new_markdown_cell(
            """## Stage 2: Model Definition

We define an Ising Energy-Based Model (EBM) with the energy function:

$$\\mathcal{E}(s) = -\\beta \\left( \\sum_{i} b_i s_i + \\sum_{(i,j)} J_{ij} s_i s_j \\right)$$

where:
- $s_i \\in \\{-1, 1\\}$ are spin variables
- $b_i$ are bias terms (first-order interactions)
- $J_{ij}$ are coupling weights (second-order interactions)
- $\\beta$ is the inverse temperature

For this example, we'll create a grid-structured Ising model that's commonly used in physics
and machine learning applications."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """def create_grid_ising_model(
    grid_size: int = 10,
    seed: int = 42,
    beta: float = 1.0,
) -> Tuple[IsingEBM, nx.Graph, List[SpinNode]]:
    \"\"\"
    Create a 2D grid Ising model.

    Args:
        grid_size: Size of the grid (grid_size x grid_size)
        seed: Random seed for reproducibility
        beta: Inverse temperature parameter

    Returns:
        Tuple of (IsingEBM model, NetworkX graph, list of nodes)
    \"\"\"
    # Create a 2D grid graph
    graph = nx.grid_2d_graph(grid_size, grid_size)

    # Create SpinNode for each grid position
    coord_to_node = {coord: SpinNode() for coord in graph.nodes}
    nx.relabel_nodes(graph, coord_to_node, copy=False)

    nodes = list(graph.nodes)
    edges = list(graph.edges)

    print(f"Created {grid_size}x{grid_size} grid Ising model:")
    print(f"  - Nodes (spins): {len(nodes)}")
    print(f"  - Edges (couplings): {len(edges)}")

    # Initialize random biases and weights
    key = jax.random.key(seed)

    key, subkey = jax.random.split(key)
    biases = jax.random.normal(subkey, (len(nodes),)) * 0.1  # Small biases

    key, subkey = jax.random.split(key)
    weights = jax.random.normal(subkey, (len(edges),))  # Random couplings

    beta_arr = jnp.array(beta)

    # Create the Ising EBM
    model = IsingEBM(nodes, edges, biases, weights, beta_arr)

    return model, graph, nodes


# Create our model
model, graph, nodes = create_grid_ising_model(grid_size=10, seed=42, beta=1.0)"""
        )
    )

    # Graph Coloring
    cells.append(
        nbf.v4.new_markdown_cell(
            """## Stage 3: Graph Coloring for Parallel Sampling

Block Gibbs sampling requires partitioning nodes into groups (blocks) that can be updated
simultaneously. Nodes in the same block must be conditionally independent given all other nodes.

For an Ising model, this means nodes in the same block cannot share an edge. We use graph
coloring to find an optimal partitioning - nodes with the same color can be sampled in parallel."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """def compute_block_coloring(graph: nx.Graph) -> Tuple[List[Block], int]:
    \"\"\"
    Compute graph coloring and create blocks for parallel sampling.

    Args:
        graph: NetworkX graph representing the model structure

    Returns:
        Tuple of (list of Blocks, number of colors used)
    \"\"\"
    # Use DSATUR algorithm for graph coloring (often gives good results)
    coloring = nx.coloring.greedy_color(graph, strategy="DSATUR")
    n_colors = max(coloring.values()) + 1

    # Group nodes by color
    color_groups = [[] for _ in range(n_colors)]
    for node in graph.nodes:
        color_groups[coloring[node]].append(node)

    # Create Block objects
    blocks = [Block(group) for group in color_groups]

    print("Graph coloring results:")
    print(f"  - Colors (blocks) needed: {n_colors}")
    for i, block in enumerate(blocks):
        print(f"  - Block {i}: {len(block)} nodes")

    return blocks, n_colors


# Compute blocks for our model
free_blocks, n_colors = compute_block_coloring(graph)
print(f"\\nTotal parallelism: {max(len(b) for b in free_blocks)} nodes can be updated simultaneously")"""
        )
    )

    # Sampling Program
    cells.append(
        nbf.v4.new_markdown_cell(
            """## Stage 4: Sampling Program Construction

The `IsingSamplingProgram` compiles the model specification into an efficient sampling program.
This compilation step performs extensive preprocessing (reindexing, slicing, padding) to enable
fast JAX/XLA execution on GPUs.

Key components:
- **Free blocks**: Blocks whose states will be updated during sampling
- **Clamped blocks**: Blocks held fixed (used for conditional sampling during training)"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Create the sampling program (no clamped blocks for unconditional sampling)
sampling_program = IsingSamplingProgram(model, free_blocks, clamped_blocks=[])

print("Sampling program created successfully!")
print(f"  - Free blocks: {len(sampling_program.gibbs_spec.free_blocks)}")
print(f"  - Sampling order: {len(sampling_program.gibbs_spec.sampling_order)} steps per sweep")"""
        )
    )

    # Sampling Execution
    cells.append(
        nbf.v4.new_markdown_cell(
            """## Stage 5: Sampling Execution

Now we run the block Gibbs sampler to generate samples from our Ising model. The sampling
schedule defines:
- **n_warmup**: Burn-in iterations to reach equilibrium
- **n_samples**: Number of samples to collect
- **steps_per_sample**: Thinning factor (Gibbs sweeps between samples)"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """def run_sampling(
    model: IsingEBM,
    program: IsingSamplingProgram,
    blocks: List[Block],
    n_warmup: int = 100,
    n_samples: int = 500,
    steps_per_sample: int = 2,
    seed: int = 42,
) -> Tuple[jnp.ndarray, float]:
    \"\"\"
    Run block Gibbs sampling on the Ising model.

    Args:
        model: The Ising EBM
        program: The compiled sampling program
        blocks: List of blocks to sample
        n_warmup: Number of warmup iterations
        n_samples: Number of samples to collect
        steps_per_sample: Gibbs sweeps between samples
        seed: Random seed

    Returns:
        Tuple of (samples array, elapsed time)
    \"\"\"
    key = jax.random.key(seed)

    # Initialize state using Hinton initialization
    key, subkey = jax.random.split(key)
    init_state = hinton_init(subkey, model, blocks, batch_shape=(1,))
    # Remove batch dimension for single chain
    init_state = [x[0] for x in init_state]

    # Define sampling schedule
    schedule = SamplingSchedule(n_warmup, n_samples, steps_per_sample)

    print("Running sampling:")
    print(f"  - Warmup: {n_warmup} iterations")
    print(f"  - Samples: {n_samples}")
    print(f"  - Steps per sample: {steps_per_sample}")
    print(f"  - Total Gibbs sweeps: {n_warmup + n_samples * steps_per_sample}")

    # Run sampling with timing
    start_time = time.time()

    key, subkey = jax.random.split(key)
    samples = sample_states(
        subkey,
        program,
        schedule,
        init_state,
        state_clamp=[],  # No clamped variables
        nodes_to_sample=[Block(model.nodes)],  # Sample all nodes
    )

    # Block until computation is complete
    samples = jax.block_until_ready(samples)
    elapsed_time = time.time() - start_time

    print("\\nSampling complete!")
    print(f"  - Elapsed time: {elapsed_time:.3f}s")
    print(f"  - Samples shape: {samples[0].shape}")

    return samples[0], elapsed_time


# Run sampling
samples, elapsed = run_sampling(model, sampling_program, free_blocks)"""
        )
    )

    # Analysis
    cells.append(
        nbf.v4.new_markdown_cell(
            """## Stage 6: Sample Analysis

Let's analyze the samples to understand the model's behavior. We'll compute:
- Magnetization: Average spin value across the lattice
- Energy: Using the Ising energy function
- Spin correlations: Pairwise correlations between neighboring spins"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """def analyze_samples(
    samples: jnp.ndarray,
    model: IsingEBM,
) -> dict:
    \"\"\"
    Analyze samples from the Ising model.

    Args:
        samples: Array of shape (n_samples, n_nodes) with boolean values
        model: The Ising EBM

    Returns:
        Dictionary of analysis results
    \"\"\"
    # Convert boolean samples to spin values (-1, +1)
    spins = 2 * samples.astype(jnp.float32) - 1

    n_samples, n_nodes = spins.shape

    # Compute magnetization per sample
    magnetization = jnp.mean(spins, axis=1)

    # Compute energy per sample
    # E = -beta * (sum_i b_i s_i + sum_ij J_ij s_i s_j)
    bias_energy = jnp.einsum("si,i->s", spins, model.biases)

    # For edge energy, we need to index into spins for each edge
    edge_spins_i = jnp.array([model.nodes.index(e[0]) for e in model.edges])
    edge_spins_j = jnp.array([model.nodes.index(e[1]) for e in model.edges])

    edge_products = spins[:, edge_spins_i] * spins[:, edge_spins_j]
    edge_energy = jnp.einsum("se,e->s", edge_products, model.weights)

    total_energy = -model.beta * (bias_energy + edge_energy)

    results = {
        "magnetization_mean": float(jnp.mean(magnetization)),
        "magnetization_std": float(jnp.std(magnetization)),
        "energy_mean": float(jnp.mean(total_energy)),
        "energy_std": float(jnp.std(total_energy)),
        "spin_up_fraction": float(jnp.mean(samples)),
        "magnetization_history": np.array(magnetization),
        "energy_history": np.array(total_energy),
    }

    print("Sample Analysis:")
    print(f"  - Mean magnetization: {results['magnetization_mean']:.4f} +/- {results['magnetization_std']:.4f}")
    print(f"  - Mean energy: {results['energy_mean']:.2f} +/- {results['energy_std']:.2f}")
    print(f"  - Spin-up fraction: {results['spin_up_fraction']:.3f}")

    return results


# Analyze our samples
analysis = analyze_samples(samples, model)"""
        )
    )

    # Visualization
    cells.append(
        nbf.v4.new_markdown_cell(
            """## Stage 7: Visualization

Let's visualize the sampling results to understand the model's behavior."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """def visualize_results(analysis: dict, samples: jnp.ndarray, grid_size: int = 10):
    \"\"\"
    Visualize sampling results.

    Args:
        analysis: Dictionary from analyze_samples
        samples: Raw sample array
        grid_size: Size of the grid for spin configuration plots
    \"\"\"
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 1. Magnetization over samples
    ax1 = axes[0, 0]
    ax1.plot(analysis["magnetization_history"], alpha=0.7, linewidth=0.5)
    ax1.axhline(y=analysis["magnetization_mean"], color="r", linestyle="--", label="Mean")
    ax1.set_xlabel("Sample Index")
    ax1.set_ylabel("Magnetization")
    ax1.set_title("Magnetization Over Samples")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. Energy over samples
    ax2 = axes[0, 1]
    ax2.plot(analysis["energy_history"], alpha=0.7, linewidth=0.5, color="orange")
    ax2.axhline(y=analysis["energy_mean"], color="r", linestyle="--", label="Mean")
    ax2.set_xlabel("Sample Index")
    ax2.set_ylabel("Energy")
    ax2.set_title("Energy Over Samples")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. Magnetization histogram
    ax3 = axes[1, 0]
    ax3.hist(analysis["magnetization_history"], bins=30, density=True, alpha=0.7, color="steelblue")
    ax3.axvline(x=analysis["magnetization_mean"], color="r", linestyle="--", label="Mean")
    ax3.set_xlabel("Magnetization")
    ax3.set_ylabel("Density")
    ax3.set_title("Magnetization Distribution")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. Sample spin configuration (last sample)
    ax4 = axes[1, 1]
    last_sample = samples[-1].reshape(grid_size, grid_size)
    im = ax4.imshow(last_sample, cmap="coolwarm", interpolation="nearest")
    ax4.set_title("Final Spin Configuration")
    ax4.set_xlabel("X")
    ax4.set_ylabel("Y")
    plt.colorbar(im, ax=ax4, label="Spin (0=down, 1=up)")

    plt.tight_layout()
    plt.savefig("tsu_pipeline_results.png", dpi=150, bbox_inches="tight")
    plt.show()

    print("\\nVisualization saved to 'tsu_pipeline_results.png'")


# Visualize results
visualize_results(analysis, samples, grid_size=10)"""
        )
    )

    # Training Pipeline
    cells.append(
        nbf.v4.new_markdown_cell(
            """## Stage 8: Training Pipeline

One of THRML's key capabilities is training Ising models using sampling-based gradient estimation.
The gradient of the KL-divergence between the model and data distribution is:

$$\\nabla_\\theta D_{KL}(Q || P) = \\mathbb{E}_Q[\\nabla_\\theta \\mathcal{E}]_{+} - 
\\mathbb{E}_P[\\nabla_\\theta \\mathcal{E}]_{-}$$

Where:
- $\\langle \\cdot \\rangle_+$ is the positive phase (data-clamped sampling)
- $\\langle \\cdot \\rangle_-$ is the negative phase (free sampling from the model)

This requires running two sampling chains: one with data clamped, one freely sampling."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """def setup_training(
    model: IsingEBM,
    graph: nx.Graph,
    nodes: List[SpinNode],
    n_data_nodes: int = 50,
    seed: int = 42,
) -> Tuple[IsingTrainingSpec, List[SpinNode], List[Block], List[Block]]:
    \"\"\"
    Set up training specification for the Ising model.

    Args:
        model: The Ising EBM
        graph: NetworkX graph of the model
        nodes: List of all nodes
        n_data_nodes: Number of nodes to treat as "visible" data
        seed: Random seed

    Returns:
        Tuple of (training spec, data nodes, clamped blocks, free blocks)
    \"\"\"
    np.random.seed(seed)

    # Select random subset of nodes as "data" (visible) nodes
    data_indices = np.random.choice(len(nodes), n_data_nodes, replace=False)
    data_nodes = [nodes[i] for i in data_indices]

    print("Training setup:")
    print(f"  - Total nodes: {len(nodes)}")
    print(f"  - Data (visible) nodes: {len(data_nodes)}")
    print(f"  - Latent nodes: {len(nodes) - len(data_nodes)}")

    # Compute coloring for free sampling (all nodes)
    coloring = nx.coloring.greedy_color(graph, strategy="DSATUR")
    n_colors = max(coloring.values()) + 1

    free_coloring = [[] for _ in range(n_colors)]
    for node in graph.nodes:
        free_coloring[coloring[node]].append(node)
    free_blocks = [Block(x) for x in free_coloring]

    # Compute coloring for clamped sampling (exclude data nodes)
    graph_latent = graph.copy()
    graph_latent.remove_nodes_from(data_nodes)

    clamped_coloring = [[] for _ in range(n_colors)]
    for node in graph_latent.nodes:
        clamped_coloring[coloring[node]].append(node)
    clamped_blocks = [Block(x) for x in clamped_coloring]

    # Create training specification
    schedule = SamplingSchedule(n_warmup=10, n_samples=50, steps_per_sample=2)

    training_spec = IsingTrainingSpec(
        model,
        data_blocks=[Block(data_nodes)],
        conditioning_blocks=[],
        positive_sampling_blocks=clamped_blocks,
        negative_sampling_blocks=free_blocks,
        schedule_positive=schedule,
        schedule_negative=schedule,
    )

    print(f"  - Free blocks: {len(free_blocks)}")
    print(f"  - Clamped blocks: {len(clamped_blocks)}")

    return training_spec, data_nodes, clamped_blocks, free_blocks


# Set up training
training_spec, data_nodes, clamped_blocks, free_blocks_train = setup_training(
    model, graph, nodes, n_data_nodes=50
)"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """def run_training_step(
    model: IsingEBM,
    training_spec: IsingTrainingSpec,
    data_nodes: List[SpinNode],
    clamped_blocks: List[Block],
    free_blocks: List[Block],
    batch_size: int = 10,
    seed: int = 42,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    \"\"\"
    Run a single training step to estimate gradients.

    Args:
        model: The Ising EBM
        training_spec: Training specification
        data_nodes: List of data nodes
        clamped_blocks: Blocks for clamped sampling
        free_blocks: Blocks for free sampling
        batch_size: Number of data samples
        seed: Random seed

    Returns:
        Tuple of (weight gradients, bias gradients)
    \"\"\"
    key = jax.random.key(seed)

    # Generate synthetic "data" (random binary patterns)
    key, subkey = jax.random.split(key)
    data = jax.random.bernoulli(subkey, 0.5, (batch_size, len(data_nodes))).astype(jnp.bool_)

    # Initialize sampling chains
    key, subkey = jax.random.split(key)
    init_state_clamped = hinton_init(subkey, model, clamped_blocks, (1, batch_size))

    key, subkey = jax.random.split(key)
    init_state_free = hinton_init(subkey, model, free_blocks, (batch_size,))

    print("Running gradient estimation:")
    print(f"  - Batch size: {batch_size}")
    print(f"  - Data shape: {data.shape}")

    # Estimate gradients
    start_time = time.time()

    key, subkey = jax.random.split(key)
    weight_grads, bias_grads, pos_moments, neg_moments = estimate_kl_grad(
        subkey,
        training_spec,
        model.nodes,  # Nodes for bias gradients
        model.edges,  # Edges for weight gradients
        [data],
        [],  # No conditioning values
        init_state_clamped,
        init_state_free,
    )

    # Block until complete
    weight_grads = jax.block_until_ready(weight_grads)
    bias_grads = jax.block_until_ready(bias_grads)
    elapsed = time.time() - start_time

    print("\\nGradient estimation complete!")
    print(f"  - Elapsed time: {elapsed:.3f}s")
    print(f"  - Weight gradients shape: {weight_grads.shape}")
    print(f"  - Bias gradients shape: {bias_grads.shape}")
    print(f"  - Weight grad mean: {float(jnp.mean(weight_grads)):.6f}")
    print(f"  - Bias grad mean: {float(jnp.mean(bias_grads)):.6f}")

    return weight_grads, bias_grads


# Run a training step
weight_grads, bias_grads = run_training_step(
    model, training_spec, data_nodes, clamped_blocks, free_blocks_train, batch_size=10
)"""
        )
    )

    # Performance Benchmarking
    cells.append(
        nbf.v4.new_markdown_cell(
            """## Stage 9: Performance Benchmarking

Let's benchmark the sampling performance to understand the throughput achievable with THRML.
This gives us an idea of what to expect when transitioning to TSU hardware."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """def benchmark_sampling(
    model: IsingEBM,
    program: IsingSamplingProgram,
    blocks: List[Block],
    chain_lengths: List[int] = [10, 50, 100, 200],
    seed: int = 42,
) -> dict:
    \"\"\"
    Benchmark sampling performance.

    Args:
        model: The Ising EBM
        program: The sampling program
        blocks: List of blocks
        chain_lengths: Different chain lengths to test
        seed: Random seed

    Returns:
        Dictionary of benchmark results
    \"\"\"
    key = jax.random.key(seed)

    # Initialize state
    key, subkey = jax.random.split(key)
    init_state = hinton_init(subkey, model, blocks, batch_shape=(1,))
    init_state = [x[0] for x in init_state]

    results = {"chain_lengths": [], "times": [], "flips_per_second": []}

    print("Benchmarking sampling performance:")
    print("-" * 50)

    for chain_len in chain_lengths:
        schedule = SamplingSchedule(chain_len, 1, 1)

        # Warmup run
        key, subkey = jax.random.split(key)
        _ = jax.block_until_ready(
            sample_states(subkey, program, schedule, init_state, [], [Block(model.nodes)])
        )

        # Timed run
        key, subkey = jax.random.split(key)
        start = time.time()
        _ = jax.block_until_ready(
            sample_states(subkey, program, schedule, init_state, [], [Block(model.nodes)])
        )
        elapsed = time.time() - start

        total_flips = chain_len * len(model.nodes)
        flips_per_sec = total_flips / elapsed

        results["chain_lengths"].append(chain_len)
        results["times"].append(elapsed)
        results["flips_per_second"].append(flips_per_sec)

        print(f"  Chain length {chain_len:4d}: {elapsed:.4f}s, {flips_per_sec/1e6:.2f}M flips/s")

    print("-" * 50)
    print(f"Peak performance: {max(results['flips_per_second'])/1e6:.2f}M flips/s")

    return results


# Run benchmark
benchmark_results = benchmark_sampling(model, sampling_program, free_blocks)"""
        )
    )

    # Summary
    cells.append(
        nbf.v4.new_markdown_cell(
            """## Summary

This notebook demonstrated a complete TSU pipeline using THRML:

1. **Model Definition**: Created a 2D grid Ising model with random biases and weights
2. **Graph Coloring**: Computed optimal block structure for parallel Gibbs sampling
3. **Program Construction**: Built an efficient sampling program using JAX/XLA compilation
4. **Sampling Execution**: Generated samples from the model using block Gibbs sampling
5. **Sample Analysis**: Computed magnetization, energy, and other statistics
6. **Visualization**: Plotted sampling trajectories and spin configurations
7. **Training Pipeline**: Set up and ran gradient estimation for model training
8. **Performance Benchmarking**: Measured sampling throughput

### Key Takeaways

- THRML provides a complete framework for probabilistic computing with Ising models
- Block Gibbs sampling with graph coloring enables efficient parallel updates
- JAX/XLA compilation delivers high performance on GPUs
- The same code will seamlessly transition to TSU hardware when available
- Training via KL-divergence gradient estimation is fully supported

### Next Steps

- Experiment with different model sizes and topologies
- Try training on real data (e.g., MNIST binarized images)
- Explore higher-order interactions using `SpinEBMFactor`
- Scale up to larger models using multi-GPU sharding

For more information, see the [THRML documentation](https://github.com/extropic-ai/thrml)."""
        )
    )

    nb.cells = cells
    return nb


def main():
    """Generate and save the notebook."""
    print("Generating TSU Pipeline notebook...")

    nb = create_notebook()

    output_path = "/home/ubuntu/repos/thrml/examples/03_tsu_pipeline.ipynb"
    with open(output_path, "w") as f:
        nbf.write(nb, f)

    print(f"Notebook saved to: {output_path}")


if __name__ == "__main__":
    main()
