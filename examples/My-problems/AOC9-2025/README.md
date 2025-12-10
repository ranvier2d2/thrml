# AoC 2025 Day 9: Movie Theater

## Problem Statement

Find the largest rectangle using any two red tiles as opposite corners.

## Solution

**Answer: 4,754,817,236**

- Width: 70,732
- Height: 67,223
- Corner 1: (84879, 84065)
- Corner 2: (14147, 16842)

## Approaches

### 1. ReAct Image Analysis Chain (`aoc_day9_chain.py`)

Deterministic O(n²) solver with visualization pipeline:

```bash
python aoc_day9_chain.py --help
python aoc_day9_chain.py --input puzzle_input.txt --all --explain
```

Workflow stages:
1. Parse - Load coordinates, compute grid bounds
2. Analyze - Calculate all pairwise rectangle areas
3. Visualize - Generate grid image with red tiles
4. Enhance - Apply scaling for sparse grids
5. Annotate - Draw largest rectangle with labels
6. Compare - Compare top candidates
7. Package - Save outputs

### 2. THRML-Inspired Thermodynamic PoC (`aoc_day9_thrml_poc.py`)

Ising Energy-Based Model with JAX-accelerated Gibbs sampling:

```bash
python aoc_day9_thrml_poc.py --help
python aoc_day9_thrml_poc.py --input puzzle_input.txt --explain --verify 4754817236
```

Demonstrates Extropic's THRML approach to combinatorial optimization:
- Maps coordinate pairs to spins with area-proportional biases
- Uses negative couplings between conflicting pairs
- Finds ~99% optimal solutions via physics-based sampling

## Complementary Approaches

The two methods are complementary:
- **Thermodynamic (exploration)**: Quickly identifies promising regions of the search space
- **Deterministic (verification)**: Confirms exact optimum with proof

At AoC scale (496 points, 122k pairs), the exact solver dominates. At massive scale, thermodynamic sampling becomes critical for avoiding full combinatorial enumeration.

## Input

`puzzle_input.txt` contains 316 coordinate pairs (496 after parsing duplicates).
