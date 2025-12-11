# TSU vs Software Solver: Understanding the Distinction

This document explains the fundamental difference between software-side variational optimization and Thermodynamic Sampling Unit (TSU) hardware sampling. Understanding this distinction is critical for correctly interpreting results from THRML and future Extropic hardware.

## Overview

When solving optimization problems on probabilistic graphical models, there are two fundamentally different approaches:

**Software-Side Optimization** computes `argmin S[O]` - finding the single trajectory or configuration that minimizes the action (or energy). This is what classical algorithms like gradient descent, greedy search, and dynamic programming do.

**TSU Hardware Sampling** draws samples from `P(O) ∝ exp(-S[O]/T)` - sampling trajectories or configurations from a probability distribution where lower-action states have higher probability. This is what Gibbs sampling and thermodynamic hardware naturally compute.

## The Mathematical Distinction

### Software Solver (Variational Optimization)

The software solver finds the mode of the distribution:

```
O* = argmin S[O]
```

This returns a single "best" trajectory - the geodesic path through configuration space. The result is deterministic given the same inputs and algorithm.

### TSU (Gibbs Sampling)

TSU samples from the Boltzmann distribution:

```
P(O) ∝ exp(-S[O]/T)
```

where `T` is the temperature parameter. This returns a distribution of trajectories, each with an associated probability. The geodesic (minimum action trajectory) is the most probable sample, but TSU provides much more information.

## What Each Approach Provides

### Software Solver Output

The software solver provides the geodesic (most probable trajectory) with its action value. This is useful when you need a single "best guess" answer quickly, but it has limitations. You don't know how confident to be in this answer, you don't see alternative solutions, and you might be stuck in a local minimum.

### TSU Output

TSU provides a full probability distribution over trajectories. This gives you confidence bounds showing how certain the "best" trajectory is relative to alternatives. You see alternative trajectories with their relative likelihoods, enabling robust decision-making. The natural exploration via thermal fluctuations helps avoid local minima. You get a full characterization of the solution landscape, not just a point estimate.

## Practical Implications

### When to Use Software Optimization

Software optimization is appropriate when you need a quick answer and don't need confidence bounds, when the problem is convex or has a single clear optimum, when computational resources are limited and sampling is expensive, or for initial prototyping before deploying TSU hardware.

### When TSU Sampling is Superior

TSU sampling excels when you need to know how confident to be in the solution, when multiple good solutions exist and you want to see alternatives, when the energy landscape has many local minima, when you need to make decisions under uncertainty, or when the problem naturally maps to a physical system.

## Code Examples

### Software-Side Geodesic Computation

```python
from thrml.models import find_optimal_trajectory

# Find the single most probable trajectory (geodesic)
geodesic = find_optimal_trajectory(
    initial_state=x0,
    final_state=xT,
    n_steps=10,
    energy_fn=energy,
    method="greedy"
)

print(f"Geodesic action: {geodesic.total_action}")
# This is the MODE of P(O), not a sample from it
```

### TSU-Style Distribution Sampling

```python
from thrml.models import sample_trajectory_distribution

# Sample from P(O) ∝ exp(-S[O]/T)
distribution = sample_trajectory_distribution(
    key=jax.random.PRNGKey(0),
    initial_state=x0,
    final_state=xT,
    n_steps=10,
    energy_fn=energy,
    temperature=1.0,
    n_samples=1000
)

print(f"Geodesic (mode): {distribution.geodesic.total_action}")
print(f"Number of samples: {len(distribution.trajectories)}")
# Now we have confidence bounds and alternatives!
```

## UI and Narrative Guidelines

When displaying trajectory results, use proper framing to avoid confusion.

Instead of saying "optimal trajectory", say "most probable trajectory (geodesic)". Instead of "TSU found the best path", say "TSU samples from the distribution; this is the mode". Instead of "the answer is X", say "the most probable answer is X with confidence Y".

Always note that low-action trajectories have high probability under `P(O) ∝ exp(-S[O]/T)`. The geodesic is the trajectory with highest probability, but TSU provides the full distribution.

## Benefits of the TSU Approach

### Confidence Quantification

With TSU sampling, you can compute confidence intervals on your solutions. If 95% of samples have similar action values, you can be confident in the solution. If samples are spread across many different trajectories, the problem may have multiple valid solutions or high uncertainty.

### Alternative Discovery

TSU naturally discovers alternative solutions. In many real-world problems, there are multiple "good enough" solutions, and knowing about alternatives is valuable for decision-making.

### Robustness to Local Minima

Software optimization can get stuck in local minima. TSU's thermal fluctuations allow it to escape local minima and explore the full solution space, often finding better global solutions.

### Natural Uncertainty Quantification

The temperature parameter `T` controls the exploration-exploitation tradeoff. Higher temperatures explore more of the solution space; lower temperatures concentrate around the mode. This provides a natural way to quantify and control uncertainty.

## Summary

The key insight is that software solvers and TSU hardware solve fundamentally different problems. Software solvers find `argmin S[O]` (a single point), while TSU samples from `P(O) ∝ exp(-S[O]/T)` (a distribution). The geodesic computed by software is the mode of the TSU distribution, but TSU provides much richer information about the solution landscape.

When using THRML's geodesic functions, remember that you're computing what TSU would identify as the most probable trajectory, but TSU would also give you confidence bounds, alternatives, and full probabilistic characterization that software optimization alone cannot provide.
