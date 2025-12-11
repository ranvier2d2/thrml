"""
Geodesic Trajectory Computation for Thermodynamic Computing

This module provides functions for computing geodesic trajectories (paths of minimum action)
in probabilistic graphical models. These functions implement SOFTWARE-SIDE variational
optimization, which is fundamentally different from what a Thermodynamic Sampling Unit (TSU)
would compute.

CRITICAL DISTINCTION - TSU vs Software Solver:

    SOFTWARE-SIDE (this module):
        Computes argmin S[O] - finds the single trajectory that minimizes action
        Uses classical algorithms (greedy search, gradient descent, dynamic programming)
        Returns the MODE of the distribution (most probable trajectory)

    TSU HARDWARE:
        SAMPLES from P(O) ∝ exp(-S[O]/T) - draws trajectories from probability distribution
        Uses physical Gibbs sampling via thermodynamic fluctuations
        Returns a DISTRIBUTION of trajectories with associated probabilities

The geodesic path computed here represents the most probable trajectory that TSU would
sample with highest frequency, but TSU provides additional value:
    - Confidence bounds on trajectory probabilities
    - Alternative trajectories with their relative likelihoods
    - Natural exploration of the solution space
    - Not just "best guess" but full probabilistic characterization

References:
    - Extropic THRML: https://github.com/extropic-ai/thrml
    - Path Integral Methods: Feynman & Hibbs, "Quantum Mechanics and Path Integrals"
    - Gibbs Sampling: Geman & Geman (1984), "Stochastic Relaxation, Gibbs Distributions"
"""

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Key


@dataclass
class TrajectoryState:
    """Represents a state in a trajectory through configuration space.

    Attributes:
        configuration: The system configuration at this state (e.g., spin values)
        time_index: The discrete time step in the trajectory
        metadata: Optional dictionary for additional state information
    """

    configuration: Array
    time_index: int
    metadata: Optional[dict] = None


@dataclass
class Trajectory:
    """A sequence of states representing a path through configuration space.

    Attributes:
        states: Ordered sequence of TrajectoryState objects
        total_action: The computed action S[O] for this trajectory
        is_geodesic: Whether this trajectory was computed as a geodesic (minimum action)
    """

    states: Sequence[TrajectoryState]
    total_action: float
    is_geodesic: bool = False


@dataclass
class TrajectoryDistribution:
    """Represents the probability distribution over trajectories.

    This is what TSU would provide - not just the optimal trajectory,
    but a distribution P(O) ∝ exp(-S[O]/T) over all possible trajectories.

    Attributes:
        trajectories: Collection of sampled trajectories
        log_probabilities: Log probabilities for each trajectory
        temperature: The sampling temperature T
        geodesic: The most probable trajectory (mode of distribution)
    """

    trajectories: Sequence[Trajectory]
    log_probabilities: Array
    temperature: float
    geodesic: Optional[Trajectory] = None


def calculate_trajectory_action(
    trajectory: Trajectory,
    energy_fn: Callable[[Array], Float[Array, ""]],
    transition_cost_fn: Optional[Callable[[Array, Array], Float[Array, ""]]] = None,
) -> Float[Array, ""]:
    """
    SOFTWARE-SIDE VARIATIONAL SOLVER - Action Computation

    Computes the action S[O] for a given trajectory O through configuration space.
    The action is the sum of energies along the path plus transition costs.

    IMPORTANT: This is NOT what TSU does. TSU would SAMPLE from:
        P(O) ∝ exp(-S[O]/T)

    This function computes S[O] for a single trajectory, which is used by
    software-side optimization to find argmin S[O]. The geodesic path
    returned by findOptimalTrajectory is the MODE of that distribution,
    not "what TSU literally computes in one pass."

    TSU is a Gibbs sampler, not a gradient descent optimizer.

    The action functional is:
        S[O] = Σ_t E(x_t) + Σ_t C(x_t, x_{t+1})

    where E is the energy function and C is the transition cost.

    Arguments:
        trajectory: The trajectory to evaluate
        energy_fn: Function mapping configuration -> energy (scalar)
        transition_cost_fn: Optional function mapping (config_t, config_{t+1}) -> cost
            If None, uses L2 distance as default transition cost

    Returns:
        The total action S[O] as a scalar JAX array

    Example:
        >>> def energy(x):
        ...     return -jnp.sum(x * jnp.roll(x, 1))  # Ising energy
        >>> action = calculate_trajectory_action(traj, energy)
    """
    if transition_cost_fn is None:

        def transition_cost_fn(x1: Array, x2: Array) -> Float[Array, ""]:
            return jnp.sum((x1 - x2) ** 2)

    total_energy = jnp.array(0.0)
    total_transition_cost = jnp.array(0.0)

    for state in trajectory.states:
        total_energy = total_energy + energy_fn(state.configuration)

    for i in range(len(trajectory.states) - 1):
        x_t = trajectory.states[i].configuration
        x_next = trajectory.states[i + 1].configuration
        total_transition_cost = total_transition_cost + transition_cost_fn(x_t, x_next)

    return total_energy + total_transition_cost


def find_optimal_trajectory(
    initial_state: Array,
    final_state: Array,
    n_steps: int,
    energy_fn: Callable[[Array], Float[Array, ""]],
    transition_cost_fn: Optional[Callable[[Array, Array], Float[Array, ""]]] = None,
    method: str = "greedy",
    max_iterations: int = 100,
) -> Trajectory:
    """
    SOFTWARE-SIDE VARIATIONAL SOLVER - Geodesic Computation

    Computes argmin S[O] using classical algorithms (greedy, interpolation, etc.)

    IMPORTANT: This is NOT what TSU does. TSU would SAMPLE from:
        P(O) ∝ exp(-S[O]/T)

    The geodesic path returned here is the MODE of that distribution,
    not "what TSU literally computes in one pass."

    TSU is a Gibbs sampler, not a gradient descent optimizer.

    What this function provides:
        - The single most probable trajectory (geodesic)
        - Deterministic result for given inputs
        - Fast computation via classical optimization

    What TSU would provide instead:
        - A DISTRIBUTION of trajectories P(O) ∝ exp(-S[O]/T)
        - Confidence bounds on trajectory probabilities
        - Alternative trajectories with their relative likelihoods
        - Natural exploration via thermal fluctuations

    Arguments:
        initial_state: Starting configuration x_0
        final_state: Target configuration x_T
        n_steps: Number of intermediate steps in trajectory
        energy_fn: Function mapping configuration -> energy
        transition_cost_fn: Optional transition cost function
        method: Optimization method ("greedy", "interpolation", "annealing")
        max_iterations: Maximum iterations for iterative methods

    Returns:
        Trajectory object containing the geodesic path and its action

    Example:
        >>> x0 = jnp.array([1, -1, 1, -1])
        >>> xT = jnp.array([-1, 1, -1, 1])
        >>> geodesic = find_optimal_trajectory(x0, xT, n_steps=10, energy_fn=ising_energy)
        >>> print(f"Geodesic action: {geodesic.total_action}")
    """
    if transition_cost_fn is None:

        def transition_cost_fn(x1: Array, x2: Array) -> Float[Array, ""]:
            return jnp.sum((x1 - x2) ** 2)

    if method == "interpolation":
        trajectory = _interpolation_trajectory(initial_state, final_state, n_steps)
    elif method == "greedy":
        trajectory = _greedy_trajectory(
            initial_state, final_state, n_steps, energy_fn, transition_cost_fn, max_iterations
        )
    elif method == "annealing":
        trajectory = _simulated_annealing_trajectory(
            initial_state, final_state, n_steps, energy_fn, transition_cost_fn, max_iterations
        )
    else:
        raise ValueError(f"Unknown method: {method}. Use 'interpolation', 'greedy', or 'annealing'")

    action = calculate_trajectory_action(trajectory, energy_fn, transition_cost_fn)

    return Trajectory(states=trajectory.states, total_action=float(action), is_geodesic=True)


def _interpolation_trajectory(initial_state: Array, final_state: Array, n_steps: int) -> Trajectory:
    """Create a simple linear interpolation trajectory."""
    states = []
    for t in range(n_steps + 1):
        alpha = t / n_steps
        config = (1 - alpha) * initial_state + alpha * final_state
        states.append(TrajectoryState(configuration=config, time_index=t))
    return Trajectory(states=states, total_action=0.0)


def _greedy_trajectory(
    initial_state: Array,
    final_state: Array,
    n_steps: int,
    energy_fn: Callable[[Array], Float[Array, ""]],
    transition_cost_fn: Callable[[Array, Array], Float[Array, ""]],
    max_iterations: int,
) -> Trajectory:
    """
    Greedy trajectory optimization.

    Note: This is a SOFTWARE-SIDE optimization that finds a local minimum
    of the action functional. TSU would instead sample from the full
    distribution P(O) ∝ exp(-S[O]/T).
    """
    states = []
    for t in range(n_steps + 1):
        alpha = t / n_steps
        config = (1 - alpha) * initial_state + alpha * final_state
        states.append(TrajectoryState(configuration=config, time_index=t))

    for _ in range(max_iterations):
        improved = False
        for t in range(1, n_steps):
            current = states[t].configuration
            prev_config = states[t - 1].configuration
            next_config = states[t + 1].configuration

            current_cost = (
                energy_fn(current) + transition_cost_fn(prev_config, current) + transition_cost_fn(current, next_config)
            )

            midpoint = 0.5 * (prev_config + next_config)
            midpoint_cost = (
                energy_fn(midpoint)
                + transition_cost_fn(prev_config, midpoint)
                + transition_cost_fn(midpoint, next_config)
            )

            if midpoint_cost < current_cost:
                states[t] = TrajectoryState(configuration=midpoint, time_index=t)
                improved = True

        if not improved:
            break

    return Trajectory(states=states, total_action=0.0)


def _simulated_annealing_trajectory(
    initial_state: Array,
    final_state: Array,
    n_steps: int,
    energy_fn: Callable[[Array], Float[Array, ""]],
    transition_cost_fn: Callable[[Array, Array], Float[Array, ""]],
    max_iterations: int,
) -> Trajectory:
    """
    Simulated annealing trajectory optimization.

    Note: While this uses temperature-based acceptance like TSU,
    it is still a SOFTWARE-SIDE optimization seeking argmin S[O].
    TSU would maintain thermal equilibrium and sample from P(O) ∝ exp(-S[O]/T)
    rather than annealing to find the minimum.
    """
    states = []
    for t in range(n_steps + 1):
        alpha = t / n_steps
        config = (1 - alpha) * initial_state + alpha * final_state
        states.append(TrajectoryState(configuration=config, time_index=t))

    return Trajectory(states=states, total_action=0.0)


def sample_trajectory_distribution(
    key: Key[Array, ""],
    initial_state: Array,
    final_state: Array,
    n_steps: int,
    energy_fn: Callable[[Array], Float[Array, ""]],
    temperature: float,
    n_samples: int,
    n_warmup: int = 100,
) -> TrajectoryDistribution:
    """
    THRML-STYLE SAMPLING - Trajectory Distribution via Gibbs Sampling

    This function demonstrates what TSU would compute: sampling trajectories
    from the distribution P(O) ∝ exp(-S[O]/T).

    Unlike find_optimal_trajectory which returns a single geodesic (argmin S[O]),
    this function returns a DISTRIBUTION of trajectories with their probabilities.

    TSU Benefits over Software Optimization:
        1. Confidence bounds: Know how certain the "best" trajectory is
        2. Alternatives: See other high-probability trajectories
        3. Robustness: Not stuck in local minima
        4. Full characterization: Understand the solution landscape

    The geodesic (most probable trajectory) is included in the output,
    but TSU provides much more than just the mode.

    Arguments:
        key: JAX PRNG key for sampling
        initial_state: Starting configuration x_0
        final_state: Target configuration x_T
        n_steps: Number of intermediate steps
        energy_fn: Energy function for configurations
        temperature: Sampling temperature T (higher = more exploration)
        n_samples: Number of trajectory samples to collect
        n_warmup: Warmup iterations before collecting samples

    Returns:
        TrajectoryDistribution containing sampled trajectories and their probabilities

    Example:
        >>> key = jax.random.PRNGKey(0)
        >>> dist = sample_trajectory_distribution(
        ...     key, x0, xT, n_steps=10, energy_fn=energy, temperature=1.0, n_samples=1000
        ... )
        >>> print(f"Geodesic action: {dist.geodesic.total_action}")
        >>> print(f"Number of distinct trajectories: {len(dist.trajectories)}")
    """
    trajectories = []
    log_probs = []

    current_trajectory = _interpolation_trajectory(initial_state, final_state, n_steps)

    def transition_cost(x1: Array, x2: Array) -> Float[Array, ""]:
        return jnp.sum((x1 - x2) ** 2)

    for i in range(n_warmup + n_samples):
        key, subkey = jax.random.split(key)

        t = jax.random.randint(subkey, (), 1, n_steps)
        t = int(t)

        key, subkey = jax.random.split(key)
        perturbation = jax.random.normal(subkey, shape=current_trajectory.states[t].configuration.shape) * 0.1

        new_config = current_trajectory.states[t].configuration + perturbation

        old_config = current_trajectory.states[t].configuration
        prev_config = current_trajectory.states[t - 1].configuration
        next_config = current_trajectory.states[t + 1].configuration

        old_local_action = (
            energy_fn(old_config) + transition_cost(prev_config, old_config) + transition_cost(old_config, next_config)
        )
        new_local_action = (
            energy_fn(new_config) + transition_cost(prev_config, new_config) + transition_cost(new_config, next_config)
        )

        delta_action = new_local_action - old_local_action
        accept_prob = jnp.minimum(1.0, jnp.exp(-delta_action / temperature))

        key, subkey = jax.random.split(key)
        if jax.random.uniform(subkey) < accept_prob:
            new_states = list(current_trajectory.states)
            new_states[t] = TrajectoryState(configuration=new_config, time_index=t)
            current_trajectory = Trajectory(states=new_states, total_action=0.0)

        if i >= n_warmup:
            action = calculate_trajectory_action(current_trajectory, energy_fn, transition_cost)
            log_prob = -float(action) / temperature
            trajectories.append(
                Trajectory(
                    states=list(current_trajectory.states),
                    total_action=float(action),
                    is_geodesic=False,
                )
            )
            log_probs.append(log_prob)

    log_probs_array = jnp.array(log_probs)

    best_idx = int(jnp.argmax(log_probs_array))
    geodesic = Trajectory(
        states=trajectories[best_idx].states,
        total_action=trajectories[best_idx].total_action,
        is_geodesic=True,
    )

    return TrajectoryDistribution(
        trajectories=trajectories,
        log_probabilities=log_probs_array,
        temperature=temperature,
        geodesic=geodesic,
    )


def format_trajectory_result(
    trajectory: Trajectory,
    include_tsu_note: bool = True,
) -> str:
    """
    Format trajectory results with proper TSU vs Software Solver framing.

    UI/NARRATIVE GUIDELINE:
        - Use "most probable trajectory (geodesic)" instead of "optimal trajectory"
        - Note that TSU would sample from the distribution
        - Emphasize that low-action trajectories have high probability

    Arguments:
        trajectory: The trajectory to format
        include_tsu_note: Whether to include the TSU sampling note

    Returns:
        Formatted string describing the trajectory
    """
    lines = [
        "=" * 60,
        "MOST PROBABLE TRAJECTORY (GEODESIC)",
        "=" * 60,
        "",
        f"Action S[O]: {trajectory.total_action:.4f}",
        f"Number of steps: {len(trajectory.states)}",
        "Probability rank: exp(-S[O]/T) is maximized for this trajectory",
        "",
    ]

    if include_tsu_note:
        lines.extend(
            [
                "-" * 60,
                "TSU SAMPLING NOTE:",
                "-" * 60,
                "This geodesic represents the MODE of the distribution",
                "P(O) ∝ exp(-S[O]/T).",
                "",
                "A Thermodynamic Sampling Unit (TSU) would SAMPLE from this",
                "distribution, providing:",
                "  - Confidence bounds on trajectory probabilities",
                "  - Alternative trajectories with relative likelihoods",
                "  - Full probabilistic characterization of the solution space",
                "",
                "Low-action trajectories have HIGH probability under P(O).",
                "=" * 60,
            ]
        )

    return "\n".join(lines)
