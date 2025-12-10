"""Physics View module for thermodynamic visualization and analysis.

This module provides utilities for visualizing the energy-probability correspondence
in thermodynamic systems, including:
- Energy-side math functions (P ↔ E correspondence)
- Anisotropy detection for TSU-friendliness assessment
- Visualization components for energy landscapes

Theoretical Foundation:
- P ↔ E correspondence: E_i = -ln(P_i), high probability = low energy (valley)
- Partition function: Z = Σ exp(-βE_i)
- Free energy: F = -T·ln(Z) = E - T·S (what TSU minimizes)
- Anisotropy: Rugged landscape with infinite barriers → TSU freezes
"""

from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple

import jax.numpy as jnp
from jaxtyping import Array, Float


# =============================================================================
# Energy-Side Math Functions
# =============================================================================


def probability_to_energy(p: Float[Array, "..."]) -> Float[Array, "..."]:
    r"""Convert probability to energy using the Boltzmann relation.

    The energy-probability correspondence is given by:
    $$E_i = -\ln(P_i)$$

    High probability corresponds to low energy (valley in the energy landscape).

    **Arguments:**

    - `p`: Probability values. Must be in range (0, 1].

    **Returns:**

    Energy values corresponding to the input probabilities.

    **Example:**

    ```python
    import jax.numpy as jnp
    from thrml.physics_view import probability_to_energy

    probs = jnp.array([0.5, 0.3, 0.2])
    energies = probability_to_energy(probs)
    # Higher probability → lower energy
    ```
    """
    # Clip to avoid log(0) = -inf
    p_safe = jnp.clip(p, 1e-10, 1.0)
    return -jnp.log(p_safe)


def energy_to_probability(
    energy: Float[Array, "..."], temperature: Float[Array, ""], partition_function: Float[Array, ""]
) -> Float[Array, "..."]:
    r"""Convert energy to probability using the Boltzmann distribution.

    The Boltzmann distribution gives:
    $$P_i = \frac{e^{-E_i / T}}{Z}$$

    where $T$ is temperature and $Z$ is the partition function.

    **Arguments:**

    - `energy`: Energy values.
    - `temperature`: Temperature parameter (T). Must be positive.
    - `partition_function`: Partition function (Z). Must be positive.

    **Returns:**

    Probability values corresponding to the input energies.

    **Example:**

    ```python
    import jax.numpy as jnp
    from thrml.physics_view import energy_to_probability, calculate_partition_function

    energies = jnp.array([1.0, 2.0, 3.0])
    T = jnp.array(1.0)
    Z = calculate_partition_function(energies, T)
    probs = energy_to_probability(energies, T, Z)
    ```
    """
    beta = 1.0 / jnp.clip(temperature, 1e-10, None)
    return jnp.exp(-beta * energy) / partition_function


def calculate_partition_function(energies: Array, temperature: Array) -> Array:
    r"""Calculate the partition function for a set of energy levels.

    The partition function is:
    $$Z = \sum_i e^{-\beta E_i}$$

    where $\beta = 1/T$ is the inverse temperature.

    **Arguments:**

    - `energies`: Array of energy values for each state.
    - `temperature`: Temperature parameter (T). Must be positive.

    **Returns:**

    The partition function Z as a scalar.

    **Example:**

    ```python
    import jax.numpy as jnp
    from thrml.physics_view import calculate_partition_function

    energies = jnp.array([0.0, 1.0, 2.0])
    T = jnp.array(1.0)
    Z = calculate_partition_function(energies, T)
    ```
    """
    beta = 1.0 / jnp.clip(temperature, 1e-10, None)
    return jnp.sum(jnp.exp(-beta * energies))


def calculate_free_energy(energies: Array, temperature: Array) -> Array:
    r"""Calculate the Helmholtz free energy.

    The free energy is:
    $$F = -T \ln(Z)$$

    This is what TSU (Thermodynamic Sampling Unit) minimizes during sampling.
    It represents the balance between energy minimization and entropy maximization.

    **Arguments:**

    - `energies`: Array of energy values for each state.
    - `temperature`: Temperature parameter (T). Must be positive.

    **Returns:**

    The free energy F as a scalar.

    **Example:**

    ```python
    import jax.numpy as jnp
    from thrml.physics_view import calculate_free_energy

    energies = jnp.array([0.0, 1.0, 2.0])
    T = jnp.array(1.0)
    F = calculate_free_energy(energies, T)
    ```
    """
    Z = calculate_partition_function(energies, temperature)
    return -temperature * jnp.log(Z)


def posteriors_to_energy_landscape(posteriors: Array) -> Array:
    r"""Convert posterior probabilities to an energy landscape.

    This function transforms a probability distribution (e.g., disease posteriors
    from a diagnostic model) into an energy landscape representation.

    The transformation uses:
    $$E_i = -\ln(P_i)$$

    **Arguments:**

    - `posteriors`: Posterior probability distribution. Should sum to 1.

    **Returns:**

    Energy landscape where lower energy = higher probability.

    **Example:**

    ```python
    import jax.numpy as jnp
    from thrml.physics_view import posteriors_to_energy_landscape

    # Disease posteriors from a diagnostic model
    posteriors = jnp.array([0.6, 0.25, 0.1, 0.05])
    energy_landscape = posteriors_to_energy_landscape(posteriors)
    # Most likely disease has lowest energy
    ```
    """
    return probability_to_energy(posteriors)


# =============================================================================
# Anisotropy Detection
# =============================================================================


class AnisotropyZone(Enum):
    """Color-coded zones for TSU-friendliness based on anisotropy index.

    - GREEN: Low anisotropy (<0.3) - TSU-friendly, smooth landscape
    - YELLOW: Medium anisotropy (0.3-0.6) - Moderate ruggedness
    - RED: High anisotropy (>0.6) - TSU may freeze, rugged landscape
    """

    GREEN = "green"
    YELLOW = "yellow"
    RED = "red"


@dataclass
class AnisotropyThresholds:
    """Thresholds for anisotropy zone classification.

    **Attributes:**

    - `green_max`: Maximum anisotropy for GREEN zone (default: 0.3)
    - `yellow_max`: Maximum anisotropy for YELLOW zone (default: 0.6)
    """

    green_max: float = 0.3
    yellow_max: float = 0.6


class AnisotropyResult(NamedTuple):
    """Result of anisotropy calculation.

    **Attributes:**

    - `index`: The anisotropy index value (0 to 1+)
    - `zone`: The color-coded zone (GREEN, YELLOW, or RED)
    - `ruggedness`: Variance-based ruggedness metric
    - `manhattan_score`: Manhattan geometry detection score
    - `tsu_friendly`: Whether the landscape is TSU-friendly
    """

    index: Float[Array, ""]
    zone: AnisotropyZone
    ruggedness: Float[Array, ""]
    manhattan_score: Float[Array, ""]
    tsu_friendly: bool


def _calculate_ruggedness(energies: Array) -> Array:
    """Calculate variance-based ruggedness metric.

    Ruggedness measures how "bumpy" the energy landscape is.
    Higher variance in energy differences indicates a more rugged landscape.

    **Arguments:**

    - `energies`: Array of energy values.

    **Returns:**

    Normalized ruggedness score (0 = flat, higher = more rugged).
    """
    if energies.shape[0] < 2:
        return jnp.array(0.0)

    # Calculate energy differences between adjacent states
    energy_diffs = jnp.diff(jnp.sort(energies))

    # Variance of differences indicates ruggedness
    variance = jnp.var(energy_diffs)

    # Normalize by mean energy scale
    mean_energy = jnp.mean(jnp.abs(energies))
    normalized_ruggedness = variance / jnp.clip(mean_energy**2, 1e-10, None)

    return normalized_ruggedness


def _calculate_manhattan_score(posteriors: Array) -> Array:
    """Calculate Manhattan geometry detection score.

    Manhattan geometry indicates axis-aligned findings where the probability
    mass is concentrated along specific dimensions. This is detected by
    measuring how "peaked" the distribution is.

    A high Manhattan score indicates the distribution is concentrated
    on few states (axis-aligned), which can create barriers in the
    energy landscape.

    **Arguments:**

    - `posteriors`: Posterior probability distribution.

    **Returns:**

    Manhattan score (0 = uniform, 1 = single peak).
    """
    n = posteriors.shape[0]
    if n < 2:
        return jnp.array(0.0)

    # Standard Gini coefficient calculation
    # Sort probabilities in ascending order
    sorted_probs = jnp.sort(posteriors)

    # Gini = (2 * sum(i * x_i) - (n+1) * sum(x_i)) / (n * sum(x_i))
    # where i is 1-indexed rank
    # Cast indices to float32 to match sorted_probs dtype for JAX strict mode
    indices = jnp.arange(1, n + 1, dtype=jnp.float32)
    total = jnp.sum(posteriors)

    # Avoid division by zero
    total_safe = jnp.clip(total, 1e-10, None)

    # Cast n to float for consistent dtype
    n_float = jnp.float32(n)
    gini = (2.0 * jnp.sum(indices * sorted_probs) - (n_float + 1) * total) / (n_float * total_safe)

    return jnp.clip(gini, 0.0, 1.0)


def calculate_anisotropy_index(
    energies: Array,
    posteriors: Array,
    thresholds: AnisotropyThresholds | None = None,
) -> AnisotropyResult:
    """Calculate the anisotropy index for TSU-friendliness assessment.

    The anisotropy index combines:
    1. Variance-based ruggedness metric - measures energy landscape bumpiness
    2. Manhattan geometry detection - measures axis-aligned concentration

    A rugged landscape with infinite barriers causes TSU to freeze,
    making it unsuitable for thermodynamic sampling.

    **Arguments:**

    - `energies`: Energy values for each state.
    - `posteriors`: Posterior probability distribution.
    - `thresholds`: Optional custom thresholds for zone classification.

    **Returns:**

    AnisotropyResult containing the index, zone, and component metrics.

    **Example:**

    ```python
    import jax.numpy as jnp
    from thrml.physics_view import calculate_anisotropy_index, posteriors_to_energy_landscape

    posteriors = jnp.array([0.6, 0.25, 0.1, 0.05])
    energies = posteriors_to_energy_landscape(posteriors)
    result = calculate_anisotropy_index(energies, posteriors)

    print(f"Anisotropy: {result.index:.2f}")
    print(f"Zone: {result.zone.value}")
    print(f"TSU-friendly: {result.tsu_friendly}")
    ```
    """
    if thresholds is None:
        thresholds = AnisotropyThresholds()

    # Calculate component metrics
    ruggedness = _calculate_ruggedness(energies)
    manhattan_score = _calculate_manhattan_score(posteriors)

    # Combine into anisotropy index (weighted average)
    # Ruggedness is more important for TSU behavior
    index = 0.6 * ruggedness + 0.4 * manhattan_score

    # Determine zone
    index_val = float(index)
    if index_val < thresholds.green_max:
        zone = AnisotropyZone.GREEN
        tsu_friendly = True
    elif index_val < thresholds.yellow_max:
        zone = AnisotropyZone.YELLOW
        tsu_friendly = True  # Still usable but with caution
    else:
        zone = AnisotropyZone.RED
        tsu_friendly = False

    return AnisotropyResult(
        index=index,
        zone=zone,
        ruggedness=ruggedness,
        manhattan_score=manhattan_score,
        tsu_friendly=tsu_friendly,
    )


# =============================================================================
# Visualization Data Structures
# =============================================================================


class EnergyBarChartData(NamedTuple):
    """Data for rendering an energy bar chart.

    **Attributes:**

    - `labels`: Labels for each state (e.g., disease names)
    - `energies`: Energy values for each state
    - `probabilities`: Corresponding probabilities
    - `colors`: Optional color values for each bar
    """

    labels: list[str]
    energies: Array
    probabilities: Array
    colors: list[str] | None = None


class EnergyHeatmap2DData(NamedTuple):
    """Data for rendering a 2D energy landscape heatmap.

    **Attributes:**

    - `x_values`: X-axis values (e.g., first principal component)
    - `y_values`: Y-axis values (e.g., second principal component)
    - `energy_grid`: 2D grid of energy values
    - `x_label`: Label for X-axis
    - `y_label`: Label for Y-axis
    """

    x_values: Array
    y_values: Array
    energy_grid: Array
    x_label: str = "Dimension 1"
    y_label: str = "Dimension 2"


class ProbabilityEnergyTableData(NamedTuple):
    """Data for rendering a side-by-side probability-energy table.

    **Attributes:**

    - `labels`: Labels for each state
    - `probabilities`: Probability values
    - `energies`: Energy values
    - `ranks`: Rank by probability (1 = highest)
    """

    labels: list[str]
    probabilities: Array
    energies: Array
    ranks: list[int]


def create_energy_bar_chart_data(
    labels: list[str],
    posteriors: Array,
    color_by_rank: bool = True,
) -> EnergyBarChartData:
    """Create data for an energy bar chart visualization.

    **Arguments:**

    - `labels`: Labels for each state (e.g., disease names).
    - `posteriors`: Posterior probability distribution.
    - `color_by_rank`: If True, color bars by probability rank.

    **Returns:**

    EnergyBarChartData ready for rendering.

    **Example:**

    ```python
    import jax.numpy as jnp
    from thrml.physics_view import create_energy_bar_chart_data

    labels = ["Disease A", "Disease B", "Disease C"]
    posteriors = jnp.array([0.6, 0.3, 0.1])
    chart_data = create_energy_bar_chart_data(labels, posteriors)
    ```
    """
    energies = posteriors_to_energy_landscape(posteriors)

    colors = None
    if color_by_rank:
        # Color gradient from green (low energy) to red (high energy)
        n = len(labels)
        sorted_indices = jnp.argsort(energies)
        colors = [""] * n
        color_palette = ["#2ecc71", "#27ae60", "#f1c40f", "#e67e22", "#e74c3c"]
        for rank, idx in enumerate(sorted_indices):
            color_idx = min(rank * len(color_palette) // n, len(color_palette) - 1)
            colors[int(idx)] = color_palette[color_idx]

    return EnergyBarChartData(
        labels=labels,
        energies=energies,
        probabilities=posteriors,
        colors=colors,
    )


def create_probability_energy_table_data(
    labels: list[str],
    posteriors: Array,
) -> ProbabilityEnergyTableData:
    """Create data for a probability-energy comparison table.

    **Arguments:**

    - `labels`: Labels for each state.
    - `posteriors`: Posterior probability distribution.

    **Returns:**

    ProbabilityEnergyTableData ready for rendering.

    **Example:**

    ```python
    import jax.numpy as jnp
    from thrml.physics_view import create_probability_energy_table_data

    labels = ["Disease A", "Disease B", "Disease C"]
    posteriors = jnp.array([0.6, 0.3, 0.1])
    table_data = create_probability_energy_table_data(labels, posteriors)
    ```
    """
    energies = posteriors_to_energy_landscape(posteriors)

    # Calculate ranks (1 = highest probability = lowest energy)
    sorted_indices = jnp.argsort(-posteriors)  # Descending order
    ranks = [0] * len(labels)
    for rank, idx in enumerate(sorted_indices):
        ranks[int(idx)] = rank + 1

    return ProbabilityEnergyTableData(
        labels=labels,
        probabilities=posteriors,
        energies=energies,
        ranks=ranks,
    )


# =============================================================================
# Anisotropy Indicator
# =============================================================================


class AnisotropyIndicatorData(NamedTuple):
    """Data for rendering the anisotropy indicator with TSU narrative.

    **Attributes:**

    - `result`: The anisotropy calculation result
    - `narrative`: Human-readable narrative about TSU applicability
    - `recommendation`: Recommendation for TSU usage
    """

    result: AnisotropyResult
    narrative: str
    recommendation: str


def create_anisotropy_indicator_data(
    energies: Array,
    posteriors: Array,
    thresholds: AnisotropyThresholds | None = None,
) -> AnisotropyIndicatorData:
    """Create data for the anisotropy indicator with TSU-focused narrative.

    The narrative explains the implications of the anisotropy index for
    Thermodynamic Sampling Unit (TSU) hardware applicability.

    **Arguments:**

    - `energies`: Energy values for each state.
    - `posteriors`: Posterior probability distribution.
    - `thresholds`: Optional custom thresholds.

    **Returns:**

    AnisotropyIndicatorData with narrative and recommendation.

    **Example:**

    ```python
    import jax.numpy as jnp
    from thrml.physics_view import (
        create_anisotropy_indicator_data,
        posteriors_to_energy_landscape
    )

    posteriors = jnp.array([0.6, 0.25, 0.1, 0.05])
    energies = posteriors_to_energy_landscape(posteriors)
    indicator = create_anisotropy_indicator_data(energies, posteriors)

    print(indicator.narrative)
    print(indicator.recommendation)
    ```
    """
    result = calculate_anisotropy_index(energies, posteriors, thresholds)

    # Generate narrative based on zone
    if result.zone == AnisotropyZone.GREEN:
        narrative = (
            "The energy landscape is smooth with low anisotropy. "
            "TSU hardware can efficiently explore this landscape through "
            "thermal fluctuations, finding the minimum free energy state. "
            "The probability distribution maps cleanly to energy valleys."
        )
        recommendation = (
            "Excellent TSU compatibility. The thermodynamic sampler will "
            "converge quickly to the correct posterior distribution."
        )
    elif result.zone == AnisotropyZone.YELLOW:
        narrative = (
            "The energy landscape shows moderate ruggedness. "
            "TSU hardware can still navigate this landscape, but may require "
            "careful temperature annealing to avoid local minima. "
            "Some probability mass is concentrated in specific regions."
        )
        recommendation = (
            "Good TSU compatibility with caveats. Consider using temperature "
            "annealing or multiple sampling chains for robust results."
        )
    else:  # RED
        narrative = (
            "The energy landscape is highly anisotropic with rugged barriers. "
            "TSU hardware may freeze in local minima, unable to explore the "
            "full state space. The Manhattan-like geometry creates infinite "
            "barriers that block thermal transitions."
        )
        recommendation = (
            "Limited TSU compatibility. Consider alternative sampling methods "
            "or problem reformulation to smooth the energy landscape."
        )

    return AnisotropyIndicatorData(
        result=result,
        narrative=narrative,
        recommendation=recommendation,
    )


# =============================================================================
# View Toggle and Controls
# =============================================================================


class ViewMode(Enum):
    """View modes for switching between Clinical and Physics perspectives."""

    CLINICAL = "clinical"
    PHYSICS = "physics"


@dataclass
class ViewToggleState:
    """State for the Clinical/Physics view toggle.

    **Attributes:**

    - `current_mode`: Currently active view mode
    - `clinical_label`: Label for clinical view (default: "Clinical View")
    - `physics_label`: Label for physics view (default: "Physics View")
    """

    current_mode: ViewMode = ViewMode.CLINICAL
    clinical_label: str = "Clinical View"
    physics_label: str = "Physics View"

    def toggle(self) -> "ViewToggleState":
        """Toggle between Clinical and Physics views."""
        new_mode = ViewMode.PHYSICS if self.current_mode == ViewMode.CLINICAL else ViewMode.CLINICAL
        return ViewToggleState(
            current_mode=new_mode,
            clinical_label=self.clinical_label,
            physics_label=self.physics_label,
        )


@dataclass
class TemperatureSliderState:
    """State for the temperature control slider.

    **Attributes:**

    - `value`: Current temperature value
    - `min_value`: Minimum allowed temperature
    - `max_value`: Maximum allowed temperature
    - `step`: Step size for slider
    - `label`: Display label
    """

    value: float = 1.0
    min_value: float = 0.01
    max_value: float = 10.0
    step: float = 0.01
    label: str = "Temperature (T)"

    def set_value(self, new_value: float) -> "TemperatureSliderState":
        """Set a new temperature value, clamped to valid range."""
        clamped = max(self.min_value, min(self.max_value, new_value))
        return TemperatureSliderState(
            value=clamped,
            min_value=self.min_value,
            max_value=self.max_value,
            step=self.step,
            label=self.label,
        )


@dataclass
class ThresholdSlidersState:
    """State for anisotropy threshold control sliders.

    **Attributes:**

    - `green_threshold`: Threshold for GREEN zone (default: 0.3)
    - `yellow_threshold`: Threshold for YELLOW zone (default: 0.6)
    - `min_value`: Minimum threshold value
    - `max_value`: Maximum threshold value
    """

    green_threshold: float = 0.3
    yellow_threshold: float = 0.6
    min_value: float = 0.0
    max_value: float = 1.0

    def set_green_threshold(self, value: float) -> "ThresholdSlidersState":
        """Set green threshold, ensuring it's less than yellow."""
        clamped = max(self.min_value, min(self.yellow_threshold - 0.01, value))
        return ThresholdSlidersState(
            green_threshold=clamped,
            yellow_threshold=self.yellow_threshold,
            min_value=self.min_value,
            max_value=self.max_value,
        )

    def set_yellow_threshold(self, value: float) -> "ThresholdSlidersState":
        """Set yellow threshold, ensuring it's greater than green."""
        clamped = max(self.green_threshold + 0.01, min(self.max_value, value))
        return ThresholdSlidersState(
            green_threshold=self.green_threshold,
            yellow_threshold=clamped,
            min_value=self.min_value,
            max_value=self.max_value,
        )

    def to_anisotropy_thresholds(self) -> AnisotropyThresholds:
        """Convert to AnisotropyThresholds for use in calculations."""
        return AnisotropyThresholds(
            green_max=self.green_threshold,
            yellow_max=self.yellow_threshold,
        )


# =============================================================================
# Thermodynamic Controls Bundle
# =============================================================================


@dataclass
class ThermodynamicControlsState:
    """Combined state for all thermodynamic controls.

    **Attributes:**

    - `temperature`: Temperature slider state
    - `thresholds`: Threshold sliders state
    - `view_toggle`: View toggle state
    """

    temperature: TemperatureSliderState
    thresholds: ThresholdSlidersState
    view_toggle: ViewToggleState

    @classmethod
    def default(cls) -> "ThermodynamicControlsState":
        """Create default thermodynamic controls state."""
        return cls(
            temperature=TemperatureSliderState(),
            thresholds=ThresholdSlidersState(),
            view_toggle=ViewToggleState(),
        )
