"""Tests for the physics_view module."""

import unittest

import jax.numpy as jnp

from thrml.physics_view import (
    AnisotropyThresholds,
    AnisotropyZone,
    TemperatureSliderState,
    ThermodynamicControlsState,
    ThresholdSlidersState,
    ViewMode,
    ViewToggleState,
    calculate_anisotropy_index,
    calculate_free_energy,
    calculate_partition_function,
    create_anisotropy_indicator_data,
    create_energy_bar_chart_data,
    create_probability_energy_table_data,
    energy_to_probability,
    posteriors_to_energy_landscape,
    probability_to_energy,
)


class TestEnergyMathFunctions(unittest.TestCase):
    """Tests for energy-side math functions."""

    def test_probability_to_energy_basic(self):
        """Test basic probability to energy conversion."""
        probs = jnp.array([0.5, 0.25, 0.125])
        energies = probability_to_energy(probs)

        # E = -ln(P), so higher probability = lower energy
        self.assertTrue(energies[0] < energies[1] < energies[2])

        # Check specific values
        expected = -jnp.log(probs)
        self.assertTrue(jnp.allclose(energies, expected, atol=1e-6))

    def test_probability_to_energy_edge_cases(self):
        """Test edge cases for probability to energy conversion."""
        # Very small probability (should not produce inf)
        small_prob = jnp.array([1e-15])
        energy = probability_to_energy(small_prob)
        self.assertTrue(jnp.isfinite(energy[0]))

        # Probability of 1 should give energy of 0
        one_prob = jnp.array([1.0])
        energy = probability_to_energy(one_prob)
        self.assertTrue(jnp.allclose(energy, jnp.array([0.0]), atol=1e-6))

    def test_calculate_partition_function(self):
        """Test partition function calculation."""
        energies = jnp.array([0.0, 1.0, 2.0])
        T = jnp.array(1.0)

        Z = calculate_partition_function(energies, T)

        # Z = exp(-0) + exp(-1) + exp(-2) = 1 + e^-1 + e^-2
        expected = jnp.exp(0.0) + jnp.exp(-1.0) + jnp.exp(-2.0)
        self.assertTrue(jnp.allclose(Z, expected, atol=1e-6))

    def test_calculate_partition_function_temperature_scaling(self):
        """Test that partition function scales correctly with temperature."""
        energies = jnp.array([0.0, 1.0, 2.0])

        # At high temperature, all states become equally likely
        Z_high_T = calculate_partition_function(energies, jnp.array(100.0))
        # At low temperature, only lowest energy state matters
        Z_low_T = calculate_partition_function(energies, jnp.array(0.1))

        # High T should give Z closer to n (uniform)
        # Low T should give Z closer to 1 (only ground state)
        self.assertTrue(Z_high_T > Z_low_T)

    def test_energy_to_probability(self):
        """Test energy to probability conversion."""
        energies = jnp.array([0.0, 1.0, 2.0])
        T = jnp.array(1.0)
        Z = calculate_partition_function(energies, T)

        probs = energy_to_probability(energies, T, Z)

        # Probabilities should sum to 1
        self.assertTrue(jnp.allclose(jnp.sum(probs), 1.0, atol=1e-6))

        # Lower energy = higher probability
        self.assertTrue(probs[0] > probs[1] > probs[2])

    def test_energy_probability_roundtrip(self):
        """Test that P -> E -> P roundtrip preserves distribution."""
        original_probs = jnp.array([0.5, 0.3, 0.2])
        T = jnp.array(1.0)

        # Convert to energies
        energies = probability_to_energy(original_probs)

        # Convert back to probabilities
        Z = calculate_partition_function(energies, T)
        recovered_probs = energy_to_probability(energies, T, Z)

        # Should recover original distribution
        self.assertTrue(jnp.allclose(original_probs, recovered_probs, atol=1e-6))

    def test_calculate_free_energy(self):
        """Test free energy calculation."""
        energies = jnp.array([0.0, 1.0, 2.0])
        T = jnp.array(1.0)

        F = calculate_free_energy(energies, T)

        # F = -T * ln(Z)
        Z = calculate_partition_function(energies, T)
        expected = -T * jnp.log(Z)
        self.assertTrue(jnp.allclose(F, expected, atol=1e-6))

    def test_posteriors_to_energy_landscape(self):
        """Test conversion of posteriors to energy landscape."""
        posteriors = jnp.array([0.6, 0.25, 0.1, 0.05])
        energies = posteriors_to_energy_landscape(posteriors)

        # Most likely state should have lowest energy
        self.assertEqual(jnp.argmin(energies), jnp.argmax(posteriors))

        # Energies should be -ln(P)
        expected = -jnp.log(posteriors)
        self.assertTrue(jnp.allclose(energies, expected, atol=1e-6))


class TestAnisotropyDetection(unittest.TestCase):
    """Tests for anisotropy detection functions."""

    def test_calculate_anisotropy_uniform_distribution(self):
        """Test anisotropy for uniform distribution (should be low)."""
        n = 10
        posteriors = jnp.ones(n) / n
        energies = posteriors_to_energy_landscape(posteriors)

        result = calculate_anisotropy_index(energies, posteriors)

        # Uniform distribution should have low anisotropy
        self.assertTrue(result.index < 0.3)
        self.assertEqual(result.zone, AnisotropyZone.GREEN)
        self.assertTrue(result.tsu_friendly)

    def test_calculate_anisotropy_peaked_distribution(self):
        """Test anisotropy for highly peaked distribution."""
        posteriors = jnp.array([0.99, 0.005, 0.003, 0.002])
        energies = posteriors_to_energy_landscape(posteriors)

        result = calculate_anisotropy_index(energies, posteriors)

        # Peaked distribution should have higher Manhattan score
        self.assertTrue(result.manhattan_score > 0.5)

    def test_anisotropy_zone_thresholds(self):
        """Test that zone classification respects thresholds."""
        posteriors = jnp.array([0.5, 0.3, 0.2])
        energies = posteriors_to_energy_landscape(posteriors)

        # Custom thresholds
        thresholds = AnisotropyThresholds(green_max=0.1, yellow_max=0.2)
        result = calculate_anisotropy_index(energies, posteriors, thresholds)

        # Result should respect custom thresholds
        if float(result.index) < 0.1:
            self.assertEqual(result.zone, AnisotropyZone.GREEN)
        elif float(result.index) < 0.2:
            self.assertEqual(result.zone, AnisotropyZone.YELLOW)
        else:
            self.assertEqual(result.zone, AnisotropyZone.RED)

    def test_anisotropy_result_components(self):
        """Test that anisotropy result contains all components."""
        posteriors = jnp.array([0.4, 0.3, 0.2, 0.1])
        energies = posteriors_to_energy_landscape(posteriors)

        result = calculate_anisotropy_index(energies, posteriors)

        # Check all components are present and valid
        self.assertTrue(jnp.isfinite(result.index))
        self.assertTrue(jnp.isfinite(result.ruggedness))
        self.assertTrue(jnp.isfinite(result.manhattan_score))
        self.assertIn(result.zone, [AnisotropyZone.GREEN, AnisotropyZone.YELLOW, AnisotropyZone.RED])
        self.assertIsInstance(result.tsu_friendly, bool)


class TestVisualizationDataStructures(unittest.TestCase):
    """Tests for visualization data structure creation."""

    def test_create_energy_bar_chart_data(self):
        """Test energy bar chart data creation."""
        labels = ["Disease A", "Disease B", "Disease C"]
        posteriors = jnp.array([0.6, 0.3, 0.1])

        chart_data = create_energy_bar_chart_data(labels, posteriors)

        self.assertEqual(chart_data.labels, labels)
        self.assertEqual(len(chart_data.energies), 3)
        self.assertEqual(len(chart_data.probabilities), 3)
        self.assertTrue(jnp.allclose(chart_data.probabilities, posteriors))

        # Colors should be assigned
        self.assertIsNotNone(chart_data.colors)
        self.assertEqual(len(chart_data.colors), 3)

    def test_create_energy_bar_chart_data_no_colors(self):
        """Test energy bar chart data without color assignment."""
        labels = ["A", "B"]
        posteriors = jnp.array([0.7, 0.3])

        chart_data = create_energy_bar_chart_data(labels, posteriors, color_by_rank=False)

        self.assertIsNone(chart_data.colors)

    def test_create_probability_energy_table_data(self):
        """Test probability-energy table data creation."""
        labels = ["State 1", "State 2", "State 3"]
        posteriors = jnp.array([0.2, 0.5, 0.3])

        table_data = create_probability_energy_table_data(labels, posteriors)

        self.assertEqual(table_data.labels, labels)
        self.assertEqual(len(table_data.probabilities), 3)
        self.assertEqual(len(table_data.energies), 3)
        self.assertEqual(len(table_data.ranks), 3)

        # Rank 1 should be the highest probability (index 1)
        self.assertEqual(table_data.ranks[1], 1)


class TestAnisotropyIndicator(unittest.TestCase):
    """Tests for anisotropy indicator with TSU narrative."""

    def test_create_anisotropy_indicator_green_zone(self):
        """Test indicator for green zone (TSU-friendly)."""
        n = 10
        posteriors = jnp.ones(n) / n
        energies = posteriors_to_energy_landscape(posteriors)

        indicator = create_anisotropy_indicator_data(energies, posteriors)

        self.assertEqual(indicator.result.zone, AnisotropyZone.GREEN)
        self.assertIn("smooth", indicator.narrative.lower())
        self.assertIn("excellent", indicator.recommendation.lower())

    def test_create_anisotropy_indicator_has_narrative(self):
        """Test that indicator always has narrative and recommendation."""
        posteriors = jnp.array([0.5, 0.3, 0.2])
        energies = posteriors_to_energy_landscape(posteriors)

        indicator = create_anisotropy_indicator_data(energies, posteriors)

        self.assertTrue(len(indicator.narrative) > 0)
        self.assertTrue(len(indicator.recommendation) > 0)


class TestViewToggle(unittest.TestCase):
    """Tests for view toggle functionality."""

    def test_view_toggle_initial_state(self):
        """Test initial view toggle state."""
        state = ViewToggleState()

        self.assertEqual(state.current_mode, ViewMode.CLINICAL)
        self.assertEqual(state.clinical_label, "Clinical View")
        self.assertEqual(state.physics_label, "Physics View")

    def test_view_toggle_toggle(self):
        """Test toggling between views."""
        state = ViewToggleState()

        # Toggle to physics
        state = state.toggle()
        self.assertEqual(state.current_mode, ViewMode.PHYSICS)

        # Toggle back to clinical
        state = state.toggle()
        self.assertEqual(state.current_mode, ViewMode.CLINICAL)


class TestThermodynamicControls(unittest.TestCase):
    """Tests for thermodynamic control components."""

    def test_temperature_slider_initial_state(self):
        """Test initial temperature slider state."""
        slider = TemperatureSliderState()

        self.assertEqual(slider.value, 1.0)
        self.assertEqual(slider.min_value, 0.01)
        self.assertEqual(slider.max_value, 10.0)

    def test_temperature_slider_set_value(self):
        """Test setting temperature value."""
        slider = TemperatureSliderState()

        # Set valid value
        slider = slider.set_value(2.5)
        self.assertEqual(slider.value, 2.5)

        # Set value below minimum (should clamp)
        slider = slider.set_value(-1.0)
        self.assertEqual(slider.value, slider.min_value)

        # Set value above maximum (should clamp)
        slider = slider.set_value(100.0)
        self.assertEqual(slider.value, slider.max_value)

    def test_threshold_sliders_initial_state(self):
        """Test initial threshold sliders state."""
        sliders = ThresholdSlidersState()

        self.assertEqual(sliders.green_threshold, 0.3)
        self.assertEqual(sliders.yellow_threshold, 0.6)

    def test_threshold_sliders_set_green(self):
        """Test setting green threshold."""
        sliders = ThresholdSlidersState()

        # Set valid value
        sliders = sliders.set_green_threshold(0.2)
        self.assertEqual(sliders.green_threshold, 0.2)

        # Set value above yellow (should clamp)
        sliders = sliders.set_green_threshold(0.7)
        self.assertTrue(sliders.green_threshold < sliders.yellow_threshold)

    def test_threshold_sliders_set_yellow(self):
        """Test setting yellow threshold."""
        sliders = ThresholdSlidersState()

        # Set valid value
        sliders = sliders.set_yellow_threshold(0.5)
        self.assertEqual(sliders.yellow_threshold, 0.5)

        # Set value below green (should clamp)
        sliders = sliders.set_yellow_threshold(0.1)
        self.assertTrue(sliders.yellow_threshold > sliders.green_threshold)

    def test_threshold_sliders_to_anisotropy_thresholds(self):
        """Test conversion to AnisotropyThresholds."""
        sliders = ThresholdSlidersState(green_threshold=0.25, yellow_threshold=0.55)

        thresholds = sliders.to_anisotropy_thresholds()

        self.assertEqual(thresholds.green_max, 0.25)
        self.assertEqual(thresholds.yellow_max, 0.55)

    def test_thermodynamic_controls_default(self):
        """Test default thermodynamic controls state."""
        controls = ThermodynamicControlsState.default()

        self.assertEqual(controls.temperature.value, 1.0)
        self.assertEqual(controls.thresholds.green_threshold, 0.3)
        self.assertEqual(controls.view_toggle.current_mode, ViewMode.CLINICAL)


if __name__ == "__main__":
    unittest.main()
