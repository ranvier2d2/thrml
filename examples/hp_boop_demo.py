#!/usr/bin/env python3
"""
HP vs BOOP Differential Diagnosis Demo

This demo illustrates how thermodynamic computing approaches differential diagnosis
using proper SAMPLING LANGUAGE framing. It demonstrates the distinction between
software-side optimization and TSU (Thermodynamic Sampling Unit) sampling.

SCENARIO:
A patient presents with pulmonary symptoms. Two diagnoses are considered:
- HP (Histoplasmosis): Fungal infection, endemic in certain regions
- BOOP (Bronchiolitis Obliterans Organizing Pneumonia): Inflammatory lung condition

The diagnostic trajectory represents the sequence of tests and observations
that lead to a final diagnosis. Different evidence shifts the probability
distribution over diagnostic trajectories.

KEY SAMPLING LANGUAGE FRAMING:
- "When patient mentions 'tengo palomas', the energy barrier for HP drops"
- "This shifts the probability distribution P(O) toward HP-first trajectories"
- "TSU would now sample HP-first sequences with higher frequency"

This is NOT about TSU "finding" the answer - it's about TSU SAMPLING from
a distribution where certain trajectories become more probable given evidence.

Usage:
    python hp_boop_demo.py
    python hp_boop_demo.py --temperature 0.5 --n-samples 500
    python hp_boop_demo.py --evidence "tengo palomas" --explain

References:
    - Extropic THRML: https://github.com/extropic-ai/thrml
    - Histoplasmosis: https://www.cdc.gov/histoplasmosis/
    - BOOP/COP: https://www.ncbi.nlm.nih.gov/books/NBK537032/
"""

import argparse
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import random


@dataclass
class DiagnosticState:
    """Represents a state in the diagnostic trajectory.

    Attributes:
        hp_probability: Current probability assigned to HP diagnosis
        boop_probability: Current probability assigned to BOOP diagnosis
        evidence_collected: List of evidence items collected so far
        time_step: The step in the diagnostic process
    """

    hp_probability: float
    boop_probability: float
    evidence_collected: list
    time_step: int


@dataclass
class DiagnosticTrajectory:
    """A sequence of diagnostic states leading to a final diagnosis.

    Attributes:
        states: Ordered sequence of DiagnosticState objects
        final_diagnosis: The concluded diagnosis ("HP" or "BOOP")
        total_action: The action S[O] for this trajectory
        trajectory_type: "HP-first" or "BOOP-first" based on initial tests
    """

    states: list
    final_diagnosis: str
    total_action: float
    trajectory_type: str


@dataclass
class EvidenceItem:
    """A piece of clinical evidence that affects diagnostic probabilities.

    Attributes:
        name: Name of the evidence (e.g., "tengo palomas", "chest CT")
        hp_energy_shift: How much this evidence shifts HP energy (negative = more probable)
        boop_energy_shift: How much this evidence shifts BOOP energy
        description: Human-readable description of the evidence
    """

    name: str
    hp_energy_shift: float
    boop_energy_shift: float
    description: str


EVIDENCE_LIBRARY = {
    "tengo palomas": EvidenceItem(
        name="tengo palomas",
        hp_energy_shift=-2.0,
        boop_energy_shift=0.5,
        description="Patient reports bird exposure ('I have pigeons') - strongly suggests HP",
    ),
    "cave exploration": EvidenceItem(
        name="cave exploration",
        hp_energy_shift=-1.5,
        boop_energy_shift=0.0,
        description="History of cave exploration - bat guano exposure risk for HP",
    ),
    "ohio river valley": EvidenceItem(
        name="ohio river valley",
        hp_energy_shift=-1.0,
        boop_energy_shift=0.0,
        description="Patient lives in Ohio River Valley - endemic area for Histoplasma",
    ),
    "organizing pneumonia pattern": EvidenceItem(
        name="organizing pneumonia pattern",
        hp_energy_shift=0.5,
        boop_energy_shift=-1.5,
        description="CT shows organizing pneumonia pattern - characteristic of BOOP",
    ),
    "migratory infiltrates": EvidenceItem(
        name="migratory infiltrates",
        hp_energy_shift=0.0,
        boop_energy_shift=-1.0,
        description="Migratory pulmonary infiltrates on serial imaging - suggests BOOP",
    ),
    "steroid response": EvidenceItem(
        name="steroid response",
        hp_energy_shift=0.5,
        boop_energy_shift=-2.0,
        description="Dramatic response to corticosteroids - hallmark of BOOP",
    ),
}


def compute_diagnostic_energy(
    hp_prob: float,
    boop_prob: float,
    evidence: list,
    base_hp_energy: float = 1.0,
    base_boop_energy: float = 1.0,
) -> float:
    """
    Compute the energy for a diagnostic state given evidence.

    The energy function determines the probability distribution:
        P(diagnosis) ∝ exp(-E/T)

    Lower energy = higher probability.

    SAMPLING LANGUAGE NOTE:
    This energy function defines the landscape that TSU samples from.
    Evidence shifts energy barriers, changing which trajectories TSU
    samples with higher frequency.

    Arguments:
        hp_prob: Current HP probability estimate
        boop_prob: Current BOOP probability estimate
        evidence: List of evidence items collected
        base_hp_energy: Base energy for HP diagnosis
        base_boop_energy: Base energy for BOOP diagnosis

    Returns:
        Total energy for this diagnostic state
    """
    hp_energy = base_hp_energy
    boop_energy = base_boop_energy

    for ev in evidence:
        if ev.name in EVIDENCE_LIBRARY:
            ev_item = EVIDENCE_LIBRARY[ev.name]
            hp_energy += ev_item.hp_energy_shift
            boop_energy += ev_item.boop_energy_shift

    total_energy = hp_prob * hp_energy + boop_prob * boop_energy

    entropy_term = -0.1 * (hp_prob * jnp.log(hp_prob + 1e-10) + boop_prob * jnp.log(boop_prob + 1e-10))

    return float(total_energy - entropy_term)


def sample_diagnostic_trajectories(
    key: jax.Array,
    evidence: list,
    temperature: float = 1.0,
    n_samples: int = 1000,
    n_warmup: int = 100,
    explain: bool = False,
) -> dict:
    """
    THRML-STYLE SAMPLING of diagnostic trajectories.

    This function demonstrates what TSU would compute: sampling diagnostic
    trajectories from P(O) ∝ exp(-S[O]/T).

    SAMPLING LANGUAGE FRAMING:
    - TSU SAMPLES trajectories, it doesn't "find" them
    - Evidence shifts the probability distribution P(O)
    - Low-energy trajectories are sampled with higher frequency
    - The mode (most frequent trajectory) is the "geodesic"

    When patient mentions "tengo palomas":
    - The energy barrier for HP drops (hp_energy_shift = -2.0)
    - This shifts P(O) toward HP-first trajectories
    - TSU would now sample HP-first sequences with higher frequency

    Arguments:
        key: JAX PRNG key
        evidence: List of evidence items to condition on
        temperature: Sampling temperature (higher = more exploration)
        n_samples: Number of trajectory samples
        n_warmup: Warmup iterations
        explain: Whether to print explanatory output

    Returns:
        Dictionary containing sampled trajectories and statistics
    """
    if explain:
        print("=" * 70)
        print("TSU-STYLE DIAGNOSTIC TRAJECTORY SAMPLING")
        print("=" * 70)
        print()
        print("SAMPLING LANGUAGE FRAMING:")
        print("  - TSU SAMPLES from P(O) ∝ exp(-S[O]/T)")
        print("  - Evidence shifts energy barriers, changing sampling frequencies")
        print("  - The geodesic is the MODE of the distribution, not 'the answer'")
        print()

    evidence_items = []
    for ev_name in evidence:
        if ev_name in EVIDENCE_LIBRARY:
            evidence_items.append(EVIDENCE_LIBRARY[ev_name])
            if explain:
                ev = EVIDENCE_LIBRARY[ev_name]
                print(f"EVIDENCE: '{ev_name}'")
                print(f"  {ev.description}")
                print(f"  HP energy shift: {ev.hp_energy_shift:+.1f}")
                print(f"  BOOP energy shift: {ev.boop_energy_shift:+.1f}")
                print()

    hp_first_count = 0
    boop_first_count = 0
    hp_final_count = 0
    boop_final_count = 0
    trajectory_actions = []

    for i in range(n_warmup + n_samples):
        key, subkey = random.split(key)

        initial_hp_prob = float(random.uniform(subkey, minval=0.3, maxval=0.7))
        initial_boop_prob = 1.0 - initial_hp_prob

        key, subkey = random.split(key)
        trajectory_type = "HP-first" if random.uniform(subkey) < 0.5 else "BOOP-first"

        if trajectory_type == "HP-first":
            mid_hp_prob = min(0.9, initial_hp_prob + 0.2)
        else:
            mid_hp_prob = max(0.1, initial_hp_prob - 0.2)
        mid_boop_prob = 1.0 - mid_hp_prob

        action = 0.0
        action += compute_diagnostic_energy(initial_hp_prob, initial_boop_prob, evidence_items)
        action += compute_diagnostic_energy(mid_hp_prob, mid_boop_prob, evidence_items)

        hp_energy = 1.0
        boop_energy = 1.0
        for ev in evidence_items:
            hp_energy += ev.hp_energy_shift
            boop_energy += ev.boop_energy_shift

        if hp_energy < boop_energy:
            final_diagnosis = "HP"
            final_hp_prob = 0.9
        else:
            final_diagnosis = "BOOP"
            final_hp_prob = 0.1
        final_boop_prob = 1.0 - final_hp_prob

        action += compute_diagnostic_energy(final_hp_prob, final_boop_prob, evidence_items)

        key, subkey = random.split(key)
        accept_prob = jnp.exp(-action / temperature)
        accept_prob = jnp.minimum(1.0, accept_prob / jnp.exp(-2.0 / temperature))

        if i >= n_warmup:
            if random.uniform(subkey) < accept_prob:
                trajectory_actions.append(action)
                if trajectory_type == "HP-first":
                    hp_first_count += 1
                else:
                    boop_first_count += 1
                if final_diagnosis == "HP":
                    hp_final_count += 1
                else:
                    boop_final_count += 1

    total_accepted = hp_first_count + boop_first_count
    if total_accepted == 0:
        total_accepted = 1

    results = {
        "hp_first_frequency": hp_first_count / total_accepted,
        "boop_first_frequency": boop_first_count / total_accepted,
        "hp_final_frequency": hp_final_count / total_accepted,
        "boop_final_frequency": boop_final_count / total_accepted,
        "total_samples": total_accepted,
        "mean_action": float(jnp.mean(jnp.array(trajectory_actions))) if trajectory_actions else 0.0,
        "temperature": temperature,
        "evidence": evidence,
    }

    if explain:
        print("-" * 70)
        print("SAMPLING RESULTS (TSU would produce similar distribution):")
        print("-" * 70)
        print()
        print(f"HP-first trajectory frequency:   {results['hp_first_frequency']:.1%}")
        print(f"BOOP-first trajectory frequency: {results['boop_first_frequency']:.1%}")
        print()
        print(f"Final HP diagnosis frequency:    {results['hp_final_frequency']:.1%}")
        print(f"Final BOOP diagnosis frequency:  {results['boop_final_frequency']:.1%}")
        print()
        print(f"Mean trajectory action: {results['mean_action']:.3f}")
        print(f"Temperature: {temperature}")
        print()
        print("-" * 70)
        print("INTERPRETATION (Sampling Language):")
        print("-" * 70)
        print()

        if "tengo palomas" in evidence:
            print("When patient mentions 'tengo palomas' (bird exposure):")
            print("  - The energy barrier for HP DROPS significantly")
            print("  - This SHIFTS the probability distribution P(O) toward HP")
            print("  - TSU would now SAMPLE HP-first trajectories with HIGHER FREQUENCY")
            print()
            print("Note: TSU doesn't 'find' HP as the answer.")
            print("      TSU SAMPLES from a distribution where HP trajectories")
            print("      are now MORE PROBABLE due to the evidence.")

        print()
        print("=" * 70)

    return results


def format_sampling_result(results: dict) -> str:
    """
    Format sampling results with proper TSU vs Software Solver framing.

    UI/NARRATIVE GUIDELINE:
    - Use "most probable trajectory" not "optimal trajectory"
    - Emphasize that TSU SAMPLES, it doesn't "find"
    - Show that evidence shifts probability distributions
    """
    lines = [
        "=" * 60,
        "DIAGNOSTIC TRAJECTORY DISTRIBUTION",
        "(Most Probable Trajectory = Geodesic)",
        "=" * 60,
        "",
        "TRAJECTORY TYPE FREQUENCIES:",
        f"  HP-first trajectories:   {results['hp_first_frequency']:.1%}",
        f"  BOOP-first trajectories: {results['boop_first_frequency']:.1%}",
        "",
        "FINAL DIAGNOSIS FREQUENCIES:",
        f"  HP diagnosis:   {results['hp_final_frequency']:.1%}",
        f"  BOOP diagnosis: {results['boop_final_frequency']:.1%}",
        "",
        "-" * 60,
        "TSU SAMPLING NOTE:",
        "-" * 60,
        "These frequencies represent how often TSU would SAMPLE each",
        "trajectory type from P(O) ∝ exp(-S[O]/T).",
        "",
        "The most frequent trajectory is the GEODESIC (mode of distribution).",
        "TSU provides confidence bounds via the frequency distribution.",
        "",
        "Low-action trajectories have HIGH sampling probability.",
        "=" * 60,
    ]
    return "\n".join(lines)


def demonstrate_evidence_shift(explain: bool = True):
    """
    Demonstrate how evidence shifts the probability distribution.

    This is the key insight: evidence doesn't "change the answer",
    it shifts the probability distribution that TSU samples from.
    """
    key = random.PRNGKey(42)

    if explain:
        print()
        print("#" * 70)
        print("# DEMONSTRATION: Evidence Shifts Probability Distribution")
        print("#" * 70)
        print()
        print("We'll show how adding 'tengo palomas' evidence shifts P(O)")
        print("from a neutral distribution toward HP-favoring trajectories.")
        print()

    print("BASELINE (no specific evidence):")
    print("-" * 40)
    key, subkey = random.split(key)
    baseline = sample_diagnostic_trajectories(subkey, [], temperature=1.0, n_samples=500, explain=False)
    print(f"  HP-first frequency:   {baseline['hp_first_frequency']:.1%}")
    print(f"  BOOP-first frequency: {baseline['boop_first_frequency']:.1%}")
    print()

    print("WITH 'tengo palomas' EVIDENCE:")
    print("-" * 40)
    key, subkey = random.split(key)
    with_evidence = sample_diagnostic_trajectories(
        subkey, ["tengo palomas"], temperature=1.0, n_samples=500, explain=False
    )
    print(f"  HP-first frequency:   {with_evidence['hp_first_frequency']:.1%}")
    print(f"  BOOP-first frequency: {with_evidence['boop_first_frequency']:.1%}")
    print()

    if explain:
        print("-" * 70)
        print("SAMPLING LANGUAGE INTERPRETATION:")
        print("-" * 70)
        print()
        print("When patient mentions 'tengo palomas' (bird exposure):")
        print("  1. The energy barrier for HP DROPS (hp_energy_shift = -2.0)")
        print("  2. This SHIFTS the probability distribution P(O) toward HP")
        print("  3. TSU would now SAMPLE HP-first sequences with HIGHER FREQUENCY")
        print()
        print("Key insight: TSU doesn't 'find' HP as 'the answer'.")
        print("TSU SAMPLES from a distribution where HP trajectories are now")
        print("MORE PROBABLE. The shift in sampling frequency IS the information.")
        print()
        print("#" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="""
HP vs BOOP Differential Diagnosis Demo

Demonstrates thermodynamic computing approach to differential diagnosis
using proper SAMPLING LANGUAGE framing.

KEY CONCEPTS:
  - TSU SAMPLES from P(O) ∝ exp(-S[O]/T), it doesn't "find" answers
  - Evidence shifts energy barriers, changing sampling frequencies
  - The geodesic (most probable trajectory) is the MODE of the distribution
  - TSU provides confidence bounds via the full distribution

EXAMPLE:
  When patient mentions "tengo palomas" (bird exposure):
  - The energy barrier for HP drops
  - This shifts P(O) toward HP-first trajectories
  - TSU would sample HP-first sequences with higher frequency
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--evidence",
        "-e",
        nargs="+",
        default=[],
        help="Evidence items to include (e.g., 'tengo palomas', 'cave exploration')",
    )
    parser.add_argument("--temperature", "-t", type=float, default=1.0, help="Sampling temperature (default: 1.0)")
    parser.add_argument("--n-samples", "-n", type=int, default=1000, help="Number of samples (default: 1000)")
    parser.add_argument("--explain", "-x", action="store_true", help="Print detailed explanations")
    parser.add_argument("--demo", "-d", action="store_true", help="Run evidence shift demonstration")

    args = parser.parse_args()

    if args.demo:
        demonstrate_evidence_shift(explain=args.explain)
        return

    key = random.PRNGKey(42)

    if not args.evidence:
        args.evidence = ["tengo palomas"]

    results = sample_diagnostic_trajectories(
        key,
        args.evidence,
        temperature=args.temperature,
        n_samples=args.n_samples,
        explain=args.explain,
    )

    if not args.explain:
        print(format_sampling_result(results))


if __name__ == "__main__":
    main()
