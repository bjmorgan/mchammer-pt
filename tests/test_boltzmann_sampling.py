"""Boltzmann-sampling test: empirical distribution at fixed T.

Pins that a `CanonicalEnsemble` subclass passed via ``ensemble_cls=``
samples the analytic Boltzmann distribution of the bundled fixture to
within statistical tolerance, plus a discriminating-power check
against an ensemble that is stationary at the wrong distribution
(`HighAcceptanceCanonicalEnsemble`).

The fixture and assertion logic live in `mchammer_pt.testing` as a
public utility so downstream packages providing custom
`CanonicalEnsemble` subclasses can pin against the same anchor
without reimplementing the analytic-Boltzmann math.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.units import kB
from icet import ClusterExpansion, ClusterSpace
from mchammer.ensembles import CanonicalEnsemble  # type: ignore[import-untyped]

from mchammer_pt import FastClusterExpansionCalculator
from mchammer_pt.replica import Replica
from mchammer_pt.testing import FIXTURE_CHAIN_INDICES, assert_boltzmann_sampling


def test_fixture_chain_indices_pin() -> None:
    """Pin the public fixture geometry constant.

    The constant has no internal consumer in this module, so silent
    drift would not fail any other test. This pin makes any change
    explicit.
    """
    assert FIXTURE_CHAIN_INDICES == ((0, 1, 2, 3),)
    # Cross-consistency: the chain spans contiguous site indices in
    # geometric order, no overlaps, no gaps.
    seen: set[int] = set()
    for chain in FIXTURE_CHAIN_INDICES:
        for site in chain:
            assert site not in seen, "FIXTURE_CHAIN_INDICES must not overlap"
            seen.add(site)
    assert seen == set(range(len(seen)))


@pytest.mark.slow
@pytest.mark.parametrize("ensemble_cls", [CanonicalEnsemble])
def test_ensemble_samples_correct_boltzmann_distribution(
    ensemble_cls: type[CanonicalEnsemble],
) -> None:
    """Empirical class population matches analytic Boltzmann to 4σ."""
    assert_boltzmann_sampling(ensemble_cls)


@pytest.mark.slow
def test_fast_calculator_samples_correct_boltzmann_distribution() -> None:
    """The bundled fixture is sampled correctly with the fast calculator."""
    assert_boltzmann_sampling(
        CanonicalEnsemble, calculator_cls=FastClusterExpansionCalculator
    )


def test_fast_calculator_samples_three_species_boltzmann_distribution() -> None:
    """A three-species chain populates every energy as Boltzmann predicts.

    Two each of Cu, Au and Ag on six sites give 90 arrangements, so the
    exact probability of each distinct energy follows from enumeration.
    """
    temperature = 600.0
    n_samples = 5_000
    primitive = Atoms("Cu", cell=[1, 5, 5], pbc=True)
    cluster_space = ClusterSpace(primitive, [2.5], ["Cu", "Au", "Ag"])
    parameters = 0.02 * np.random.default_rng(0).normal(size=len(cluster_space))
    ce = ClusterExpansion(cluster_space, parameters)
    atoms = primitive.repeat((6, 1, 1))
    atoms.set_chemical_symbols(["Cu", "Cu", "Au", "Au", "Ag", "Ag"])

    energies = []
    work = atoms.copy()
    for numbers in set(itertools.permutations(atoms.numbers)):
        work.set_atomic_numbers(numbers)
        energies.append(len(work) * ce.predict(work))
    assert len(energies) == 90
    levels, multiplicities = np.unique(
        np.round(energies, 8), return_counts=True
    )
    assert len(levels) == 11
    weights = multiplicities * np.exp(-(levels - levels.min()) / (kB * temperature))
    expected = weights / weights.sum()

    replica = Replica(
        ce,
        atoms,
        temperature=temperature,
        random_seed=0,
        calculator_cls=FastClusterExpansionCalculator,
    )
    replica.advance(n_steps=2_000)
    counts = np.zeros(len(levels))
    for _ in range(n_samples):
        replica.advance(n_steps=20)
        distance = np.abs(levels - replica.current_energy())
        assert distance.min() < 1e-6
        counts[distance.argmin()] += 1

    standard_errors = np.sqrt(expected * (1.0 - expected) / n_samples)
    deviations = np.abs(counts / n_samples - expected) / standard_errors
    assert deviations.max() < 4.0, deviations


@pytest.mark.slow
def test_boltzmann_check_detects_broken_acceptance() -> None:
    """Sanity: the test fails when the ensemble accepts every move.

    `HighAcceptanceCanonicalEnsemble` overrides `_acceptance_condition`
    to always return True. Its stationary distribution under the
    canonical-swap proposal kernel on this 2-Cu/2-Au fixture is
    uniform over the six microstates (4:2 by class multiplicity),
    because the proposal kernel is doubly stochastic — every state
    has the same number of (Cu, Au) site-pairs. Detailed balance
    therefore holds against the wrong stationary distribution; what
    fails is the *match to the target Boltzmann distribution*. The
    analytic Boltzmann distribution at T = 1000 K with ΔE ≈ 3 kT is
    far from uniform; the Boltzmann-sampling assertion must detect
    the deviation.
    """
    from tests._ensemble_fixtures import HighAcceptanceCanonicalEnsemble

    with pytest.raises(AssertionError, match="empirical"):
        assert_boltzmann_sampling(HighAcceptanceCanonicalEnsemble)


def test_assert_boltzmann_sampling_forwards_ensemble_kwargs() -> None:
    """ensemble_kwargs reach the constructed ensemble.

    Pins the kwarg pass-through that `FIXTURE_CHAIN_INDICES` consumers
    rely on. A regression that dropped the kwarg or conflated
    None-vs-{} would silently leave downstream chain-aware moves
    constructed without their chain definitions; this test surfaces
    such a regression as a missing sentinel.
    """
    captured: list[str] = []

    class _StopAfterCapture(Exception):
        pass

    class _KwargRecorder(CanonicalEnsemble):
        def __init__(self, *, sentinel: str, **kwargs: Any) -> None:
            captured.append(sentinel)
            raise _StopAfterCapture()

    with pytest.raises(_StopAfterCapture):
        assert_boltzmann_sampling(
            _KwargRecorder,
            ensemble_kwargs={"sentinel": "abc123"},
        )
    assert captured == ["abc123"]
