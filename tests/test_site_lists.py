"""`DeferredSiteLists` against icet's `ConfigurationManager`, alone and in runs."""

from __future__ import annotations

import random
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from ase.build import bulk
from icet import ClusterSpace
from mchammer.calculators import ClusterExpansionCalculator
from mchammer.configuration_manager import ConfigurationManager, SwapNotPossibleError
from mchammer_moves import (
    CustomCanonicalEnsemble,
    CustomWangLandauEnsemble,
    PairSwap,
    SitePermutation,
)

from mchammer_pt.contrib import CoordinatedCustomWangLandauEnsemble
from mchammer_pt.replica import Replica
from mchammer_pt.seeding import walk
from mchammer_pt.site_lists import DeferredSiteLists, install_deferred_site_lists
from mchammer_pt.wl_replica import WangLandauReplica
from tests._site_list_helpers import checkpoint_state, stock_site_lists

N_SITES = 128
THREE_AND_THREE = [["Na", "K", "Li"], ["Cl", "Br", "I"]]
# A vacancy on one sublattice and a single species on the other.
VACANCY_AND_SINGLE = [["Na", "K", "X"], ["Cl"]]


def _rocksalt(
    species: list[list[str]] = THREE_AND_THREE,
    *,
    uniform: bool = False,
    repeat: int = 4,
) -> tuple[Any, Any]:
    """Build a rocksalt with two sublattices, by default of 128 sites.

    Args:
        species: allowed species on each sublattice.
        uniform: if true, each sublattice holds a single species.
        repeat: number of primitive cells along each axis.
    """
    primitive = bulk("NaCl", "rocksalt", a=4.0)
    cluster_space = ClusterSpace(primitive, [3.0], species)
    structure = primitive.repeat(repeat)
    sublattices = cluster_space.get_sublattices(structure)
    if not uniform:
        rng = np.random.default_rng(0)
        numbers = structure.numbers
        for sublattice in sublattices:
            numbers[sublattice.indices] = rng.choice(
                sublattice.atomic_numbers, len(sublattice.indices)
            )
        structure.numbers = numbers
    return structure, sublattices


def _managers(
    species: list[list[str]] = THREE_AND_THREE,
) -> tuple[ConfigurationManager, DeferredSiteLists]:
    """Build icet's manager and the deferred one on the same configuration."""
    structure, sublattices = _rocksalt(species)
    return (
        ConfigurationManager(structure, sublattices),
        DeferredSiteLists(structure, sublattices),
    )


def _lists(manager: ConfigurationManager) -> list[dict[int, list[int]]]:
    """Convert `_sites_by_species` to plain ints."""
    return [
        {int(z): [int(s) for s in sites] for z, sites in sublattice.items()}
        for sublattice in manager._sites_by_species
    ]


def _random_update(
    manager: ConfigurationManager, rng: np.random.Generator, max_changed: int = 30
) -> tuple[list[int], list[int]]:
    """Draw 1 to `max_changed` distinct sites and an allowed species for each.

    A species may be the one the site already holds.
    """
    n_changed = int(rng.integers(1, max_changed + 1))
    sites = rng.choice(N_SITES, n_changed, replace=False).tolist()
    sublattices = manager.sublattices
    species = [
        int(
            rng.choice(
                sublattices[
                    sublattices.get_sublattice_index_from_site_index(site)
                ].atomic_numbers
            )
        )
        for site in sites
    ]
    return sites, species


@pytest.mark.parametrize("allowed", [THREE_AND_THREE, VACANCY_AND_SINGLE])
def test_lists_match_icets_in_order(allowed: list[list[str]]) -> None:
    icets, ours = _managers(allowed)
    rng = np.random.default_rng(1)
    for step in range(3000):
        sites, species = _random_update(icets, rng)
        icets.update_occupations(sites, species)
        ours.update_occupations(sites, species)
        if step % 7 == 0:
            assert _lists(ours) == _lists(icets)
    assert _lists(ours) == _lists(icets)
    np.testing.assert_array_equal(ours.occupations, icets.occupations)


def test_lists_match_icets_after_a_few_small_updates() -> None:
    icets, ours = _managers()
    rng = np.random.default_rng(5)
    for step in range(3000):
        # So few sites that the same one is often changed twice between reads.
        sites, species = _random_update(icets, rng, max_changed=2)
        icets.update_occupations(sites, species)
        ours.update_occupations(sites, species)
        if step % 3 == 0:
            assert _lists(ours) == _lists(icets)


def _swap(
    manager: ConfigurationManager,
    seed: int,
    sublattice_index: int,
    filters: dict[str, list[int]],
) -> tuple[list[list[int]], object]:
    """Draw a swap from a seeded generator; return it and the state after."""
    random.seed(seed)
    swap = manager.get_swapped_state(sublattice_index, **filters)
    return [[int(x) for x in part] for part in swap], random.getstate()


@pytest.mark.parametrize("by_species", [False, True])
@pytest.mark.parametrize("by_site", [False, True])
def test_swaps_match_icets(by_species: bool, by_site: bool) -> None:
    icets, ours = _managers()
    rng = np.random.default_rng(2)
    for step in range(500):
        sites, species = _random_update(icets, rng)
        icets.update_occupations(sites, species)
        ours.update_occupations(sites, species)
        index = step % 2
        sublattice = icets.sublattices[index]
        filters = {}
        if by_species:
            pair = rng.choice(sublattice.atomic_numbers, 2, replace=False)
            filters["allowed_species"] = pair.tolist()
        if by_site:
            # Includes sites of the other sublattice.
            filters["allowed_sites"] = rng.permutation(N_SITES)[:80].tolist()
        assert _swap(ours, step, index, filters) == _swap(icets, step, index, filters)


def test_assigned_lists_replace_saved_changes() -> None:
    icets, ours = _managers()
    saved = _lists(icets)
    sites, species = _random_update(ours, np.random.default_rng(3))
    ours.update_occupations(sites, species)

    ours._sites_by_species = saved

    assert ours.n_pending == 0
    assert _lists(ours) == saved


def test_replacing_every_occupation_discards_saved_changes() -> None:
    icets, deferred = _managers()
    original = icets.occupations
    sites, species = _random_update(icets, np.random.default_rng(6))
    for manager in (icets, deferred):
        manager.update_occupations(sites, species)
        manager.set_occupations(original)

    assert deferred.n_pending == 0
    assert _lists(deferred) == _lists(icets)
    np.testing.assert_array_equal(deferred.occupations, original)


def test_saved_changes_stay_bounded() -> None:
    _, ours = _managers()
    rng = np.random.default_rng(4)
    for _ in range(10_000):
        ours.update_occupations(*_random_update(ours, rng))
        assert ours.n_pending < N_SITES


def test_empty_update_changes_nothing() -> None:
    _, ours = _managers()
    before = _lists(ours)
    occupations = ours.occupations

    ours.update_occupations([], [])

    assert ours.n_pending == 0
    assert _lists(ours) == before
    np.testing.assert_array_equal(ours.occupations, occupations)


@pytest.mark.parametrize(
    "sites, species",
    [
        ([0], [47]),
        ([0], [500]),
        ([-1], [11]),
        ([128], [11]),
        ([0, 0], [19, 3]),
        ([0, 1], [11]),
        ([0.5], [19]),
        ([0], [19.5]),
    ],
)
def test_bad_update_raises_and_changes_nothing(
    sites: list[float], species: list[float]
) -> None:
    icets, ours = _managers()
    for manager in (icets, ours):
        manager.update_occupations([2, 4], [11, 11])
    occupations = ours.occupations

    with pytest.raises(ValueError):
        ours.update_occupations(sites, species)

    assert ours.n_pending == 2
    np.testing.assert_array_equal(ours.occupations, occupations)
    assert _lists(ours) == _lists(icets)


def test_swap_on_a_uniform_sublattice_raises() -> None:
    ours = DeferredSiteLists(*_rocksalt(uniform=True))
    with pytest.raises(SwapNotPossibleError):
        ours.get_swapped_state(0)


@pytest.mark.parametrize("allowed_sites", [[], [0]])
def test_swap_without_two_allowed_sites_raises(allowed_sites: list[int]) -> None:
    _, ours = _managers()
    index = ours.sublattices.get_sublattice_index_from_site_index(0)
    with pytest.raises(SwapNotPossibleError):
        ours.get_swapped_state(index, allowed_sites=allowed_sites)


def _large_manager(
    species: list[list[str]] = THREE_AND_THREE,
) -> ConfigurationManager:
    """Build icet's manager on 432 sites, enough for it to be replaced."""
    return ConfigurationManager(*_rocksalt(species, repeat=6))


def test_install_keeps_the_order_of_the_lists() -> None:
    icets = _large_manager()
    icets.update_occupations(*_random_update(icets, np.random.default_rng(5)))
    ensemble = SimpleNamespace(configuration=icets)

    install_deferred_site_lists(ensemble)

    installed = ensemble.configuration
    assert type(installed) is DeferredSiteLists
    assert _lists(installed) == _lists(icets)
    np.testing.assert_array_equal(installed.occupations, icets.occupations)


def test_install_keeps_the_neighbour_constraint() -> None:
    icets = _large_manager(VACANCY_AND_SINGLE)
    first, second = np.flatnonzero(icets.occupations == 0)[:2].tolist()
    icets.set_neighbor_sites_to_avoid({first: [second], second: [first]})
    ensemble = SimpleNamespace(configuration=icets)

    install_deferred_site_lists(ensemble)

    installed = ensemble.configuration
    assert installed.neighbor_sites_to_avoid == icets.neighbor_sites_to_avoid
    assert installed.is_constraint_violated([first, second], [11, 11])


def test_install_leaves_another_configuration_manager_alone() -> None:
    class OtherManager(ConfigurationManager):
        pass

    manager = OtherManager(*_rocksalt(repeat=6))
    ensemble = SimpleNamespace(configuration=manager)

    install_deferred_site_lists(ensemble)

    assert ensemble.configuration is manager


def test_install_leaves_a_small_supercell_alone() -> None:
    manager = ConfigurationManager(*_rocksalt())
    ensemble = SimpleNamespace(configuration=manager)

    install_deferred_site_lists(ensemble)

    assert ensemble.configuration is manager


def _replica(
    kind: str, ce: Any, atoms: Any, **kwargs: Any
) -> Replica | WangLandauReplica:
    """Build a canonical or an unbounded Wang-Landau replica."""
    if kind == "canonical":
        return Replica(ce, atoms, temperature=600.0, random_seed=0, **kwargs)
    return WangLandauReplica(
        ce,
        atoms,
        energy_spacing=0.1,
        energy_limit_left=None,
        energy_limit_right=None,
        random_seed=0,
        **kwargs,
    )


@pytest.mark.parametrize("kind", ["canonical", "wang_landau"])
def test_replicas_use_deferred_site_lists(
    kind: str, toy_ce: Any, large_atoms: Any
) -> None:
    replica = _replica(kind, toy_ce, large_atoms)
    assert type(replica.ensemble.configuration) is DeferredSiteLists


def test_confined_walk_uses_deferred_site_lists(
    toy_ce: Any, large_atoms: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    used = []

    class RecordingEnsemble(CustomWangLandauEnsemble):
        def run(self, number_of_trial_steps: int) -> None:
            used.append(type(self.configuration))
            super().run(number_of_trial_steps)

    monkeypatch.setattr(walk, "CustomWangLandauEnsemble", RecordingEnsemble)
    walk.confined_walk(
        large_atoms,
        ClusterExpansionCalculator(large_atoms, toy_ce),
        [(PairSwap(), 1.0)],
        lo=None,
        hi=None,
        energy_spacing=0.1,
        window_search_penalty=2.0,
        n_steps=1,
        seed=0,
    )

    assert used == [DeferredSiteLists]


@pytest.mark.parametrize("kind", ["canonical", "wang_landau"])
@pytest.mark.parametrize("moves", ["plain swaps", "with cell-wide moves"])
def test_same_seed_run_matches_stock_lists(
    kind: str,
    moves: str,
    toy_ce: Any,
    large_atoms: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The count of accepted trials restarts at each write of ensemble data.
    ensemble_kwargs: dict[str, Any] = {"ensemble_data_write_interval": 10_000}
    kwargs: dict[str, Any] = {"ensemble_kwargs": ensemble_kwargs}
    if moves == "with cell-wide moves":
        # One conventional cell along x is 36 sites, within each of the four
        # 108-site blocks. The sites are listed backwards, so that the order
        # they are touched in matters.
        shift = {
            site: site // 108 * 108 + (site + 36) % 108
            for site in reversed(range(len(large_atoms)))
        }
        ensemble_kwargs["moves"] = [(PairSwap(), 0.9), (SitePermutation([shift]), 0.1)]
        kwargs["ensemble_cls"] = (
            CustomCanonicalEnsemble
            if kind == "canonical"
            else CoordinatedCustomWangLandauEnsemble
        )
    with stock_site_lists(monkeypatch):
        stock = _replica(kind, toy_ce, large_atoms, **kwargs)
    deferred = _replica(kind, toy_ce, large_atoms, **kwargs)
    assert type(stock.ensemble.configuration) is ConfigurationManager
    assert type(deferred.ensemble.configuration) is DeferredSiteLists

    for replica in (stock, deferred):
        replica.advance(5000)

    state = checkpoint_state(deferred)
    assert state == checkpoint_state(stock)
    assert state["accepted_trials"] > 100
    if moves == "with cell-wide moves":
        rates = deferred.ensemble.acceptance_rates()
        assert rates["site_permutation"].accepted > 100
