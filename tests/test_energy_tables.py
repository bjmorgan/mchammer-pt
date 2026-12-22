"""Tests for the energy tables, with icet's own calculator as the reference."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import cache

import numpy as np
import pytest
from ase import Atoms
from icet import ClusterExpansion, ClusterSpace
from mchammer.calculators import ClusterExpansionCalculator

from mchammer_pt.energy_tables import EnergyTables, energy_change

from ._energy_fixtures import SYSTEMS, random_occupations

CASES = [
    (key, index)
    for key, system in SYSTEMS.items()
    for index in range(len(system.cells))
]
N_CHANGES = 100
NICKEL = 28


@dataclass(frozen=True)
class Model:
    """Energy tables and icet's calculator for one supercell.

    Attributes:
        atoms: the supercell.
        ce: cluster expansion the tables are built from.
        tables: the energy tables.
        reference: icet's calculator, built from its own cluster expansion.
        allowed: atomic numbers allowed on each site, empty for a fixed site.
    """

    atoms: Atoms
    ce: ClusterExpansion
    tables: EnergyTables
    reference: ClusterExpansionCalculator
    allowed: list[list[int]]

    @property
    def active_sites(self) -> np.ndarray:
        return np.flatnonzero([len(species) > 0 for species in self.allowed])

    def random_species(self, sites: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return np.array([rng.choice(self.allowed[site]) for site in sites])

    def expected_change(
        self, occupations: np.ndarray, sites: np.ndarray, new_species: np.ndarray
    ) -> float:
        return self.reference.calculate_change(
            sites=sites.tolist(),
            current_occupations=occupations.copy(),
            new_site_occupations=new_species.tolist(),
        )

    def expected_total(self, occupations: np.ndarray) -> float:
        return self.reference.calculate_total(occupations=occupations)


def _model(atoms: Atoms, ce: ClusterExpansion) -> Model:
    """Build the tables from `ce`, and the reference from a copy of it."""
    tables = EnergyTables(atoms, ce)
    copy = ClusterExpansion(ce.get_cluster_space_copy(), ce.parameters.copy())
    reference = ClusterExpansionCalculator(atoms, copy)
    allowed: list[list[int]] = [[] for _ in atoms]
    for sublattice in reference.sublattices.active_sublattices:
        for site in sublattice.indices:
            allowed[site] = list(sublattice.atomic_numbers)
    return Model(atoms, ce, tables, reference, allowed)


@cache
def _case(key: str, index: int) -> Model:
    system = SYSTEMS[key]
    return _model(system.supercells()[index], system.cluster_expansion())


def _check_changes(model: Model, n_changes: int = N_CHANGES) -> None:
    """Compare random changes, and one of every active site, with icet."""
    rng = np.random.default_rng(1)
    z = random_occupations(model.ce, model.atoms, rng)
    choices = [
        rng.choice(model.active_sites, size=rng.integers(1, 13))
        for _ in range(n_changes)
    ]
    for sites in [*choices, model.active_sites]:
        new_species = model.random_species(sites, rng)
        before = z.copy()
        expected = model.expected_change(z, sites, new_species)
        change = model.tables.change(z, sites, new_species)
        assert change == pytest.approx(expected, abs=1e-9)
        np.testing.assert_array_equal(z, before)


def _check_totals(model: Model) -> None:
    """Compare the totals of random arrangements with icet."""
    rng = np.random.default_rng(2)
    for _ in range(10):
        z = random_occupations(model.ce, model.atoms, rng)
        before = z.copy()
        expected = model.expected_total(z)
        assert model.tables.total(z) == pytest.approx(expected, abs=1e-8)
        np.testing.assert_array_equal(z, before)


@pytest.mark.parametrize("key, index", CASES)
def test_changes_match_icet(key: str, index: int) -> None:
    _check_changes(_case(key, index))


@pytest.mark.parametrize("key, index", CASES)
def test_totals_match_icet(key: str, index: int) -> None:
    _check_totals(_case(key, index))


@pytest.mark.parametrize("key", SYSTEMS)
def test_change_is_the_difference_of_totals(key: str) -> None:
    model = _case(key, len(SYSTEMS[key].cells) - 1)
    rng = np.random.default_rng(3)
    before = random_occupations(model.ce, model.atoms, rng)
    after = random_occupations(model.ce, model.atoms, rng)
    sites = np.flatnonzero(before != after)

    change = model.tables.change(before, sites, after[sites])

    difference = model.tables.total(after) - model.tables.total(before)
    assert change == pytest.approx(difference, abs=1e-8)


def test_new_species_may_be_a_view_of_the_occupations() -> None:
    # A non-diagonal cell: reversing a diagonal one does not change its energy.
    model = _case("fcc3", 5)
    z = random_occupations(model.ce, model.atoms, np.random.default_rng(8))
    sites = np.arange(len(z))
    expected = model.tables.change(z, sites, z[::-1].copy())

    change = model.tables.change(z, sites, z[::-1])

    assert change == pytest.approx(expected, rel=0, abs=1e-9)


def test_shuffled_atoms_match_icet() -> None:
    system = SYSTEMS["rocksalt32"]
    atoms = system.primitive.repeat(3)
    atoms = atoms[np.random.default_rng(4).permutation(len(atoms))]
    model = _model(atoms, system.cluster_expansion())
    _check_changes(model)
    _check_totals(model)


def test_merged_orbits_match_icet() -> None:
    system = SYSTEMS["fcc3"]
    cs = system.cluster_expansion().get_cluster_space_copy()
    cs.merge_orbits({1: [2]})
    parameters = np.random.default_rng(5).normal(size=len(cs))
    model = _model(system.primitive.repeat(3), ClusterExpansion(cs, parameters))
    _check_changes(model)
    _check_totals(model)


def _merged_rocksalt(species: list[list[str]], into: int, orbit: int) -> Model:
    """A 54-site rocksalt model with one orbit merged into another."""
    primitive = SYSTEMS["rocksalt32"].primitive
    cs = ClusterSpace(primitive, [4.1, 3.5], species)
    cs.merge_orbits({into: [orbit]})
    parameters = np.random.default_rng(7).normal(size=len(cs))
    return _model(primitive.repeat(3), ClusterExpansion(cs, parameters))


@pytest.mark.parametrize("into, orbit", [(0, 1), (3, 4), (6, 7), (12, 13)])
@pytest.mark.parametrize(
    "species",
    [[["Na", "K", "Li"], ["Na", "K"]], [["Na", "K", "Li", "Cs"], ["K", "Li"]]],
    ids=["NaKLi-NaK", "NaKLiCs-KLi"],
)
def test_orbits_merged_with_fewer_species_match_icet(
    species: list[list[str]], into: int, orbit: int
) -> None:
    model = _merged_rocksalt(species, into, orbit)
    _check_changes(model)
    _check_totals(model)


def test_orbits_merged_with_more_species_are_refused() -> None:
    with pytest.raises(ValueError, match="orbit 3"):
        _merged_rocksalt([["Na", "K"], ["Na", "K", "Li"]], 3, 4)


def test_orbits_without_parameters_are_left_out() -> None:
    # The 4x4x4 cell is self-interacting only through orbits longer than 5.
    system = SYSTEMS["fcc3"]
    ce = system.cluster_expansion()
    parameters = ce.parameters.copy()
    for term in ce._cluster_space.as_list[1:]:
        if term["radius"] > 2.5:
            parameters[term["index"]] = 0.0
    ce = ClusterExpansion(ce.get_cluster_space_copy(), parameters)
    model = _model(system.primitive.repeat(4), ce)

    assert not model.tables.self_interacting
    np.testing.assert_array_equal(ce.parameters, parameters)
    _check_changes(model)
    _check_totals(model)


@pytest.mark.parametrize(
    "key, cell, n", [("fcc3", (1, 2, 3), 729), ("rocksalt32", (1, 2, 2), 1296)]
)
def test_every_arrangement_matches_icet(
    key: str, cell: tuple[int, int, int], n: int
) -> None:
    system = SYSTEMS[key]
    model = _model(system.primitive.repeat(cell), system.cluster_expansion())
    count = 0
    for arrangement in itertools.product(*model.allowed):
        z = np.array(arrangement)
        assert model.tables.total(z) == pytest.approx(
            model.expected_total(z), abs=1e-8
        )
        if count % 8 == 0:
            for site, species in enumerate(model.allowed):
                for number in species:
                    sites, new_species = np.array([site]), np.array([number])
                    assert model.tables.change(z, sites, new_species) == pytest.approx(
                        model.expected_change(z, sites, new_species), abs=1e-9
                    )
        count += 1
    assert count == n


@pytest.mark.parametrize(
    "key, repeat, expected",
    [
        ("fcc3", 4, True),
        ("fcc3", 5, False),
        ("rocksalt32", 2, True),
        ("rocksalt32", 3, False),
    ],
)
def test_self_interaction_agrees_with_icet(
    key: str, repeat: int, expected: bool
) -> None:
    ce = SYSTEMS[key].cluster_expansion()
    atoms = SYSTEMS[key].primitive.repeat(repeat)
    assert EnergyTables(atoms, ce).self_interacting is expected
    assert ce._cluster_space.is_supercell_self_interacting(atoms) is expected


@pytest.fixture
def rocksalt() -> tuple[EnergyTables, np.ndarray]:
    """Tables for a 54-site rocksalt cell, with sodium on site 0."""
    model = _case("rocksalt32", 2)
    z = random_occupations(model.ce, model.atoms, np.random.default_rng(6))
    z[0] = 11
    return model.tables, z


@pytest.mark.parametrize(
    "sites, new_species",
    [
        pytest.param([-1], [19], id="site -1"),
        pytest.param([54], [19], id="site N"),
        pytest.param([0, 2], [19], id="two sites, one species"),
        pytest.param([0], [NICKEL], id="species of no site"),
        pytest.param([0], [17], id="species of the other sublattice"),
        pytest.param([0], [500], id="species 500"),
        pytest.param([2, 0], [19, NICKEL], id="second species"),
    ],
)
def test_bad_changes_are_refused(
    rocksalt: tuple[EnergyTables, np.ndarray], sites: list[int], new_species: list[int]
) -> None:
    tables, z = rocksalt
    before = z.copy()
    with pytest.raises(ValueError):
        tables.change(z, np.array(sites), np.array(new_species))
    np.testing.assert_array_equal(z, before)


def test_occupations_of_the_wrong_length_are_refused(
    rocksalt: tuple[EnergyTables, np.ndarray],
) -> None:
    tables, z = rocksalt
    for wrong in (z[:-3], np.tile(z, 2)):
        with pytest.raises(ValueError, match="occupations must have one entry"):
            energy_change(tables.arrays, wrong, np.array([0]), np.array([19]))
        with pytest.raises(ValueError, match="occupations must have one entry"):
            tables.total(wrong)


@pytest.mark.parametrize("new_species", [[19], [19, 19, 19]])
def test_a_species_is_needed_for_every_changed_site(
    rocksalt: tuple[EnergyTables, np.ndarray], new_species: list[int]
) -> None:
    tables, z = rocksalt
    with pytest.raises(ValueError, match="new_species must have one entry"):
        energy_change(tables.arrays, z, np.array([0, 2]), np.array(new_species))


@pytest.mark.parametrize("number", [NICKEL, 500, -1])
def test_total_names_the_first_site_with_a_disallowed_species(
    rocksalt: tuple[EnergyTables, np.ndarray], number: int
) -> None:
    tables, z = rocksalt
    z[7] = number
    z[30] = NICKEL
    with pytest.raises(ValueError, match=rf"atomic number {number} .* site 7\b"):
        tables.total(z)


def test_occupations_with_a_disallowed_species_are_refused(
    rocksalt: tuple[EnergyTables, np.ndarray],
) -> None:
    tables, z = rocksalt
    distances = _case("rocksalt32", 2).atoms.get_distances(0, range(54), mic=True)
    z[np.argsort(distances)[1]] = NICKEL
    before = z.copy()
    with pytest.raises(ValueError):
        tables.change(z, np.array([0]), np.array([19]))
    np.testing.assert_array_equal(z, before)
