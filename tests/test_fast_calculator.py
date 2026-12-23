"""Tests for FastClusterExpansionCalculator, with icet's calculator as the reference."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from icet import ClusterExpansion
from icet.input_output.logging_tools import logger
from mchammer.calculators import ClusterExpansionCalculator
from mchammer.ensembles import CanonicalEnsemble

from mchammer_pt import FastClusterExpansionCalculator

from ._energy_fixtures import SYSTEMS, random_occupations


class _ComparingCalculator(ClusterExpansionCalculator):
    """icet's calculator, checking the fast one against every change asked of it."""

    def __init__(self, structure: Atoms, ce: ClusterExpansion) -> None:
        super().__init__(structure, ce)
        self.fast = FastClusterExpansionCalculator(structure, ce)
        self.n_compared = 0

    def calculate_change(
        self,
        *,
        sites: list[int],
        current_occupations: list[int],
        new_site_occupations: list[int],
    ) -> float:
        arguments = {
            "sites": sites,
            "current_occupations": current_occupations,
            "new_site_occupations": new_site_occupations,
        }
        expected = super().calculate_change(**arguments)
        assert self.fast.calculate_change(**arguments) == pytest.approx(
            expected, rel=0, abs=1e-9
        )
        self.n_compared += 1
        return expected


def test_list_read_only_and_32_bit_occupations_agree():
    system = SYSTEMS["rocksalt32"]
    ce = system.cluster_expansion()
    atoms = system.supercells()[1]
    calculator = FastClusterExpansionCalculator(atoms, ce)
    reference = ClusterExpansionCalculator(atoms, ce)
    rng = np.random.default_rng(1)
    occupations = random_occupations(ce, atoms, rng)
    sites = [0, 2]
    new_species = random_occupations(ce, atoms, rng)[sites].tolist()
    total = reference.calculate_total(occupations=occupations)
    reference.set_occupations(occupations)
    change = reference.calculate_change(
        sites=sites,
        current_occupations=occupations,
        new_site_occupations=new_species,
    )
    read_only = occupations.copy()
    read_only.flags.writeable = False
    writeable = occupations.astype(np.int64)  # passed to the tables uncopied
    forms = (occupations.tolist(), read_only, occupations.astype(np.int32), writeable)

    for form in forms:
        assert calculator.calculate_total(occupations=form) == pytest.approx(
            total, rel=0, abs=1e-8
        )
        assert calculator.calculate_change(
            sites=sites,
            current_occupations=form,
            new_site_occupations=new_species,
        ) == pytest.approx(change, rel=0, abs=1e-9)
    np.testing.assert_array_equal(writeable, occupations)


@pytest.mark.parametrize(
    "argument", ["sites", "current_occupations", "new_site_occupations"]
)
def test_values_that_are_not_integers_are_refused(toy_ce, toy_atoms, argument):
    calculator = FastClusterExpansionCalculator(toy_atoms, toy_ce)
    arguments = {
        "sites": [0],
        "current_occupations": toy_atoms.numbers,
        "new_site_occupations": [29],
    }
    arguments[argument] = np.asarray(arguments[argument]) + 0.5

    with pytest.raises(ValueError, match=f"{argument} must be integers"):
        calculator.calculate_change(**arguments)


def test_total_of_occupations_that_are_not_integers_is_refused(toy_ce, toy_atoms):
    calculator = FastClusterExpansionCalculator(toy_atoms, toy_ce)
    with pytest.raises(ValueError, match="occupations must be integers"):
        calculator.calculate_total(occupations=toy_atoms.numbers + 0.5)


def test_an_empty_change_is_zero(toy_ce, toy_atoms):
    calculator = FastClusterExpansionCalculator(toy_atoms, toy_ce)
    change = calculator.calculate_change(
        sites=[], current_occupations=toy_atoms.numbers, new_site_occupations=[]
    )
    assert change == 0.0


def test_new_occupations_may_be_a_view_of_the_current_ones():
    system = SYSTEMS["fcc3"]
    ce = system.cluster_expansion()
    # A non-diagonal cell: reversing a diagonal one does not change its energy.
    atoms = system.supercells()[5]
    calculator = FastClusterExpansionCalculator(atoms, ce)
    reference = ClusterExpansionCalculator(atoms, ce)
    occupations = random_occupations(ce, atoms, np.random.default_rng(8))
    occupations = occupations.astype(np.int64)
    arguments = {
        "sites": np.arange(len(atoms)),
        "current_occupations": occupations,
        "new_site_occupations": occupations[::-1],
    }
    reference.set_occupations(occupations)
    expected = reference.calculate_change(**arguments)

    assert calculator.calculate_change(**arguments) == pytest.approx(
        expected, rel=0, abs=1e-9
    )


def test_cluster_expansion_is_separate_from_the_callers(toy_ce, toy_atoms):
    original = np.array(toy_ce.parameters)
    calculator = FastClusterExpansionCalculator(toy_atoms, toy_ce)

    toy_ce.parameters[0] = 5.0
    calculator.cluster_expansion.parameters[1] = 5.0

    np.testing.assert_array_equal(calculator.cluster_expansion.parameters, original)
    np.testing.assert_array_equal(toy_ce.parameters[1:], original[1:])


def test_self_interacting_cell_logs_icets_warning(toy_ce, toy_atoms, monkeypatch):
    messages: list[str] = []
    monkeypatch.setattr(logger, "warning", messages.append)
    system = SYSTEMS["fcc3"]
    ce = system.cluster_expansion()
    atoms = system.supercells()[0]

    ClusterExpansionCalculator(atoms, ce)
    FastClusterExpansionCalculator(atoms, ce)

    expected, warning = messages
    assert warning == expected

    messages.clear()
    FastClusterExpansionCalculator(toy_atoms, toy_ce)
    assert not messages


def test_sublattices_match_icet():
    system = SYSTEMS["rocksalt32"]
    ce = system.cluster_expansion()
    atoms = system.supercells()[2]
    calculator = FastClusterExpansionCalculator(atoms, ce)
    reference = ClusterExpansionCalculator(atoms, ce)

    def described(sublattices):
        return [(s.chemical_symbols, list(s.indices)) for s in sublattices]

    assert described(calculator.sublattices) == described(reference.sublattices)


@pytest.mark.parametrize("system", ["toy", "rocksalt32"])
def test_every_change_proposed_in_a_canonical_run_matches_icet(
    system, toy_ce, toy_atoms
):
    if system == "toy":
        ce, atoms = toy_ce, toy_atoms
    else:
        ce = SYSTEMS[system].cluster_expansion()
        atoms = SYSTEMS[system].supercells()[2]
        atoms.numbers = random_occupations(ce, atoms, np.random.default_rng(1))
    calculator = _ComparingCalculator(atoms, ce)
    ensemble = CanonicalEnsemble(atoms, calculator, temperature=1000.0, random_seed=1)

    ensemble.run(2000)

    assert calculator.n_compared > 1000
