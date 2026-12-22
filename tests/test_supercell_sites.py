"""Tests for matching supercell sites to primitive sites and cell offsets."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache

import numpy as np
import pytest
from ase import Atoms

from mchammer_pt.supercell_sites import SupercellSites

from ._energy_fixtures import SYSTEMS

CASES = [
    (key, index)
    for key, system in SYSTEMS.items()
    for index in range(len(system.cells))
]
SKEWED_CASES = [
    (key, index) for key, index in CASES if np.ndim(SYSTEMS[key].cells[index]) == 2
]


@cache
def _primitive(key: str) -> Atoms:
    return SYSTEMS[key].cluster_expansion().primitive_structure


def _case(key: str, index: int) -> tuple[Atoms, Atoms]:
    """Return a supercell and the primitive cell of its cluster expansion."""
    return SYSTEMS[key].supercells()[index], _primitive(key)


@pytest.mark.parametrize("key, index", CASES)
def test_every_site_is_found_at_its_own_offset(key: str, index: int) -> None:
    structure, primitive = _case(key, index)
    sites = SupercellSites(structure, primitive)

    assert sites.n_cells == len(structure) // len(primitive)
    np.testing.assert_allclose(
        primitive.positions[sites.primitive_site]
        + sites.offset @ primitive.cell.array,
        structure.positions,
        rtol=0,
        atol=1e-3,
    )
    for j in range(len(primitive)):
        own = np.flatnonzero(sites.primitive_site == j)
        assert len(own) == sites.n_cells
        np.testing.assert_array_equal(sites.find(j, sites.offset[own]), own)


@pytest.mark.parametrize("key, index", SKEWED_CASES)
def test_offsets_one_supercell_vector_apart_are_the_same_site(
    key: str, index: int
) -> None:
    structure, primitive = _case(key, index)
    sites = SupercellSites(structure, primitive)
    vectors = np.rint(
        structure.cell.array @ np.linalg.inv(primitive.cell.array)
    ).astype(int)

    assert len(np.unique(sites.wrap(sites.offset))) == sites.n_cells
    for vector in [*vectors, *-vectors, vectors.sum(axis=0)]:
        shifted = sites.offset + vector
        np.testing.assert_array_equal(sites.wrap(shifted), sites.wrap(sites.offset))
        for j in range(len(primitive)):
            np.testing.assert_array_equal(
                sites.find(j, shifted), sites.find(j, sites.offset)
            )


@pytest.mark.parametrize("key, index", CASES)
def test_shuffled_atoms_are_matched(key: str, index: int) -> None:
    structure, primitive = _case(key, index)
    order = np.random.default_rng(0).permutation(len(structure))
    shuffled = structure[order]
    sites = SupercellSites(structure, primitive)
    shuffled_sites = SupercellSites(shuffled, primitive)

    for j in range(len(primitive)):
        np.testing.assert_array_equal(
            shuffled.positions[shuffled_sites.find(j, sites.offset)],
            structure.positions[sites.find(j, sites.offset)],
        )


def _stretch_cell(atoms: Atoms) -> Atoms:
    atoms.set_cell(atoms.cell * 1.01, scale_atoms=True)
    return atoms


def _displace_atom(atoms: Atoms) -> Atoms:
    atoms.positions[0, 0] += 0.05
    return atoms


def _remove_atom(atoms: Atoms) -> Atoms:
    del atoms[0]
    return atoms


def _duplicate_atom(atoms: Atoms) -> Atoms:
    return atoms + atoms[[0]]


@pytest.mark.parametrize(
    "damage, match",
    [
        (_stretch_cell, "multiple of the primitive cell"),
        (_displace_atom, "does not match"),
        (_remove_atom, "missing"),
        (_duplicate_atom, "more than once"),
    ],
)
def test_unusable_structure_raises(
    damage: Callable[[Atoms], Atoms], match: str
) -> None:
    structure, primitive = _case("rocksalt32", 1)

    with pytest.raises(ValueError, match=match):
        SupercellSites(damage(structure), primitive)
