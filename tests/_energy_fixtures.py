"""Test systems with three or more species for the energy tests."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from ase import Atoms
from ase.build import bulk, make_supercell
from icet import ClusterExpansion, ClusterSpace

Cell = int | tuple[int, int, int] | list[list[int]]


@dataclass(frozen=True)
class System:
    """A cluster expansion and the supercells to test it on.

    Attributes:
        primitive: structure the cluster space is built from.
        cutoffs: cluster cutoffs in Angstrom.
        chemical_symbols: allowed species, for all sites or for each site.
        cells: supercells, each a repeat or a 3x3 transformation matrix.
    """

    primitive: Atoms
    cutoffs: Sequence[float]
    chemical_symbols: list[str] | list[list[str]]
    cells: Sequence[Cell]

    def cluster_expansion(self) -> ClusterExpansion:
        """Build the cluster expansion, with reproducible random parameters."""
        cs = ClusterSpace(self.primitive, list(self.cutoffs), self.chemical_symbols)
        parameters = np.random.default_rng(0).normal(size=len(cs))
        return ClusterExpansion(cs, parameters)

    def supercells(self) -> list[Atoms]:
        """Build one structure for each entry in `cells`."""
        return [
            make_supercell(self.primitive, cell)
            if np.ndim(cell) == 2
            else self.primitive.repeat(cell)
            for cell in self.cells
        ]


def random_occupations(
    ce: ClusterExpansion, atoms: Atoms, rng: np.random.Generator
) -> np.ndarray:
    """Draw atomic numbers for `atoms`.

    Each site of an active sublattice takes one of that sublattice's species.
    Other sites keep the species they have.
    """
    occupations = atoms.numbers.copy()
    sublattices = ce.get_cluster_space_copy().get_sublattices(atoms)
    for sublattice in sublattices.active_sublattices:
        occupations[sublattice.indices] = rng.choice(
            sublattice.atomic_numbers, size=len(sublattice.indices)
        )
    return occupations


_SKEWED: list[Cell] = [
    [[2, 0, 0], [1, 2, 0], [0, 0, 3]],
    [[-2, 2, 2], [2, -2, 2], [2, 2, -2]],
]
_MANY_CELLS: list[Cell] = [1, 2, 3, (1, 1, 4), *_SKEWED]

_FCC = bulk("Au", "fcc", a=4.0)
_ROCKSALT = bulk("NaCl", "rocksalt", a=4.0)
_PEROVSKITE = Atoms(
    "BaTiO3",
    scaled_positions=[
        (0.0, 0.0, 0.0),
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.0),
        (0.5, 0.0, 0.5),
        (0.0, 0.5, 0.5),
    ],
    cell=[4.0, 4.0, 4.0],
    pbc=True,
)
_A_SPECIES = ["Ba", "Sr", "Ca"]
_ANIONS = ["O", "F", "N"]

SYSTEMS: dict[str, System] = {
    "fcc3": System(_FCC, (6.0, 4.5), ["Au", "Cu", "Ag"], _MANY_CELLS),
    "fcc4": System(_FCC, (4.5, 4.1), ["Au", "Cu", "Ag", "Pd"], [2, 3]),
    "fcc5": System(_FCC, (4.1, 2.9, 2.9), ["Au", "Cu", "Ag", "Pd", "Ni"], [2, 3]),
    "rocksalt32": System(
        _ROCKSALT,
        (4.1, 3.5, 2.9),
        [["Na", "K", "Li"], ["Cl", "Br"]],
        _MANY_CELLS,
    ),
    "rocksalt_vacancies": System(
        _ROCKSALT, (4.1, 3.5), [["Na", "K", "X"], ["Cl", "Br", "X"]], [2, 3]
    ),
    "perovskite": System(
        _PEROVSKITE,
        (4.1, 3.0),
        [_A_SPECIES, ["Ti", "Zr"], _ANIONS, _ANIONS, _ANIONS],
        [1, 2],
    ),
    "perovskite_fixed_b": System(
        _PEROVSKITE,
        (4.1, 3.0),
        [_A_SPECIES, ["Ti"], _ANIONS, _ANIONS, _ANIONS],
        [2],
    ),
    "hcp3": System(
        bulk("Mg", "hcp", a=3.0, c=4.9),
        (5.0, 4.0),
        ["Mg", "Zn", "Al"],
        [2, (3, 3, 2)],
    ),
}
