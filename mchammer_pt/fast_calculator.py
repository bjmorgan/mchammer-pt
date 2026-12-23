"""A cluster expansion calculator that reads energies from lookup tables.

It gives the same total energies and energy changes as icet's
`ClusterExpansionCalculator` with its default scaling.
"""

from __future__ import annotations

import numpy as np
from ase import Atoms
from icet import ClusterExpansion
from icet.core.sublattices import Sublattices
from icet.input_output.logging_tools import logger
from mchammer.calculators.base_calculator import BaseCalculator
from numpy.typing import ArrayLike

from mchammer_pt.energy_tables import EnergyTables


class FastClusterExpansionCalculator(BaseCalculator):  # type: ignore[misc]
    """Calculator for `mchammer` ensembles, backed by `EnergyTables`."""

    def __init__(
        self,
        structure: Atoms,
        cluster_expansion: ClusterExpansion,
        name: str = "Fast Cluster Expansion Calculator",
    ) -> None:
        """Set up the calculator for `structure`.

        Args:
            structure: a supercell of the cluster expansion's primitive cell.
            cluster_expansion: the cluster expansion, which is not modified.
            name: human-readable name of the calculator.

        Raises:
            ValueError: if `structure` is not a supercell of the primitive cell.
        """
        super().__init__(name=name)
        self._tables = EnergyTables(structure, cluster_expansion)
        if self._tables.self_interacting:
            logger.warning(
                "The ClusterExpansionCalculator self-interacts, "
                "which may lead to erroneous results. To avoid "
                "self-interaction, use a larger supercell or a "
                "cluster space with shorter cutoffs."
            )
        self._cluster_expansion = cluster_expansion.copy()
        cluster_space = cluster_expansion.get_cluster_space_copy()
        self._sublattices = cluster_space.get_sublattices(structure)

    @property
    def cluster_expansion(self) -> ClusterExpansion:
        """Copy of the cluster expansion the calculator was set up from."""
        return self._cluster_expansion.copy()

    @property
    def sublattices(self) -> Sublattices:
        """Sublattices of the calculator's structure."""
        return self._sublattices

    def calculate_total(self, *, occupations: ArrayLike) -> float:
        """Total energy of an arrangement.

        Args:
            occupations: atomic number of every site.

        Returns:
            The energy of the supercell.

        Raises:
            ValueError: if `occupations` has the wrong length, holds anything
                but integers, or holds a species that is not allowed on its
                site.
        """
        return self._tables.total(_writeable_int64(occupations, "occupations"))

    def calculate_change(
        self,
        *,
        sites: ArrayLike,
        current_occupations: ArrayLike,
        new_site_occupations: ArrayLike,
    ) -> float:
        """Energy change from changing the species on some sites.

        Args:
            sites: indices of the sites to change.
            current_occupations: atomic number of every site before the change.
            new_site_occupations: atomic number to place on each of `sites`.

        Returns:
            The change in the total energy.

        Raises:
            ValueError: if an array has the wrong length or holds anything but
                integers, a site is out of range, or a changed site or one of
                its neighbours holds or is given a species that is not allowed
                on it.
        """
        return self._tables.change(
            _writeable_int64(current_occupations, "current_occupations"),
            _int64(sites, "sites"),
            _int64(new_site_occupations, "new_site_occupations"),
        )


def _int64(values: ArrayLike, name: str) -> np.ndarray:
    """`values` as an int64 array, copied only if necessary.

    Raises:
        ValueError: if `values`, called `name` in the message, holds anything
            but integers.
    """
    array = np.asarray(values)
    # An empty sequence converts to a float array.
    if array.size and array.dtype.kind not in "iu":
        raise ValueError(f"{name} must be integers, got an array of {array.dtype}")
    return array.astype(np.int64, copy=False)


def _writeable_int64(values: ArrayLike, name: str) -> np.ndarray:
    """`_int64(values, name)` as a contiguous, writeable array.

    `EnergyTables` writes to the array during a calculation and restores it.
    """
    return np.require(_int64(values, name), requirements=["C", "W"])
