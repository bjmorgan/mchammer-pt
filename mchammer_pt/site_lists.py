"""A `ConfigurationManager` that updates its site lists only when they are read.

icet's `ConfigurationManager` keeps, for each sublattice and species, a list
of the sites holding that species, and removes sites from these lists one at
a time on every update. `DeferredSiteLists` records which sites changed and
updates the affected lists when they are next read. The lists hold the
same sites in the same order as icet's: untouched sites keep their order,
followed by the touched sites in the order they were last touched.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

import numpy as np
from ase import Atoms
from icet.core.sublattices import Sublattices
from icet.tools.geometry import atomic_number_to_chemical_symbol
from mchammer.configuration_manager import ConfigurationManager, SwapNotPossibleError
from mchammer.ensembles.base_ensemble import BaseEnsemble

# Atomic numbers run from 0 (vacancy) to 118.
_N_ATOMIC_NUMBERS = 119

# In smaller supercells, swaps are faster with icet's `ConfigurationManager`.
_MIN_SITES = 400

# Up to this many changed sites are moved one at a time, which is faster than
# rebuilding the lists.
_MAX_MOVED_SINGLY = 6


class DeferredSiteLists(ConfigurationManager):  # type: ignore[misc]
    """`ConfigurationManager` that defers the upkeep of its site lists.

    `_sites_by_species` holds one dictionary per sublattice, mapping each
    allowed atomic number to an array of sites. Reading it applies any saved
    changes. The arrays are the manager's own and must be treated as
    read-only: a change made in place alters the lists until the array is
    next replaced by a rebuild.

    Args:
        structure: configuration to be handled.
        sublattices: sublattices defining the allowed occupations.
    """

    def __init__(self, structure: Atoms, sublattices: Sublattices) -> None:
        super().__init__(structure, sublattices)
        n_sites = len(self._occupations)
        self._sites_of_sublattice = [sublattice.indices for sublattice in sublattices]
        self._sublattice_of_site = np.zeros(n_sites, dtype=int)
        self._is_allowed = np.zeros((len(sublattices), _N_ATOMIC_NUMBERS), dtype=bool)
        for index, sublattice in enumerate(sublattices):
            self._sublattice_of_site[sublattice.indices] = index
            self._is_allowed[index, sublattice.atomic_numbers] = True

    @property
    def n_pending(self) -> int:
        """Number of changed sites not yet applied to the site lists."""
        return self._n_pending

    @property
    def _sites_by_species(self) -> list[dict[int, np.ndarray]]:
        self._apply_pending()
        return self._site_lists

    @_sites_by_species.setter
    def _sites_by_species(
        self, sites_by_species: Sequence[dict[int, Sequence[int]]]
    ) -> None:
        self._site_lists = [
            {species: np.array(sites, dtype=int) for species, sites in lists.items()}
            for lists in sites_by_species
        ]
        self._clear_pending()

    def update_occupations(self, sites: list[int], species: list[int]) -> None:
        """Change the species on a set of sites.

        Nothing is changed if the update is refused.

        Args:
            sites: indices of the sites to change, each given once.
            species: new atomic number for each site.

        Raises:
            ValueError: if `sites` and `species` differ in length, either
                holds anything but integers, a site is out of range or
                repeated, or a species is not allowed on its site.
        """
        changed = np.asarray(sites)
        numbers = np.asarray(species)
        self._check_update(changed, numbers)
        if not changed.size:
            return
        # A copy, as the caller may reuse its array before the lists are rebuilt.
        changed = changed.astype(int)
        self._pending.append((changed, self._occupations[changed]))
        self._occupations[changed] = numbers
        self._n_pending += changed.size
        # Bounds the memory used by runs that never read the lists.
        if self._n_pending >= len(self._occupations):
            self._apply_pending()

    def get_swapped_state(
        self,
        sublattice_index: int,
        allowed_species: list[int] | None = None,
        allowed_sites: list[int] | None = None,
    ) -> tuple[list[int], list[int]]:
        """Pick two sites of different species to exchange.

        Draws the same random numbers, and returns the same swap, as icet's
        method.

        Args:
            sublattice_index: sublattice to pick the sites from.
            allowed_species: atomic numbers the swap is restricted to.
            allowed_sites: site indices the swap is restricted to.

        Returns:
            The two sites, and the species on each after the swap.

        Raises:
            SwapNotPossibleError: if there is no pair of sites to exchange.
        """
        lists = self._sites_by_species[sublattice_index]
        groups: Sequence[np.ndarray | list[int]]
        if allowed_species is None:
            groups = [self._sites_of_sublattice[sublattice_index]]
        else:
            # icet takes the sites of each species in increasing order here.
            groups = [np.sort(lists[species]) for species in allowed_species]
        first = _pick_site(groups, allowed_sites)
        if first is None:
            raise SwapNotPossibleError(
                f"No site to swap on sublattice {sublattice_index}."
            )

        current = self._occupations[first]
        if allowed_species is None:
            allowed_species = self.sublattices[sublattice_index].atomic_numbers
        # The set expression fixes the order of the species, as in icet.
        others = set(allowed_species) - set([current])
        second = _pick_site([lists[species] for species in others], allowed_sites)
        if second is None:
            symbol = atomic_number_to_chemical_symbol([current])[0]
            raise SwapNotPossibleError(
                f"No site on sublattice {sublattice_index} to swap with a site "
                f"holding {symbol}."
            )
        return [first, second], [self._occupations[second], current]

    def _check_update(self, sites: np.ndarray, species: np.ndarray) -> None:
        """Raise `ValueError` if an update cannot be made."""
        if sites.ndim != 1 or sites.shape != species.shape:
            raise ValueError(
                f"Expected one species for each site, got sites of shape "
                f"{sites.shape} and species of shape {species.shape}."
            )
        # An empty sequence converts to a float array.
        if not sites.size:
            return
        if sites.dtype.kind not in "iu" or species.dtype.kind not in "iu":
            raise ValueError(
                f"Sites and species must be integers, got {sites.tolist()} and "
                f"{species.tolist()}."
            )
        if sites.min() < 0 or sites.max() >= len(self._occupations):
            raise ValueError(f"Invalid site index in {sites.tolist()}.")
        if (
            species.min() < 0
            or species.max() >= _N_ATOMIC_NUMBERS
            or not self._is_allowed[self._sublattice_of_site[sites], species].all()
        ):
            raise ValueError(
                f"Species {species.tolist()} not allowed on sites {sites.tolist()}."
            )
        if len(set(sites.tolist())) != sites.size:
            raise ValueError(f"Repeated site in {sites.tolist()}.")

    def _clear_pending(self) -> None:
        """Forget the saved changes."""
        # The sites of each update, and the species they held before it.
        self._pending: list[tuple[np.ndarray, np.ndarray]] = []
        self._n_pending = 0

    def _apply_pending(self) -> None:
        """Move every changed site to the end of the list for its species."""
        if not self._pending:
            return
        if self._n_pending <= _MAX_MOVED_SINGLY:
            self._move_singly()
        else:
            self._rebuild_lists()
        self._clear_pending()

    def _move_singly(self) -> None:
        """Move the changed sites one at a time."""
        # The species each site is listed under, in the order of last change.
        listed_under: dict[int, int] = {}
        for sites, species in self._pending:
            for site, number in zip(sites.tolist(), species.tolist(), strict=True):
                listed_under[site] = listed_under.pop(site, number)
        for site, number in listed_under.items():
            lists = self._site_lists[self._sublattice_of_site[site]]
            lists[number] = lists[number][lists[number] != site]
            current = int(self._occupations[site])
            lists[current] = np.concatenate((lists[current], (site,)))

    def _rebuild_lists(self) -> None:
        """Rebuild the lists of every sublattice with a changed site."""
        changed = _in_order_of_last_occurrence(
            np.concatenate([sites for sites, _ in self._pending])
        )
        is_changed = np.zeros(len(self._occupations), dtype=bool)
        is_changed[changed] = True
        sublattice_of_changed = self._sublattice_of_site[changed]
        for index in np.unique(sublattice_of_changed):
            moved = changed[sublattice_of_changed == index]
            moved_species = self._occupations[moved]
            lists = self._site_lists[index]
            for species, sites in lists.items():
                lists[species] = np.concatenate(
                    [sites[~is_changed[sites]], moved[moved_species == species]]
                )


def _pick_site(
    groups: Sequence[np.ndarray | list[int]], allowed_sites: list[int] | None
) -> int | None:
    """Pick a random site from groups of sites placed end to end.

    Args:
        groups: sites to pick from.
        allowed_sites: if given, the only sites that may be picked.

    Returns:
        The site, or `None` if there is none to pick.
    """
    if allowed_sites is not None:
        candidates: list[int] = []
        for sites in groups:
            if isinstance(sites, np.ndarray):
                # Plain ints are quicker to put in a set than numpy ones.
                sites = sites.tolist()
            candidates.extend(sites)
        # The set expression fixes the order of the sites, as in icet.
        groups = [list(set(candidates).intersection(allowed_sites))]
    total = sum(len(sites) for sites in groups)
    if not total:
        return None
    # Indexed by position, as joining the groups would copy every site.
    position = random.randrange(total)
    for sites in groups:
        if position < len(sites):
            break
        position -= len(sites)
    return sites[position]


def _in_order_of_last_occurrence(sites: np.ndarray) -> np.ndarray:
    """Return the distinct values of `sites`, ordered by their last occurrence."""
    backwards = sites[::-1]
    _, first_seen = np.unique(backwards, return_index=True)
    return backwards[np.sort(first_seen)][::-1]


def install_deferred_site_lists(ensemble: BaseEnsemble) -> None:
    """Give an ensemble a `DeferredSiteLists` configuration manager.

    The configuration, the order of the site lists and any neighbour
    constraint carry over. An ensemble with its own `ConfigurationManager`
    subclass is left alone, and so is one with a small supercell, where icet's
    class is faster. Trajectories are the same with either class.

    Args:
        ensemble: ensemble whose `configuration` is replaced.
    """
    current = ensemble.configuration
    if type(current) is not ConfigurationManager:
        return
    if len(current.occupations) < _MIN_SITES:
        return
    deferred = DeferredSiteLists(current.structure, current.sublattices)
    deferred._sites_by_species = current._sites_by_species
    deferred.set_neighbor_sites_to_avoid(current.neighbor_sites_to_avoid)
    ensemble.configuration = deferred
