"""Energies of a cluster expansion on a supercell, from lookup tables.

The energy of one cluster depends only on the species on its sites, so it is
held in a table with one axis for each site. The tables around a site are the
same for all of its translations, and are stored once for each site of the
primitive cell. Changing the species of a site changes the energy by the
difference of two entries in each table around it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers
from icet import ClusterExpansion, ClusterSpace
from numba import njit

from mchammer_pt.supercell_sites import SupercellSites

# A site relative to another: its primitive site and wrapped cell offset.
_Label = tuple[int, int]


class EnergyArrays(NamedTuple):
    """The arrays read by `energy_change`.

    A site's species index is the position of its species among those allowed
    on it. Clusters are grouped by the primitive site they surround.

    Attributes:
        primitive_site: primitive site of each supercell site, shape (N,).
        neighbours: supercell indices of the sites that share a cluster with
            each supercell site, shape (N, max neighbours).
        n_neighbours: number of neighbours of each primitive site.
        n_species: number of species allowed on each primitive site.
        species_index: species index of each atomic number on each primitive
            site, -1 if not allowed, shape (n primitive sites, 119).
        cluster_start: index of the first cluster of each primitive site, and
            the total number of clusters, shape (n primitive sites + 1,).
        cluster_slots: columns of `neighbours` holding the other sites of each
            cluster, shape (n clusters, max other sites).
        cluster_strides: number of table rows between successive species of
            each of those sites, 0 where a slot is unused. A row holds one
            entry for each species of the changing site.
        table_start: index in `tables` of each cluster's first entry.
        tables: energies of all clusters, the changing site on the last axis.
    """

    primitive_site: np.ndarray
    neighbours: np.ndarray
    n_neighbours: np.ndarray
    n_species: np.ndarray
    species_index: np.ndarray
    cluster_start: np.ndarray
    cluster_slots: np.ndarray
    cluster_strides: np.ndarray
    table_start: np.ndarray
    tables: np.ndarray


@njit
def _species_index(arrays: EnergyArrays, site: int, number: int) -> int:
    """Species index of an atomic number on a supercell site, -1 if not allowed."""
    if number < 0 or number >= arrays.species_index.shape[1]:
        return -1
    return arrays.species_index[arrays.primitive_site[site], number]


@njit
def energy_change(
    arrays: EnergyArrays,
    occupations: np.ndarray,
    sites: np.ndarray,
    new_species: np.ndarray,
) -> float:
    """Energy change from placing `new_species` on `sites`, one after another.

    `occupations` is modified during the calculation and restored before
    returning or raising. `sites` and `new_species` must not share memory with
    it.

    Args:
        arrays: the energy tables.
        occupations: atomic number of every supercell site, int64.
        sites: supercell sites to change, int64. A site may be repeated.
        new_species: atomic number to place on each of `sites`, int64.

    Returns:
        The change in the total energy.

    Raises:
        ValueError: if an array has the wrong length, a site is out of range,
            or a changed site or one of its neighbours holds or is given a
            species that is not allowed on it.
    """
    if len(occupations) != len(arrays.primitive_site):
        raise ValueError("occupations must have one entry for each supercell site")
    if len(new_species) != len(sites):
        raise ValueError("new_species must have one entry for each changed site")
    n_changes = len(sites)
    for q in range(n_changes):
        if sites[q] < 0 or sites[q] >= len(occupations):
            raise ValueError("site index out of range")
        if _species_index(arrays, sites[q], new_species[q]) < 0:
            raise ValueError("new species is not allowed on its site")
    previous = np.empty(n_changes, occupations.dtype)
    index = np.zeros(arrays.neighbours.shape[1], np.int64)
    change = 0.0
    valid = True
    for q in range(n_changes):
        site = sites[q]
        previous[q] = occupations[site]
        if previous[q] == new_species[q]:
            continue
        kind = arrays.primitive_site[site]
        old = _species_index(arrays, site, previous[q])
        new = _species_index(arrays, site, new_species[q])
        valid &= old >= 0
        for m in range(arrays.n_neighbours[kind]):
            neighbour = arrays.neighbours[site, m]
            index[m] = _species_index(arrays, neighbour, occupations[neighbour])
            valid &= index[m] >= 0
        occupations[site] = new_species[q]
        if not valid:
            continue
        for c in range(arrays.cluster_start[kind], arrays.cluster_start[kind + 1]):
            row = 0
            for m in range(arrays.cluster_slots.shape[1]):
                row += arrays.cluster_strides[c, m] * index[arrays.cluster_slots[c, m]]
            start = arrays.table_start[c] + row * arrays.n_species[kind]
            change += arrays.tables[start + new] - arrays.tables[start + old]
    for q in range(n_changes - 1, -1, -1):  # reverse: a site may be listed twice
        occupations[sites[q]] = previous[q]
    if not valid:
        raise ValueError("occupations hold a species that is not allowed on its site")
    return change


class EnergyTables:
    """Total energies and energy changes of a cluster expansion on a supercell.

    Energies are for the whole supercell, as from icet's calculator with its
    default scaling.

    Attributes:
        arrays: the tables, in the form read by `energy_change`.
        self_interacting: whether a cluster covers a site of the supercell more
            than once, or two clusters cover the same sites.
    """

    arrays: EnergyArrays
    self_interacting: bool

    def __init__(self, structure: Atoms, cluster_expansion: ClusterExpansion) -> None:
        """Build the tables for `structure`.

        Args:
            structure: a supercell of the cluster expansion's primitive cell,
                with its atoms in any order. Its species are not used.
            cluster_expansion: the cluster expansion, which is not modified.

        Raises:
            ValueError: if `structure` is not a supercell of the primitive cell,
                or a merged orbit has a cluster that allows a species its
                representative cluster does not.
        """
        cluster_space = cluster_expansion.get_cluster_space_copy()
        parameters = np.asarray(cluster_expansion.parameters)
        sites = SupercellSites(structure, cluster_space.primitive_structure)
        species = _allowed_species(cluster_space)
        clusters = _clusters(cluster_space, parameters, species)
        surroundings = [_surroundings(j, clusters, sites) for j in range(len(species))]

        self.self_interacting = any(s.self_interacting for s in surroundings)
        self.arrays = _energy_arrays(sites, species, surroundings)

        # The arrangement with the first allowed species on every site.
        first_species = np.array([next(iter(s)) for s in species], dtype=np.int64)
        self._reference = first_species[sites.primitive_site]
        self._reference_energy = float(
            parameters[0] * len(structure)
            + sites.n_cells * sum(cluster.table.flat[0] for cluster in clusters)
        )

    def change(
        self, occupations: np.ndarray, sites: np.ndarray, new_species: np.ndarray
    ) -> float:
        """Energy change from placing `new_species` on `sites`, one after another.

        Args:
            occupations: atomic number of every supercell site, int64.
            sites: supercell sites to change, int64. A site may be repeated.
            new_species: atomic number to place on each of `sites`, int64.

        Returns:
            The change in the total energy.

        Raises:
            ValueError: if an array has the wrong length, a site is out of
                range, or a changed site or one of its neighbours holds or is
                given a species that is not allowed on it.
        """
        # `new_species` may be a view of `occupations`, which is written to.
        return energy_change(self.arrays, occupations, sites, new_species.copy())

    def total(self, occupations: np.ndarray) -> float:
        """Total energy of an arrangement.

        Args:
            occupations: atomic number of every supercell site, int64.

        Returns:
            The energy of the supercell.

        Raises:
            ValueError: if `occupations` has the wrong length, or holds a
                species that is not allowed on its site.
        """
        self._check_occupations(occupations)
        every_site = np.arange(len(self._reference))
        return self._reference_energy + self.change(
            self._reference.copy(), every_site, occupations
        )

    def _check_occupations(self, occupations: np.ndarray) -> None:
        """Raise ValueError unless every site holds a species allowed on it."""
        species_index = self.arrays.species_index
        if len(occupations) != len(self._reference):
            raise ValueError("occupations must have one entry for each supercell site")
        known = (occupations >= 0) & (occupations < species_index.shape[1])
        numbers = np.where(known, occupations, 0)
        allowed = known & (species_index[self.arrays.primitive_site, numbers] >= 0)
        if not allowed.all():
            site = np.argmin(allowed)
            raise ValueError(
                f"atomic number {occupations[site]} is not allowed on site {site}"
            )


def _allowed_species(cluster_space: ClusterSpace) -> list[dict[int, int]]:
    """Species index of each atomic number allowed on each primitive site.

    Each dictionary is in order of species index.
    """
    allowed = []
    for symbols in cluster_space.chemical_symbols:
        numbers = {atomic_numbers[symbol] for symbol in symbols}
        species_map = next(m for m in cluster_space.species_maps if set(m) == numbers)
        allowed.append(dict(sorted(species_map.items(), key=lambda item: item[1])))
    return allowed


@dataclass(frozen=True)
class _Cluster:
    """A cluster of the primitive cell and its energies.

    Attributes:
        primitive_sites: primitive site of each of its sites.
        offsets: cell offset of each of its sites, shape (n sites, 3).
        table: energy for each combination of species indices, one axis for
            each site.
    """

    primitive_sites: list[int]
    offsets: np.ndarray
    table: np.ndarray


def _clusters(
    cluster_space: ClusterSpace,
    parameters: np.ndarray,
    species: Sequence[dict[int, int]],
) -> list[_Cluster]:
    """List the clusters of the primitive cell, one for each translation.

    Orbits whose parameters are all zero are left out. A merged orbit may have
    clusters that allow fewer species than its representative cluster. As in
    icet, each species has the same cluster functions on all of them.

    Raises:
        ValueError: if a cluster allows a species that the representative
            cluster of its orbit does not.
    """
    orbit_parameters: dict[int, list[float]] = {}
    for term in cluster_space.as_list[1:]:
        orbit_parameters.setdefault(term["orbit_index"], []).append(
            parameters[term["index"]]
        )

    clusters = []
    for orbit_index, values in orbit_parameters.items():
        if not np.any(values):
            continue
        orbit = cluster_space.orbit_list.get_orbit(orbit_index)
        orbit_species = [
            species[site.index] for site in orbit.representative_cluster.lattice_sites
        ]
        table = _orbit_table(
            cluster_space,
            orbit.cluster_vector_elements,
            values,
            [len(allowed) for allowed in orbit_species],
        )
        # icet averages cluster functions over the clusters of an orbit, and its
        # parameters give an energy per atom, counting atoms on inactive sites.
        table *= len(species) / len(orbit.clusters)
        for cluster in orbit.clusters:
            primitive_sites = [site.index for site in cluster.lattice_sites]
            offsets = np.rint([site.unitcell_offset for site in cluster.lattice_sites])
            cluster_species = [species[j] for j in primitive_sites]
            pairs = list(zip(cluster_species, orbit_species, strict=True))
            if any(own.keys() - shared.keys() for own, shared in pairs):
                raise ValueError(
                    f"a cluster of orbit {orbit_index} allows a species that the "
                    "orbit's representative cluster does not"
                )
            entries = np.ix_(*[[shared[z] for z in own] for own, shared in pairs])
            clusters.append(
                _Cluster(primitive_sites, offsets.astype(np.int64), table[entries])
            )
    return clusters


def _orbit_table(
    cluster_space: ClusterSpace,
    elements: Sequence[dict[str, Any]],
    parameters: Sequence[float],
    n_species: Sequence[int],
) -> np.ndarray:
    """Sum of an orbit's cluster functions, weighted by their parameters.

    A cluster function is a product of point functions, one for each site. An
    element's `multicomponent_vector` lists the point functions, and its
    `site_permutations` the equivalent ways to assign them: site m takes entry
    permutation[m] of the vector. The products are averaged over permutations.

    Args:
        cluster_space: evaluates the point functions.
        elements: the orbit's `cluster_vector_elements`.
        parameters: the parameter of each element.
        n_species: number of species allowed on each site of a cluster.

    Returns:
        The sum for each combination of species indices, one axis for each site.
    """
    table = np.zeros(n_species)
    for element, parameter in zip(elements, parameters, strict=True):
        functions = element["multicomponent_vector"]
        permutations = element["site_permutations"]
        for permutation in permutations:
            product = np.ones(())
            for n, p in zip(n_species, permutation, strict=True):
                values = [
                    cluster_space.evaluate_cluster_function(n, functions[p], s)
                    for s in range(n)
                ]
                product = np.multiply.outer(product, values)
            table += parameter / len(permutations) * product
    return table


@dataclass
class _Surroundings:
    """The clusters around one primitive site.

    Attributes:
        tables: energies of the clusters, keyed by the sorted labels of their
            other sites. The first axis is the central site, and the rest
            follow the key.
        neighbours: cell offset of each of the other sites, relative to the
            central site.
        self_interacting: whether a cluster covers a site more than once, or
            two clusters cover the same sites.
    """

    tables: dict[tuple[_Label, ...], np.ndarray] = field(default_factory=dict)
    neighbours: dict[_Label, np.ndarray] = field(default_factory=dict)
    self_interacting: bool = False


def _surroundings(
    centre: int, clusters: Sequence[_Cluster], sites: SupercellSites
) -> _Surroundings:
    """Collect the clusters around a primitive site, each counted once."""
    around = _Surroundings()
    for cluster in clusters:
        images = set()
        for site, origin in zip(cluster.primitive_sites, cluster.offsets, strict=True):
            image = int(sites.wrap(-origin))
            if site != centre or image in images:
                continue
            images.add(image)
            _add_cluster(around, centre, cluster, cluster.offsets - origin, sites)
    _absorb_subsets(around.tables)
    return around


def _add_cluster(
    around: _Surroundings,
    centre: int,
    cluster: _Cluster,
    offsets: np.ndarray,
    sites: SupercellSites,
) -> None:
    """Add a cluster, shifted to `offsets`, to those around the central site."""
    wrapped = sites.wrap(offsets).tolist()
    labels: list[_Label] = list(zip(cluster.primitive_sites, wrapped, strict=True))
    central_label = (centre, int(sites.wrap(np.zeros(3, dtype=np.int64))))
    others = tuple(sorted(set(labels) - {central_label}))
    around.neighbours.update(
        (label, offset)
        for label, offset in zip(labels, offsets, strict=True)
        if label != central_label
    )

    # A repeated axis number takes the diagonal: one site has one species.
    axes = [central_label, *others]
    table = np.einsum(
        cluster.table, [axes.index(label) for label in labels], range(len(axes))
    )
    if len(axes) < len(labels) or others in around.tables:
        around.self_interacting = True
    around.tables[others] = around.tables.get(others, 0.0) + table


def _absorb_subsets(tables: dict[tuple[_Label, ...], np.ndarray]) -> None:
    """Add each table to one that covers all of its sites and more, if any."""
    for labels in sorted(tables, key=len):
        larger = next((other for other in tables if set(labels) < set(other)), None)
        if larger is None:
            continue
        # Keys are sorted, so the shared axes are in the same order in both.
        new_axes = tuple(
            axis for axis, label in enumerate(larger, start=1) if label not in labels
        )
        tables[larger] = tables[larger] + np.expand_dims(tables.pop(labels), new_axes)


def _energy_arrays(
    sites: SupercellSites,
    species: Sequence[dict[int, int]],
    surroundings: Sequence[_Surroundings],
) -> EnergyArrays:
    """Flatten the tables around each primitive site into plain arrays."""
    n_species = np.array([len(s) for s in species], dtype=np.int64)
    species_index = np.full((len(species), 119), -1, dtype=np.int8)
    for j, indices in enumerate(species):
        species_index[j, list(indices)] = list(indices.values())

    slots: list[list[int]] = []
    strides: list[list[int]] = []
    tables: list[np.ndarray] = []
    for around in surroundings:
        columns = {label: m for m, label in enumerate(around.neighbours)}
        for labels, table in around.tables.items():
            slots.append([columns[label] for label in labels])
            strides.append(
                [int(np.prod(table.shape[m + 1 :])) for m in range(1, table.ndim)]
            )
            tables.append(np.moveaxis(table, 0, -1).ravel())

    return EnergyArrays(
        primitive_site=sites.primitive_site,
        neighbours=_neighbours(sites, surroundings),
        n_neighbours=np.array(
            [len(s.neighbours) for s in surroundings], dtype=np.int64
        ),
        n_species=n_species,
        species_index=species_index,
        cluster_start=_starts([len(s.tables) for s in surroundings]),
        cluster_slots=_padded(slots),
        cluster_strides=_padded(strides),
        table_start=_starts([table.size for table in tables])[:-1],
        tables=np.concatenate([np.empty(0), *tables]),
    )


def _neighbours(
    sites: SupercellSites, surroundings: Sequence[_Surroundings]
) -> np.ndarray:
    """Supercell indices of the neighbours of every supercell site."""
    width = max(1, *(len(around.neighbours) for around in surroundings))
    neighbours = np.zeros((len(sites.primitive_site), width), dtype=np.int32)
    for j, around in enumerate(surroundings):
        own = np.flatnonzero(sites.primitive_site == j)
        for m, ((site, _), offset) in enumerate(around.neighbours.items()):
            neighbours[own, m] = sites.find(site, sites.offset[own] + offset)
    return neighbours


def _starts(sizes: Sequence[int]) -> np.ndarray:
    """Start of each block when blocks of these sizes are joined, and the end."""
    return np.cumsum([0, *sizes], dtype=np.int64)


def _padded(rows: Sequence[Sequence[int]]) -> np.ndarray:
    """Stack rows of different lengths, filled with 0 to a width of at least 1."""
    width = max((len(row) for row in rows), default=0)
    padded = np.zeros((len(rows), max(1, width)), dtype=np.int32)
    for i, row in enumerate(rows):
        padded[i, : len(row)] = row
    return padded
