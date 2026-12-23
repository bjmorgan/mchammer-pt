"""Match the sites of a supercell to sites of its primitive cell.

Each supercell site is a primitive-cell site shifted by a whole number of
primitive cell vectors (the cell offset). Offsets that differ by a supercell
vector refer to the same supercell site.
"""

from __future__ import annotations

import numpy as np
from ase import Atoms

# Distance, in Angstrom, within which two cell vectors or positions always agree.
_MIN_TOLERANCE = 1e-3


class SupercellSites:
    """The primitive site and cell offset of every site in a supercell.

    Every direction is treated as periodic, whatever the structure's `pbc`
    flags, as in icet's calculator.

    Attributes:
        primitive_site: index into the primitive cell of each supercell site,
            shape (N,).
        offset: cell offset of each supercell site, shape (N, 3), not wrapped
            into the supercell.
        n_cells: number of primitive cells in the supercell.
    """

    primitive_site: np.ndarray
    offset: np.ndarray
    n_cells: int

    def __init__(
        self,
        structure: Atoms,
        primitive: Atoms,
        position_tolerance: float = _MIN_TOLERANCE,
    ) -> None:
        """Match the sites of `structure` to those of `primitive`.

        Args:
            structure: a supercell of `primitive`, with its atoms in any order.
            primitive: the primitive cell.
            position_tolerance: largest distance, in Angstrom, at which two
                cell vectors or positions agree. Values below 0.001 are raised
                to it.

        Raises:
            ValueError: if the cell of `structure` is not a multiple of the
                primitive cell, or its atoms do not occupy every site of that
                supercell exactly once.
        """
        tolerance = max(position_tolerance, _MIN_TOLERANCE)
        cell = structure.cell.array
        primitive_cell = primitive.cell.array
        inverse = np.linalg.inv(primitive_cell)

        # Rows are the supercell vectors in units of the primitive cell vectors.
        transformation = np.rint(cell @ inverse).astype(np.int64)
        determinant = round(np.linalg.det(transformation))
        mismatch = np.linalg.norm(transformation @ primitive_cell - cell, axis=1)
        if determinant == 0 or mismatch.max() > tolerance:
            raise ValueError(
                "the cell of the structure is not a multiple of the primitive cell"
            )
        self.n_cells = abs(determinant)
        self._adjugate = np.rint(
            np.linalg.inv(transformation) * determinant
        ).astype(np.int64)

        scaled = structure.positions @ inverse
        self.primitive_site = np.full(len(structure), -1, dtype=np.int64)
        self.offset = np.zeros((len(structure), 3), dtype=np.int64)
        for j, basis in enumerate(primitive.positions @ inverse):
            shift = scaled - basis
            nearest = np.rint(shift)
            distance = np.linalg.norm((shift - nearest) @ primitive_cell, axis=1)
            matched = distance < tolerance
            self.primitive_site[matched] = j
            self.offset[matched] = nearest[matched]

        unmatched = np.flatnonzero(self.primitive_site < 0)
        if unmatched.size:
            raise ValueError(
                f"atom {unmatched[0]} does not match any site of the primitive cell"
            )

        keys = self._key(self.primitive_site, self.offset)
        self._order = np.argsort(keys)
        self._sorted_keys = keys[self._order]
        if np.any(np.diff(self._sorted_keys) == 0):
            raise ValueError("the structure holds a site more than once")
        n_missing = len(primitive) * self.n_cells - len(structure)
        if n_missing:
            raise ValueError(f"the structure is missing {n_missing} site(s)")

    def wrap(self, offset: np.ndarray) -> np.ndarray:
        """Label of each offset (..., 3), equal for periodic images.

        Args:
            offset: integer cell offsets, shape (..., 3).

        Returns:
            Integer labels, shape (...).
        """
        # offset @ adjugate is divisible by n_cells exactly when the offset is a
        # supercell vector.
        x = (offset @ self._adjugate) % self.n_cells
        label: np.ndarray = (x[..., 0] * self.n_cells + x[..., 1]) * self.n_cells
        return label + x[..., 2]

    def find(self, primitive_site: int, offset: np.ndarray) -> np.ndarray:
        """Supercell index of a primitive site at each offset (..., 3).

        Args:
            primitive_site: index into the primitive cell.
            offset: integer cell offsets, shape (..., 3).

        Returns:
            Supercell site indices, shape (...).
        """
        position = np.searchsorted(
            self._sorted_keys, self._key(primitive_site, offset)
        )
        return self._order[position]

    def _key(
        self, primitive_site: int | np.ndarray, offset: np.ndarray
    ) -> np.ndarray:
        """Integer that identifies a supercell site."""
        return primitive_site * self.n_cells**3 + self.wrap(offset)
