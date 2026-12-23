"""Helpers for comparing runs with stock and deferred site lists."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest

from mchammer_pt import replica as canonical_module
from mchammer_pt import wl_replica as wang_landau_module
from mchammer_pt.base import BaseParallelTempering
from mchammer_pt.replica import Replica
from mchammer_pt.wl_replica import WangLandauReplica


@contextmanager
def stock_site_lists(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Build replicas that keep icet's own `ConfigurationManager`."""
    with monkeypatch.context() as patch:
        for module in (canonical_module, wang_landau_module):
            patch.setattr(
                module, "install_deferred_site_lists", lambda ensemble: None
            )
        yield


def checkpoint_state(replica: Replica | WangLandauReplica) -> dict[str, Any]:
    """Everything a replica saves in a checkpoint.

    Holds the step, the occupations, the ordered site lists as plain ints, the
    accepted trials and the random state, plus the density of states for
    Wang-Landau.
    """
    extras = replica.snapshot_for_checkpoint()
    return {**replica.data_container()._last_state, **extras}


def checkpoint_states(run: BaseParallelTempering) -> list[dict[str, Any]]:
    """`checkpoint_state` of each replica of a serial, single-walker run."""
    return [checkpoint_state(replica) for replica in run.pool.replicas]
