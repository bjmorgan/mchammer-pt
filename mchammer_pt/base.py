"""Abstract parallel-tempering orchestrator.

`BaseParallelTempering` drives the cycle loop, records per-cycle
observations, and coordinates exchange proposals. All replica state
lives in the pool (`ReplicaPool`, `CanonicalPool`, `WangLandauPool`,
or their observable variants); the orchestrator routes queries
through it and never holds replica state directly.

Ensemble-specific subclasses override exactly one method:
`_log_prob_ratio(i, a, j, b)`.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from ase import Atoms
from mchammer.observers.base_observer import (
    BaseObserver,
)

from .callbacks import CycleCallback, ExchangeCallback
from .checkpoint import CheckpointWriter
from .exchange import metropolis_accept, pair_set_for_cycle
from .history import ExchangeHistory
from .parallel.backend import ReplicaPool, _ObserverAttach

if TYPE_CHECKING:
    from .history import MetaValue


class BaseParallelTempering(ABC):
    """Abstract PT orchestrator.

    Args:
        pool: a `ReplicaPool` owning one replica per ladder rung. If
            the pool satisfies `_ObserverAttach`
            (i.e. it is an `ObservablePool` or
            `WangLandauObservablePool`), `attach_observer` will
            forward to it; otherwise calling `attach_observer` raises
            `TypeError`.
        block_size: MC trial steps per replica per cycle.
        random_seed: master seed for the exchange-proposal RNG.
        template_atoms: reference structure whose cell, positions, and
            pbc are used by `final_configurations` to reconstruct
            full ``Atoms`` objects from occupation vectors.
    """

    def __init__(
        self,
        pool: ReplicaPool,
        block_size: int,
        random_seed: int,
        *,
        template_atoms: Atoms,
    ) -> None:
        if len(pool) < 2:
            raise ValueError("parallel tempering requires at least 2 replicas")
        self._pool = pool
        self._block_size = int(block_size)
        self._rng = np.random.default_rng(int(random_seed))
        self._callbacks: list[ExchangeCallback] = []
        self._cycle_callbacks: list[CycleCallback] = []
        self._replica_labels = np.arange(pool.n_carriers(), dtype=np.int64)
        _counts = [pool.n_walkers(i) for i in range(len(pool))]
        self._position_offset = np.concatenate(
            ([0], np.cumsum(_counts))
        )[:-1].astype(np.int64)
        self._history: ExchangeHistory | None = None
        # Cycles executed in the current (or most recent) `run()` segment.
        # Both orchestrators' run loops maintain it; `_write_checkpoint`
        # reads it to trim the pre-allocated per-cycle history to its true
        # length so a checkpoint carries no zero-padded phantom cycles.
        self.cycles_in_segment = 0
        # Cycles executed since the run began, over every `run()` segment
        # and resume. Sets which pairs exchange next.
        self._cycles_completed = 0
        self._template_atoms: Atoms = template_atoms.copy()  # type: ignore[no-untyped-call]

    # --- public API ----

    def __enter__(self) -> BaseParallelTempering:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: object,
    ) -> None:
        """Shutdown the underlying pool on context exit.

        Context-manager use is the recommended pattern — `with
        CanonicalParallelTempering.process_pool(...) as pt: pt.run(...)`
        ensures worker processes are joined and any tempdirs owned by
        the factory are cleaned up on exit, including the exceptional
        path.
        """
        self._pool.shutdown()

    @property
    def pool(self) -> ReplicaPool:
        """The underlying replica pool."""
        return self._pool

    @property
    def history(self) -> ExchangeHistory | None:
        return self._history

    @property
    def replica_labels(self) -> np.ndarray:
        return self._replica_labels.copy()

    def final_configurations(self) -> list[Atoms]:
        """The current Atoms at each temperature position.

        Returns one ``Atoms`` per temperature, in ladder order. Each
        ``Atoms`` has the same cell, positions, and pbc as the starting
        structure; only the site occupations (atomic numbers) reflect
        the current state.
        """
        configs: list[Atoms] = []
        for i in range(len(self._pool)):
            a: Atoms = self._template_atoms.copy()  # type: ignore[no-untyped-call]
            a.numbers = self._pool.current_occupations(i)
            configs.append(a)
        return configs

    def attach_callback(self, callback: ExchangeCallback) -> None:
        """Register an exchange-event callback.

        Multiple exchange callbacks compose; they are invoked in
        registration order on each proposed exchange.
        """
        self._callbacks.append(callback)

    def attach_cycle_callback(self, callback: CycleCallback) -> None:
        """Register a per-cycle callback.

        Multiple cycle callbacks compose; they are invoked in
        registration order at the end of each cycle, after history
        rows for that cycle have been written.
        """
        self._cycle_callbacks.append(callback)

    def attach_checkpoint_writer(
        self,
        path: Path | str,
        *,
        interval: int = 1000,
    ) -> None:
        """Attach a periodic checkpoint writer to this orchestrator.

        Convenience wrapper around `CheckpointWriter` that binds the
        orchestrator at attach time. Equivalent to::

            from mchammer_pt import CheckpointWriter
            pt.attach_cycle_callback(CheckpointWriter(path, interval=interval, pt=pt))

        See `CheckpointWriter` for output shape and atomicity
        semantics.
        """
        self.attach_cycle_callback(
            CheckpointWriter(path, interval=interval, pt=self)
        )

    def attach_observer(
        self,
        observer: BaseObserver,
        replicas: Sequence[int] | Literal["all"] = "all",
    ) -> None:
        """Attach an mchammer observer to one or more replicas.

        Requires the pool to satisfy the `_ObserverAttach` mixin
        Protocol, which `ObservablePool` (canonical) and
        `WangLandauObservablePool` (REWL) both extend. Pools that
        don't expose observer attach raise `TypeError`.

        For ``attach_observer_class`` and ``attach_observer_factory``,
        reach the pool directly via ``self.pool``.

        Args:
            observer: an mchammer `BaseObserver` instance.
            replicas: either the string ``"all"``, or an explicit sequence
                of replica indices to attach to.
        """
        if not isinstance(self._pool, _ObserverAttach):
            raise TypeError(
                f"attach_observer requires a pool that supports observer "
                f"attach; {type(self._pool).__name__} does not."
            )
        self._pool.attach_observer(observer, replicas)

    def run(self, n_cycles: int) -> ExchangeHistory:
        """Advance all replicas for ``n_cycles`` MC+exchange cycles.

        Overwrites any history from a previous call. If an exception is
        raised at any point during the call, `self.history` reflects the
        partial history (rows past the failure point are zeros).
        """
        n_replicas = len(self._pool)
        history = ExchangeHistory.empty(
            n_cycles=n_cycles,
            n_replicas=n_replicas,
            n_carriers=self._pool.n_carriers(),
            window_of_position=self._pool.window_of_position(),
        )
        # Publish the in-progress history on `self._history` before the loop
        # so cycle callbacks (e.g. `CheckpointWriter`) can read live
        # orchestrator state via `self`, and so an exception inside the loop
        # leaves `self.history` pointing at the partially filled history.
        self._history = history
        # Reset the counter atomically with `_history` (before the row-0
        # snapshot writes) so it is never stale relative to the history a
        # checkpoint would serialise.
        self.cycles_in_segment = 0
        history.energies_per_cycle[0] = self._pool.current_energies()
        history.replica_labels_per_cycle[0] = self._replica_labels
        for c in range(n_cycles):
            self._pool.advance_all(self._block_size)
            self._exchange_phase(c, history)
            history.energies_per_cycle[c + 1] = self._pool.current_energies()
            history.replica_labels_per_cycle[c + 1] = self._replica_labels
            self.cycles_in_segment = c + 1
            self._cycles_completed += 1
            for cb in self._cycle_callbacks:
                cb.on_cycle_end(c, n_cycles, history)
        return history

    # --- abstract hook ----

    @abstractmethod
    def _log_prob_ratio(self, i: int, a: int, j: int, b: int) -> float:
        """Log of the exchange acceptance ratio for walker ``a`` of replica
        ``i`` against walker ``b`` of replica ``j``."""
        ...

    def _checkpoint_meta(self) -> dict[str, MetaValue]:
        """Subclass-specific keys for the checkpoint meta dict.

        Default: empty dict (subclass contributes nothing beyond the
        shared keys). Canonical PT returns ``{"temperatures": ...}``;
        Wang-Landau PT returns ``{"windows": ..., "energy_spacing": ...}``.
        Shared keys (block_size, random_seed, identity hashes,
        schema_version) live in `checkpoint._write_checkpoint`.
        """
        return {}

    # --- internals ----

    def _restore_exchange_state(
        self,
        *,
        replica_labels: np.ndarray,
        rng_state: str,
        cycles_completed: int,
    ) -> None:
        """Restore the state that decides future exchanges from a checkpoint.

        Args:
            replica_labels: the replica label at each position.
            rng_state: JSON-encoded state of the exchange-proposal RNG.
            cycles_completed: cycles executed before the checkpoint.
        """
        self._replica_labels = replica_labels
        self._rng.bit_generator.state = json.loads(rng_state)
        self._cycles_completed = cycles_completed

    def _exchange_phase(self, cycle: int, history: ExchangeHistory) -> None:
        """Propose and apply exchanges for one cycle's active boundaries.

        Active boundaries (even/odd alternation) are non-overlapping, so
        the per-boundary matchings are disjoint; accepted swaps across all
        active boundaries are collected and applied in one batch.

        The alternation carries on from one `run()` to the next, so that a
        run split into several calls attempts the same pairs as a single
        call.

        Args:
            cycle: index within the current `run()`, passed to callbacks.
            history: history to record the attempts in.
        """
        n_replicas = len(self._pool)
        accepted: list[tuple[int, int, int, int]] = []
        for pair in pair_set_for_cycle(n_replicas, self._cycles_completed):
            self._propose_boundary(int(pair), int(pair) + 1, cycle, history, accepted)
        if accepted:
            self._pool.apply_swaps(accepted)
            # Permute the carrier labels only after the configurations
            # physically move, so _replica_labels never diverges from pool
            # state if apply_swaps raises. The accepted swaps are disjoint,
            # so the position swaps commute and order is immaterial.
            for i, a, j, b in accepted:
                p1 = int(self._position_offset[i] + a)
                p2 = int(self._position_offset[j] + b)
                self._replica_labels[[p1, p2]] = self._replica_labels[[p2, p1]]

    def _propose_boundary(
        self,
        i: int,
        j: int,
        cycle: int,
        history: ExchangeHistory,
        accepted: list[tuple[int, int, int, int]],
    ) -> None:
        """Propose one boundary's matched walker swaps.

        Draws the random walker matching for boundary ``(i, j)`` and, for
        each ``(a, b)`` pair, evaluates the acceptance ratio, records the
        attempt and fires exchange callbacks under ``pair_index =
        min(i, j)``, and on acceptance appends ``(i, a, j, b)`` to
        ``accepted``. Both the physical configuration move and the carrier
        label permutation are deferred to the caller, which applies them
        as a batch only after ``apply_swaps`` succeeds, so the orchestrator
        labels never diverge from the pool state on a failure path.
        """
        pair_index = min(i, j)
        for a, b in self._pool.candidate_pairs(i, j, self._rng):
            log_r = self._log_prob_ratio(i, a, j, b)
            if np.isnan(log_r) or log_r == np.inf:
                E_i = self._pool.walker_energy(i, a)
                E_j = self._pool.walker_energy(j, b)
                raise RuntimeError(
                    f"Non-finite log-probability ratio on cycle {cycle}, "
                    f"boundary ({i}, {j}) walkers ({a}, {b}): log_r = {log_r}, "
                    f"E_i = {E_i}, E_j = {E_j}. "
                    f"Check for NaN/+inf replica energies (diverged MC, "
                    f"bad cluster expansion, or a REWL replica that has "
                    f"drifted outside its own window). Negative-infinity ratios "
                    f"are legal (e.g. out-of-window partner energy in REWL)."
                )
            is_accepted = metropolis_accept(log_r, self._rng)
            history.swap_attempted[pair_index] += 1
            for callback in self._callbacks:
                callback.on_exchange(
                    cycle=cycle,
                    pair_index=pair_index,
                    accepted=is_accepted,
                    log_prob_ratio=log_r,
                )
            if is_accepted:
                accepted.append((i, a, j, b))
                history.swap_accepted[pair_index] += 1
