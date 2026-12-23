"""Worker-side implementation of the persistent multiprocessing pools.

``BaseWorker`` holds the handler table and dispatch logic, but does
not own a ``Connection``. Replies are written through a caller-supplied
``reply_sink`` callable. The production read loop lives in the module
level ``_run_worker_loop`` free function. ``CanonicalWorker`` and
``WangLandauWorker`` extend ``BaseWorker`` with replica-specific
construction and extra opcodes. The two thin entry points ``_worker``
and ``_wl_worker`` satisfy ``Process(target=...)``.

Shared opcodes (``BaseWorker``):

- ``("ADVANCE", n_steps)`` -> ``Reply("OK", ..., None)``
- ``("ENERGY",)`` -> ``Reply("OK", ..., float)``
- ``("GET_OCC",)`` -> ``Reply("OK", ..., np.ndarray)``
- ``("SET_OCC", occupations)`` -> ``Reply("OK", ..., None)``
- ``("GET_DC",)`` -> ``Reply("OK", ..., BaseDataContainer)``
- ``("SNAPSHOT_FOR_CHECKPOINT",)`` -> ``Reply("OK", ..., dict)``
- ``("RESTORE_STATE", container, sites_by_species)``
  -> ``Reply("OK", ..., None)``
- ``("ATTACH_OBS", blob)`` -> ``Reply("OK", ..., None)``
- ``("ATTACH_OBS_CLS", cls, args, kwargs)``
  -> ``Reply("OK", ..., None)``
- ``("ATTACH_OBS_FACTORY", factory)``
  -> ``Reply("OK", ..., None)``
- ``("GET_OBSERVERS",)``
  -> ``Reply("OK", ..., dict[str, BaseObserver])``
- ``("SHUTDOWN",)`` -> ``Reply("OK", ..., None)`` then exits

REWL-only opcodes (``WangLandauWorker``):

- ``("ADVANCE", n_steps)`` -> ``Reply("OK", ..., WalkerPostBlockState)``
- ``("LOG_G_AT", E_i, E_j)``
  -> ``Reply("OK", ..., (g_at_E_i, g_at_E_j))``
- ``("CONVERGED",)`` -> ``Reply("OK", ..., bool)``
- ``("WL_STATS",)`` -> ``Reply("OK", ..., dict)``
- ``("GET_ENTROPY",)`` -> ``Reply("OK", ..., dict)``
- ``("SET_ENTROPY", merged_entropy)`` -> ``Reply("OK", ..., None)``
- ``("FORCE_HALVE",)`` -> ``Reply("OK", ..., None)``
- ``("SET_PHASE", phase)`` -> ``Reply("OK", ..., None)``
- ``("FINALISE_MERGE", merged_entropy)`` -> ``Reply("OK", ..., None)``
- ``("ATTACH_RECORDER", blob)`` -> ``Reply("OK", ..., None)``

Every reply is a ``Reply(status, op, payload)`` named tuple.
``status`` is ``"OK"``, ``"ERR_PICKLE"`` (unpicklable reply;
parent translates to ``TypeError``), or ``"ERR"`` (worker-side
failure; parent translates to ``RuntimeError``).
"""

from __future__ import annotations

import pickle
import traceback
from collections.abc import Callable
from multiprocessing.connection import Connection
from typing import Any

from mchammer.observers.base_observer import (
    BaseObserver,
)

from ..replica import Replica
from ..wl_coordinator import WalkerPostBlockState
from ..wl_replica import WangLandauReplica
from ._builder import CanonicalBuilder, WLBuilder
from ._comms import Reply


class _Shutdown(BaseException):
    """Raised by SHUTDOWN handler to exit the command loop."""


class BaseWorker:
    """Command-loop base class for persistent pool workers.

    Construction takes a ``Builder`` describing how to construct the
    replica (or ``None`` when the caller will set ``self._replica``
    externally, used by in-process tests). The ``reply_sink`` callable
    receives :class:`Reply` instances; the worker does not own a
    ``Connection``. The production read loop lives in
    ``_run_worker_loop``.

    Subclasses do not provide their own ``__init__`` or
    ``_build_replica``: construction is handled here, replica
    construction lives on the :class:`Builder`. Subclasses override
    ``_register_extra_handlers`` to add opcodes beyond the base set.
    """

    def __init__(
        self,
        *,
        builder: CanonicalBuilder | WLBuilder | None,
        reply_sink: Callable[[Reply], None],
    ) -> None:
        self._builder = builder
        self._reply_sink = reply_sink
        self._op: str = ""
        self._replica: Any = None
        self._handlers: dict[str, Callable[[tuple[Any, ...]], None]] = {
            "ADVANCE": self._handle_advance,
            "ENERGY": self._handle_energy,
            "GET_OCC": self._handle_get_occ,
            "SET_OCC": self._handle_set_occ,
            "GET_DC": self._handle_get_dc,
            "SNAPSHOT_FOR_CHECKPOINT": self._handle_snapshot_for_checkpoint,
            "RESTORE_STATE": self._handle_restore_state,
            "ATTACH_OBS": self._handle_attach_obs,
            "ATTACH_OBS_CLS": self._handle_attach_obs_cls,
            "ATTACH_OBS_FACTORY": self._handle_attach_obs_factory,
            "GET_OBSERVERS": self._handle_get_observers,
            "SHUTDOWN": self._handle_shutdown,
        }
        self._register_extra_handlers()

    def _register_extra_handlers(self) -> None:
        """Hook for subclasses to add opcodes."""

    def _build_replica(self) -> Any:
        """Construct the replica from the worker's builder.

        Called by ``_run_worker_loop`` on the production path. Raises
        ``RuntimeError`` if no builder was supplied; the in-process-test
        path uses ``for_replica`` (which sets ``self._replica``
        externally and never calls this method).
        """
        if self._builder is None:
            raise RuntimeError(
                "_build_replica called on a worker constructed with "
                "builder=None; the caller must set self._replica directly"
            )
        return self._builder.build()

    def _handle(self, cmd: tuple[Any, ...]) -> None:
        """Dispatch one command through the handler table.

        Reads the opcode from ``cmd[0]``, looks up the handler, and
        calls it. Unknown opcodes produce an ``ERR`` reply. Handler
        exceptions are translated to ``ERR`` replies; ``_Shutdown``
        propagates so the caller can break the command loop.
        """
        self._op = cmd[0]
        handler = self._handlers.get(self._op)
        if handler is None:
            self._reply_sink(
                Reply("ERR", self._op, f"unknown command: {self._op!r}")
            )
            return
        try:
            handler(cmd)
        except _Shutdown:
            raise
        except Exception:
            self._reply_error(traceback.format_exc())

    def _reply(self, payload: Any) -> None:
        self._reply_sink(Reply("OK", self._op, payload))

    def _reply_error(self, tb: str) -> None:
        self._reply_sink(Reply("ERR", self._op, tb))

    def _reply_pickle_error(self, tb: str) -> None:
        self._reply_sink(Reply("ERR_PICKLE", self._op, tb))

    def _handle_advance(self, cmd: tuple[Any, ...]) -> None:
        self._replica.advance(cmd[1])
        self._reply(None)

    def _handle_energy(self, cmd: tuple[Any, ...]) -> None:
        self._reply(self._replica.current_energy())

    def _handle_get_occ(self, cmd: tuple[Any, ...]) -> None:
        self._reply(self._replica.current_occupations())

    def _handle_set_occ(self, cmd: tuple[Any, ...]) -> None:
        self._replica.set_occupations(cmd[1])
        self._reply(None)

    def _handle_get_dc(self, cmd: tuple[Any, ...]) -> None:
        self._reply(self._replica.data_container())

    def _handle_snapshot_for_checkpoint(self, cmd: tuple[Any, ...]) -> None:
        self._reply(self._replica.snapshot_for_checkpoint())

    def _handle_restore_state(self, cmd: tuple[Any, ...]) -> None:
        _, container, sites_by_species = cmd
        self._replica.restore_state(
            container, sites_by_species=sites_by_species
        )
        self._reply(None)

    def _handle_attach_obs(self, cmd: tuple[Any, ...]) -> None:
        observer = pickle.loads(cmd[1])
        self._replica.attach_mchammer_observer(observer)
        self._reply(None)

    def _handle_attach_obs_cls(self, cmd: tuple[Any, ...]) -> None:
        _, cls, args, kwargs = cmd
        self._replica.attach_mchammer_observer(cls(*args, **kwargs))
        self._reply(None)

    def _handle_attach_obs_factory(self, cmd: tuple[Any, ...]) -> None:
        factory = cmd[1]
        observer = factory(self._replica)
        if not isinstance(observer, BaseObserver):
            raise TypeError(
                f"attach_observer_factory: factory returned "
                f"{type(observer).__name__}, not a BaseObserver"
            )
        self._replica.attach_mchammer_observer(observer)
        self._reply(None)

    def _handle_get_observers(self, cmd: tuple[Any, ...]) -> None:
        observers = self._replica.ensemble.observers
        try:
            pickle.dumps(observers)
        except Exception:
            self._reply_pickle_error(traceback.format_exc())
        else:
            self._reply(observers)

    def _handle_shutdown(self, cmd: tuple[Any, ...]) -> None:
        self._reply(None)
        raise _Shutdown


class CanonicalWorker(BaseWorker):
    """Worker for canonical-ensemble replicas.

    Adds only the ``for_replica`` test-construction classmethod;
    all dispatch behaviour is inherited from :class:`BaseWorker`.
    """

    @classmethod
    def for_replica(
        cls,
        replica: Replica,
        *,
        reply_sink: Callable[[Reply], None],
    ) -> CanonicalWorker:
        """Build a worker around a pre-existing replica.

        For in-process tests that drive the worker's handler table
        against a real replica without crossing the pickle boundary.
        """
        worker = cls(builder=None, reply_sink=reply_sink)
        worker._replica = replica
        return worker


class WangLandauWorker(BaseWorker):
    """Worker for Wang-Landau (REWL) replicas."""

    def _register_extra_handlers(self) -> None:
        """Add REWL-only opcode handlers to the dispatch table."""
        self._handlers.update({
            "LOG_G_AT": self._handle_log_g_at,
            "CONVERGED": self._handle_converged,
            "WL_STATS": self._handle_wl_stats,
            "GET_ENTROPY": self._handle_get_entropy,
            "SET_ENTROPY": self._handle_set_entropy,
            "FORCE_HALVE": self._handle_force_halve,
            "SET_PHASE": self._handle_set_phase,
            "FINALISE_MERGE": self._handle_finalise_merge,
            "ATTACH_RECORDER": self._handle_attach_recorder,
        })

    @classmethod
    def for_replica(
        cls,
        replica: WangLandauReplica,
        *,
        reply_sink: Callable[[Reply], None],
    ) -> WangLandauWorker:
        """Build a worker around a pre-existing replica.

        For in-process tests that drive the worker's handler table
        against a real replica without crossing the pickle boundary.
        """
        worker = cls(builder=None, reply_sink=reply_sink)
        worker._replica = replica
        return worker

    def _handle_get_dc(self, cmd: tuple[Any, ...]) -> None:
        self._replica.refresh_last_state()
        self._reply(self._replica.data_container())

    def _handle_advance(self, cmd: tuple[Any, ...]) -> None:
        n_steps = int(cmd[1])
        self._replica.advance(n_steps)
        e = self._replica.ensemble
        self._reply(WalkerPostBlockState(
            halving_criterion_met=self._replica.halving_criterion_met(),
            fill_factor=float(e._fill_factor),
            entropy=dict(e._entropy),
            step=int(e.step),
            window_entry_step=(
                None
                if e._window_entry_step is None
                else int(e._window_entry_step)
            ),
            histogram=dict(e._histogram),
            reached_energy_window=bool(e._reached_energy_window),
            current_energy=self._replica.current_energy(),
        ))

    def _handle_log_g_at(self, cmd: tuple[Any, ...]) -> None:
        _, E_i, E_j = cmd
        self._reply((self._replica.log_g(E_i), self._replica.log_g(E_j)))

    def _handle_converged(self, cmd: tuple[Any, ...]) -> None:
        self._reply(self._replica.converged)

    def _handle_wl_stats(self, cmd: tuple[Any, ...]) -> None:
        # The reply enriches `window_stats()` with the raw set of
        # MC-visited bins (as a sorted list) so the master-side
        # `_merge_per_window_stats` can compute the union across
        # walkers. Stripped from the user-facing dict by that merge.
        stats = dict(self._replica.window_stats())
        stats["visited_bins"] = sorted(
            self._replica.ensemble._visited_bins
        )
        stats["recency_weights"] = dict(
            self._replica.ensemble.recency_effective_weights()
        )
        self._reply(stats)

    def _handle_get_entropy(self, cmd: tuple[Any, ...]) -> None:
        self._reply(dict(self._replica.ensemble._entropy))

    def _handle_set_entropy(self, cmd: tuple[Any, ...]) -> None:
        merged = cmd[1]
        self._replica.ensemble._entropy = dict(merged)
        self._reply(None)

    def _handle_force_halve(self, cmd: tuple[Any, ...]) -> None:
        self._replica.force_halve()
        self._reply(None)

    def _handle_set_phase(self, cmd: tuple[Any, ...]) -> None:
        # Entry mechanics (fill-factor continuity policy, schedule-clock
        # origin, history non-write) live on the replica's
        # ``switch_to_phase`` seam.
        self._replica.switch_to_phase(str(cmd[1]))
        self._reply(None)

    def _handle_finalise_merge(self, cmd: tuple[Any, ...]) -> None:
        """Write the supplied merged entropy dict; refresh ``_last_state``.

        Used at end of run by the coordinator's finalise-for-reporting
        path. Mirrors ``SET_ENTROPY`` but also calls
        ``refresh_last_state`` so the data container picks up the
        merged values without an additional round-trip.
        """
        merged = cmd[1]
        self._replica.ensemble._entropy = dict(merged)
        self._replica.refresh_last_state()
        self._reply(None)

    def _handle_attach_recorder(self, cmd: tuple[Any, ...]) -> None:
        """Deserialise an observer blob and install it as a per-bin recorder.

        Calls ``replica.record_observable`` on the deserialised copy so
        the recorder is restore-aware: if a prior checkpoint stored a
        state for this observer's tag, the recorder seeds from it.
        """
        observer = pickle.loads(cmd[1])
        self._replica.record_observable(observer)
        self._reply(None)


def _run_worker_loop(worker: BaseWorker, conn: Connection) -> None:
    """Run a worker's command loop against a real connection.

    Builds the replica via ``worker._build_replica``, sends the
    STARTUP handshake, then loops on ``conn.recv()`` dispatching
    through ``worker._handle``. ``EOFError`` or ``ConnectionError``
    (parent died) and ``_Shutdown`` (clean exit) end the loop.

    Production entry point. Tests that drive the worker in-process
    bypass this loop and invoke ``worker._handle`` directly.
    """
    try:
        worker._replica = worker._build_replica()
    except BaseException:
        worker._reply_sink(Reply("ERR", "STARTUP", traceback.format_exc()))
        conn.close()
        return

    worker._reply_sink(Reply("OK", "STARTUP", None))

    while True:
        try:
            cmd = conn.recv()
        except (EOFError, ConnectionError):
            return
        try:
            worker._handle(cmd)
        except _Shutdown:
            conn.close()
            return


def _worker(conn: Connection, builder: CanonicalBuilder) -> None:
    """Canonical worker entry point for Process(target=...)."""
    worker = CanonicalWorker(builder=builder, reply_sink=conn.send)
    _run_worker_loop(worker, conn)


def _wl_worker(conn: Connection, builder: WLBuilder) -> None:
    """REWL worker entry point for Process(target=...)."""
    worker = WangLandauWorker(builder=builder, reply_sink=conn.send)
    _run_worker_loop(worker, conn)
