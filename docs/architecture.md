# mchammer-pt architecture

This document is for developers working on mchammer-pt. For library
usage see the README.

This document describes the Wang-Landau (REWL) runtime. Canonical
parallel tempering uses a simpler structure (one ensemble per
temperature, no per-block coordinator) and is not covered here.

## Mental model

The REWL runtime hierarchy is:

```
Pool   (SerialWangLandauPool / ProcessWangLandauPool)
 |     owns pool-level policy (flatness_mode, merge_cadence)
 |
 +-- Slot   (WangLandauSlot Protocol)
 |   |     covers one energy window;
 |   |     carries walker_states + schedule + flatness_limit + phase;
 |   |     applies the CoordinatorPlan returned by decide_block_actions
 |   |
 |   +-- If W=1: WangLandauReplica IS the slot (slot and walker collapse)
 |   |
 |   +-- If W>1: WangLandauWindowGroup IS the slot
 |       +-- contains N WangLandauReplicas (the walkers)
 |
 +-- (Each WangLandauReplica wraps a CoordinatedWangLandauEnsemble
      from mchammer.)
```

A **slot** is the unit that gets one `CoordinatorPlan` per block. A
slot covers exactly one energy window. Walkers live inside the slot
when there is more than one. For `n_walkers_per_window == 1`, the slot
IS the walker (a bare `WangLandauReplica`). For `n_walkers_per_window
> 1`, the slot is a `WangLandauWindowGroup` containing N
`WangLandauReplica` walkers that share the window.

"Window" is not a layer in the hierarchy; it is a property of every
slot (`slot.energy_window`).

The Pool drives every slot uniformly through the `WangLandauSlot`
Protocol.

## The four-phase pipeline

Both `SerialWangLandauPool.advance_all` and
`ProcessWangLandauPool.advance_all` follow the same shape:

1. **Advance.** Every walker runs `n_steps` MC steps. The serial
   pool loops over slots in-process. The process pool fans out one
   batched IPC round across every walker in every slot.
2. **Collect.** Each slot's `walker_states: Sequence[WalkerPostBlockState]`
   is populated. For W=1 it is a 1-tuple; for W>1 it contains
   one snapshot per walker.
3. **Decide.** The pool builds a `SlotView` for each slot -- reading
   `walker_states`, `phase`, `schedule`, `flatness_limit` off the
   slot, and `flatness_mode`, `merge_cadence` off the pool -- and
   calls the pure function `decide_block_actions(view) ->
   CoordinatorPlan`.
4. **Apply.** Each pool applies the per-slot plans in a
   backend-appropriate way. The serial pool calls `slot.apply_plan(plan)`
   per slot. The process pool keeps its existing three batched IPC
   rounds (FORCE_HALVE / SET_ENTROPY / SET_PHASE), each parallelised
   across walkers of all slots that need the action.

Exchange across a window boundary draws a random matching of the two
windows' walkers and attempts one swap per disjoint pair, so per-walker
exchange rate does not dilute as walkers are added (for W=1 the matching
is the single pair). Acceptance is evaluated entirely parent-side from
the per-walker `(energy, entropy)` snapshots gathered each block, and
the accepted swaps are applied in one batched IPC round.

## Policy lives at the pool

`flatness_mode` and `merge_cadence` are orchestrator-level parameters:
they apply uniformly to all windows in a run. They live on the pool,
not on individual slots. Slots carry their own state (`walker_states`,
`schedule`, `flatness_limit`, `phase`) but not the policy that decides
when collective halving fires.

The pool's `_view_of(slot)` adapter combines slot state with pool
policy to build the `SlotView` consumed by `decide_block_actions`.

## The coordinator pure function

`decide_block_actions(view: SlotView) -> CoordinatorPlan` is the
single home for the collective-halving policy. It is pure -- same
input, same output, no side effects. Direct unit tests in
`tests/test_wl_coordinator.py` exercise the policy matrix
(`flatness_mode` x `merge_cadence` x `schedule` x `phase`).

The decision body covers:

- **Phase gate.** In the 1/t phase the plan is empty (no halve, no
  merge, no switch).
- **Halve gate.** In the halving phase the plan halves if either
  `flatness_mode="per_walker"` and every walker is independently
  flat, or `flatness_mode="pooled"` and the summed histogram across
  walkers is flat.
- **Merge.** If halving and `merge_cadence="at_halve"` and W>1,
  the plan includes merged entropy for write-back.
- **BP switch.** If halving and `schedule="1_over_t"` and every
  walker satisfies `1/t > f_post_halve`, the plan flips the phase
  to `"1_over_t"`.

## Serial vs process

Both backends follow the four-phase shape. The differences are
mechanical:

- **Serial** runs MC in-process and applies plans by calling
  `slot.apply_plan` for each slot. No IPC; no batching.
- **Process** runs MC in worker subprocesses (one per walker) and
  applies plans by three batched IPC rounds (FORCE_HALVE,
  SET_ENTROPY, SET_PHASE), each parallelised across all walkers of
  all slots that need the corresponding action.

## Site lists

`mchammer`'s `ConfigurationManager` holds the occupations and, for each
sublattice and species, a list of the sites holding that species. Every
accepted move removes its sites from these lists one at a time, searching
the lists for each, which is slow for large supercells and for moves that
change many sites.

`Replica`, `WangLandauReplica` and `confined_walk` replace it with a
`DeferredSiteLists` as soon as the ensemble is built. This records which
sites changed and updates the affected lists when they are next read, by a
swap proposal or by a checkpoint. A few changed sites are moved one at a
time; more than that are handled by rebuilding the lists in one pass.
Supercells of fewer than 400 sites keep the `ConfigurationManager`, whose
searches are then faster. So does an ensemble that sets up its own subclass
of it.

The order of the sites in each list is part of the state of a run. A swap
proposal draws a random position in the lists, so the same random number
picks a different site if the order is different. `DeferredSiteLists`
therefore keeps the order that `ConfigurationManager` would give: sites that
no move has touched come first, then the others in the order they were last
touched. Runs with the same seed follow the same trajectory with either
class, and a checkpoint written with one resumes identically with the other.
Checkpoints store the lists because their order cannot be recovered from the
occupations.

## Where to look

- `mchammer_pt/wl_coordinator.py` -- the policy types
  (`WalkerPostBlockState`, `SlotView`, `CoordinatorPlan`,
  `FlatnessMode`, `MergeCadence`) and the pure function
  `decide_block_actions`.
- `mchammer_pt/wl_replica.py` -- `WangLandauReplica` (one walker;
  also serves as the 1-walker slot) and the `WangLandauSlot`
  Protocol.
- `mchammer_pt/wl_window_group.py` -- `WangLandauWindowGroup`
  (multi-walker slot).
- `mchammer_pt/parallel/serial.py` -- `SerialWangLandauPool`.
- `mchammer_pt/parallel/processes.py` -- `ProcessWangLandauPool`.
- `mchammer_pt/wl.py` -- `WangLandauParallelTempering`
  orchestrator.
- `mchammer_pt/site_lists.py` -- `DeferredSiteLists` and
  `install_deferred_site_lists`, which puts one on an ensemble.
- `mchammer_pt/fast_calculator.py` -- `FastClusterExpansionCalculator`,
  the `mchammer` calculator interface to the energy tables.
- `mchammer_pt/energy_tables.py` -- `EnergyTables`, which builds the lookup
  tables of a cluster expansion on a supercell and evaluates energies from
  them in compiled code.
- `mchammer_pt/supercell_sites.py` -- `SupercellSites`, the primitive site
  and cell offset of every supercell site.

## Window seeding (`seed_window_configs`)

`mchammer_pt.seed_window_configs` is the companion to
`WangLandauParallelTempering.process_pool(atoms=...)`: it produces the
per-window list-of-lists of starting structures that the orchestrator's
`atoms` / `n_walkers_per_window` arguments consume.

It is deliberately separate from the REWL pool machinery. The pool runs
N persistent replicas coordinated every cycle; seeding runs many short,
independent confined walks. The seeding orchestrator is a plain spawn
`concurrent.futures.ProcessPoolExecutor` (not `ProcessWangLandauPool`);
it shares only the small helpers `AtomsSpec` and `_check_importable`
with the pool. The executor surfaces a worker killed by the OS (e.g. an
out-of-memory kill) as a `BrokenProcessPool` rather than hanging, which
the orchestrator re-raises as a clear `RuntimeError`.

Each walk reuses `mchammer_moves.CustomWangLandauEnsemble`'s built-in
window search: a penalty walk drives a configuration into the target
band, then normal WL sampling confines it there. Lower-half windows
start each walk from the caller's ground-state anchor and climb up;
upper-half windows start from a fresh `random_fill` and settle down.
The search is material-agnostic -- ground state, random fill, and moves
are all caller-supplied -- so a downstream project is a thin adapter that
provides those three and calls `seed_window_configs`.

The handoff:

    configs = seed_window_configs(ce, moves, windows, counts, spacing,
                                  bottom_anchor, random_fill,
                                  random_seed=seed)
    pt = WangLandauParallelTempering.process_pool(
        cluster_expansion=ce, atoms=configs, windows=windows,
        energy_spacing=spacing, block_size=..., random_seed=...,
        n_walkers_per_window=counts)

The modules:

- `mchammer_pt/seeding/params.py` -- `SeedSearchParams` knobs.
- `mchammer_pt/seeding/anchoring.py` -- energy-based bottom/top anchor
  assignment.
- `mchammer_pt/seeding/bookkeeping.py` -- `WindowHarvest` per-window
  dedup and K-cap.
- `mchammer_pt/seeding/walk.py` -- `confined_walk`, one walk -> one
  in-band seed.
- `mchammer_pt/seeding/search.py` -- `seed_window_configs` spawn-pool
  orchestration.

## Field observables

A fixed-size `np.ndarray` observer (S pixels) rides the *scalar* observable
pipeline unchanged. `_coerce_scalars` (`wl_observable_recorder.py`) flattens
the array C-order via `np.ndarray.ravel`, so the recorder accumulates the
field as S pixels labelled `{tag}_0 .. {tag}_{S-1}`, with
`count`/`sum`/`sum2`/`sum4` per energy bin. The field is stored **packed as a
vector per bin** in recording and in the checkpoint (`to_state`); it is
exploded into `{tag}_{i}` columns only at the stitch/CSV boundary
(`analysis/observables.py`), because the analysis interchange is CSV (one
scalar per cell). `analysis.field.field_map` folds the reweighted
`{tag}_{i}_mean` columns into an `(n_T, *shape)` map, reading pixels in the
same C-order.

The pixel axis is orthogonal to what stitch (energy merge) and reweight
(energy -> temperature) do. For a field, `sum2`/`sum4` and the per-pixel
Binder cumulant are recorded but unused (`field_map` reads only `_mean`); they
serve scalar order parameters, where they give the susceptibility and the
Binder crossing used to locate `T_c`.

Because a bin's `count` is shared across all S pixels, the recorder drops an
observation whole when any element is non-finite rather than element-wise; see
`EnergyBinnedObservableRecorder.record` for why a partial record would corrupt
the per-pixel mean.
