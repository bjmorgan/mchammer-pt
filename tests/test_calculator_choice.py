"""Choosing the calculator of parallel tempering with `calculator_cls`."""

from __future__ import annotations

import warnings

import h5py
import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from icet import ClusterExpansion, ClusterSpace
from mchammer.calculators import ClusterExpansionCalculator
from mchammer.ensembles import CanonicalEnsemble

from mchammer_pt import (
    CanonicalParallelTempering,
    FastClusterExpansionCalculator,
    WangLandauParallelTempering,
)
from mchammer_pt.history import read_hdf5
from mchammer_pt.parallel.processes import ProcessPool, ProcessWangLandauPool
from mchammer_pt.parallel.serial import SerialPool
from mchammer_pt.replica import Replica
from mchammer_pt.testing import assert_boltzmann_sampling
from mchammer_pt.wl_replica import WangLandauReplica
from tests._wl_fixtures import make_wl_atoms, make_wl_ce

_TEMPERATURES = [300.0, 400.0]
_ICET_FQN = f"{ClusterExpansionCalculator.__module__}.ClusterExpansionCalculator"
_FAST_FQN = "mchammer_pt.fast_calculator.FastClusterExpansionCalculator"


class _RefusingCalculator(FastClusterExpansionCalculator):
    """A calculator whose construction fails, to show where it is built."""

    def __init__(self, structure: Atoms, cluster_expansion: ClusterExpansion) -> None:
        raise RuntimeError("_RefusingCalculator was constructed")


def _pt(ce, atoms, **kwargs):
    return CanonicalParallelTempering(
        cluster_expansion=ce,
        atoms=atoms,
        temperatures=_TEMPERATURES,
        block_size=10,
        random_seed=0,
        **kwargs,
    )


def _process_pt(ce, atoms, **kwargs):
    return CanonicalParallelTempering.process_pool(
        cluster_expansion=ce,
        atoms=atoms,
        temperatures=_TEMPERATURES,
        block_size=10,
        random_seed=0,
        **kwargs,
    )


def _write_run(ce, atoms, path, **kwargs):
    pt = _pt(ce, atoms, **kwargs)
    pt.run(n_cycles=2)
    pt.save_checkpoint(path)


def test_replica_uses_the_calculator(toy_ce, toy_atoms):
    replica = Replica(
        toy_ce,
        toy_atoms,
        temperature=300.0,
        random_seed=0,
        calculator_cls=FastClusterExpansionCalculator,
    )
    assert type(replica.ensemble.calculator) is FastClusterExpansionCalculator


def test_orchestrator_defaults_to_icet_calculator(toy_ce, toy_atoms, tmp_path):
    path = tmp_path / "ckpt.h5"
    _write_run(toy_ce, toy_atoms, path)
    _, _, meta = read_hdf5(path)
    assert meta["calculator_cls_fqn"] == _ICET_FQN


@pytest.mark.parametrize("build", [_pt, _process_pt], ids=["serial", "process_pool"])
def test_checkpoint_records_the_calculator(build, toy_ce, toy_atoms, tmp_path):
    path = tmp_path / "ckpt.h5"
    with build(toy_ce, toy_atoms, calculator_cls=FastClusterExpansionCalculator) as pt:
        pt.run(n_cycles=2)
        pt.save_checkpoint(path)
    _, _, meta = read_hdf5(path)
    assert meta["calculator_cls_fqn"] == _FAST_FQN


def test_process_pool_workers_build_the_calculator(toy_ce, toy_atoms):
    with pytest.raises(RuntimeError, match="_RefusingCalculator was constructed"):
        _process_pt(toy_ce, toy_atoms, calculator_cls=_RefusingCalculator)


@pytest.mark.parametrize("resume", ["resume", "resume_process_pool"])
def test_resuming_with_another_calculator_warns_and_runs(
    resume, toy_ce, toy_atoms, tmp_path
):
    path = tmp_path / "ckpt.h5"
    _write_run(toy_ce, toy_atoms, path)

    with pytest.warns(
        UserWarning, match="ClusterExpansionCalculator.*FastClusterExpansionCalculator"
    ):
        pt = getattr(CanonicalParallelTempering, resume)(
            path,
            cluster_expansion=toy_ce,
            calculator_cls=FastClusterExpansionCalculator,
        )
    with pt:
        pt.run(n_cycles=2)
        pt.save_checkpoint(path)

    _, _, meta = read_hdf5(path)
    assert meta["calculator_cls_fqn"] == _FAST_FQN


@pytest.mark.parametrize("recorded", [True, False], ids=["same", "unrecorded"])
def test_same_or_unrecorded_calculator_does_not_warn(
    recorded, toy_ce, toy_atoms, tmp_path
):
    path = tmp_path / "ckpt.h5"
    _write_run(
        toy_ce, toy_atoms, path, calculator_cls=FastClusterExpansionCalculator
    )
    if not recorded:
        with h5py.File(path, "r+") as f:
            del f["meta"].attrs["calculator_cls_fqn"]

    # An unrecorded calculator is accepted whichever one is supplied.
    supplied = (
        FastClusterExpansionCalculator if recorded else ClusterExpansionCalculator
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        pt = CanonicalParallelTempering.resume(
            path, cluster_expansion=toy_ce, calculator_cls=supplied
        )
    pt.run(n_cycles=1)


def test_calculator_cls_with_an_explicit_pool_raises(toy_ce, toy_atoms):
    pool = SerialPool(
        [
            Replica(toy_ce, toy_atoms, temperature=T, random_seed=0)
            for T in _TEMPERATURES
        ]
    )
    with pytest.raises(ValueError, match="calculator_cls"):
        _pt(
            toy_ce,
            toy_atoms,
            pool=pool,
            calculator_cls=FastClusterExpansionCalculator,
        )


def test_process_pool_rejects_a_calculator_workers_cannot_import(
    toy_ce, toy_atoms, tmp_path
):
    class LocalCalculator(FastClusterExpansionCalculator):
        pass

    ce_path = tmp_path / "toy.ce"
    toy_ce.write(str(ce_path))
    with pytest.raises(ValueError, match="calculator_cls=.*<locals>"):
        ProcessPool(
            ce_path=ce_path,
            initial_atoms=toy_atoms,
            temperatures=_TEMPERATURES,
            seeds=[0, 1],
            calculator_cls=LocalCalculator,
        )


def test_assert_boltzmann_sampling_uses_the_calculator():
    with pytest.raises(RuntimeError, match="_RefusingCalculator was constructed"):
        assert_boltzmann_sampling(
            CanonicalEnsemble, calculator_cls=_RefusingCalculator
        )


def _total_energy(ce, atoms):
    return float(
        ClusterExpansionCalculator(atoms, ce).calculate_total(
            occupations=atoms.numbers
        )
    )


def _wl_windows(energy):
    """Two overlapping windows that both hold `energy`."""
    return [(None, energy + 5.0), (energy - 5.0, None)]


def _wl_kwargs(**kwargs):
    """Arguments of a two-window run on the toy Wang-Landau model."""
    ce, atoms = make_wl_ce(), make_wl_atoms()
    return {
        "cluster_expansion": ce,
        "atoms": [atoms, atoms],
        "windows": _wl_windows(_total_energy(ce, atoms)),
        "energy_spacing": 0.1,
        "block_size": 10,
        "random_seed": 0,
        **kwargs,
    }


def _wl_pt(**kwargs):
    return WangLandauParallelTempering(**_wl_kwargs(**kwargs))


def _wl_process_pt(**kwargs):
    return WangLandauParallelTempering.process_pool(**_wl_kwargs(**kwargs))


def _wl_binned_pt(**kwargs):
    arguments = _wl_kwargs(**kwargs)
    energy = arguments.pop("windows")[0][1] - 5.0
    return WangLandauParallelTempering.from_bin_count(
        n_bins=2,
        minimum_energy=energy - 5.0,
        maximum_energy=energy + 5.0,
        **arguments,
    )


def _wl_replica_kwargs():
    ce, atoms = make_wl_ce(), make_wl_atoms()
    return {
        "cluster_expansion": ce,
        "atoms": atoms,
        "energy_spacing": 0.1,
        "energy_limit_left": None,
        "energy_limit_right": None,
        "random_seed": 0,
    }


def _write_wl_run(path, **kwargs):
    pt = _wl_pt(**kwargs)
    pt.run(n_cycles=2)
    pt.save_checkpoint(path)


_WL_RESUMES = [
    "resume",
    "resume_process_pool",
    "measure_from_checkpoint",
    "measure_from_checkpoint_process_pool",
]


@pytest.mark.parametrize(
    "build",
    [_wl_pt, _wl_process_pt, _wl_binned_pt],
    ids=["serial", "process_pool", "from_bin_count"],
)
def test_wl_constructors_build_the_calculator(build):
    with pytest.raises(RuntimeError, match="_RefusingCalculator was constructed"):
        build(calculator_cls=_RefusingCalculator)


@pytest.mark.parametrize("resume", _WL_RESUMES)
def test_wl_resumes_build_the_calculator(resume, tmp_path):
    path = tmp_path / "ckpt.h5"
    _write_wl_run(path)
    with (
        pytest.warns(UserWarning, match="calculator_cls"),
        pytest.raises(RuntimeError, match="_RefusingCalculator was constructed"),
    ):
        getattr(WangLandauParallelTempering, resume)(
            path,
            cluster_expansion=make_wl_ce(),
            calculator_cls=_RefusingCalculator,
        )


def test_wl_replica_uses_the_calculator():
    replica = WangLandauReplica(
        **_wl_replica_kwargs(), calculator_cls=FastClusterExpansionCalculator
    )
    assert type(replica.ensemble.calculator) is FastClusterExpansionCalculator

    replica.refresh_last_state()
    restarted = WangLandauReplica.restart_from(
        replica.data_container(),
        **_wl_replica_kwargs(),
        calculator_cls=FastClusterExpansionCalculator,
    )
    assert type(restarted.ensemble.calculator) is FastClusterExpansionCalculator


@pytest.mark.parametrize(
    "build", [_wl_pt, _wl_process_pt], ids=["serial", "process_pool"]
)
@pytest.mark.parametrize(
    ("kwargs", "recorded"),
    [
        ({}, _ICET_FQN),
        ({"calculator_cls": FastClusterExpansionCalculator}, _FAST_FQN),
    ],
    ids=["default", "fast"],
)
def test_wl_checkpoint_records_the_calculator(build, kwargs, recorded, tmp_path):
    path = tmp_path / "ckpt.h5"
    with build(**kwargs) as pt:
        pt.run(n_cycles=2)
        pt.save_checkpoint(path)
    _, _, meta = read_hdf5(path)
    assert meta["calculator_cls_fqn"] == recorded


@pytest.mark.parametrize("resume", _WL_RESUMES)
def test_wl_resuming_with_another_calculator_warns_once(resume, tmp_path):
    path = tmp_path / "ckpt.h5"
    _write_wl_run(path)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pt = getattr(WangLandauParallelTempering, resume)(
            path,
            cluster_expansion=make_wl_ce(),
            calculator_cls=FastClusterExpansionCalculator,
        )
    (warning,) = [w for w in caught if "calculator_cls" in str(w.message)]
    assert f"but {resume} is using {_FAST_FQN!r}" in str(warning.message)
    assert warning.filename == __file__

    with pt:
        pt.run(n_cycles=2)
        pt.save_checkpoint(path)
    _, _, meta = read_hdf5(path)
    assert meta["calculator_cls_fqn"] == _FAST_FQN


@pytest.mark.parametrize("recorded", [True, False], ids=["same", "unrecorded"])
def test_wl_same_or_unrecorded_calculator_does_not_warn(recorded, tmp_path):
    path = tmp_path / "ckpt.h5"
    _write_wl_run(path, calculator_cls=FastClusterExpansionCalculator)
    if not recorded:
        with h5py.File(path, "r+") as f:
            del f["meta"].attrs["calculator_cls_fqn"]

    supplied = (
        FastClusterExpansionCalculator if recorded else ClusterExpansionCalculator
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        pt = WangLandauParallelTempering.resume(
            path, cluster_expansion=make_wl_ce(), calculator_cls=supplied
        )
    pt.run(n_cycles=1)


def test_wl_calculator_cls_with_an_explicit_pool_raises():
    pool = _wl_pt()._pool
    with pytest.raises(ValueError, match="calculator_cls"):
        _wl_pt(pool=pool, calculator_cls=FastClusterExpansionCalculator)


def test_wl_process_pool_rejects_a_calculator_workers_cannot_import(tmp_path):
    class LocalCalculator(FastClusterExpansionCalculator):
        pass

    arguments = _wl_kwargs()
    ce_path = tmp_path / "toy.ce"
    arguments["cluster_expansion"].write(str(ce_path))
    with pytest.raises(ValueError, match="calculator_cls=.*<locals>"):
        ProcessWangLandauPool(
            ce_path=ce_path,
            initial_atoms=arguments["atoms"],
            windows=arguments["windows"],
            energy_spacing=0.1,
            seeds=[0, 1],
            calculator_cls=LocalCalculator,
        )


def _two_species_model():
    """The toy Wang-Landau model and its energy spacing."""
    return make_wl_ce(), make_wl_atoms(), 0.1


def _three_plus_three_model():
    """Rocksalt with three species on each sublattice, one of them a vacancy."""
    primitive = bulk("NaCl", "rocksalt", a=4.0)
    cluster_space = ClusterSpace(
        primitive, [4.1, 3.5], [["Na", "K", "X"], ["Cl", "Br", "I"]]
    )
    parameters = 0.05 * np.random.default_rng(7).normal(size=len(cluster_space))
    atoms = primitive.repeat(4)
    rng = np.random.default_rng(7)
    numbers = atoms.numbers.copy()
    for sublattice in cluster_space.get_sublattices(atoms).active_sublattices:
        numbers[sublattice.indices] = rng.choice(
            sublattice.atomic_numbers, len(sublattice.indices)
        )
    atoms.numbers = numbers
    return ClusterExpansion(cluster_space, parameters), atoms, 0.2


@pytest.mark.parametrize(
    "build",
    [WangLandauParallelTempering, WangLandauParallelTempering.process_pool],
    ids=["serial", "process_pool"],
)
@pytest.mark.parametrize(
    "model",
    [_two_species_model, _three_plus_three_model],
    ids=["two_species", "three_plus_three"],
)
def test_same_seed_wang_landau_matches_icet(build, model, tmp_path):
    ce, atoms, energy_spacing = model()
    windows = _wl_windows(_total_energy(ce, atoms))

    def run(calculator_cls):
        path = tmp_path / f"{calculator_cls.__name__}.h5"
        with build(
            cluster_expansion=ce,
            atoms=[atoms, atoms],
            windows=windows,
            energy_spacing=energy_spacing,
            block_size=200,
            random_seed=0,
            calculator_cls=calculator_cls,
            # Writing data resets mchammer's `accepted_trials`.
            ensemble_kwargs={"ensemble_data_write_interval": 10**6},
        ) as pt:
            history = pt.run(n_cycles=20)
            pt.save_checkpoint(path)
        _, containers, _ = read_hdf5(path)
        return containers, history.energies_per_cycle

    containers_fast, energies_fast = run(FastClusterExpansionCalculator)
    containers_icet, energies_icet = run(ClusterExpansionCalculator)

    for ours, icets in zip(containers_fast, containers_icet, strict=True):
        assert ours._last_state["occupations"] == icets._last_state["occupations"]
        assert ours._last_state["random_state"] == icets._last_state["random_state"]
        assert (
            ours._last_state["accepted_trials"] == icets._last_state["accepted_trials"]
        )
    np.testing.assert_allclose(energies_fast, energies_icet, atol=1e-8)
    # Enough moves for agreement to mean something.
    assert sum(c._last_state["accepted_trials"] for c in containers_fast) > 100
