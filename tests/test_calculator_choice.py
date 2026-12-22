"""Choosing the calculator of canonical parallel tempering with `calculator_cls`."""

from __future__ import annotations

import warnings

import h5py
import pytest
from ase import Atoms
from icet import ClusterExpansion
from mchammer.calculators import ClusterExpansionCalculator
from mchammer.ensembles import CanonicalEnsemble

from mchammer_pt import CanonicalParallelTempering, FastClusterExpansionCalculator
from mchammer_pt.history import read_hdf5
from mchammer_pt.parallel.processes import ProcessPool
from mchammer_pt.parallel.serial import SerialPool
from mchammer_pt.replica import Replica
from mchammer_pt.testing import assert_boltzmann_sampling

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
