"""Resuming checkpoints written by mchammer-pt 0.27.1 with icet 3.2.

The files in ``tests/data`` come from two-cycle runs of `make_wl_atoms()`
under `make_zero_term_wl_ce()`. The serial canonical run stored the
identity of the expansion without its zero terms, and the process-pool
Wang-Landau run stored the identity with them. Usernames and hostnames
in the files are placeholders.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mchammer_pt import CanonicalParallelTempering, WangLandauParallelTempering
from mchammer_pt.history import read_hdf5
from tests._wl_fixtures import make_zero_term_wl_ce

DATA = Path(__file__).parent / "data"


@pytest.mark.parametrize("resume", ["resume", "resume_process_pool"])
@pytest.mark.parametrize(
    ("orchestrator", "filename"),
    [
        (CanonicalParallelTempering, "icet_3_2_canonical_serial.hdf5"),
        (WangLandauParallelTempering, "icet_3_2_wang_landau_process_pool.hdf5"),
    ],
)
def test_icet_3_2_checkpoint_resumes_and_keeps_its_identity(
    tmp_path, orchestrator, filename, resume
):
    second_path = tmp_path / "second.hdf5"
    with getattr(orchestrator, resume)(
        DATA / filename, cluster_expansion=make_zero_term_wl_ce()
    ) as resumed:
        resumed.run(n_cycles=2)
        resumed.save_checkpoint(second_path)
    saved = read_hdf5(DATA / filename)[2]["ce_identity"]
    assert read_hdf5(second_path)[2]["ce_identity"] == saved
