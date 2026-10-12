"""A hung ORCA job must not be able to hold a campaign open forever."""

from __future__ import annotations

import pytest

from nmrforge.engines.orca import OrcaEngine, OrcaSettings


class _Molecule:
    def __init__(self, n):
        self.n_atoms = n
        self.name = "test"


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr("nmrforge.engines.orca.find_orca", lambda *_a, **_k: None)
    e = OrcaEngine.__new__(OrcaEngine)
    e.settings = OrcaSettings()
    e.timeout = None
    e.seconds_per_atom = 300.0
    e.min_timeout = 1800.0
    return e


def test_a_job_gets_a_deadline_by_default(engine):
    """Waiting forever is what let one molecule stall a finished run for
    thirteen hours: ORCA's MPI layer lost its ranks and the survivors
    busy-waited on dead sockets rather than exiting."""
    assert engine.deadline_for(_Molecule(47)) is not None


def test_the_deadline_scales_with_the_molecule(engine):
    """A fixed limit is either too short for something large or no use
    for something small."""
    small = engine.deadline_for(_Molecule(5))
    large = engine.deadline_for(_Molecule(80))
    assert large > small
    assert small >= engine.min_timeout          # floor protects small jobs
    assert large == pytest.approx(80 * 300.0)


def test_an_explicit_timeout_wins(engine):
    engine.timeout = 42.0
    assert engine.deadline_for(_Molecule(80)) == 42.0


def test_zero_means_no_limit(engine):
    """An escape hatch for a calculation known to be long."""
    engine.timeout = 0
    assert engine.deadline_for(_Molecule(80)) is None


def test_planning_uses_physical_cores_not_threads(monkeypatch):
    """MPI allocates ranks against physical cores. Planning against the
    SMT-doubled count oversubscribes by two without any error: a campaign
    on this machine ran 15 jobs of 4 ranks, 60 in all, across 32 physical
    cores for thirty-eight hours.
    """
    from nmrforge.engines import parallel

    monkeypatch.setattr(parallel, "_physical_cores", lambda: 32)
    monkeypatch.setattr(parallel.os, "sched_getaffinity", lambda _pid: set(range(64)))
    monkeypatch.setattr(parallel, "available_memory_mb", lambda: 400_000)

    assert parallel.available_cores() == 64
    assert parallel.available_cores(physical=True) == 32

    workers, per = parallel.plan_resources(500)
    assert workers * per <= 32, f"planned {workers}x{per} ranks on 32 cores"
