"""Running many quantum-chemistry jobs at once.

A quantum-chemistry code parallelises one job across cores with rapidly
diminishing returns -- for the small molecules this package deals with,
ORCA on eight cores is not much slower than ORCA on sixty-four, because
the job is too small to keep them busy.  Running eight jobs of eight
cores is close to eight times the throughput of one job on sixty-four.

So the unit of parallelism here is the *molecule*, not the SCF.  This
module sizes the two levels against the machine and runs the jobs as a
pool, which is the difference between a scaling-factor refit taking an
afternoon and taking a week.

    engine = OrcaEngine(settings)
    results = compute_many(engine, molecules)
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace

__all__ = ["JobResult", "plan_resources", "compute_many", "available_cores", "available_memory_mb"]


@dataclass
class JobResult:
    """One molecule's outcome, successful or not."""

    index: int
    name: str
    parameters: object | None = None
    error: str = ""
    seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return self.parameters is not None


def available_cores(*, physical: bool = False) -> int:
    """Cores this process may actually use, honouring any affinity mask.

    ``physical`` discounts SMT siblings. It matters because OpenMPI
    allocates slots against physical cores, so asking a quantum-chemistry
    program for more ranks than there are cores fails outright -- "There
    are not enough slots available in the system" -- and asking for
    almost that many silently oversubscribes. On a machine with 16 cores
    on each of two sockets, the logical count is 64 and the number of MPI
    slots is 32.
    """
    try:
        logical = len(os.sched_getaffinity(0))
    except AttributeError:  # pragma: no cover - not Linux
        logical = os.cpu_count() or 1
    if not physical:
        return logical
    return min(logical, _physical_cores() or logical)


def _physical_cores() -> int:
    """Distinct physical cores on this machine, or 0 if it cannot be told."""
    try:
        seen = set()
        with open("/proc/cpuinfo") as fh:
            core = socket = None
            for line in fh:
                if line.startswith("physical id"):
                    socket = line.split(":")[1].strip()
                elif line.startswith("core id"):
                    core = line.split(":")[1].strip()
                elif not line.strip() and core is not None:
                    seen.add((socket, core))
                    core = socket = None
            if core is not None:
                seen.add((socket, core))
        return len(seen)
    except OSError:  # pragma: no cover
        return 0


def available_memory_mb() -> int:
    """Physical memory not currently in use, in MB."""
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except OSError:  # pragma: no cover - not Linux
        pass
    return 8192


def plan_resources(
    n_jobs: int,
    *,
    cores: int | None = None,
    nprocs_each: int | None = None,
    workers: int | None = None,
    min_nprocs: int = 4,
    max_nprocs: int = 8,
    reserve: int = 2,
    memory_per_core_mb: int = 3000,
    memory_fraction: float = 0.7,
) -> tuple[int, int]:
    """Choose how many jobs to run at once and how many cores each gets.

    Two things bound this, and ignoring either one hurts.

    **Parallel efficiency inside a job is poor, but narrower is not
    always better.**  Measured on this codebase, twelve small molecules
    through ORCA, seconds per molecule:

    ======================  ======
    1 worker x 16 cores      10.8
    4 workers x 8 cores       4.0
    **8 workers x 4 cores**   **3.3**
    16 workers x 2 cores      28-39
    24 workers x 1 core       5.2
    ======================  ======

    The collapse at two cores per job is reproducible and is *not* a
    core-count effect -- 8x4 and 16x2 occupy the same thirty-two cores
    and differ tenfold.  It appears to be MPI rank binding: concurrent
    two-rank jobs end up contending for the same physical cores.  Serial
    jobs avoid MPI entirely and are fine.  So the width is kept at one,
    or at four and above, and never in between.

    **Memory is the real limit, not cores.**  Each worker asks for
    ``maxcore`` megabytes *per core*, so sixty-two single-core jobs at
    3 GB each want 186 GB.  Filling the core count without checking that
    is how a run dies two hours in with an out-of-memory kill, which is
    worse than running slower.  Only a fraction of free memory is
    committed, leaving room for the driver and page cache.
    """
    # Physical cores, not logical. Every engine scheduled here runs under
    # MPI, which allocates ranks against physical cores: planning against
    # the SMT-doubled count silently oversubscribes by two. The measured
    # table above was taken on the thirty-two physical cores of this
    # machine, not its sixty-four threads.
    total = max(1, (cores if cores is not None
                    else available_cores(physical=True)) - reserve)
    budget_procs = max(
        1, int(available_memory_mb() * memory_fraction) // max(1, memory_per_core_mb)
    )
    total = min(total, budget_procs)

    if workers and nprocs_each:
        return max(1, workers), max(1, nprocs_each)
    if nprocs_each:
        per = max(1, min(nprocs_each, total))
        return max(1, min(n_jobs, total // per)), per
    if workers:
        w = max(1, min(workers, n_jobs))
        return w, max(1, total // w)

    # widest split that keeps each job at a sensible width
    per = int(min(max_nprocs, max(min_nprocs, total // max(1, n_jobs))))
    per = _snap_width(per, total)
    w = max(1, min(n_jobs, max(1, total // per)))
    return w, per


def _snap_width(per: int, total: int) -> int:
    """Keep the per-job width out of the range that measured badly."""
    per = max(1, min(per, total))
    if 1 < per < 4:
        # either drop MPI altogether or give the job enough ranks to
        # spread; two and three are the pathological widths
        return 1 if total < 4 else 4
    return per


def compute_many(
    engine,
    molecules: Sequence,
    *,
    workers: int | None = None,
    nprocs_each: int | None = None,
    cores: int | None = None,
    max_nprocs: int = 8,
    on_result: Callable[[JobResult], None] | None = None,
    progress: bool = True,
    **compute_kwargs,
) -> list[JobResult]:
    """Run ``engine.compute`` over many molecules concurrently.

    Threads rather than processes: each job is an external program, and
    the driver spends its time waiting on a subprocess with the GIL
    released.

    A failure is recorded against its molecule and does not stop the
    others -- in a few hundred jobs there is always one that will not
    converge, and losing the rest to it is not acceptable.
    """
    molecules = list(molecules)
    if not molecules:
        return []
    # the engine's own per-core memory request is what actually has to fit,
    # so take it from there rather than guessing
    settings0 = getattr(engine, "settings", None)
    per_core_mb = int(getattr(settings0, "maxcore_mb", 3000) or 3000)
    n_workers, per = plan_resources(
        len(molecules), cores=cores, nprocs_each=nprocs_each,
        workers=workers, max_nprocs=max_nprocs,
        memory_per_core_mb=per_core_mb,
    )
    settings = getattr(engine, "settings", None)
    if settings is not None and getattr(settings, "nprocs", None) != per:
        engine = replace_engine_nprocs(engine, per)

    if progress:
        print(f"[nmrforge] {len(molecules)} jobs, {n_workers} at a time, "
              f"{per} cores each ({n_workers * per} of {available_cores()} cores, "
              f"{available_memory_mb() // 1024} GB free)", flush=True)

    results: list[JobResult] = [None] * len(molecules)  # type: ignore[list-item]
    started = time.perf_counter()
    done = 0

    def run(i: int) -> JobResult:
        mol = molecules[i]
        name = getattr(mol, "name", str(i))
        t0 = time.perf_counter()
        try:
            params = engine.compute(mol, **compute_kwargs)
            return JobResult(i, name, params, "", time.perf_counter() - t0)
        except Exception as exc:
            return JobResult(i, name, None, f"{type(exc).__name__}: {exc}"[:200],
                             time.perf_counter() - t0)

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(run, i): i for i in range(len(molecules))}
        for fut in as_completed(futures):
            r = fut.result()
            results[r.index] = r
            done += 1
            if on_result:
                on_result(r)
            if progress and (done % max(1, len(molecules) // 20) == 0
                             or done == len(molecules)):
                elapsed = time.perf_counter() - started
                rate = done / elapsed
                remaining = (len(molecules) - done) / rate if rate else 0.0
                failed = sum(1 for x in results if x is not None and not x.ok)
                print(f"[nmrforge]   {done}/{len(molecules)}  "
                      f"{failed} failed  {elapsed:.0f}s elapsed  "
                      f"~{remaining:.0f}s left", flush=True)
    return results


def replace_engine_nprocs(engine, nprocs: int):
    """A copy of the engine whose jobs use ``nprocs`` cores each."""
    import copy

    out = copy.copy(engine)
    out.settings = replace(engine.settings, nprocs=nprocs)
    return out
