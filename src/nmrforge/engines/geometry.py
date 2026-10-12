"""Geometry optimisation, as an explicit and recorded step.

Computing a shielding on a force-field geometry and calling the result
DFT is a common way to get a disappointing number.  Shieldings are
sensitive to bond lengths and angles at the few-ppm level for carbon, so
the geometry is part of the method, not a detail before it.

It is also part of any *scaling factor*.  A fitted slope and intercept
absorb systematic error in the functional, the basis, the solvent model
**and the geometry source** together, so a factor fitted on DFT-optimised
structures does not transfer to force-field ones.  Because of that the
protocol used here is written into the level string that keys the scaling
library, which turns a silent mismatch into a visible one.

Three protocols, in increasing cost:

``none``
    Use the geometry as supplied.  Right when it came from a crystal
    structure or a database of optimised structures, wrong when it came
    from a force field and the answer matters.
``gfn2``
    GFN2-xTB.  Seconds, and far better than a force field.  The sensible
    default for large batches.
``b3lyp/6-31G*`` (or any ORCA method string)
    A DFT optimisation.  The CHESHIRE protocol and the usual choice when
    the shifts are going to be quoted.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..core.molecule import Molecule

__all__ = ["GeometryResult", "optimize", "optimize_many", "PROTOCOLS"]

#: ``r2SCAN-3c`` and ``B97-3c`` are ORCA composite methods built for
#: exactly this job -- a fast, good geometry -- and are usually a better
#: trade than B3LYP with a small basis.  They take no separate basis, so
#: they are written without one.
PROTOCOLS = ("none", "gfn2", "gfn1", "r2SCAN-3c", "B97-3c",
             "b3lyp/6-31G*", "pbe0/def2-SVP")


@dataclass
class GeometryResult:
    molecule: Molecule
    protocol: str
    energy: float | None = None
    seconds: float = 0.0
    note: str = ""


def optimize(
    molecule: Molecule,
    protocol: str = "gfn2",
    *,
    solvent: str | None = None,
    nprocs: int = 4,
    engine=None,
) -> GeometryResult:
    """Optimise a geometry with the named protocol.

    Falls back to the input geometry, with the reason recorded, rather
    than raising: one molecule that will not converge should not end a
    batch of several hundred.
    """
    import time

    t0 = time.perf_counter()
    if not protocol or protocol == "none":
        return GeometryResult(molecule, "none", note="used as supplied")

    if protocol.startswith("gfn"):
        try:
            from ..core.conformers import xtb_optimize

            try:
                mol, energy = xtb_optimize(molecule, method=protocol, solvent=solvent,
                                           threads=max(1, nprocs))
            except Exception:
                # xtb's multithreaded LAPACK diagonalisation fails on some
                # machines for molecules it handles fine on one thread
                if nprocs <= 1:
                    raise
                mol, energy = xtb_optimize(molecule, method=protocol, solvent=solvent, threads=1)
            return GeometryResult(mol, protocol, energy, time.perf_counter() - t0)
        except Exception as exc:
            return GeometryResult(molecule, "none", seconds=time.perf_counter() - t0,
                                  note=f"{protocol} failed ({type(exc).__name__}); "
                                       "used the input geometry")

    return _orca_optimize(molecule, protocol, solvent, nprocs, engine, t0)


def _orca_optimize(molecule, protocol, solvent, nprocs, engine, t0):
    import time

    from .orca import OrcaEngine, OrcaSettings

    functional, _, basis = protocol.partition("/")
    if not basis and functional.lower().endswith("-3c"):
        basis = ""  # composite methods carry their own basis
    settings = OrcaSettings(
        functional=functional or "B3LYP",
        basis=basis if basis or functional.lower().endswith("-3c") else "6-31G*",
        solvent=solvent, shieldings=False, couplings=False, optimize=True,
        nprocs=nprocs, grid="defgrid2", aux="AutoAux",
        scf="NormalSCF",  # tight convergence at every optimisation step is waste
    )
    eng = engine or OrcaEngine(settings)
    if not eng.available():
        return GeometryResult(molecule, "none", note="ORCA not available")
    try:
        result = eng.compute(molecule, settings=settings)
        optimised = _read_optimised(result, molecule)
        return GeometryResult(optimised, protocol, result.energy,
                              time.perf_counter() - t0)
    except Exception as exc:
        return GeometryResult(molecule, "none", seconds=time.perf_counter() - t0,
                              note=f"{protocol} failed ({type(exc).__name__}); "
                                   "used the input geometry")


def _read_optimised(result, fallback: Molecule) -> Molecule:
    """Pull the optimised coordinates out of an ORCA run directory."""
    from pathlib import Path

    from ..core.molecule import from_xyz

    workdir = result.metadata.get("workdir")
    if not workdir:
        return fallback
    xyz = Path(workdir) / "nmr.xyz"
    if not xyz.exists():
        return fallback
    try:
        mol = from_xyz(xyz.read_text(), charge=fallback.charge,
                       multiplicity=fallback.multiplicity, perceive=False)
    except Exception:
        return fallback
    mol.rdkit_mol = fallback.rdkit_mol
    mol.name = fallback.name
    mol.source = fallback.source
    return mol


def optimize_many(
    molecules,
    protocol: str = "gfn2",
    *,
    solvent: str | None = None,
    workers: int | None = None,
    nprocs_each: int | None = None,
    progress: bool = True,
) -> list[GeometryResult]:
    """Optimise many geometries at once.

    xtb is a serial binary, so the pool is simply one job per core.  ORCA
    protocols are sized the same way the shielding jobs are.
    """
    import time
    from concurrent.futures import ThreadPoolExecutor

    from .parallel import available_cores, plan_resources

    molecules = list(molecules)
    if not molecules:
        return []
    if not protocol or protocol == "none":
        return [GeometryResult(m, "none", note="used as supplied") for m in molecules]

    if protocol.startswith("gfn"):
        # xtb threads are pinned to one per job (see xtb_optimize), so one
        # worker per core is now actually one thread per core.
        n_workers = workers or min(len(molecules), max(1, available_cores() - 2))
        per = 1
    else:
        n_workers, per = plan_resources(
            len(molecules), workers=workers, nprocs_each=nprocs_each,
            memory_per_core_mb=1500,
        )
    if progress:
        print(f"[nmrforge] optimising {len(molecules)} geometries at {protocol}: "
              f"{n_workers} at a time, {per} core(s) each", flush=True)

    t0 = time.perf_counter()
    done = 0
    results: list[GeometryResult | None] = [None] * len(molecules)

    def run(i):
        return i, optimize(molecules[i], protocol, solvent=solvent, nprocs=per)

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for i, res in pool.map(run, range(len(molecules))):
            results[i] = res
            done += 1
            if progress and (done % max(1, len(molecules) // 10) == 0
                             or done == len(molecules)):
                el = time.perf_counter() - t0
                fell_back = sum(1 for r in results if r and r.protocol == "none")
                print(f"[nmrforge]   {done}/{len(molecules)}  {fell_back} fell back  "
                      f"{el:.0f}s  ~{el / done * (len(molecules) - done):.0f}s left",
                      flush=True)
    return [r for r in results if r is not None]
