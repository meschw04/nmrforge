"""DELTA50: fitted scaling factors, and the shieldings behind them.

DELTA50 is 50 small organic molecules chosen to avoid the pathologies
that make larger benchmark sets misleading, with carefully measured 1H
and 13C shifts.  The published dataset ships 610 DFT calculations across
13 solvent conditions, every atom's isotropic shielding, and -- most
useful here -- the linear scaling factors fitted against experiment by
ordinary least squares.

Those factors are what turn a computed shielding into a chemical shift,
and the ones this package shipped until now were invented placeholders.

One caveat governs how they may be used.  A scaling factor absorbs
systematic error in the functional, the basis, the geometry *and the
program's implementation*, so a factor fitted for NWChem with COSMO is
not automatically valid for ORCA with CPCM.  :func:`cross_check_orca`
tests exactly that by recomputing DELTA50 molecules in ORCA and comparing
shieldings directly; the answer decides whether the factors transfer.

References
----------
Liu et al., Molecules 28, 2449 (2023), doi:10.3390/molecules28062449
Dataset: https://zenodo.org/records/18622993 (CC BY 4.0)
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

__all__ = [
    "Delta50Molecule",
    "published_geometry",
    "load_molecules",
    "load_shieldings",
    "load_scaling_factors",
    "scaling_library_entries",
    "cross_check_orca",
    "experimental_shifts",
    "compose_with_cross_check",
    "load_cross_check",
    "dataset_root",
    "SOLVENT_ALIASES",
]

#: DELTA50's solvent names against the ones ORCA's CPCM expects.
SOLVENT_ALIASES = {
    "CHCl3": "chloroform", "DCM": "dichloromethane", "DMSO": "dmso",
    "DMF": "dmf", "THF": "thf", "Acetone": "acetone",
    "Acetonitrile": "acetonitrile", "Methanol": "methanol",
    "Benzene": "benzene", "Toluene": "toluene", "Pyridine": "pyridine",
    "Water": "water", "vacuum": None,
}


def dataset_root() -> Path:
    """Where the extracted DELTA50 archive lives."""
    from .datasets import data_root

    base = data_root() / "delta50"
    for candidate in (base / "extracted" / "dataset", base / "dataset", base):
        if (candidate / "scaling_factors").is_dir():
            return candidate
    return base


@dataclass(frozen=True)
class Delta50Molecule:
    compound_id: str
    name: str
    smiles: str
    formula: str
    n_h: int
    n_c: int


@lru_cache(maxsize=1)
def load_molecules() -> dict[str, Delta50Molecule]:
    path = dataset_root() / "molecules" / "molecules.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Unzip the DELTA50 archive in "
            f"{dataset_root().parent}; see `nmrforge data`."
        )
    out = {}
    with path.open() as fh:
        for row in csv.DictReader(fh):
            out[row["compound_id"]] = Delta50Molecule(
                compound_id=row["compound_id"], name=row["name"],
                smiles=row["smiles"], formula=row["molecular_formula"],
                n_h=int(row["num_h_atoms"]), n_c=int(row["num_c_atoms"]),
            )
    return out


@lru_cache(maxsize=1)
def load_shieldings() -> dict:
    """``{compound_id: {solvent: {...}}}`` with per-atom isotropic shieldings."""
    path = dataset_root() / "shielding_tensors" / "shielding_tensors.json"
    with path.open() as fh:
        return json.load(fh)


@dataclass(frozen=True)
class ScalingRow:
    functional: str
    basis_set: str
    nucleus: str
    solvent: str
    slope: float
    intercept: float
    r_squared: float
    mae: float
    rmsd: float
    n_points: int


@lru_cache(maxsize=1)
def load_scaling_factors() -> list[ScalingRow]:
    path = dataset_root() / "scaling_factors" / "scaling_factors.csv"
    rows = []
    with path.open() as fh:
        for r in csv.DictReader(fh):
            rows.append(ScalingRow(
                functional=r["functional"], basis_set=r["basis_set"],
                nucleus=r["nucleus"], solvent=r["solvent"],
                slope=float(r["slope"]), intercept=float(r["intercept"]),
                r_squared=float(r["r_squared"]), mae=float(r["mae"]),
                rmsd=float(r["rmsd"]), n_points=int(r["n_points"]),
            ))
    return rows


def scaling_library_entries(program: str = "nwchem", solvent_model: str = "COSMO"):
    """DELTA50's factors in the form :mod:`nmrforge.engines.referencing` wants.

    Keyed on the level string a calculation reports, so a mismatch between
    what was fitted and what was run is visible rather than silent.
    """
    from ..engines.referencing import ScalingFactors

    out = {}
    for r in load_scaling_factors():
        solv = SOLVENT_ALIASES.get(r.solvent, r.solvent.lower())
        level = f"{program}/{r.functional}/{r.basis_set}"
        if solv:
            level += f"/{solvent_model}({solv})"
        out[(r.nucleus, level)] = ScalingFactors(
            nucleus=r.nucleus, slope=r.slope, intercept=r.intercept, level=level,
            source=(f"DELTA50 (Liu et al., Molecules 28, 2449 (2023)); "
                    f"fitted on {r.n_points} shifts, r2 = {r.r_squared:.4f}"),
            rmsd=r.rmsd,
        )
    return out


def _match_solvent(entry: dict, solvent: str) -> str | None:
    """Find a solvent in the shielding table.

    The shielding file keys on the full solvent name (``chloroform``)
    while the scaling table uses the formula (``CHCl3``), and the record
    itself carries a third spelling, so all three are tried.
    """
    want = solvent.lower()
    alias = (SOLVENT_ALIASES.get(solvent) or "").lower()
    for key, rec in entry.items():
        if key.lower() in (want, alias):
            return key
        inner = str(rec.get("solvent", "")).lower() if isinstance(rec, dict) else ""
        if inner and inner in (want, alias):
            return key
    return None


def published_geometry(compound_id: str, solvent: str = "chloroform"):
    """The geometry DELTA50 actually computed on, from its NWChem input.

    Needed to separate two things that otherwise get confused.  Running
    ORCA on a force-field geometry and comparing with NWChem on a
    DFT-optimised one measures the *geometry* difference far more than
    the program difference, because shieldings are sensitive to geometry
    at the few-ppm level that is exactly the size of the effect being
    looked for.
    """
    import re

    from ..core.molecule import Molecule

    folder = dataset_root() / "calculations" / compound_id
    key = solvent.lower()
    candidates = [folder / key] + [d for d in folder.iterdir() if d.is_dir()] \
        if folder.is_dir() else []
    for d in candidates:
        nw = d / "shielding.nw"
        if not nw.exists():
            continue
        text = nw.read_text(errors="replace")
        m = re.search(r"geometry[^\n]*\n(.*?)\nend", text, re.S)
        if not m:
            continue
        symbols, coords = [], []
        for line in m.group(1).strip().splitlines():
            parts = line.split()
            if len(parts) >= 4:
                try:
                    coords.append([float(x) for x in parts[1:4]])
                except ValueError:
                    continue
                symbols.append(parts[0])
        if symbols:
            return Molecule(symbols=symbols, coords=np.array(coords),
                            name=compound_id, source=f"delta50:{d.name}")
    return None


def cross_check_orca(
    compound_ids: list[str] | None = None,
    solvent: str = "CHCl3",
    *,
    nprocs: int = 8,
    functional: str = "B3LYP",
    basis: str = "6-311+G(2d,p)",
    use_published_geometry: bool = True,
    max_nprocs: int = 8,
    progress: bool = True,
) -> dict:
    """Recompute DELTA50 molecules in ORCA and compare shieldings with NWChem.

    DELTA50's scaling factors were fitted to NWChem with COSMO.  Using
    them on ORCA output is only legitimate if the two programs agree on
    the shielding itself, so this measures that rather than assuming it.

    ``use_published_geometry`` runs on DELTA50's own coordinates rather
    than an embedded one.  Leave it on: with a force-field geometry the
    comparison is dominated by the geometry difference and says almost
    nothing about the programs.  It also makes the comparison atom by
    atom rather than between sorted lists.

    A systematic offset between programs is absorbed by the intercept and
    is harmless; a *slope* difference or a large scatter is not, and means
    the factors have to be refitted rather than borrowed.
    """
    from ..core.molecule import from_smiles
    from ..engines.orca import OrcaEngine, OrcaSettings

    mols = load_molecules()
    shieldings = load_shieldings()
    ids = compound_ids or sorted(mols)
    cpcm = SOLVENT_ALIASES.get(solvent, solvent.lower())

    engine = OrcaEngine(OrcaSettings(
        functional=functional, basis=basis, solvent=cpcm,
        solvent_model="CPCM", couplings=False, nprocs=nprocs,
        grid="defgrid2", aux="AutoAux",
    ))
    engine.check()

    # Build every molecule first, then run them as a pool.  One ORCA job
    # cannot keep this machine busy; fifty of them can.
    from ..engines.parallel import compute_many

    per_molecule: dict[str, dict] = {}
    wanted: list[tuple[str, dict, object]] = []
    for cid in ids:
        entry = shieldings.get(cid, {})
        key = _match_solvent(entry, solvent)
        if key is None:
            continue
        mol = published_geometry(cid, key) if use_published_geometry else None
        if mol is None:
            try:
                mol = from_smiles(mols[cid].smiles, name=cid)
            except Exception as exc:
                per_molecule[cid] = {"error": f"{type(exc).__name__}: {str(exc)[:110]}"}
                continue
        mol.name = cid
        wanted.append((cid, entry[key]["shielding_data"], mol))

    jobs = compute_many(engine, [m for _c, _r, m in wanted],
                        progress=progress, max_nprocs=max_nprocs)

    pairs: dict[str, list[tuple[float, float]]] = {"H": [], "C": []}
    for (cid, ref, mol), job in zip(wanted, jobs, strict=True):
        if not job.ok:
            per_molecule[cid] = {"error": job.error}
            continue
        got = job.parameters
        ref_atoms, ref_sig = ref["atom"], ref["shielding"]

        # On DELTA50's own geometry the atom order matches theirs, so the
        # comparison is atom by atom.  On an embedded geometry it is not,
        # and the sorted shieldings of each element are the best that can
        # be done.
        aligned = (use_published_geometry
                   and len(ref_atoms) == mol.n_atoms
                   and list(ref_atoms) == list(mol.symbols))
        local = {"aligned": aligned, "seconds": round(job.seconds, 1)}
        for element in ("H", "C"):
            if aligned:
                idx = [i for i, a in enumerate(ref_atoms) if a == element
                       and i in got.shieldings]
                theirs = [ref_sig[i] for i in idx]
                ours = [got.shieldings[i] for i in idx]
            else:
                theirs = sorted(s for a, s in zip(ref_atoms, ref_sig, strict=True)
                                if a == element)
                ours = sorted(got.shieldings[i] for i in range(mol.n_atoms)
                              if mol.symbols[i] == element and i in got.shieldings)
            if len(theirs) != len(ours) or not theirs:
                continue
            pairs[element].extend(zip(ours, theirs, strict=True))
            local[element] = float(np.mean(np.abs(np.array(ours) - np.array(theirs))))
        per_molecule[cid] = local

    summary = {"solvent": solvent, "level": f"{functional}/{basis}",
               "geometry": "delta50-published" if use_published_geometry else "embedded",
               "per_molecule": per_molecule}
    for element, data in pairs.items():
        if len(data) < 3:
            continue
        ours = np.array([d[0] for d in data])
        theirs = np.array([d[1] for d in data])
        slope, intercept = np.polyfit(theirs, ours, 1)
        residual = ours - (slope * theirs + intercept)
        summary[element] = {
            "n": len(data),
            "mean_difference_ppm": float(np.mean(ours - theirs)),
            "mae_ppm": float(np.mean(np.abs(ours - theirs))),
            "max_ppm": float(np.max(np.abs(ours - theirs))),
            "slope_orca_vs_nwchem": float(slope),
            "intercept": float(intercept),
            "r": float(np.corrcoef(ours, theirs)[0, 1]),
            # scatter left after the linear bridge; this is the part the
            # composition cannot remove, so it enters the error budget
            "residual_rmsd_ppm": float(np.sqrt(np.mean(residual ** 2))),
            "residual_max_ppm": float(np.max(np.abs(residual))),
        }
    summary["pairs"] = {k: [[float(a), float(b)] for a, b in v]
                        for k, v in pairs.items() if v}
    return summary


# ---------------------------------------------------------------------------
# transferring the factors between programs
# ---------------------------------------------------------------------------

#: Where the measured ORCA-versus-NWChem relation is cached.  It is our own
#: measurement on a public dataset, so it ships with the package.
CROSS_CHECK_FILE = Path(__file__).resolve().parent.parent / "data" / "orca_nwchem_crosscheck.json"


def load_cross_check() -> dict | None:
    """The stored ORCA-versus-NWChem shielding relation, if it has been measured."""
    if not CROSS_CHECK_FILE.exists():
        return None
    with CROSS_CHECK_FILE.open() as fh:
        return json.load(fh)


def compose_with_cross_check(cross: dict, program: str = "orca",
                             solvent_model: str = "CPCM"):
    """Turn DELTA50's NWChem factors into ORCA factors, via a measured bridge.

    DELTA50 fitted ``sigma_NWChem = m*delta + c`` against experiment.
    :func:`cross_check_orca` measures ``sigma_ORCA = a*sigma_NWChem + b``
    between the two programs on the same molecules.  Composing them gives
    ORCA's own relation to experiment without needing the experimental
    shifts, which the published archive does not include::

        sigma_ORCA = (a*m) * delta + (a*c + b)

    This is worth doing rather than reusing the NWChem numbers directly.
    The bridge is not the identity: ORCA's carbon shielding range comes
    out a couple of per cent wider, which over 200 ppm is several ppm at
    the extremes -- the same size as the fit error being corrected for.

    The scatter around the bridge does not disappear, so it is added in
    quadrature to DELTA50's own residual and reported as the rmsd.
    """
    from ..engines.referencing import ScalingFactors

    out = {}
    for r in load_scaling_factors():
        bridge = cross.get(_element_of(r.nucleus))
        if bridge is None:
            continue
        a = bridge["slope_orca_vs_nwchem"]
        b = bridge["intercept"]
        solv = SOLVENT_ALIASES.get(r.solvent, r.solvent.lower())
        level = f"{program}/{r.functional}/{r.basis_set}"
        if solv:
            level += f"/{solvent_model}({solv})"
        rmsd = float(np.hypot(r.rmsd, bridge.get("residual_rmsd_ppm", 0.0)))
        out[(r.nucleus, level)] = ScalingFactors(
            nucleus=r.nucleus,
            slope=a * r.slope,
            intercept=a * r.intercept + b,
            level=level,
            source=(
                f"DELTA50 fit (Liu et al., Molecules 28, 2449 (2023), "
                f"{r.n_points} shifts, r2 = {r.r_squared:.4f}) composed with a "
                f"measured ORCA/NWChem shielding bridge "
                f"(slope {a:.4f}, n = {bridge['n']}, r = {bridge['r']:.5f}). "
                f"The bridge was measured for {cross.get('solvent', '?')} and is "
                f"assumed solvent independent."
            ),
            rmsd=rmsd,
        )
    return out


def _element_of(nucleus: str) -> str:
    return "".join(ch for ch in nucleus if ch.isalpha())


# ---------------------------------------------------------------------------
# the measured shifts, from the paper's supplementary workbook
# ---------------------------------------------------------------------------

#: The header row of each data table in ``DELTA50_benchmark.xlsx``.  The
#: sheets carry many method columns, but only three are needed: the
#: compound, the atom number, and the measured shift.
_EXPT_HEADERS = ("compound", "expt")


def experimental_shifts(nucleus: str = "13C", sheet: str | None = None) -> dict:
    """Measured shifts for the DELTA50 molecules, from the paper's SI.

    The Zenodo archive ships the *fitted* scaling factors but not the
    experimental values behind them, which are in the supplementary
    workbook instead.  Without these the only way to judge a new fit is
    against its own held-out split; with them a fit can be evaluated on
    the same fifty molecules the literature uses.

    Returns ``{compound_name: {atom_number: shift_ppm}}``.
    """
    import openpyxl

    path = _si_workbook()
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    name = sheet or next(
        (s for s in wb.sheetnames if s.startswith(nucleus) and "Solvent" in s),
        next(s for s in wb.sheetnames if s.startswith(nucleus)),
    )
    ws = wb[name]

    out: dict[str, dict[int, float]] = {}
    current = None
    header_row = None
    col_compound = col_atom = col_expt = None
    for i, row in enumerate(ws.iter_rows(values_only=True)):
        cells = [str(c).strip().lower() if c is not None else "" for c in row[:8]]
        if header_row is None:
            if cells and cells[0] == "compound":
                header_row = i
                col_compound = 0
                col_atom = next((j for j, c in enumerate(cells) if c.endswith("-#")), 1)
                col_expt = next((j for j, c in enumerate(cells) if c.startswith("expt")), 2)
            continue
        compound = row[col_compound]
        if compound:
            current = str(compound).strip()
            out.setdefault(current, {})
        if current is None:
            continue
        shift = row[col_expt]
        if not isinstance(shift, (int, float)):
            continue
        atom = row[col_atom]
        try:
            index = int(atom)
        except (TypeError, ValueError):
            # a few rows carry the shift but no atom label; number them
            # in order within the compound rather than dropping them
            index = max(out[current], default=0) + 1
        out[current][index] = float(shift)
    return {k: v for k, v in out.items() if v}


def _si_workbook() -> Path:
    from .datasets import data_root

    base = data_root() / "delta50"
    for candidate in (base / "si" / "DELTA50_benchmark.xlsx",
                      base / "DELTA50_benchmark.xlsx"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "DELTA50_benchmark.xlsx not found. It is inside the paper's "
        "supplementary archive (molecules-28-02449-s001.zip), not the Zenodo "
        f"dataset; unzip it under {base}."
    )
