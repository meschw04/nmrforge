"""Curating a set of molecules to fit scaling factors against.

A scaling factor is a two-parameter regression, so it does not need many
molecules -- CHESHIRE uses 80, DELTA50 uses 50.  What it needs is
molecules whose *experimental* shift is trustworthy and whose computed
shielding will not be dominated by something the regression cannot
absorb.

The filters below are all aimed at that second point.  Each removes a
source of error that is real but is not what a slope and intercept are
for:

conformational flexibility
    A shift measured in solution is an average over conformers, while a
    single-geometry calculation is not.  For a flexible molecule that
    difference can exceed the error being corrected, so rotatable bonds
    are capped.
heavy elements
    Anything past the third row needs a relativistic treatment that this
    pipeline does not apply.
charges and radicals
    Both are computable but both behave differently enough to deserve
    their own fit rather than contaminating the neutral one.
one solvent
    Shifts are solvent dependent by a few tenths of a ppm for 1H.
    Pooling solvents puts a physical effect into the residual.
implausible shifts
    nmrshiftdb2 is a community database and contains some mis-entered
    values; a carbon reported at 400 ppm is an error, not a discovery.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

__all__ = ["FitEntry", "curate", "CurationStats", "PLAUSIBLE_RANGE",
           "PLAUSIBLE_SHIELDING", "implausible_shieldings"]

#: Shift ranges outside which a value is almost certainly a data-entry
#: error rather than an unusual compound.
PLAUSIBLE_RANGE = {"13C": (-25.0, 250.0), "1H": (-3.0, 16.0),
                   "15N": (-400.0, 100.0), "19F": (-300.0, 100.0)}

#: Elements this pipeline treats without a relativistic Hamiltonian.
LIGHT_ELEMENTS = frozenset("H C N O F P S Cl".split())

#: Absolute isotropic shieldings outside these bounds are not unusual
#: chemistry, they are a broken calculation -- a mangled geometry, a wrong
#: charge or spin state, or a molecule missing atoms.  Used as a guard on
#: computed values, never on measured ones.
PLAUSIBLE_SHIELDING = {"C": (-60.0, 260.0), "H": (10.0, 40.0),
                       "N": (-400.0, 400.0), "F": (-100.0, 600.0)}


def implausible_shieldings(molecule, shieldings: dict[int, float]) -> list[tuple]:
    """Atoms whose computed shielding cannot be right.

    Returns ``(index, element, value)`` for each. An empty list means the
    calculation is at least self-consistent with being a real molecule;
    it says nothing about accuracy.
    """
    bad = []
    for atom, value in shieldings.items():
        if atom >= molecule.n_atoms:
            continue
        lo, hi = PLAUSIBLE_SHIELDING.get(molecule.symbols[atom], (-1e4, 1e4))
        if not (lo <= value <= hi):
            bad.append((atom, molecule.symbols[atom], value))
    return bad


@dataclass
class FitEntry:
    """One molecule with measured shifts, ready to compute against."""

    molecule: object
    shifts: dict[str, dict[int, float]]  # nucleus -> atom index -> ppm
    entry_id: str = ""
    name: str = ""
    inchi: str = ""
    solvent: str = ""

    def n_shifts(self, nucleus: str) -> int:
        return len(self.shifts.get(nucleus, {}))


@dataclass
class CurationStats:
    """Why molecules were rejected, so the filters can be judged."""

    seen: int = 0
    kept: int = 0
    rejected: dict[str, int] = field(default_factory=dict)

    def reject(self, reason: str) -> None:
        self.rejected[reason] = self.rejected.get(reason, 0) + 1

    def report(self) -> str:
        lines = [f"{self.seen} records examined, {self.kept} kept"]
        for reason, n in sorted(self.rejected.items(), key=lambda kv: -kv[1]):
            lines.append(f"   {n:6d}  {reason}")
        return "\n".join(lines)


def _resolve_assignments(mol, raw: dict[int, float], element: str) -> dict[int, float]:
    """Map a database assignment onto the atom it actually refers to.

    nmrshiftdb2 indexes a proton signal by the *heavy atom it is attached
    to* whenever the hydrogen is implicit in the molfile, and by the
    hydrogen itself when it is explicit -- and one record can do both.
    Requiring the index to be a hydrogen therefore discards most proton
    assignments in the database: 128,000 available shifts came through as
    360.

    A signal indexed by a carbon is spread over every hydrogen on that
    carbon, which is correct -- those protons are equivalent and share
    one resonance.
    """
    out: dict[int, float] = {}
    rd = mol.rdkit_mol
    for idx, value in raw.items():
        if idx >= mol.n_atoms:
            continue
        symbol = mol.symbols[idx]
        if symbol == element:
            out[idx] = value
        elif element == "H" and rd is not None and symbol in ("C", "N", "O", "S"):
            for nb in rd.GetAtomWithIdx(int(idx)).GetNeighbors():
                if nb.GetSymbol() == "H":
                    out[nb.GetIdx()] = value
    return out


def _add_hydrogens(mol):
    """Return a copy with explicit hydrogens placed from the heavy-atom geometry."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from ..core.molecule import Molecule

    try:
        rd = Chem.AddHs(mol.rdkit_mol, addCoords=True)
        if rd.GetNumAtoms() == mol.rdkit_mol.GetNumAtoms():
            return mol  # already saturated, nothing to do
        if rd.GetNumConformers() == 0:
            return None
        # nudge only the new hydrogens into place, leaving heavy atoms put
        try:
            ff = AllChem.MMFFGetMoleculeForceField(
                rd, AllChem.MMFFGetMoleculeProperties(rd))
            if ff is not None:
                for a in rd.GetAtoms():
                    if a.GetSymbol() != "H":
                        ff.AddFixedPoint(a.GetIdx())
                ff.Minimize(maxIts=500)
        except Exception:
            pass
        conf = rd.GetConformer()
        return Molecule(
            symbols=[a.GetSymbol() for a in rd.GetAtoms()],
            coords=np.array(conf.GetPositions()),
            charge=Chem.GetFormalCharge(rd), rdkit_mol=rd,
            name=mol.name, source=mol.source + "+H",
        )
    except Exception:
        return None


def curate(
    *,
    nuclei: tuple[str, ...] = ("13C", "1H"),
    solvent: str = "Chloroform",
    max_heavy_atoms: int = 18,
    max_rotatable_bonds: int = 4,
    min_shifts: int = 2,
    limit: int | None = None,
    scan_limit: int | None = None,
    path: str | None = None,
    stats: CurationStats | None = None,
    require_3d: bool = True,
) -> Iterator[FitEntry]:
    """Stream molecules suitable for fitting scaling factors.

    Reads the 3D nmrshiftdb2 export by default, because a real geometry
    is a much better starting point for an optimisation than a flattened
    one with every hydrogen at the origin.
    """
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    from . import nmrshiftdb as db

    stats = stats if stats is not None else CurationStats()
    source = path or str(db.default_path("nmrshiftdb2withsignals_3d.sd"))
    seen_inchi: set[str] = set()
    kept = 0

    for rec in db.iter_records(source, nuclei=list(nuclei), solvent=solvent,
                               limit=scan_limit):
        stats.seen += 1
        mol = rec.molecule
        rd = mol.rdkit_mol
        if rd is None:
            stats.reject("no bond graph")
            continue

        elements = set(mol.symbols)
        if not elements <= LIGHT_ELEMENTS:
            stats.reject(f"heavy element ({','.join(sorted(elements - LIGHT_ELEMENTS))})")
            continue
        if Chem.GetFormalCharge(rd) != 0:
            stats.reject("charged")
            continue
        if any(a.GetNumRadicalElectrons() for a in rd.GetAtoms()):
            stats.reject("radical")
            continue

        heavy = sum(1 for s in mol.symbols if s != "H")
        if heavy > max_heavy_atoms:
            stats.reject(f"more than {max_heavy_atoms} heavy atoms")
            continue
        if heavy < 2:
            stats.reject("too small")
            continue

        rot = rdMolDescriptors.CalcNumRotatableBonds(rd)
        if rot > max_rotatable_bonds:
            stats.reject(f"more than {max_rotatable_bonds} rotatable bonds")
            continue

        if require_3d and np.allclose(mol.coords[:, 2], 0.0):
            stats.reject("no 3D coordinates")
            continue

        # Nearly half of nmrshiftdb2's records omit hydrogens, and -- the
        # trap -- some omit only *most* of them. Testing "are there any
        # hydrogens" lets a molecule through with two of its twenty, which
        # then gets computed with broken valences and returns shieldings
        # that are not merely inaccurate but impossible: carbon at -452 ppm
        # against a measured 18.7. So the test is whether the molecule is
        # *saturated*, not whether it has any hydrogens at all.
        grown = _add_hydrogens(mol)
        if grown is None:
            stats.reject("hydrogens could not be added")
            continue
        if grown.n_atoms != mol.n_atoms:
            stats.reject_note = f"added {grown.n_atoms - mol.n_atoms} H"
            mol = grown
            rd = mol.rdkit_mol

        shifts: dict[str, dict[int, float]] = {}
        bad = False
        for nucleus in nuclei:
            element = {"13C": "C", "1H": "H", "15N": "N", "19F": "F"}.get(nucleus)
            got = _resolve_assignments(mol, rec.shifts(nucleus), element)
            lo, hi = PLAUSIBLE_RANGE.get(nucleus, (-1e9, 1e9))
            if any(not (lo <= v <= hi) for v in got.values()):
                bad = True
                break
            if got:
                shifts[nucleus] = got
        if bad:
            stats.reject("implausible shift value")
            continue
        if sum(len(v) for v in shifts.values()) < min_shifts:
            stats.reject("too few assigned shifts")
            continue

        inchi = rec.inchi or Chem.MolToInchi(rd)
        if inchi and inchi in seen_inchi:
            stats.reject("duplicate structure")
            continue
        if inchi:
            seen_inchi.add(inchi)

        stats.kept += 1
        kept += 1
        yield FitEntry(molecule=mol, shifts=shifts, entry_id=rec.entry_id,
                       name=rec.name, inchi=inchi, solvent=rec.solvent)
        if limit is not None and kept >= limit:
            return
