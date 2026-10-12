"""Building a per-atom shift dataset out of nmrshiftdb2.

Much looser than the curation used for scaling factors, and
deliberately so.  A two-parameter regression needs clean, rigid,
single-solvent molecules; a neural network needs *coverage*, and it can
learn around noise that a linear fit cannot.  So the filters here only
remove records that are wrong rather than records that are awkward:
implausible shift values, computed spectra, and structures RDKit cannot
read.

Solvent is kept as a feature rather than a filter for the same reason.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

__all__ = ["ShiftRecord", "extract", "write_jsonl", "load_jsonl", "Split",
           "split_by_molecule", "parse_smiles", "exclude_structures",
           "structure_key"]

PLAUSIBLE = {"13C": (-25.0, 250.0), "1H": (-3.0, 16.0)}


def parse_smiles(smiles: str):
    """Parse a stored SMILES back into the atom ordering its shifts assume.

    Two details matter and both bite silently.  RDKit's SMILES parser
    strips explicit hydrogens during sanitisation, which would renumber
    every atom after the first one and leave proton assignments pointing
    at nothing, so ``removeHs`` is off.  And atom indices follow the order
    atoms appear in the string, which is why :func:`extract` re-keys its
    shifts onto the *written* order before storing them rather than
    keeping the order the SD file happened to use.
    """
    from rdkit import Chem

    params = Chem.SmilesParserParams()
    params.removeHs = False
    return Chem.MolFromSmiles(smiles, params)


@dataclass
class ShiftRecord:
    smiles: str
    shifts: dict[str, dict[int, float]]
    entry_id: str = ""
    solvent: str = ""

    def to_json(self) -> str:
        return json.dumps({
            "smiles": self.smiles, "entry_id": self.entry_id,
            "solvent": self.solvent,
            "shifts": {n: {str(k): v for k, v in s.items()}
                       for n, s in self.shifts.items()},
        })

    @staticmethod
    def from_json(line: str) -> ShiftRecord:
        d = json.loads(line)
        return ShiftRecord(
            smiles=d["smiles"], entry_id=d.get("entry_id", ""),
            solvent=d.get("solvent", ""),
            shifts={n: {int(k): float(v) for k, v in s.items()}
                    for n, s in d["shifts"].items()},
        )


def extract(
    *, nuclei: tuple[str, ...] = ("13C", "1H"), path: str | None = None,
    limit: int | None = None, progress_every: int = 20000,
) -> Iterator[ShiftRecord]:
    """Stream (structure, per-atom shifts) records for training.

    Atom indices are expressed against the molecule **with explicit
    hydrogens**, because that is what the featuriser sees, and because
    proton assignments frequently point at a carbon rather than at the
    hydrogen itself.
    """
    from rdkit import Chem

    from ..validate import nmrshiftdb as db
    from ..validate.fitset import _resolve_assignments

    source = path or str(db.default_path("nmrshiftdb2withsignals.sd"))
    kept = seen = misplaced = 0
    for rec in db.iter_records(source, nuclei=list(nuclei)):
        seen += 1
        if progress_every and seen % progress_every == 0:
            print(f"  scanned {seen}, kept {kept}"
                  + (f", {misplaced} misplaced assignments dropped" if misplaced else ""),
                  flush=True)
        mol = rec.molecule
        rd = mol.rdkit_mol
        if rd is None:
            continue
        try:
            rd_h = Chem.AddHs(rd)
            smiles = Chem.MolToSmiles(rd_h)
            if not smiles:
                continue
            # MolToSmiles writes atoms in canonical order, not the order the
            # SD file used, so the indices the assignments refer to have to be
            # moved onto the written order before the SMILES is stored.  This
            # was silently mislabelling a quarter of the set: a 13C shift
            # would end up attached to whichever atom inherited its old index.
            written = list(map(int, rd_h.GetProp("_smilesAtomOutputOrder")
                               .strip("[],").split(",")))
            renumber = {old_i: new_i for new_i, old_i in enumerate(written)}
            written_symbol = [rd_h.GetAtomWithIdx(i).GetSymbol() for i in written]
        except Exception:
            continue

        # Resolve against the hydrogen-bearing molecule, not the record's
        # own. nmrshiftdb2 indexes most proton signals by the heavy atom
        # they hang off, and _resolve_assignments spreads such a signal
        # over that atom's hydrogens -- but only if there are hydrogens to
        # spread onto. Just 12.7% of source records carry explicit ones,
        # so passing the record's molecule silently discarded nearly every
        # proton assignment in the database while carbon came through
        # fine, because AddHs leaves heavy-atom indices where they were.
        mol_h = replace(mol, symbols=[a.GetSymbol() for a in rd_h.GetAtoms()],
                        coords=np.zeros((rd_h.GetNumAtoms(), 3)), rdkit_mol=rd_h)

        shifts: dict[str, dict[int, float]] = {}
        for nucleus in nuclei:
            element = {"13C": "C", "1H": "H"}[nucleus]
            got = _resolve_assignments(mol_h, rec.shifts(nucleus), element)
            lo, hi = PLAUSIBLE[nucleus]
            got = {k: v for k, v in got.items() if lo <= v <= hi}
            got = {renumber[k]: v for k, v in got.items() if k in renumber}
            # cheap self-check: after renumbering every index must still name
            # an atom of the right element.  Silence here is what let the
            # ordering bug run for a whole training set.
            wrong = [k for k in got if written_symbol[k] != element]
            if wrong:
                misplaced += len(wrong)
                got = {k: v for k, v in got.items() if k not in wrong}
            if got:
                shifts[nucleus] = got
        if not shifts:
            continue
        kept += 1
        yield ShiftRecord(smiles=smiles, shifts=shifts,
                          entry_id=rec.entry_id, solvent=rec.solvent)
        if limit is not None and kept >= limit:
            return


def write_jsonl(records: Iterator[ShiftRecord], path: str | Path) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with p.open("w") as fh:
        for r in records:
            fh.write(r.to_json() + "\n")
            n += 1
    return n


def load_jsonl(path: str | Path, limit: int | None = None) -> list[ShiftRecord]:
    out = []
    with Path(path).open() as fh:
        for i, line in enumerate(fh):
            if limit is not None and i >= limit:
                break
            if line.strip():
                out.append(ShiftRecord.from_json(line))
    return out


@dataclass
class Split:
    train: list = field(default_factory=list)
    val: list = field(default_factory=list)
    test: list = field(default_factory=list)


def structure_key(smiles: str, *, ignore_stereo: bool = False) -> str:
    """A key that is the same for two spellings of the same structure.

    The stored SMILES is canonical, so string equality nearly works --
    only 44 of 36,342 structures in nmrshiftdb2 are written more than one
    way.  An InChIKey closes that gap, and its first block alone ignores
    stereochemistry, which is the stricter test: two diastereomers have
    different shifts, but close enough ones that keeping a pair together
    makes for an honester split.
    """
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    try:
        key = Chem.MolToInchiKey(Chem.RemoveHs(mol))
    except Exception:
        return smiles
    if not key:
        return smiles
    return key.split("-")[0] if ignore_stereo else key


def exclude_structures(records, smiles, *, ignore_stereo: bool = False):
    """Drop records whose structure appears in ``smiles``.

    For holding a published benchmark out of training, so that evaluating
    on it afterwards measures generalisation rather than recall.  Matching
    is on structure rather than on the SMILES string, because a benchmark
    writes its molecules its own way.

    Returns the kept records and how many were dropped.
    """
    blocked = {structure_key(x, ignore_stereo=ignore_stereo) for x in smiles if x}
    if not blocked:
        return list(records), 0
    kept, dropped = [], 0
    for r in records:
        if structure_key(r.smiles, ignore_stereo=ignore_stereo) in blocked:
            dropped += 1
        else:
            kept.append(r)
    return kept, dropped


def split_by_molecule(records, *, val: float = 0.1, test: float = 0.1,
                      seed: int = 20260922, ignore_stereo: bool = False) -> Split:
    """Split on the *structure*, so the same molecule never straddles sets.

    nmrshiftdb2 holds several spectra of the same compound. Splitting by
    record would put a molecule in train and test at once, and the
    reported error would be a memorisation score.

    ``ignore_stereo`` additionally keeps stereoisomers together.  There
    are 1,143 such pairs here, and their shifts are close enough that
    splitting them makes the test set slightly easier than it looks.
    """
    import hashlib
    import random

    by_structure: dict[str, list] = {}
    for r in records:
        key = structure_key(r.smiles, ignore_stereo=ignore_stereo)
        by_structure.setdefault(hashlib.sha1(key.encode()).hexdigest(), []).append(r)
    keys = sorted(by_structure)
    random.Random(seed).shuffle(keys)
    n = len(keys)
    n_val, n_test = int(n * val), int(n * test)
    out = Split()
    for i, k in enumerate(keys):
        bucket = out.test if i < n_test else (out.val if i < n_test + n_val else out.train)
        bucket.extend(by_structure[k])
    return out
