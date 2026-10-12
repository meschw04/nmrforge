"""Reading nmrshiftdb2, and benchmarking shift prediction against it.

nmrshiftdb2 is the largest open collection of measured NMR spectra with
assignments: roughly 270k structures and 70k spectra, each signal tied to
a specific atom of the molfile.  That per-atom assignment is what makes it
usable as a benchmark -- a predicted shift can be compared with the
measured shift *of the same atom*, with no matching step to get wrong.

Two things about the file need care.

**Not every spectrum is experimental.**  The database also holds computed
spectra, marked by ``NMRProgram`` / ``NMRMethod`` tags.  Scoring a
prediction against someone else's DFT tells you how well you reproduce
their functional, not their molecule, so those are excluded by default.

**The multiplicity letter is free information.**  Each signal carries
S/D/T/Q for a carbon with zero/one/two/three attached protons, which is a
direct check on multiplicity editing -- something a shift comparison
alone cannot test.

    from nmrforge.validate import nmrshiftdb
    for rec in nmrshiftdb.iter_records(limit=100):
        print(rec.name, rec.solvent, rec.shifts("13C"))

Licence
-------
nmrshiftdb2's licence (ODbL-derived) requires that software relying on the
database be released under an OSI-approved licence, which MIT satisfies,
and applies share-alike to derived databases.  A curated subset extracted
here is a derived database: publish it under the same terms, not MIT.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = [
    "Record",
    "Signal",
    "iter_records",
    "default_path",
    "parse_spectrum",
    "MULTIPLICITY",
]

#: nmrshiftdb2's multiplicity letters, as the number of attached protons.
#: S is a quaternary carbon, D a CH, T a CH2, Q a CH3 -- the letters name
#: the multiplet the carbon shows in a proton-coupled spectrum.
MULTIPLICITY = {"S": 0, "D": 1, "T": 2, "Q": 3}

_SPECTRUM_TAG = re.compile(r"^Spectrum (\S+) (\d+)$")


def default_path(name: str = "nmrshiftdb2withsignals.sd") -> Path:
    from .datasets import data_root

    return data_root() / "nmrshiftdb2" / name


@dataclass(frozen=True)
class Signal:
    """One assigned resonance."""

    shift: float  # ppm
    atom_index: int  # into the molfile, 0-based
    intensity: float = 0.0
    multiplicity: str = ""  # S/D/T/Q for 13C

    @property
    def n_attached_protons(self) -> int | None:
        return MULTIPLICITY.get(self.multiplicity)


@dataclass
class Record:
    """One nmrshiftdb2 entry: a structure plus its assigned spectra."""

    molecule: object  # nmrforge Molecule
    spectra: dict[str, list[list[Signal]]] = field(default_factory=dict)
    name: str = ""
    entry_id: str = ""
    inchi: str = ""
    solvent: str = ""
    field_mhz: float | None = None
    temperature_k: float | None = None
    computed: bool = False
    method: str = ""
    raw: dict = field(default_factory=dict)

    def nuclei(self) -> list[str]:
        return sorted(self.spectra)

    def signals(self, nucleus: str) -> list[Signal]:
        """All signals for a nucleus, from the first spectrum recorded."""
        got = self.spectra.get(nucleus)
        return got[0] if got else []

    def shifts(self, nucleus: str) -> dict[int, float]:
        """Atom index -> measured shift, for the first spectrum."""
        return {s.atom_index: s.shift for s in self.signals(nucleus)}

    def attached_protons(self) -> dict[int, int]:
        """Atom index -> attached proton count, from the multiplicity letters."""
        out = {}
        for s in self.signals("13C"):
            n = s.n_attached_protons
            if n is not None:
                out[s.atom_index] = n
        return out

    def __repr__(self) -> str:  # pragma: no cover
        nuc = ",".join(f"{k}x{len(v)}" for k, v in sorted(self.spectra.items()))
        return (f"Record({self.entry_id} {self.name[:30]!r}, {nuc}, "
                f"{self.solvent or '?'}{', computed' if self.computed else ''})")


def parse_spectrum(text: str) -> list[Signal]:
    """Parse one ``Spectrum <nucleus> <n>`` field.

    The format is pipe-separated ``shift;intensity+multiplicity;atom``
    triples, e.g. ``17.6;0.0Q;10|18.3;0.0T;0|``.  The multiplicity letter
    is glued to the end of the intensity with no separator.
    """
    signals = []
    for part in text.replace("\n", "").split("|"):
        part = part.strip()
        if not part:
            continue
        fields = part.split(";")
        if len(fields) < 3:
            continue
        try:
            shift = float(fields[0])
        except ValueError:
            continue
        m = re.match(r"(-?[\d.eE+]*)\s*([A-Za-z]*)", fields[1].strip())
        intensity = 0.0
        mult = ""
        if m:
            try:
                intensity = float(m.group(1))
            except ValueError:
                intensity = 0.0
            mult = m.group(2).upper()
        try:
            atom = int(fields[2])
        except ValueError:
            continue
        signals.append(Signal(shift, atom, intensity, mult))
    return signals


def iter_records(
    path: str | Path | None = None,
    *,
    limit: int | None = None,
    nuclei: list[str] | None = None,
    experimental_only: bool = True,
    solvent: str | None = None,
    require_hydrogens: bool = False,
    skip: int = 0,
) -> Iterator[Record]:
    """Stream records from an nmrshiftdb2 SDF.

    The file is 160 MB and holds a quarter of a million records, so it is
    read as a stream and never held in memory.

    Parameters
    ----------
    nuclei:
        Keep only records carrying a spectrum for at least one of these.
    experimental_only:
        Drop computed spectra.  On by default: scoring against someone
        else's DFT measures agreement with their functional, not accuracy.
    solvent:
        Substring match against the recorded solvent, e.g. ``"CDCl3"``.
        Shifts are solvent dependent, so a mixed-solvent benchmark carries
        an irreducible spread of a few tenths of a ppm for 1H.
    """
    from rdkit import Chem

    from ..core.molecule import Molecule

    p = Path(path) if path else default_path()
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found. Run `nmrforge data` to see where it goes."
        )

    supplier = Chem.ForwardSDMolSupplier(str(p), removeHs=False, sanitize=False)
    seen = 0
    for mol in supplier:
        if mol is None:
            continue
        props = mol.GetPropsAsDict(includePrivate=False, includeComputed=False)
        spectra: dict[str, list[list[Signal]]] = {}
        for key, value in props.items():
            m = _SPECTRUM_TAG.match(str(key))
            if not m:
                continue
            sig = parse_spectrum(str(value))
            if sig:
                spectra.setdefault(m.group(1), []).append(sig)
        if not spectra:
            continue
        if nuclei and not any(n in spectra for n in nuclei):
            continue

        computed = any(
            k in props and str(props[k]).strip()
            for k in ("NMRProgram", "NMRMethod", "NMRBasisSet")
        )
        if experimental_only and computed:
            continue
        solv = str(props.get("Solvent", "")).strip()
        if solvent and solvent.lower() not in solv.lower():
            continue
        if require_hydrogens and not any(a.GetSymbol() == "H" for a in mol.GetAtoms()):
            continue

        if skip:
            skip -= 1
            continue

        try:
            Chem.SanitizeMol(mol)
        except Exception:
            continue
        conf = mol.GetConformer() if mol.GetNumConformers() else None
        coords = (np.array(conf.GetPositions()) if conf is not None
                  else np.zeros((mol.GetNumAtoms(), 3)))
        wrapped = Molecule(
            symbols=[a.GetSymbol() for a in mol.GetAtoms()],
            coords=coords,
            charge=Chem.GetFormalCharge(mol),
            rdkit_mol=mol,
            name=str(props.get("CHEMNAME", props.get("nmrshiftdb2 ID", "")))[:60],
            source="nmrshiftdb2",
        )
        yield Record(
            molecule=wrapped,
            spectra=spectra,
            name=wrapped.name,
            entry_id=str(props.get("nmrshiftdb2 ID", "")),
            inchi=str(props.get("INChI", "")),
            solvent=solv,
            field_mhz=_maybe_float(props.get("Field Strength [MHz]")),
            temperature_k=_maybe_float(props.get("Temperature [K]")),
            computed=computed,
            method=str(props.get("NMRMethod", "")),
            raw=props,
        )
        seen += 1
        if limit is not None and seen >= limit:
            return


def _maybe_float(value) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(str(value).split()[0])
    except (ValueError, IndexError):
        return None
