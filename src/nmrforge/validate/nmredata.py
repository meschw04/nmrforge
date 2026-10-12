"""Reading NMReDATA, for its assigned 2D correlations.

NMReDATA is an SDF with extra tags, and the tags that matter here are the
2D ones. Each names a correlation type and then lists pairs of assignment
labels -- ``3/H1`` for a carbon-proton correlation, ``H2/H1`` for a
proton-proton one -- while the assignment block gives every label its
measured shift. Between them a cross-peak list in ppm falls straight out,
with no peak picking and no matching heuristics.

That is what makes these files worth having: they are the only
permissively licensed source of *assigned* HMBC and COSY correlations we
have found, and they are what lets those experiments be checked the way
HSQC already was -- inject the measured shifts, simulate, and ask whether
the cross peaks land where the assignment says they must.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["Assignment", "Correlation2D", "NmrEdataRecord", "read_records",
           "fixture_dir", "iter_fixtures", "resolve_labels"]

#: tag -> the experiment that produces it
CORRELATION_TAGS = {
    "NMREDATA_2D_13C_1J_1H": "hsqc",
    "NMREDATA_2D_13C_NJ_1H": "hmbc",
    "NMREDATA_2D_1H_NJ_1H": "cosy",
    "NMREDATA_2D_1H_1H": "cosy",
}


def fixture_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "nmredata"


@dataclass
class Assignment:
    """One resonance: its label, its shift, and the atoms it covers."""

    label: str
    shift: float
    atoms: list[str] = field(default_factory=list)

    @property
    def is_proton(self) -> bool:
        return self.label.upper().startswith("H")


@dataclass
class Correlation2D:
    """One cross peak, as the two resonances it connects."""

    experiment: str
    label_1: str          # the indirect (carbon, or first proton) label
    label_2: str          # the direct (proton) label
    shift_1: float = float("nan")
    shift_2: float = float("nan")


@dataclass
class NmrEdataRecord:
    name: str
    molblock: str = ""
    solvent: str = ""
    assignments: dict[str, Assignment] = field(default_factory=dict)
    correlations: list[Correlation2D] = field(default_factory=list)
    has_known_error: bool = False

    def by_experiment(self, experiment: str) -> list[Correlation2D]:
        return [c for c in self.correlations if c.experiment == experiment]

    @property
    def experiments(self) -> set[str]:
        return {c.experiment for c in self.correlations}

    def molecule(self):
        """The structure, from the molblock."""
        from ..core.molecule import from_molblock

        mol = from_molblock(self.molblock)
        mol.name = self.name
        return mol


def _tags(block: str) -> dict[str, list[str]]:
    """Every ``> <TAG>`` and its lines, with NMReDATA's trailing backslashes
    stripped -- they are line continuations in the format, not data."""
    out: dict[str, list[str]] = {}
    tag = None
    for line in block.splitlines():
        m = re.match(r">\s*<([^>]+)>", line)
        if m:
            tag = m.group(1).strip()
            out[tag] = []
            continue
        if tag is None:
            continue
        if not line.strip():
            tag = None
            continue
        out[tag].append(line.rstrip().rstrip("\\").strip())
    return out


def _parse_assignments(lines: list[str]) -> dict[str, Assignment]:
    out: dict[str, Assignment] = {}
    for line in lines:
        parts = [p.strip() for p in line.split(",") if p.strip()]
        if len(parts) < 2:
            continue
        try:
            shift = float(parts[1])
        except ValueError:
            continue
        out[parts[0]] = Assignment(parts[0], shift, parts[2:])
    return out


def _parse_correlations(tag: str, lines: list[str],
                        assignments: dict[str, Assignment]) -> list[Correlation2D]:
    experiment = CORRELATION_TAGS[tag]
    for line in lines:
        # the block may name its own type, which wins over the tag
        m = re.match(r"CorrType\s*=\s*(\w+)", line, re.I)
        if m:
            experiment = m.group(1).lower()
    out = []
    for line in lines:
        if "=" in line or "/" not in line:
            continue          # Larmor=, CorrType=, Spectrum_Location=
        a, _, b = line.partition("/")
        a, b = a.strip(), b.strip()
        if not a or not b:
            continue
        out.append(Correlation2D(
            experiment=experiment, label_1=a, label_2=b,
            shift_1=assignments[a].shift if a in assignments else float("nan"),
            shift_2=assignments[b].shift if b in assignments else float("nan"),
        ))
    return out


def read_records(path: str | Path) -> list[NmrEdataRecord]:
    """Every record in one NMReDATA SDF."""
    p = Path(path)
    text = p.read_text(errors="replace")
    records = []
    for block in text.split("$$$$"):
        if not block.strip():
            continue
        tags = _tags(block)
        if "NMREDATA_ASSIGNMENT" not in tags:
            continue
        molblock = block.split("M  END")[0] + "M  END\n"
        assignments = _parse_assignments(tags["NMREDATA_ASSIGNMENT"])
        correlations: list[Correlation2D] = []
        for tag, lines in tags.items():
            if tag in CORRELATION_TAGS:
                correlations += _parse_correlations(tag, lines, assignments)
        records.append(NmrEdataRecord(
            name=p.stem, molblock=molblock,
            solvent=(tags.get("NMREDATA_SOLVENT") or [""])[0],
            assignments=assignments, correlations=correlations,
            has_known_error="haserror" in p.stem.lower().replace("_", ""),
        ))
    return records


def iter_fixtures(experiment: str | None = None):
    """Vendored fixtures, optionally only those carrying one experiment."""
    for path in sorted(fixture_dir().glob("*.sdf")):
        for rec in read_records(path):
            if experiment is None or rec.by_experiment(experiment):
                yield rec


#: what a shift has to fall inside for a label to be believed
_PLAUSIBLE = {"C": (-20.0, 240.0), "H": (-4.0, 16.0)}

#: A label names a nucleus and the atom it sits on. Beyond the bare forms
#: the fixtures use "Me7" for a methyl, and "H1ax"/"H1eq"/"H2a"/"H2b" for
#: diastereotopic partners -- which atom they sit on is unambiguous even
#: though which of the two protons is not, and for a cross peak in shift
#: space that is enough.
_LABEL = re.compile(r"(H|Me)?(\d+)(?:ax|eq|[ab])?('*)$", re.I)


def resolve_labels(record: NmrEdataRecord) -> tuple[dict[str, list[int]], dict[str, str]]:
    """Map each assignment label onto atom indices, or refuse.

    The convention in these files is that a bare number is the atom's
    position in the molfile and ``H<n>`` means the hydrogens on atom
    *n*; primes mark symmetry replicates of the same label. Verified
    against the fixtures, that holds for 223 of 234 labels.

    It does not hold universally, and the exceptions are worth refusing
    rather than guessing at: one fixture carries 19F assignments under
    the same numbering, so label "6" has a shift of -63.3 ppm and names
    a carbon. Anything whose shift is implausible for the element it
    would land on, or that names an atom bearing no hydrogen when it
    claims to be a proton, is returned as unresolved with a reason.
    """
    mol = record.molecule()
    rd = mol.rdkit_mol
    resolved: dict[str, list[int]] = {}
    refused: dict[str, str] = {}
    on_atom: dict[int, list[str]] = {}
    if rd is None:
        return resolved, {lab: "no bond graph" for lab in record.assignments}

    for label, assignment in record.assignments.items():
        m = _LABEL.match(label)
        if not m:
            refused[label] = "label is not <n> or H<n>"
            continue
        prefix = (m.group(1) or "").lower()
        is_proton, n = prefix in ("h", "me"), int(m.group(2))
        if not 1 <= n <= rd.GetNumAtoms():
            refused[label] = f"atom {n} is outside the molecule"
            continue
        atom = rd.GetAtomWithIdx(n - 1)
        element = "H" if is_proton else atom.GetSymbol()
        lo, hi = _PLAUSIBLE.get(element, (-1e9, 1e9))
        if not lo <= assignment.shift <= hi:
            refused[label] = (f"shift {assignment.shift:.2f} is not a "
                              f"{element} shift; probably another nucleus")
            continue
        if is_proton:
            hydrogens = [nb.GetIdx() for nb in atom.GetNeighbors()
                         if nb.GetSymbol() == "H"]
            if not hydrogens:
                if atom.GetTotalNumHs() == 0:
                    refused[label] = f"atom {n} bears no hydrogen"
                    continue
                refused[label] = f"hydrogens on atom {n} are implicit"
                continue
            resolved[label] = hydrogens
            on_atom.setdefault(n - 1, []).append(label)
        else:
            resolved[label] = [n - 1]

    # Diastereotopic partners -- H8a and H8b, H1ax and H1eq -- name the two
    # protons of one CH2 and have *different* measured shifts. Giving both
    # every hydrogen on the carbon hands them the same shift, which puts
    # their cross peak on the diagonal and loses it. Which physical proton
    # is which is arbitrary and unknowable from the file, but keeping them
    # distinct is not: split the carbon's hydrogens between the labels.
    for labels in on_atom.values():
        hydrogens = resolved[labels[0]]
        if len(labels) < 2 or len(labels) > len(hydrogens):
            continue
        shifts = {lab: record.assignments[lab].shift for lab in labels}
        if len(set(round(v, 4) for v in shifts.values())) < 2:
            continue                      # same shift anyway; nothing to split
        for lab, h in zip(sorted(labels), hydrogens, strict=False):
            resolved[lab] = [h]
    return resolved, refused
