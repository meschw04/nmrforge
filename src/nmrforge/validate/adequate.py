"""DFT coupling constants for strychnine and cervinomycin A2.

The supporting information of Buevich, Williamson and Martin (J. Nat.
Prod. 2014, 77, 1942, doi:10.1021/np500445s) tabulates calculated JCH
and JCC matrices for two molecules chosen precisely because they are
hard: strychnine is the standard hard test for 2D structure elucidation,
and cervinomycin A2 is a fused polycyclic where the carbon skeleton
cannot be traced from HMBC alone.

These are calculated values, not measured ones, which limits what they
can be used for.  They cannot tell us whether our couplings are right in
an absolute sense.  What they can do is check our Ramsey terms against
another group's independent DFT on molecules far larger than anything in
a unit test -- and, because ADEQUATE and INADEQUATE key on one-bond JCC,
they are the only reference we have for the couplings those experiments
actually depend on.

The paper's own atom numbering is preserved rather than mapped onto our
indices, because that mapping is an assignment problem in its own right
and guessing it silently is how a comparison ends up measuring nothing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .datasets import data_root

__all__ = ["CouplingTable", "load_tables", "source_path"]


def source_path() -> Path:
    return data_root() / "papers" / "np500445s_si_001.pdf"


@dataclass
class CouplingTable:
    """One published coupling matrix, in the paper's own atom labels."""

    molecule: str
    kind: str                       # "JCH" or "JCC"
    rows: list[str] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    values: dict[tuple[str, str], float] = field(default_factory=dict)

    def get(self, row: str, column: str) -> float | None:
        return self.values.get((str(row), str(column)))

    @property
    def one_bond(self) -> dict[tuple[str, str], float]:
        """Entries big enough to be one-bond couplings.

        A 1JCC in a saturated skeleton is 30-60 Hz and a 1JCH 120-180,
        while everything further away is a few Hz at most, so a threshold
        separates them cleanly without needing the connectivity.
        """
        floor = 100.0 if self.kind == "JCH" else 25.0
        return {k: v for k, v in self.values.items() if abs(v) >= floor}

    def __len__(self) -> int:
        return len(self.values)


_HEADER = re.compile(
    r"Table\s+\d+\.\s*DFT\s+calculated\s+J(CH|CC)\s+couplings\s*\(Hz\)\s*for\s+(.+?)\s*$",
    re.I)
_NUMBER = re.compile(r"^-?\d+\.\d+$")


def _parse_block(lines: list[str], molecule: str, kind: str) -> CouplingTable | None:
    """Read one table: a 'Carbons ...' header row then one row per carbon."""
    columns: list[str] = []
    table = CouplingTable(molecule=molecule, kind=kind)
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "Carbons" and len(parts) > 2:
            # the column labels, which for JCH carry an a/b suffix on
            # diastereotopic pairs and so are not all integers
            columns = parts[1:]
            table.columns = columns
            continue
        if not columns:
            continue
        label, rest = parts[0], parts[1:]
        if not re.fullmatch(r"\d+[ab]?", label):
            continue
        # a dash marks the diagonal of a JCC table: a carbon has no
        # coupling to itself, and dropping it is not the same as zero
        cleaned = [p for p in rest if _NUMBER.match(p) or p == "-"]
        if len(cleaned) != len(columns):
            continue
        table.rows.append(label)
        for column, cell in zip(columns, cleaned, strict=True):
            if cell != "-":
                table.values[(label, column)] = float(cell)
    return table if table.values else None


def load_tables(path: str | Path | None = None) -> list[CouplingTable]:
    """Every coupling matrix in the supporting information."""
    import subprocess

    p = Path(path) if path else source_path()
    if not p.exists():
        return []
    text = subprocess.run(["pdftotext", "-layout", str(p), "-"],
                          capture_output=True, text=True, check=True).stdout

    lines = text.splitlines()
    starts = [(i, m) for i, line in enumerate(lines)
              if (m := _HEADER.match(line.strip()))]
    out = []
    for n, (i, m) in enumerate(starts):
        end = starts[n + 1][0] if n + 1 < len(starts) else len(lines)
        table = _parse_block(lines[i + 1:end], m.group(2).strip(),
                             "J" + m.group(1).upper())
        if table is not None:
            out.append(table)
    return out
