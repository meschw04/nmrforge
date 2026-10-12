"""Published linear scaling factors from the CHESHIRE repository.

CHESHIRE collects the slope and intercept that turn a computed isotropic
shielding into a chemical shift, for a few hundred combinations of
geometry and NMR method, together with the RMSD each combination reaches
on its own test set.  That last column is what makes the collection
useful here: it is the field's own answer to "how good is good", so our
fitted factors can be reported against a published number rather than
against nothing.

The factors are only meaningful for the exact protocol they were fitted
at -- geometry included -- so :func:`comparable` deliberately matches on
functional, basis and solvent rather than returning a single "best"
reference to be quoted out of context.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

from .datasets import data_root

__all__ = ["ScalingEntry", "load_entries", "comparable", "source_path"]


def source_path() -> Path:
    return data_root() / "papers" / "cheshire_data.htm"


@dataclass(frozen=True)
class ScalingEntry:
    """One published (slope, intercept) pair and how well it did."""

    table: str
    nucleus: str
    geometry: str
    method: str
    slope: float
    intercept: float
    rmsd: float | None = None
    r2: float | None = None
    source: str = ""

    @property
    def solvent(self) -> str:
        """The solvent the NMR step used, as far as the label reveals it."""
        text = f"{self.table} {self.method}".lower()
        for name in ("chloroform", "dichloromethane", "acetonitrile", "acetone",
                     "benzene", "toluene", "methanol", "water",
                     "tetrahydrofuran", "dimethylsulfoxide"):
            if name in text:
                return name
        if "scrf" in text or "smd" in text or "cpcm" in text:
            return "solution"
        return "gas"

    def shift(self, shielding: float) -> float:
        return (shielding - self.intercept) / self.slope


class _Tables(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tables: list[list[list[str]]] = []
        self._table: list[list[str]] | None = None
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self._table = []
        elif tag == "tr" and self._table is not None:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None:
            self._row.append(re.sub(r"\s+", " ", "".join(self._cell)).strip())
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if any(self._row):
                self._table.append(self._row)
            self._row = None
        elif tag == "table" and self._table is not None:
            self.tables.append(self._table)
            self._table = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


_NUMBER = r"[-+]?\d*\.?\d+"
_SLOPE = re.compile(rf"slope:\s*({_NUMBER})", re.I)
_INTERCEPT = re.compile(rf"intercept:\s*({_NUMBER})", re.I)
_RMSD = re.compile(rf"RMSD:\s*({_NUMBER})", re.I)
_R2 = re.compile(rf"R2:\s*({_NUMBER})", re.I)
_NUCLEUS = re.compile(r"\b(1\s*H|13\s*C|11\s*B|15\s*N|19\s*F|31\s*P)\b")


def _nucleus_at(header: list[str], col: int) -> str | None:
    """Which nucleus a column is headed by, if any."""
    if col < len(header):
        m = _NUCLEUS.search(header[col])
        if m:
            return m.group(1).replace(" ", "")
    return None


def _captions(markup: str) -> list[tuple[str, str]]:
    """Per-table headings, in document order, as (label, source).

    Each table is introduced by a block naming it and crediting a paper;
    the identical labels in the page's contents list are not followed by
    a "Nuclei:" line, which is what separates the two.
    """
    plain = re.sub(r"<[^>]+>", " ", markup)
    plain = re.sub(r"&[a-z]+;|&#\d+;", " ", plain)
    plain = re.sub(r"\s+", " ", plain)
    out = []
    for m in re.finditer(r"Table\s*#?\s*([0-9]+[a-z]?(?:\s*-\s*\w+)?)\s+"
                         r"Nuclei:\s*(.*?)\s*Source:\s*(.*?)\s+Databases:", plain):
        out.append((f"Table {m.group(1).strip()}", m.group(3).strip()))
    return out


def load_entries(path: str | Path | None = None) -> list[ScalingEntry]:
    """Every published (slope, intercept) in the repository page."""
    p = Path(path) if path else source_path()
    markup = p.read_text(encoding="utf-8", errors="replace")

    parser = _Tables()
    parser.feed(markup)
    captions = _captions(markup)

    entries: list[ScalingEntry] = []
    for i, table in enumerate(parser.tables):
        label, source = captions[i] if i < len(captions) else (f"table {i}", "")
        if len(table) < 2:
            continue
        header = table[1]
        body = [r for r in table[2:] if any("slope" in c.lower() for c in r)]
        if not body:
            continue

        # The header names a nucleus over both its scaling factors and its
        # performance, so the columns have to be told apart by what the data
        # cells hold, not by the heading: a factor cell carries "slope", a
        # performance cell carries "RMSD" and no slope.
        width = max(len(r) for r in body)
        factor_cols, perf_cols = [], []
        for col in range(width):
            cells = [r[col] for r in body if col < len(r)]
            if any("slope" in c.lower() for c in cells):
                factor_cols.append(col)
            elif any("rmsd" in c.lower() for c in cells):
                perf_cols.append(col)

        # Pair each factor column with the performance column for the same
        # nucleus, preferring the test set over the probe set.  Where the
        # heading is blank -- the single-nucleus tables leave it so -- the
        # performance belongs to the factor column it follows.
        pairing: dict[int, int] = {}
        for col in factor_cols:
            nucleus = _nucleus_at(header, col)
            candidates = [c for c in perf_cols if c > col and
                          (_nucleus_at(header, c) == nucleus or _nucleus_at(header, c) is None)]
            if not candidates:
                continue
            preferred = [c for c in candidates if c < len(header)
                         and "test" in header[c].lower()]
            pairing[col] = (preferred or candidates)[0]

        for row in body:
            geometry, method = row[0], row[1]
            for col in factor_cols:
                if col >= len(row):
                    continue
                nucleus = _nucleus_at(header, col)
                if nucleus is None:
                    continue
                slope = _SLOPE.search(row[col])
                intercept = _INTERCEPT.search(row[col])
                if not (slope and intercept):
                    continue
                rmsd = r2 = None
                perf = pairing.get(col)
                if perf is not None and perf < len(row):
                    hit = _RMSD.search(row[perf])
                    if hit:
                        rmsd = float(hit.group(1))
                    hit = _R2.search(row[perf])
                    if hit:
                        r2 = float(hit.group(1))
                entries.append(ScalingEntry(
                    table=label, nucleus=nucleus, geometry=geometry,
                    method=method, slope=float(slope.group(1)),
                    intercept=float(intercept.group(1)),
                    rmsd=rmsd, r2=r2, source=source))
    return entries


def comparable(nucleus: str, *, functional: str | None = None,
               basis: str | None = None, solvent: str | None = None,
               entries: list[ScalingEntry] | None = None) -> list[ScalingEntry]:
    """Published entries whose protocol resembles the one described.

    Matching is on substrings of the method label because the page writes
    methods the way a Gaussian input does, and no controlled vocabulary
    connects that to how anyone else names the same calculation.
    """
    rows = entries if entries is not None else load_entries()
    want = nucleus.replace(" ", "")
    out = [e for e in rows if e.nucleus == want]
    if functional:
        f = functional.lower().replace("-", "")
        out = [e for e in out if f in e.method.lower().replace("-", "")]
    if basis:
        b = basis.lower().replace("-", "")
        out = [e for e in out if b in e.method.lower().replace("-", "")]
    if solvent:
        s = solvent.lower()
        out = [e for e in out if e.solvent == s]
    return sorted(out, key=lambda e: (e.rmsd if e.rmsd is not None else 1e9))
