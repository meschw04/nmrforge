"""Delta learning: let DFT do the physics, let the network fix the rest.

A scaled DFT shielding already carries what a graph cannot easily learn --
ring strain, heavy-atom neighbours, anything whose effect on the shift is
electronic rather than topological.  Its errors, though, are systematic:
a fixed functional and basis, an approximate solvent model and a single
optimised geometry standing in for a conformer ensemble.  Those are
smooth functions of structure, which is exactly what a network is good
at.  So the network predicts the *residual* against the scaled shielding
rather than the shift itself, and inherits the physics for free.

Joining the two halves is the awkward part and is done on the measured
shift rather than on an atom index.  The DFT campaign and the graph
dataset number their atoms by different conventions -- a naive join on
(entry, atom) puts 52% of the pairs on the wrong atom -- whereas a
measured shift means the same thing in both.  Where symmetry makes
several atoms share a shift the choice between them is arbitrary and
harmless: equivalent atoms have equal shieldings too.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["DeltaRecord", "load_pairs", "join_to_graphs", "JoinReport"]


@dataclass
class JoinReport:
    """What the join managed, so a poor yield cannot pass unnoticed."""

    pairs: int = 0
    joined: int = 0
    no_record: int = 0
    no_matching_shift: int = 0
    ambiguous: int = 0
    molecules: int = 0

    def __str__(self) -> str:
        pct = 100.0 * self.joined / self.pairs if self.pairs else 0.0
        return (f"joined {self.joined}/{self.pairs} pairs ({pct:.1f}%) over "
                f"{self.molecules} molecules; dropped {self.no_record} with no "
                f"graph record and {self.no_matching_shift} with no matching "
                f"shift; {self.ambiguous} resolved by symmetry")


@dataclass
class DeltaRecord:
    """One molecule with both a measured shift and a computed shielding."""

    smiles: str
    entry_id: str
    #: atom index (in the stored SMILES order) -> measured shift
    shifts: dict[int, float] = field(default_factory=dict)
    #: atom index -> isotropic shielding from the DFT campaign
    shieldings: dict[int, float] = field(default_factory=dict)


def load_pairs(path: str | Path) -> tuple[list[dict], str]:
    """Read a campaign's (sigma, delta) pairs and the level they came from."""
    data = json.loads(Path(path).read_text())
    return data["pairs"], data.get("level", "")


def join_to_graphs(pairs, records, *, tolerance: float = 1e-6):
    """Attach computed shieldings to the graph records they belong to.

    ``records`` is the graph dataset keyed by entry id.  Returns the
    joined records and a :class:`JoinReport`.
    """
    by_entry: dict[str, list[dict]] = {}
    for p in pairs:
        by_entry.setdefault(p["entry"], []).append(p)

    report = JoinReport(pairs=len(pairs))
    out: list[DeltaRecord] = []
    for entry, rows in by_entry.items():
        record = records.get(entry)
        if record is None:
            report.no_record += len(rows)
            continue
        shifts: dict[int, float] = {}
        shieldings: dict[int, float] = {}
        for p in rows:
            measured = record.shifts.get(p["nucleus"], {})
            hits = [i for i, v in measured.items()
                    if abs(v - p["delta"]) <= tolerance and i not in shieldings]
            if not hits:
                # either the graph dataset filtered this shift out, or every
                # atom carrying it has already been claimed by another pair
                report.no_matching_shift += 1
                continue
            if len(hits) > 1:
                report.ambiguous += 1
            idx = hits[0]
            shifts[idx] = p["delta"]
            shieldings[idx] = p["sigma"]
            report.joined += 1
        if shieldings:
            out.append(DeltaRecord(smiles=record.smiles, entry_id=entry,
                                   shifts=shifts, shieldings=shieldings))
    report.molecules = len(out)
    return out, report


def residual_targets(record: DeltaRecord, factors: dict[str, dict],
                     element_of: dict[int, str]) -> dict[int, float]:
    """Measured shift minus the scaled shielding, per atom.

    ``factors`` maps a nucleus to its fitted slope and intercept, the same
    linear map the package ships; scaling here rather than inside the
    network keeps the baseline a stated, inspectable quantity.
    """
    nucleus_of = {"C": "13C", "H": "1H"}
    out = {}
    for idx, sigma in record.shieldings.items():
        nucleus = nucleus_of.get(element_of.get(idx, ""))
        f = factors.get(nucleus) if nucleus else None
        if f is None:
            continue
        scaled = (sigma - f["intercept"]) / f["slope"]
        out[idx] = record.shifts[idx] - scaled
    return out


def baseline_shifts(record: DeltaRecord, factors: dict[str, dict],
                    element_of: dict[int, str]) -> dict[int, float]:
    """The scaled DFT shift the network starts from."""
    nucleus_of = {"C": "13C", "H": "1H"}
    out = {}
    for idx, sigma in record.shieldings.items():
        nucleus = nucleus_of.get(element_of.get(idx, ""))
        f = factors.get(nucleus) if nucleus else None
        if f is not None:
            out[idx] = (sigma - f["intercept"]) / f["slope"]
    return out


def summarise_baseline(records, factors, element_lookup) -> dict:
    """How good the scaled DFT is on its own, before any correction.

    The number the delta model has to beat, and worth printing first: a
    correction that does not improve on its own baseline is not learning
    anything useful about the residual.
    """
    errs: dict[str, list[float]] = {}
    for r in records:
        elements = element_lookup(r.smiles)
        base = baseline_shifts(r, factors, elements)
        for idx, value in base.items():
            errs.setdefault(elements[idx], []).append(abs(r.shifts[idx] - value))
    return {k: (float(np.mean(v)), len(v)) for k, v in sorted(errs.items())}
