"""Check a list of candidate structures for twins, in one call.

When the candidates for an unknown are generated -- every isomer a
structure-elucidation program proposes, say -- some of them may be twins:
pairs whose predicted spectra agree within the prediction error, so that
no comparison with the measurement can choose between them. This predicts
each candidate's shifts, finds the 13C twins among them, and walks each
twin pair up the experiment ladder to the first experiment that separates
it.

    >>> from nmrforge.twins import check_candidates
    >>> for t in check_candidates(["CCCCO", "CCC(C)O", "CC(C)CO"]):
    ...     print(t)

Twins are judged on predicted spectra at the stated prediction error, as
in the paper's analyses, so the result is a list of pairs to worry about,
not a guarantee. "Separated" means the two predictions differ by more than
the error, which is necessary for a measurement to choose between them but
does not guarantee it will.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .core import Spectrum, find_twins
from .dimensions import TOLERANCE, DimensionResult, cross_peaks, first_separating

__all__ = ["CandidateTwin", "check_candidates"]

#: The routine experiments, in the order an analyst would add them.
ROUTINE = ("13C", "1H", "hsqc", "cosy", "hmbc")


@dataclass
class CandidateTwin:
    """Two candidates whose predicted 13C spectra agree within the error."""

    a: str
    b: str
    worst_13c_ppm: float
    separated_by: str | None
    ladder: list[DimensionResult] = field(default_factory=list, repr=False)

    def __str__(self) -> str:
        how = (f"first separated by {self.separated_by}" if self.separated_by
               else "no routine experiment separates them")
        return f"{self.a} ~ {self.b}  (worst 13C {self.worst_13c_ppm:.2f} ppm; {how})"


def check_candidates(structures, *, level: str = "graph", tolerance: dict | None = None,
                     ladder=ROUTINE) -> list[CandidateTwin]:
    """The twin pairs among ``structures`` and what separates each.

    ``structures`` is anything :func:`nmrforge.load` reads (SMILES, InChI,
    files). ``level`` is the forward map, as for :func:`nmrforge.predict`,
    by default the graph network; ``tolerance`` defaults to the shipped graph network's DELTA50 errors,
    so pass your own if you use another level. Only isomers are compared,
    since a formula from mass spectrometry already tells the others apart.
    """
    from ..api import LEVELS, _make_engine, parameters

    tol = dict(TOLERANCE if tolerance is None else tolerance)
    # load a model once rather than per candidate; levels that optimise a
    # geometry first must build their own pipeline each time
    engine = (_make_engine(level, None)[0]
              if LEVELS.get(level, {}).get("geometry") in (None, "none") else None)
    spectra, mols, shifts = [], {}, {}
    for k, s in enumerate(structures):
        params = parameters(s, level=level, engine=engine)
        mol = params.molecule.rdkit_mol
        if mol is None:
            raise ValueError(f"candidate {s!r} has no bond graph")
        label = s if isinstance(s, str) else f"candidate {k}"
        key = f"{k}"
        mols[key], shifts[key] = mol, dict(params.shifts)
        carbons = [p[0] for p in cross_peaks(mol, shifts[key], "13C")]
        spectra.append(Spectrum(identifier=key, shifts=tuple(carbons),
                                formula=params.molecule.formula, smiles=label))

    out = []
    for pair in find_twins(spectra, threshold=tol["13C"]):
        a, b = pair.a.identifier, pair.b.identifier
        steps = first_separating(mols[a], shifts[a], mols[b], shifts[b],
                                 ladder=ladder, tolerance=tol)
        hit = next((r.experiment for r in steps if r.separated), None)
        out.append(CandidateTwin(pair.a.smiles, pair.b.smiles, pair.max_shift_gap, hit, steps))
    return out
