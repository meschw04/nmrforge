"""Validating the 2D machinery, with the shift problem taken out of it.

This is the GISSMO trick applied to two dimensions.  Comparing a
*predicted* HSQC against a measured one confounds two questions -- are
the shifts right, and is the coherence transfer right.  Feeding the
**measured** shifts into the spin system and simulating from those
isolates the second.  If a cross peak then lands somewhere other than
the measured (dH, dC) pair, or a pair that should be there is missing,
the fault is in the pulse sequence or the spin dynamics, with nothing
else to blame.

That matters more here than for 1D, because producing real cross peaks
by coherence transfer -- rather than drawing a dot wherever a bond
exists -- is the thing this package claims to do that the alternatives
do not.  It had not been tested against experiment at all until now.

The reference peak list comes from records that carry *both* 13C and 1H
assignments: for every C-H bond whose two atoms are both assigned, the
pair of shifts is a cross peak that an HSQC must show.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

__all__ = ["HsqcReference", "reference_peaks", "iter_references", "score_hsqc",
           "HsqcScore"]


@dataclass
class HsqcReference:
    """A molecule with the cross peaks its HSQC must show."""

    molecule: object
    peaks: list[tuple[float, float, int, int]]  # (dH, dC, h_index, c_index)
    entry_id: str = ""
    name: str = ""
    solvent: str = ""
    shifts: dict = field(default_factory=dict)

    @property
    def n_peaks(self) -> int:
        return len(self.peaks)


def reference_peaks(molecule, shifts: dict, *, tol_h: float = 1e-3,
                    tol_c: float = 1e-2) -> list[tuple[float, float, int, int]]:
    """Cross peaks implied by assigned 1H and 13C shifts.

    One per *observable* position, not one per C-H bond.  A methyl has
    three protons at the same shift on the same carbon and shows **one**
    cross peak, so emitting three would guarantee two of them are counted
    missing -- which is what made a working HSQC look 64 % correct.  A
    carbon with two *inequivalent* protons does give two cross peaks, and
    those are kept because their proton shifts differ.
    """
    carbon = shifts.get("13C", {})
    proton = shifts.get("1H", {})
    if not carbon or not proton:
        return []
    rd = molecule.rdkit_mol
    if rd is None:
        return []
    out: list[tuple[float, float, int, int]] = []

    def add(d_h: float, d_c: float, h_idx: int, c_idx: int) -> None:
        if any(abs(d_h - a) <= tol_h and abs(d_c - b) <= tol_c
               for a, b, _, _ in out):
            return  # an equivalent proton on the same carbon
        out.append((float(d_h), float(d_c), h_idx, c_idx))

    for idx, d_h in sorted(proton.items()):
        if idx >= molecule.n_atoms:
            continue
        symbol = molecule.symbols[idx]
        if symbol == "H":
            # the signal is indexed by the proton itself
            for nb in rd.GetAtomWithIdx(idx).GetNeighbors():
                if nb.GetSymbol() == "C" and nb.GetIdx() in carbon:
                    add(d_h, carbon[nb.GetIdx()], idx, nb.GetIdx())
        elif symbol == "C" and idx in carbon:
            # nmrshiftdb2 indexes a proton signal by the *heavy atom it is
            # attached to* whenever the hydrogen is implicit in the
            # molfile, and by the hydrogen when it is explicit -- and a
            # single record can do both. Reading only the second
            # convention silently drops every aromatic CH, which is most
            # of the interesting cross peaks.
            attached = [nb.GetIdx() for nb in rd.GetAtomWithIdx(idx).GetNeighbors()
                        if nb.GetSymbol() == "H"]
            add(d_h, carbon[idx], attached[0] if attached else -1, idx)
    return out


def iter_references(
    *, solvent: str = "Chloroform", min_peaks: int = 2, limit: int | None = None,
    max_heavy_atoms: int = 30, path: str | None = None,
) -> Iterator[HsqcReference]:
    """Stream molecules whose HSQC cross peaks are known from assignments."""
    from . import nmrshiftdb as db

    source = path or str(db.default_path("nmrshiftdb2withsignals_3d.sd"))
    kept = 0
    for rec in db.iter_records(source, nuclei=["13C"], solvent=solvent):
        shifts = {"13C": rec.shifts("13C"), "1H": rec.shifts("1H")}
        if not shifts["1H"]:
            continue
        mol = rec.molecule
        if sum(1 for s in mol.symbols if s != "H") > max_heavy_atoms:
            continue
        peaks = reference_peaks(mol, shifts)
        if len(peaks) < min_peaks:
            continue
        yield HsqcReference(molecule=mol, peaks=peaks, entry_id=rec.entry_id,
                            name=rec.name, solvent=rec.solvent, shifts=shifts)
        kept += 1
        if limit is not None and kept >= limit:
            return


@dataclass
class HsqcScore:
    """How well a simulated HSQC reproduced the expected cross peaks."""

    entry_id: str
    n_expected: int
    n_simulated: int
    matched: int = 0
    missing: int = 0
    spurious: int = 0
    mae_h_ppm: float | None = None
    mae_c_ppm: float | None = None
    max_h_ppm: float | None = None
    max_c_ppm: float | None = None
    seconds: float = 0.0
    error: str = ""

    @property
    def recall(self) -> float:
        return self.matched / self.n_expected if self.n_expected else float("nan")


def score_hsqc(
    ref: HsqcReference,
    *,
    field_mhz: float = 500.0,
    tol_h: float = 0.15,
    tol_c: float = 2.0,
    rel_threshold: float = 0.02,
    max_spins: int = 9,
    cluster_h: float = 0.04,
    cluster_c: float = 0.30,
) -> HsqcScore:
    """Simulate an HSQC from the measured shifts and score the cross peaks.

    There are two tolerances and they are not the same thing.
    ``cluster_*`` groups the transitions of one multiplet into a single
    cross peak, and must be *narrow* -- a proton multiplet spans a few
    hertz, which is hundredths of a ppm.  ``tol_*`` decides whether a
    cross peak is in the right place, and can be loose.  Using the
    matching tolerance to cluster merges genuinely distinct cross peaks:
    two methoxy carbons 0.8 ppm apart are separate resonances, and
    collapsing them makes a correct spectrum look like it lost a peak.
    """
    import time

    from ..core.nuclei import get_isotope
    from ..core.spin_system import Spin, SpinSystem
    from ..experiments.library import get as get_experiment
    from ..sim.simulator import SimulationConfig, Simulator

    t0 = time.perf_counter()
    score = HsqcScore(ref.entry_id, len(ref.peaks), 0)
    proton, carbon13 = get_isotope("1H"), get_isotope("13C")
    mol = ref.molecule

    # Build the spin systems from the cross-peak list rather than from the
    # bond graph. Attachment cannot be read off the graph reliably here:
    # nmrshiftdb2 indexes a proton signal by its carbon when the hydrogen
    # is implicit in the molfile, so half the protons have no graph
    # neighbour to find. The cross-peak list already says which proton
    # sits on which carbon, which is precisely what is needed.
    by_carbon: dict[int, list[float]] = {}
    carbon_shift: dict[int, float] = {}
    for d_h, d_c, _h_idx, c_idx in ref.peaks:
        by_carbon.setdefault(c_idx, []).append(d_h)
        carbon_shift[c_idx] = d_c

    simulated: list[tuple[float, float]] = []
    try:
        cfg = SimulationConfig(field_mhz=field_mhz, linewidth_hz=2.0,
                               carriers_ppm={"1H": 5.0, "13C": 100.0})
        seq = get_experiment("hsqc")
        rd = mol.rdkit_mol
        for c_idx, attached in by_carbon.items():
            # spectators: protons on directly bonded carbons are three
            # bonds away and split the direct dimension
            neighbours: list[float] = []
            if rd is not None and c_idx < mol.n_atoms:
                for nb in rd.GetAtomWithIdx(int(c_idx)).GetNeighbors():
                    neighbours.extend(by_carbon.get(nb.GetIdx(), []))
            spins = [Spin(carbon13, carbon_shift[c_idx], f"C{c_idx}")]
            spins += [Spin(proton, d, f"H{k}") for k, d in enumerate(attached)]
            n_attached = len(attached)
            spins += [Spin(proton, d, f"S{k}") for k, d in enumerate(neighbours)]
            n = len(spins)
            j = np.zeros((n, n))
            for k in range(1, n_attached + 1):
                j[0, k] = j[k, 0] = 145.0
                for m in range(n_attached + 1, n):
                    j[k, m] = j[m, k] = 7.0
            system = SpinSystem(spins, j, name=ref.entry_id)
            for frag in system.fragment(max_spins=max_spins):
                if not any(sp.isotope.name == "13C" for sp in frag.spins):
                    continue
                pl = Simulator(frag, cfg).run(seq)
                if len(pl) == 0:
                    continue
                pl = pl.merge([2.0, 20.0]).prune(rel_threshold)
                simulated.extend((float(a), float(b)) for a, b in pl.ppm_all())
    except Exception as exc:  # pragma: no cover - reported, not raised
        score.error = f"{type(exc).__name__}: {exc}"[:150]
        score.seconds = time.perf_counter() - t0
        return score

    score.n_simulated = len(simulated)
    errs_h, errs_c = [], []
    used = set()
    for d_h, d_c, _hi, _ci in ref.peaks:
        best, best_d = None, None
        for k, (s_h, s_c) in enumerate(simulated):
            if k in used:
                continue
            dh, dc = abs(s_h - d_h), abs(s_c - d_c)
            if dh <= tol_h and dc <= tol_c:
                d = dh / tol_h + dc / tol_c
                if best_d is None or d < best_d:
                    best, best_d = k, d
        if best is None:
            score.missing += 1
        else:
            used.add(best)
            score.matched += 1
            errs_h.append(abs(simulated[best][0] - d_h))
            errs_c.append(abs(simulated[best][1] - d_c))
    # A cross peak is a multiplet of transitions, so count spurious peaks
    # after grouping them: an unclustered count calls every 3J(HH) line of
    # a correct cross peak spurious.
    score.spurious = sum(
        not any(abs(s_h - d_h) <= tol_h and abs(s_c - d_c) <= tol_c
                for d_h, d_c, _hi, _ci in ref.peaks)
        for s_h, s_c in _cluster(simulated, cluster_h, cluster_c))
    if errs_h:
        score.mae_h_ppm = float(np.mean(errs_h))
        score.mae_c_ppm = float(np.mean(errs_c))
        score.max_h_ppm = float(np.max(errs_h))
        score.max_c_ppm = float(np.max(errs_c))
    score.seconds = time.perf_counter() - t0
    return score


def _cluster(peaks, tol_h: float, tol_c: float):
    """Group transitions into cross peaks by single-linkage proximity."""
    if not peaks:
        return []
    remaining = sorted(peaks, key=lambda p: (round(p[1], 1), p[0]))
    clusters: list[list[tuple[float, float]]] = []
    for peak in remaining:
        for group in clusters:
            if any(abs(peak[0] - q[0]) <= tol_h and abs(peak[1] - q[1]) <= tol_c
                   for q in group):
                group.append(peak)
                break
        else:
            clusters.append([peak])
    return [(float(np.mean([q[0] for q in g])), float(np.mean([q[1] for q in g])))
            for g in clusters]


def _bonded(molecule, a: int, b: int) -> bool:
    rd = molecule.rdkit_mol
    return rd is not None and rd.GetBondBetweenAtoms(int(a), int(b)) is not None


def _bonds_apart(molecule, a: int, b: int) -> int:
    from rdkit import Chem

    rd = molecule.rdkit_mol
    if rd is None:
        return 99
    return int(Chem.GetDistanceMatrix(rd)[a][b])
