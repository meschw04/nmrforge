"""HMBC and COSY against assigned correlations, the way HSQC was done.

Comparing a predicted 2D against a measured one confounds two questions:
are the shifts right, and is the coherence transfer right. Feeding the
*measured* shifts in and simulating from those isolates the second, so a
cross peak in the wrong place has nothing to blame but the pulse
sequence and the spin dynamics.

The couplings come from the molecular graph -- a proton couples to
carbons two and three bonds away, and to protons three bonds away --
and emphatically **not** from the correlation list being tested. Setting
J only where a correlation is expected would reproduce that list
perfectly and prove nothing.

HMBC and COSY are harder to score than HSQC, and honestly so. HSQC has
one cross peak per C-H bond and the reference is complete. A long-range
experiment shows a correlation only when its coupling is large enough to
survive the chosen delay, so an assigned list is a lower bound on what
should appear: recall is meaningful, and a simulated peak with no
assigned partner is not necessarily wrong.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

__all__ = ["CorrelationScore", "score_record", "COUPLING_HZ"]

#: Typical couplings, by how many bonds separate the pair. These are the
#: values a textbook gives; the point of the exercise is the transfer,
#: not the coupling, and using real numbers per pair would need the very
#: assignment being tested.
COUPLING_HZ = {
    ("C", "H", 1): 145.0,
    ("C", "H", 2): 5.0,
    ("C", "H", 3): 7.0,
    ("H", "H", 2): -12.0,
    ("H", "H", 3): 7.0,
}


@dataclass
class CorrelationScore:
    name: str
    experiment: str
    n_reference: int = 0
    matched: int = 0
    missing: int = 0
    n_simulated: int = 0
    unassigned: int = 0
    skipped_labels: int = 0
    seconds: float = 0.0
    error: str = ""
    missed: list[str] = field(default_factory=list)

    @property
    def recall(self) -> float:
        return self.matched / self.n_reference if self.n_reference else 0.0


def _spin_systems(mol, shifts_by_atom, experiment, max_spins):
    """Spin systems built from the graph, with the measured shifts in."""
    from rdkit.Chem import rdmolops

    from ..core.nuclei import get_isotope
    from ..core.spin_system import Spin, SpinSystem

    rd = mol.rdkit_mol
    dist = rdmolops.GetDistanceMatrix(rd)
    proton, carbon13 = get_isotope("1H"), get_isotope("13C")

    protons = [i for i in shifts_by_atom if rd.GetAtomWithIdx(i).GetSymbol() == "H"]
    carbons = [i for i in shifts_by_atom if rd.GetAtomWithIdx(i).GetSymbol() == "C"]

    systems = []
    if experiment == "cosy":
        idx = protons
        spins = [Spin(proton, shifts_by_atom[i], f"H{i}") for i in idx]
        j = np.zeros((len(idx), len(idx)))
        for a, ia in enumerate(idx):
            for b, ib in enumerate(idx):
                if a >= b:
                    continue
                nb = int(dist[ia, ib])
                v = COUPLING_HZ.get(("H", "H", nb), 0.0)
                j[a, b] = j[b, a] = v
        systems.append(SpinSystem(spins, j))
    else:                                   # hmbc: one carbon at a time
        for c in carbons:
            near = [h for h in protons if 1 <= int(dist[c, h]) <= 3]
            if not near:
                continue
            idx = [c] + near
            spins = [Spin(carbon13, shifts_by_atom[c], f"C{c}")]
            spins += [Spin(proton, shifts_by_atom[h], f"H{h}") for h in near]
            j = np.zeros((len(idx), len(idx)))
            for a in range(1, len(idx)):
                nb = int(dist[c, idx[a]])
                j[0, a] = j[a, 0] = COUPLING_HZ.get(("C", "H", nb), 0.0)
                for b in range(a + 1, len(idx)):
                    nbb = int(dist[idx[a], idx[b]])
                    v = COUPLING_HZ.get(("H", "H", nbb), 0.0)
                    j[a, b] = j[b, a] = v
            systems.append(SpinSystem(spins, j))

    # Fragmenting can strand a carbon with no protons left beside it, and
    # a sequence that detects 1H cannot run on that. Such a fragment has
    # no cross peak to contribute, so dropping it loses nothing.
    needed = {"1H"} if experiment == "cosy" else {"1H", "13C"}
    out = []
    for system in systems:
        for frag in system.fragment(max_spins=max_spins):
            if needed <= {sp.isotope.name for sp in frag.spins}:
                out.append(frag)
    return out


def score_record(record, experiment: str, *, field_mhz: float = 500.0,
                 max_spins: int = 12, tol_direct: float = 0.15,
                 tol_indirect: float = 2.0,
                 rel_threshold: float = 0.02) -> CorrelationScore:
    """Simulate one record's HMBC or COSY and score it against assignment."""
    from ..experiments.library import get as get_experiment
    from ..sim.simulator import SimulationConfig, Simulator
    from .nmredata import resolve_labels

    t0 = time.perf_counter()
    reference = record.by_experiment(experiment)
    score = CorrelationScore(record.name, experiment, len(reference))
    resolved, refused = resolve_labels(record)
    score.skipped_labels = len(refused)

    # reference cross peaks in ppm, dropping any whose labels we refused
    peaks = []
    for c in reference:
        if c.label_1 in resolved and c.label_2 in resolved:
            peaks.append((c.shift_2, c.shift_1, f"{c.label_1}/{c.label_2}"))
    score.n_reference = len(peaks)
    if not peaks:
        score.seconds = time.perf_counter() - t0
        return score

    shifts_by_atom: dict[int, float] = {}
    for label, atoms in resolved.items():
        for a in atoms:
            shifts_by_atom[a] = record.assignments[label].shift

    simulated: list[tuple[float, float]] = []
    try:
        mol = record.molecule()
        carriers = ({"1H": 5.0} if experiment == "cosy"
                    else {"1H": 5.0, "13C": 100.0})
        cfg = SimulationConfig(field_mhz=field_mhz, linewidth_hz=2.0,
                               carriers_ppm=carriers)
        seq = get_experiment(experiment)
        for frag in _spin_systems(mol, shifts_by_atom, experiment, max_spins):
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
    used = set()
    for d_direct, d_indirect, label in peaks:
        best, best_d = None, None
        for k, (s_a, s_b) in enumerate(simulated):
            if k in used:
                continue
            da, db = abs(s_a - d_direct), abs(s_b - d_indirect)
            if da <= tol_direct and db <= tol_indirect:
                d = da / tol_direct + db / tol_indirect
                if best_d is None or d < best_d:
                    best, best_d = k, d
        if best is None:
            score.missing += 1
            score.missed.append(label)
        else:
            used.add(best)
            score.matched += 1
    # a long-range experiment legitimately shows peaks an assignment
    # omits, so this is reported and not counted against the simulation
    score.unassigned = len(simulated) - len(used)
    score.seconds = time.perf_counter() - t0
    return score
