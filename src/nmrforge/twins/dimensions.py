"""Which experiment breaks a twin, and at what resolution.

A pair of molecules that a 1D 13C spectrum cannot separate may still be
separable by a 2D one, because a 2D experiment reports *correlations*
rather than more peaks: which proton sits on which carbon, which protons
are three bonds apart, which carbons a proton can see. Two molecules can
carry the same shift multiset and disagree completely about how those
shifts are connected.

This walks a twin pair up the ladder
{1H} -> {+HSQC} -> {+COSY} -> {+HMBC} and reports where it breaks.

**The tolerance is a prediction error, not a linewidth.** A twin here is
a pair we could not tell apart *given the accuracy we actually have*, so
the thresholds default to this package's own measured errors -- 1.34 ppm
for 13C and 0.13 ppm for 1H on DELTA50 -- rather than to what a
spectrometer could resolve. That is the question worth answering: not
which molecules are genuinely isospectral, but which ones today's
forward map cannot separate.

Cross-peak lists are taken from the molecular graph rather than by
running the simulator on all 130,000 molecules. That shortcut is only
defensible because the simulator was checked against assigned
experimental correlations first: COSY 28/28 and HMBC 86/89 within the
coupling model, HSQC 1854/1854, and 46 of 59 graph-listed HMBC peaks
appear in fully assigned records (examples/validate_2d.py). The graph predicts the peaks; the
simulator was shown to produce them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["LADDER", "TOLERANCE", "COUNT_TOLERANCE", "INTENSITY_EXPERIMENTS", "axes_for",
           "cross_peaks", "peaks_separable", "first_separating", "DimensionResult"]

#: The order an analyst would actually add experiments.
LADDER = ("13C", "1H", "hsqc", "cosy", "hmbc", "15N", "hsqc15n")

#: Per-axis prediction error, in ppm. 13C and 1H are this package's
#: measured numbers on DELTA50 for the shipped graph network. 15N is the
#: leave-one-out error of a nine-compound fit, because no network
#: predicts 15N here and no database supplies enough of it to train one --
#: nmrshiftdb2 has 37 shifts and mixes two reference scales. 15N
#: therefore costs a DFT calculation per molecule, unlike the other two.
TOLERANCE = {"13C": 1.344, "1H": 0.134, "15N": 4.04}

#: Tolerance on a count axis (protons in an integral, protons on a carbon).
#: Counts are integers, so any difference of one or more separates.
COUNT_TOLERANCE = 0.5

#: Intensity-aware 1D experiments: the 1D spectrum plus what it measures
#: besides position.
INTENSITY_EXPERIMENTS = ("1h_int", "13c_dept")


@dataclass
class DimensionResult:
    experiment: str
    separated: bool
    reason: str = ""
    n_a: int = 0
    n_b: int = 0
    distance: float = 0.0


def _classes(mol):
    from ..core.conformers import fast_exchange_groups

    rep: dict[int, int] = {}
    for group in fast_exchange_groups(mol):
        for atom in group:
            rep[atom] = group[0]
    return rep


def cross_peaks(mol, shifts: dict[int, float], experiment: str, *,
                cluster_ppm: float | None = None, exchangeable: bool = False):
    """The correlations an experiment should show, from the graph.

    ``shifts`` is per atom. Returns a list of tuples: one value for a 1D
    experiment, (direct, indirect) for a 2D one, collapsed onto
    equivalence classes so a methyl counts once. A symmetric experiment
    (COSY, INADEQUATE) gives each peak in shift order, so that the result
    does not depend on how the atoms are numbered.

    Protons on O, N and S are left out unless ``exchangeable`` is set,
    except in the 1H-15N HSQC, which observes them directly. Their shifts
    depend on solvent, concentration and temperature, they are often
    broadened or missing, and the shift models are not trained to predict
    them, so no prediction error stated for carbon-bound protons applies.
    """
    from rdkit.Chem import rdmolops

    if cluster_ppm is None:
        cluster_ppm = TOLERANCE["1H"]
    rep = _classes(mol)
    dist = rdmolops.GetDistanceMatrix(mol)
    sym = {i: mol.GetAtomWithIdx(i).GetSymbol() for i in range(mol.GetNumAtoms())}
    if not exchangeable and experiment != "hsqc15n":
        shifts = {i: v for i, v in shifts.items()
                  if not (sym.get(i) == "H" and
                          any(nb.GetSymbol() in ("O", "N", "S")
                              for nb in mol.GetAtomWithIdx(i).GetNeighbors()))}

    def collapse(pairs):
        seen: dict[tuple, list[tuple]] = {}
        for key, value in pairs:
            seen.setdefault(key, []).append(value)
        return sorted(tuple(np.mean(np.array(v), axis=0).tolist())
                      if isinstance(v[0], tuple) else (float(np.mean(v)),)
                      for v in seen.values())

    if experiment == "1h_int":
        # 1H with integrals: (shift, protons). Signals closer than the
        # prediction error cannot be resolved, so their integrals merge
        # (3H + 3H at nearly the same shift reads as 6H); group them first.
        groups: dict[int, list[float]] = {}
        for i in shifts:
            if sym.get(i) == "H":
                groups.setdefault(rep.get(i, i), []).append(shifts[i])
        signals = sorted((float(np.mean(v)), len(v)) for v in groups.values())
        merged: list[list[float]] = []
        for shift, n in signals:
            if merged and shift - merged[-1][2] <= cluster_ppm:
                merged[-1][0] += shift * n
                merged[-1][1] += n
                merged[-1][2] = shift
            else:
                merged.append([shift * n, n, shift])
        return [(total / n, float(n)) for total, n, _last in merged]

    if experiment == "13c_dept":
        # 13C with DEPT multiplicity: (shift, attached protons)
        out: dict[int, tuple[list[float], float]] = {}
        for i in shifts:
            if sym.get(i) == "C":
                n_h = sum(1 for nb in mol.GetAtomWithIdx(i).GetNeighbors()
                          if nb.GetSymbol() == "H")
                out.setdefault(rep.get(i, i), ([], float(n_h)))[0].append(shifts[i])
        return sorted((float(np.mean(v)), n_h) for v, n_h in out.values())

    if experiment in ("13C", "1H", "15N"):
        want = {"13C": "C", "1H": "H", "15N": "N"}[experiment]
        return collapse([(rep.get(i, i), shifts[i]) for i in shifts
                         if sym.get(i) == want])

    if experiment == "inadequate":
        # directly bonded 13C-13C pairs, unordered
        cc = []
        for i in shifts:
            for k in shifts:
                if (sym.get(i) == "C" and sym.get(k) == "C" and int(dist[i, k]) == 1
                        and rep.get(i, i) <= rep.get(k, k)):
                    lo, hi = sorted((shifts[i], shifts[k]))
                    cc.append(((rep.get(i, i), rep.get(k, k)), (lo, hi)))
        return collapse(cc)

    pairs = []
    for i in shifts:
        if sym.get(i) != "H":
            continue
        for k in shifts:
            n = int(dist[i, k])
            if experiment == "hsqc" and sym.get(k) == "C" and n == 1:
                pairs.append(((rep.get(i, i), rep.get(k, k)), (shifts[i], shifts[k])))
            elif experiment == "h2bc" and sym.get(k) == "C" and n == 2:
                pairs.append(((rep.get(i, i), rep.get(k, k)), (shifts[i], shifts[k])))
            elif experiment == "hmbc_lr" and sym.get(k) == "C" and 2 <= n <= 4:
                pairs.append(((rep.get(i, i), rep.get(k, k)), (shifts[i], shifts[k])))
            elif experiment == "hmbc" and sym.get(k) == "C" and 2 <= n <= 3:
                pairs.append(((rep.get(i, i), rep.get(k, k)), (shifts[i], shifts[k])))
            elif experiment == "hsqc15n" and sym.get(k) == "N" and n == 1:
                pairs.append(((rep.get(i, i), rep.get(k, k)), (shifts[i], shifts[k])))
            elif (experiment == "cosy" and sym.get(k) == "H"
                  and 2 <= n <= 3 and rep.get(i, i) < rep.get(k, k)):
                # symmetric about the diagonal: store each peak in shift order
                pairs.append(((rep.get(i, i), rep.get(k, k)), tuple(sorted((shifts[i], shifts[k])))))
    return collapse(pairs)


def peaks_separable(a, b, tolerances) -> tuple[bool, float]:
    """Whether two peak lists differ by more than the prediction error.

    A different number of cross peaks separates the pair outright -- an
    experiment counts its correlations, and that count is structural.
    Otherwise the peaks are matched optimally and the pair is separable
    when the best possible matching still leaves a peak further than the
    tolerance allows.

    "Best" means the bottleneck matching of the paper's Eq. (1): the one
    whose worst-matched peak is closest. An earlier version took the
    minimum-*sum* matching (``linear_sum_assignment``) and reported its
    worst peak. That is never smaller than the bottleneck value, often
    larger, and because min-sum matchings are frequently tied it jumped
    with float32 rounding noise in the predicted shifts (GPU against CPU
    flipped 5 of 497 1H verdicts and 10 DEPT ones).
    """
    if len(a) != len(b):
        return True, float("inf")
    if not a:
        return False, 0.0

    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.ndim != 2 or x.shape != y.shape:
        raise ValueError(f"peak lists must have one shape, got {x.shape} and {y.shape}")
    if np.isnan(x).any() or np.isnan(y).any():
        raise ValueError("NaN in peak positions")
    tol = np.asarray(tolerances, dtype=float).ravel()
    if tol.size < x.shape[1]:
        # a short tuple would broadcast one tolerance over every axis
        raise ValueError(f"{tol.size} tolerances for {x.shape[1]}-dimensional peaks")
    tol = tol[:x.shape[1]]
    # cost in units of the tolerance, so axes with different scales are
    # weighted by how well each is actually predicted
    cost = np.linalg.norm(
        (x[:, None, :] - y[None, :, :]) / tol, ord=np.inf, axis=-1)
    worst = _bottleneck(cost)
    return worst > 1.0, worst


def _bottleneck(cost: np.ndarray) -> float:
    """Smallest t such that a perfect matching uses only costs <= t."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching

    if cost.ndim != 2 or cost.shape[0] != cost.shape[1]:
        raise ValueError(f"square cost matrix required, got {cost.shape}")
    if np.isnan(cost).any():
        raise ValueError("NaN in cost matrix")
    n = cost.shape[0]
    values = np.unique(cost)
    lo, hi = 0, len(values) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        match = maximum_bipartite_matching(csr_matrix(cost <= values[mid]), perm_type="column")
        if int((match >= 0).sum()) == n:
            hi = mid
        else:
            lo = mid + 1
    return float(values[lo])


def axes_for(tolerance=None) -> dict[str, tuple[float, ...]]:
    """Per-axis tolerances for every experiment."""
    tol = dict(TOLERANCE if tolerance is None else tolerance)
    return {"13C": (tol["13C"],), "1H": (tol["1H"],), "15N": (tol["15N"],),
            "hsqc": (tol["1H"], tol["13C"]), "hmbc": (tol["1H"], tol["13C"]),
            "cosy": (tol["1H"], tol["1H"]), "hsqc15n": (tol["1H"], tol["15N"]),
            "h2bc": (tol["1H"], tol["13C"]), "hmbc_lr": (tol["1H"], tol["13C"]),
            "inadequate": (tol["13C"], tol["13C"]),
            "1h_int": (tol["1H"], COUNT_TOLERANCE),
            "13c_dept": (tol["13C"], COUNT_TOLERANCE)}


def first_separating(mol_a, shifts_a, mol_b, shifts_b, *, ladder=LADDER,
                     tolerance=None):
    """Walk the ladder and report the first experiment that separates."""
    axes = axes_for(tolerance)
    out = []
    for experiment in ladder:
        pa = cross_peaks(mol_a, shifts_a, experiment)
        pb = cross_peaks(mol_b, shifts_b, experiment)
        sep, d = peaks_separable(pa, pb, axes[experiment])
        reason = ""
        if sep:
            reason = ("different number of correlations"
                      if len(pa) != len(pb) else
                      f"worst peak differs by {d:.2f} tolerances")
        out.append(DimensionResult(experiment, sep, reason, len(pa), len(pb), d))
        if sep:
            break
    return out
