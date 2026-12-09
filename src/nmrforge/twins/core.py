"""The sortable key, the distance, and the windowed search."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["Spectrum", "spectral_radius", "transport_distance",
           "candidate_pairs", "find_twins", "TwinPair"]


@dataclass(frozen=True)
class Spectrum:
    """One molecule's shift multiset, with what it takes to group it."""

    identifier: str
    shifts: tuple[float, ...]
    formula: str = ""
    smiles: str = ""
    extra: dict = field(default_factory=dict, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "shifts", tuple(sorted(self.shifts)))

    @property
    def n(self) -> int:
        return len(self.shifts)

    @property
    def radius(self) -> float:
        return spectral_radius(self.shifts)


def spectral_radius(shifts) -> float:
    """The sortable scalar: the root sum of squares of the shifts.

    The analogue of R = sqrt(A^2 + B^2 + C^2). Its value is that it is
    1-Lipschitz against the L2 distance between two shift vectors of the
    same length, so two spectra that are close cannot have distant radii
    and a sorted window provably contains every near neighbour. It is
    *not* composition-invariant on its own, which is why the funnel
    groups by molecular formula first -- exactly as the rotational work
    takes the formula from a co-run mass spectrum.
    """
    a = np.asarray(shifts, dtype=float)
    return float(np.sqrt(np.sum(a * a)))


def transport_distance(a, b, *, metric: str = "max") -> float:
    """Optimal-transport distance between two shift multisets, in ppm.

    For equal-length sorted multisets on the line the optimal coupling is
    the sorted pairing, so both metrics fall out of one subtraction.

    ``metric="max"`` is the **worst** peak displacement under that
    coupling, and it is the default because it is what
    indistinguishability means: if any peak is clearly displaced, the two
    spectra can be told apart, however well the rest agree. ``"mean"`` is
    the Wasserstein-1 distance, which is the better *ranking* -- it says
    how alike two spectra are overall -- but a poor threshold, since a
    pair with one peak 5 ppm out and nine peaks coincident has a small
    mean and is trivially separable.

    Mixing the two is a real trap. Selecting pairs on the mean and then
    asking whether an experiment separates them on the worst peak makes
    1D 13C appear to separate 95% of the pairs it just called twins.

    Returns infinity for different lengths, which is deliberate: two
    molecules with different numbers of carbons are not twins at any
    resolution.
    """
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.size != y.size:
        return float("inf")
    if x.size == 0:
        return 0.0
    gaps = np.abs(np.sort(x) - np.sort(y))
    return float(gaps.max() if metric == "max" else gaps.mean())


def candidate_pairs(spectra, *, threshold: float):
    """Pairs whose radii are close enough that they might be twins.

    Sorting on the radius and sweeping a window makes the search
    O(n log n) in the corpus rather than O(n^2), and it discards nothing:
    a Wasserstein-1 distance of ``d`` over ``n`` peaks moves the radius
    by at most ``d * sqrt(n)``, so the window is a bound rather than a
    heuristic.
    """
    by_group: dict[tuple[str, int], list[Spectrum]] = {}
    for s in spectra:
        by_group.setdefault((s.formula, s.n), []).append(s)

    for (_formula, n), group in by_group.items():
        if len(group) < 2:
            continue
        group.sort(key=lambda s: s.radius)
        span = threshold * np.sqrt(n) * n      # generous; see docstring
        radii = [s.radius for s in group]
        for i, s in enumerate(group):
            for k in range(i + 1, len(group)):
                if radii[k] - radii[i] > span:
                    break
                yield s, group[k]


@dataclass
class TwinPair:
    a: Spectrum
    b: Spectrum
    distance: float
    max_shift_gap: float

    def __str__(self) -> str:
        return (f"{self.a.identifier} ~ {self.b.identifier}  "
                f"W1 {self.distance:.3f} ppm, worst peak {self.max_shift_gap:.3f}")


def find_twins(spectra, *, threshold: float, require_distinct=None,
               metric: str = "max"):
    """Every pair closer than ``threshold`` ppm by ``metric``.

    The default, ``"max"``, is the worst-matched peak of the sorted
    pairing, which in one dimension is the exact bottleneck matching of
    the paper's Eq. (1); ``"mean"`` gives the Wasserstein-1 mean.

    ``threshold`` should be a resolution -- a linewidth, or the error of
    the forward map being used -- not a number chosen for a pleasing
    answer: the claim a pair makes is that at that resolution the two
    cannot be told apart. ``metric`` defaults to the worst peak for the
    same reason.

    ``require_distinct`` is called with the two spectra and must return
    True for the pair to count. Use it to exclude pairs that are the same
    compound under different identifiers, which would otherwise dominate
    any corpus assembled from a public database.
    """
    out = []
    for a, b in candidate_pairs(spectra, threshold=threshold):
        d = transport_distance(a.shifts, b.shifts, metric=metric)
        if d > threshold:
            continue
        if require_distinct is not None and not require_distinct(a, b):
            continue
        gap = float(np.max(np.abs(np.asarray(a.shifts) - np.asarray(b.shifts))))
        out.append(TwinPair(a, b, d, gap))
    out.sort(key=lambda t: t.distance)
    return out
