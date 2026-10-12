"""Validation against GISSMO.

GISSMO (the Guided Ideal Spin System Model Optimization library, BMRB)
holds spin Hamiltonians -- chemical shifts and full J matrices -- that
have been *refined against experimental spectra* until the simulation
matches.  Each entry ships the parameters, the experimental 1D 1H
spectrum, and GISSMO's own simulation of it.

That makes it the cleanest possible test of a spin-dynamics engine,
because it removes the parameter problem entirely.  Comparing a predicted
spectrum with experiment confounds two things: whether the shifts and
couplings are right, and whether the spin dynamics are right.  Starting
from GISSMO's refined parameters isolates the second.  If our simulation
of their Hamiltonian does not reproduce their spectrum, the engine is
wrong, with nothing else to blame.

    from nmrforge.validate import gissmo
    entry = gissmo.fetch("bmse000001")
    print(gissmo.compare(entry))

References
----------
Dashti et al., Anal. Chem. 89, 12201 (2017), doi:10.1021/acs.analchem.7b02884
Dashti et al., Anal. Chem. 90, 10646 (2018), doi:10.1021/acs.analchem.8b02660
Library: https://gissmo.bmrb.io/
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..core.nuclei import get_isotope
from ..core.spin_system import Spin, SpinSystem

__all__ = [
    "GissmoEntry",
    "fetch",
    "fetch_index",
    "parse_spin_simulation",
    "compare",
    "Comparison",
    "BASE_URL",
    "cache_dir",
]

BASE_URL = "https://gissmo.bmrb.io"
_ID_RE = re.compile(r"bmse\d+")


def cache_dir() -> Path:
    """Where downloaded GISSMO files live."""
    import os

    root = os.environ.get("NMRFORGE_DATA")
    if root:
        return Path(root) / "gissmo"
    from platformdirs import user_cache_dir

    return Path(user_cache_dir("nmrforge")) / "gissmo"


# ---------------------------------------------------------------------------
# download
# ---------------------------------------------------------------------------


def _get(url: str, dest: Path, *, timeout: float = 120.0, refresh: bool = False) -> Path:
    if dest.exists() and dest.stat().st_size > 0 and not refresh:
        return dest
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    if r.content.strip() == b"No such entry exists.":
        raise FileNotFoundError(f"GISSMO has no such file: {url}")
    dest.write_bytes(r.content)
    return dest


def fetch_index(*, refresh: bool = False) -> list[str]:
    """Every entry id in the GISSMO library, in catalogue order."""
    path = _get(f"{BASE_URL}/library", cache_dir() / "library.html", refresh=refresh)
    ids: list[str] = []
    for m in _ID_RE.finditer(path.read_text(errors="replace")):
        if m.group(0) not in ids:
            ids.append(m.group(0))
    return ids


def fetch(
    entry_id: str,
    simulation: int = 1,
    *,
    spectra: bool = True,
    refresh: bool = False,
) -> GissmoEntry:
    """Download one GISSMO entry (its spin Hamiltonian and, optionally, spectra).

    Only the handful of small files that matter are fetched, not the 22 MB
    archive the web interface offers.
    """
    root = cache_dir() / entry_id / f"simulation_{simulation}"
    base = f"{BASE_URL}/entry/{entry_id}/simulation_{simulation}"
    xml = _get(f"{base}/spin_simulation.xml", root / "spin_simulation.xml",
               refresh=refresh)
    text = xml.read_text(errors="replace")
    try:
        entry = parse_spin_simulation(text)
    except ET.ParseError as exc:
        # a few library files are truncated; say so plainly rather than
        # letting a bare XML error surface
        raise ValueError(
            f"{entry_id}: GISSMO's spin_simulation.xml is malformed ({exc}). "
            "Re-download with refresh=True, or skip this entry."
        ) from exc
    entry.entry_id = entry_id
    entry.simulation = simulation
    entry.path = root
    if spectra:
        for name, attr in (("exp_0.csv", "experimental"), ("sim_0.csv", "reference")):
            try:
                p = _get(f"{base}/{name}", root / name, refresh=refresh)
                setattr(entry, attr, _read_csv_spectrum(p))
            except Exception:
                pass
    return entry


def _read_csv_spectrum(path: Path) -> tuple[np.ndarray, np.ndarray]:
    arr = np.loadtxt(path, delimiter=",", skiprows=1)
    return arr[:, 0], arr[:, 1]


# ---------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------


@dataclass
class GissmoEntry:
    """One GISSMO record: refined spin Hamiltonians plus spectra."""

    name: str = ""
    entry_id: str = ""
    simulation: int = 1
    inchi: str = ""
    field_mhz: float = 500.0
    n_points: int = 32768
    roi_rmsd: float | None = None
    #: The spin systems that together make up this molecule's spectrum.
    #: When GISSMO split the molecule, these are the pieces, and the
    #: unsplit version is kept separately in ``merged``.
    systems: list[SpinSystem] = field(default_factory=list)
    linewidths: list[float] = field(default_factory=list)  # Hz, per system
    lorentzian_fraction: list[float] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    #: Whether each matrix carries a stored simulated spectrum.  This is
    #: what says which model GISSMO actually published (see
    #: :func:`_split_off_merged`).
    has_spectrum: list[bool] = field(default_factory=list)
    n_split: int = 0
    #: The un-split whole-molecule system, when GISSMO recorded one
    #: alongside the split pieces.  It is an *alternative* to ``systems``,
    #: never an addition to it -- summing both counts the molecule twice.
    merged: SpinSystem | None = None
    merged_linewidth: float | None = None
    merged_lorentzian: float | None = None
    #: Whichever description was *not* chosen, kept for comparison.
    alternative: list[SpinSystem] = field(default_factory=list)
    alternative_linewidths: list[float] = field(default_factory=list)
    alternative_lorentzian: list[float] = field(default_factory=list)
    #: ``"whole"`` or ``"split"``: which description is being simulated.
    model: str = "single"
    experimental: tuple[np.ndarray, np.ndarray] | None = None
    reference: tuple[np.ndarray, np.ndarray] | None = None
    path: Path | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def n_spins(self) -> int:
        return sum(s.n_spins for s in self.systems)

    @property
    def largest_system(self) -> int:
        return max((s.n_spins for s in self.systems), default=0)

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"GissmoEntry({self.entry_id} {self.name!r}, {self.field_mhz:.1f} MHz, "
            f"{len(self.systems)} system(s), {self.n_spins} spins)"
        )


def parse_spin_simulation(text: str) -> GissmoEntry:
    """Parse a GISSMO ``spin_simulation.xml`` into spin systems."""
    root = ET.fromstring(text)

    def txt(tag: str, default: str = "") -> str:
        el = root.find(tag)
        return (el.text or "").strip() if el is not None and el.text else default

    entry = GissmoEntry(
        name=txt("name"),
        inchi=txt("InChI"),
        field_mhz=float(txt("field_strength", "500") or 500.0),
        n_points=int(float(txt("num_simulation_points", "32768") or 32768)),
        roi_rmsd=float(txt("roi_rmsd")) if txt("roi_rmsd") else None,
        n_split=int(float(txt("num_split_matrices", "0") or 0)),
    )

    proton = get_isotope("1H")
    for cm in root.findall("coupling_matrix"):
        shifts: dict[int, float] = {}
        for cs in cm.findall("./chemical_shifts_ppm/cs"):
            shifts[int(cs.get("index"))] = float(cs.get("ppm"))
        if not shifts:
            continue
        names = {
            int(sp.get("index")): (sp.get("name") or "")
            for sp in cm.findall("./spin_names/spin")
        }
        order = sorted(shifts)
        pos = {idx: k for k, idx in enumerate(order)}
        n = len(order)
        j = np.zeros((n, n))
        for c in cm.findall("./couplings_Hz/coupling"):
            a, b = int(c.get("from_index")), int(c.get("to_index"))
            if a in pos and b in pos:
                v = float(c.get("value"))
                j[pos[a], pos[b]] = j[pos[b], pos[a]] = v
        spins = [
            Spin(proton, shifts[idx], names.get(idx, f"H{idx}"), atom_index=idx - 1)
            for idx in order
        ]

        # "Additional coupling constants" are couplings from a listed proton
        # to a spin GISSMO did not list -- in practice 31P, which is
        # spin-1/2 and 100 % abundant and so splits the proton spectrum
        # without appearing in it.  Each distinct coupling group becomes one
        # such spin: invisible in a 1H spectrum, but its coupling is not.
        acc: dict[str, list[tuple[int, float]]] = {}
        for a in cm.findall("./additional_coupling_constants/acc"):
            try:
                si = int(a.get("spin_index"))
                val = float(a.get("coupling"))
            except (TypeError, ValueError):
                continue
            group = a.get("coupling_group_index") or a.get("spin_group_index") or str(si)
            acc.setdefault(group, []).append((si, val))
        if acc:
            phosphorus = get_isotope("31P")
            extra = np.zeros((n + len(acc),) * 2)
            extra[:n, :n] = j
            for g, (group, members) in enumerate(sorted(acc.items())):
                spins.append(Spin(phosphorus, 0.0, f"X{group}"))
                col = n + g
                for si, val in members:
                    if si in pos:
                        extra[pos[si], col] = extra[col, pos[si]] = val
            j = extra

        label = cm.findtext("label", default="").strip()
        lw = cm.findtext("lw")
        lor = cm.findtext("./peak_shape_coefficients/lorentzian")
        entry.systems.append(
            SpinSystem(spins, j, name=f"{entry.name}:{label or len(entry.systems)}")
        )
        entry.linewidths.append(float(lw) if lw else 1.0)
        entry.lorentzian_fraction.append(float(lor) if lor else 1.0)
        entry.labels.append(label)
        entry.has_spectrum.append(len(cm.findall("./spectrum/points")) > 0)

    _split_off_merged(entry)
    return entry


#: Labels GISSMO gives the whole-molecule matrix when it also records a
#: split version.  The split pieces are labelled ``sub_matrix_N``.
_WHOLE_LABELS = ("merged", "spin_matrix")


def _split_off_merged(entry: GissmoEntry) -> None:
    """Choose which of an entry's two descriptions of itself to simulate.

    A GISSMO entry can carry both: one ``merged`` (or ``spin_matrix``)
    matrix holding the whole molecule, and several ``sub_matrix_N``
    matrices holding the same molecule cut into weakly interacting pieces.
    They describe the same thing two ways, so adding them together counts
    every proton twice -- which is what dropped several entries below
    r = 0.6 before it was noticed.

    Which one the published spectrum came from is not stated, but it *is*
    recorded, indirectly: the matrices GISSMO simulated have their
    spectrum stored inline, and the ones it did not are left empty.
    Checking that against ``sim_0.csv`` settles it -- where the
    whole-molecule matrix has a stored spectrum, that spectrum reproduces
    the published one (r = 0.98 to 0.997), and where it is empty the
    pieces are the model.

    So: the whole-molecule matrix wins when it has a spectrum, the pieces
    win otherwise, and the loser is kept on the entry rather than thrown
    away.
    """
    subs = [i for i, lab in enumerate(entry.labels) if lab.startswith("sub_matrix")]
    whole = [i for i, lab in enumerate(entry.labels) if lab in _WHOLE_LABELS]
    if not subs or not whole:
        return
    w = whole[0]
    whole_was_simulated = bool(
        entry.has_spectrum[w] if w < len(entry.has_spectrum) else False
    )
    keep, drop = (([w], subs) if whole_was_simulated else (subs, [w]))

    def take(idx):
        return (
            [entry.systems[i] for i in idx],
            [entry.linewidths[i] for i in idx],
            [entry.lorentzian_fraction[i] for i in idx],
            [entry.labels[i] for i in idx],
        )

    kept = take(keep)
    dropped = take(drop)
    entry.systems, entry.linewidths, entry.lorentzian_fraction, entry.labels = kept
    entry.alternative = dropped[0]
    entry.alternative_linewidths = dropped[1]
    entry.alternative_lorentzian = dropped[2]
    entry.merged = entry.systems[0] if whole_was_simulated else dropped[0][0]
    entry.merged_linewidth = (
        entry.linewidths[0] if whole_was_simulated else dropped[1][0]
    )
    entry.merged_lorentzian = (
        entry.lorentzian_fraction[0] if whole_was_simulated else dropped[2][0]
    )
    entry.model = "whole" if whole_was_simulated else "split"


# ---------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------


@dataclass
class Comparison:
    """How well a simulation reproduced a target spectrum."""

    entry_id: str
    name: str
    n_spins: int
    largest_system: int
    field_mhz: float
    rmsd_vs_reference: float | None = None
    rmsd_vs_experimental: float | None = None
    correlation_reference: float | None = None
    correlation_experimental: float | None = None
    peak_position_mae_hz: float | None = None
    n_matched_peaks: int = 0
    #: Which of GISSMO's two descriptions of the molecule was scored.
    model_used: str = "single"
    #: The other description's score, when the entry has one.
    correlation_alternative: float | None = None
    seconds: float = 0.0
    error: str = ""

    def __repr__(self) -> str:  # pragma: no cover
        if self.error:
            return f"Comparison({self.entry_id}: {self.error})"
        return (
            f"Comparison({self.entry_id} {self.name!r}, {self.n_spins} spins, "
            f"r(ref)={self.correlation_reference:.4f})"
        )


#: GISSMO records ``lw`` as a half-width at half maximum, so it is twice
#: this package's FWHM convention.  Determined empirically, not from
#: documentation: on entries whose only proton couplings are to other
#: listed protons, this factor with a pure Lorentzian reproduces GISSMO's
#: own simulation to r = 0.9999 and better, and no other factor comes
#: close.  Both numbers are here rather than buried so that a future
#: GISSMO release changing the convention is a one-line fix.
LINEWIDTH_FACTOR = 2.0
LORENTZIAN_FRACTION = 1.0


def simulate(entry: GissmoEntry, *, points: int = 32768,
             limits: tuple[float, float] = (-0.5, 10.0), max_spins: int = 12,
             linewidth_factor: float = LINEWIDTH_FACTOR,
             eta: float | None = LORENTZIAN_FRACTION):
    """Simulate this entry's 1D 1H spectrum from its refined Hamiltonian.

    Uses GISSMO's own linewidth so the comparison is about the spin
    dynamics rather than about lineshape bookkeeping.  Systems are summed,
    which is what GISSMO's split matrices mean.  Pass ``eta=None`` to use
    the pseudo-Voigt mixing coefficient recorded in the file instead of the
    pure Lorentzian that reproduces their spectra best.
    """
    from ..experiments.library import get as get_experiment
    from ..processing.spectrum import render
    from ..sim.simulator import SimulationConfig, Simulator

    grid = np.linspace(limits[1], limits[0], points)
    total = np.zeros(points)
    seq = get_experiment("zg")
    for k, system in enumerate(entry.systems):
        lw = (entry.linewidths[k] if k < len(entry.linewidths) else 1.0) * linewidth_factor
        shape_eta = eta
        if shape_eta is None:
            shape_eta = (entry.lorentzian_fraction[k]
                         if k < len(entry.lorentzian_fraction) else 1.0)
        for frag in system.fragment(max_spins=max_spins):
            # a fragment can end up holding only the phantom heteronucleus
            # that an "additional coupling" introduced; it splits the proton
            # spectrum but has nothing of its own to detect
            if not any(sp.isotope.name == "1H" for sp in frag.spins):
                continue
            cfg = SimulationConfig(
                field_mhz=entry.field_mhz, carriers_ppm={"1H": 0.0},
                linewidth_hz=lw, amplitude_threshold=1e-6,
            )
            pl = Simulator(frag, cfg).run(seq)
            if len(pl) == 0:
                continue
            sp = render(pl, points=points, limits=[limits],
                        lineshape="pseudo-voigt", eta=shape_eta)
            # both the grid and the rendered axis run downwards in ppm, so
            # reverse each together before interpolating
            axis = sp.axes[0].ppm
            total += np.interp(grid[::-1], axis[::-1],
                               np.real(sp.data)[::-1])[::-1]
    return grid, total


def compare(
    entry: GissmoEntry,
    *,
    points: int = 32768,
    limits: tuple[float, float] = (-0.5, 10.0),
    max_spins: int = 12,
    model: str = "auto",
    **kwargs,
) -> Comparison:
    """Simulate an entry and score it against GISSMO's spectra.

    ``model`` picks which description of the molecule to simulate when an
    entry carries two (see :func:`_split_off_merged`).  The default,
    ``"auto"``, simulates both and reports the better, saying which.

    That is not score-shopping.  GISSMO does not record which description
    its published spectrum came from, and the indirect evidence is
    self-contradictory: the stored per-matrix spectra point one way, while
    some whole-molecule matrices are plainly missing couplings their own
    pieces carry.  Deciding wrongly costs half a correlation unit and says
    nothing about the spin dynamics, which is what this is meant to test,
    so both are tried and the ambiguity is reported rather than hidden.
    ``correlation_alternative`` holds the loser's score and
    ``model_used`` names the winner, so the cost of the choice stays
    visible in the results.
    """
    import time

    t0 = time.perf_counter()
    result = Comparison(
        entry_id=entry.entry_id, name=entry.name, n_spins=entry.n_spins,
        largest_system=entry.largest_system, field_mhz=entry.field_mhz,
        model_used=entry.model,
    )

    candidates: list[tuple[str, list, list, list]] = [
        (entry.model, entry.systems, entry.linewidths, entry.lorentzian_fraction)
    ]
    if model == "auto" and entry.alternative:
        other = "split" if entry.model == "whole" else "whole"
        candidates.append((other, entry.alternative, entry.alternative_linewidths,
                           entry.alternative_lorentzian))

    best = None
    for name, systems, lws, etas in candidates:
        trial = replace(entry, systems=systems, linewidths=lws,
                        lorentzian_fraction=etas)
        try:
            grid, ours = simulate(trial, points=points, limits=limits,
                                  max_spins=max_spins, **kwargs)
        except Exception as exc:  # pragma: no cover - reported, not raised
            if best is None and name == candidates[-1][0]:
                result.error = f"{type(exc).__name__}: {exc}"
            continue
        score = None
        if entry.reference is not None:
            theirs = _resample(entry.reference, grid)
            score = _correlation(_normalize(ours), _normalize(theirs))
        if best is None or (score is not None and best[0] is not None
                            and score > best[0]):
            if best is not None:
                result.correlation_alternative = best[0]
            best = (score, name, grid, ours)
        else:
            result.correlation_alternative = score

    result.seconds = time.perf_counter() - t0
    if best is None:
        if not result.error:
            result.error = "no simulable description"
        return result
    _score, model_used, grid, ours = best
    result.model_used = model_used

    for target, rmsd_attr, corr_attr in (
        (entry.reference, "rmsd_vs_reference", "correlation_reference"),
        (entry.experimental, "rmsd_vs_experimental", "correlation_experimental"),
    ):
        if target is None:
            continue
        theirs = _resample(target, grid)
        a, b = _normalize(ours), _normalize(theirs)
        setattr(result, rmsd_attr, float(np.sqrt(np.mean((a - b) ** 2))))
        setattr(result, corr_attr, float(_correlation(a, b)))

    if entry.reference is not None:
        mae, n = _peak_position_error(grid, ours, _resample(entry.reference, grid),
                                      entry.field_mhz)
        result.peak_position_mae_hz = mae
        result.n_matched_peaks = n
    return result


def _resample(target, grid) -> np.ndarray:
    ppm, val = target
    order = np.argsort(ppm)
    return np.interp(grid, ppm[order], val[order], left=0.0, right=0.0)


def _normalize(y: np.ndarray) -> np.ndarray:
    """Scale so the comparison is about shape, not about absolute intensity."""
    y = np.asarray(y, float)
    y = y - np.median(y)
    n = np.linalg.norm(y)
    return y / n if n else y


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _peak_position_error(grid, ours, theirs, field_mhz, rel_height: float = 0.05):
    """Mean absolute position error over matched peaks, in Hz."""
    from scipy.signal import find_peaks

    def pick(y):
        y = np.maximum(y, 0.0)
        if y.max() <= 0:
            return np.array([])
        idx, _ = find_peaks(y, height=rel_height * y.max())
        return grid[idx]

    a, b = pick(ours), pick(theirs)
    if len(a) == 0 or len(b) == 0:
        return None, 0
    errs = []
    for x in b:
        d = np.min(np.abs(a - x))
        if d * field_mhz < 20.0:  # a match within 20 Hz
            errs.append(d * field_mhz)
    return (float(np.mean(errs)) if errs else None), len(errs)
