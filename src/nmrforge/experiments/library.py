"""The experiment library.

Every entry is *data*: a list of events the generic simulator executes.
Adding an experiment does not require touching the simulator, and a user
can write their own sequence and simulate it the same way as a built-in.

Sequences are registered by name with aliases matching the vendor pulse
program names people actually type (``hsqcedetgpsisp`` -> ``hsqc``), so
``predict(mol, "hsqcetgpsi")`` does the obvious thing.

Delays are written symbolically against the parameters ``J_CH`` (one-bond
C-H coupling), ``J_NH``, ``J_CC``, ``J_LR`` (the long-range coupling an
HMBC is tuned for), ``J_HH``, and the mixing times ``tau_m`` (NOESY) and
``tau_tocsy``.  Defaults are the values a spectroscopist would dial in.
"""

from __future__ import annotations

from collections.abc import Callable

from ..sim.sequence import (
    Acquire,
    Delay,
    Dimension,
    Evolve,
    Mixing,
    Pulse,
    Purge,
    Select,
    Sequence,
)

__all__ = ["register", "get", "available", "describe", "REGISTRY", "ALIASES"]

REGISTRY: dict[str, Callable[..., Sequence]] = {}
ALIASES: dict[str, str] = {}
CATEGORIES: dict[str, str] = {}

DEFAULTS = {
    "J_CH": 145.0, "J_NH": 92.0, "J_CC": 55.0, "J_LR": 8.0, "J_HH": 7.0,
    "J_CAB": 35.0, "J_CO": 55.0, "J_NCA": 11.0, "J_NCO": 15.0,
    "tau_m": 0.5, "tau_tocsy": 0.06, "tau_roesy": 0.2, "tau_cp": 0.002,
    "dept_angle": 135.0, "tau_inv": 1.0, "tau_cpmg": 0.1,
}


def register(name: str, *, aliases=(), category: str = "other"):
    """Decorator registering a sequence factory under ``name``."""

    def deco(fn):
        REGISTRY[name] = fn
        CATEGORIES[name] = category
        for a in aliases:
            ALIASES[a.lower()] = name
        fn.__experiment_name__ = name
        return fn

    return deco


def _canonical(name: str) -> str:
    key = name.strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    if key in REGISTRY:
        return key
    if key in ALIASES:
        return ALIASES[key]
    # vendor pulse programs: strip the usual gradient/sensitivity suffixes
    for suffix in ("etgpsisp2", "etgpsisp", "edetgpsisp", "etgpsi", "gpph", "gpndqf",
                   "etgp", "gpsi", "gpmlev", "gpprqf", "phpr", "gp", "qf", "ph",
                   "pr", "sp", "f2", "f3", "nd", "2d", "3d"):
        if key.endswith(suffix):
            trimmed = key[: -len(suffix)]
            if trimmed in REGISTRY:
                return trimmed
            if trimmed in ALIASES:
                return ALIASES[trimmed]
    raise KeyError(
        f"unknown experiment {name!r}. Available: {', '.join(sorted(REGISTRY))}"
    )


def get(name: str, **params) -> Sequence:
    """Build a registered sequence by name (or vendor alias)."""
    seq = REGISTRY[_canonical(name)](**params)
    seq.parameters = {**DEFAULTS, **seq.parameters, **params}
    return seq


def available(category: str | None = None) -> list[str]:
    if category is None:
        return sorted(REGISTRY)
    return sorted(k for k in REGISTRY if CATEGORIES.get(k) == category)


def describe() -> str:
    """A table of every registered experiment."""
    rows = []
    for name in sorted(REGISTRY, key=lambda n: (CATEGORIES.get(n, ""), n)):
        try:
            s = get(name)
            dims = f"{s.ndim}D"
            nuc = "/".join(d.nucleus for d in reversed(s.dimensions))
        except Exception:  # pragma: no cover - a factory needing arguments
            dims, nuc = "?", "?"
            s = None
        desc = (s.description if s else "")[:62]
        rows.append(f"  {name:<18} {CATEGORIES.get(name,''):<12} {dims:<4} {nuc:<14} {desc}")
    head = f"  {'name':<18} {'category':<12} {'dim':<4} {'nuclei':<14} description"
    return "\n".join([head, "  " + "-" * 100, *rows])


# ===========================================================================
# 1D
# ===========================================================================


@register("zg", aliases=("pulseacquire", "1h", "proton", "zg30", "onepulse"), category="1D")
def zg(nucleus: str = "1H", flip: float = 90.0, decouple=None, **_) -> Sequence:
    """Pulse-acquire: the simplest experiment there is."""
    dec = list(decouple or [])
    return Sequence(
        name="zg",
        channels=[nucleus, *dec],
        events=[Pulse(nucleus, flip, "x"), Acquire(nucleus, 0, decouple=dec)],
        dimensions=[Dimension(nucleus, 0)],
        description=f"{nucleus} pulse-acquire",
    )


@register("zgdc", aliases=("carbon", "13c", "zgpg", "zgpg30", "c13cpd"), category="1D")
def zgdc(nucleus: str = "13C", decouple=("1H",), **_) -> Sequence:
    """Proton-decoupled observation of a heteronucleus."""
    dec = list(decouple)
    return Sequence(
        name="zgdc",
        channels=[nucleus, *dec],
        events=[Pulse(nucleus, 90, "x"), Acquire(nucleus, 0, decouple=dec)],
        dimensions=[Dimension(nucleus, 0)],
        description=f"{nucleus} with broadband {'/'.join(dec)} decoupling",
    )


@register("inept", aliases=("ineptnd",), category="1D")
def inept(source: str = "1H", target: str = "13C", refocused: bool = True, **_) -> Sequence:
    """Polarisation transfer from an abundant to a dilute spin.

    Refocused INEPT gives an in-phase, decouplable multiplet; unrefocused
    INEPT gives the antiphase doublet that HSQC is built on.
    """
    ev = [
        Pulse(source, 90, "x"),
        Delay("1/(4*J_CH)"), Pulse(source, 180, "x"), Pulse(target, 180, "x"),
        Delay("1/(4*J_CH)"),
        Pulse(source, 90, "y"), Pulse(target, 90, "x"),
    ]
    if refocused:
        ev += [
            Delay("1/(4*J_CH)"), Pulse(source, 180, "x"), Pulse(target, 180, "x"),
            Delay("1/(4*J_CH)"),
            Acquire(target, 0, decouple=[source]),
        ]
    else:
        ev += [Acquire(target, 0)]
    return Sequence(
        "inept" + ("rd" if refocused else ""), [source, target], ev,
        [Dimension(target, 0)],
        description=f"{'refocused ' if refocused else ''}INEPT {source}->{target}",
    )


@register("dept", aliases=("dept135", "dept45", "dept90", "deptq"), category="1D")
def dept(source: str = "1H", target: str = "13C", angle: float | str = "dept_angle", **_) -> Sequence:
    """DEPT: multiplicity editing by the final proton flip angle.

    At 135 deg, CH and CH3 are positive and CH2 negative; at 90 deg only CH
    survives; at 45 deg everything is positive.  The simulator reproduces
    this from the physics rather than from a lookup table, so a CH with an
    unusual 1J(CH) edits imperfectly, exactly as it does on a spectrometer.
    """
    return Sequence(
        "dept", [source, target],
        [
            Pulse(source, 90, "x"),
            Delay("1/(2*J_CH)"),
            Pulse(target, 90, "x"), Pulse(source, 180, "x"),
            Delay("1/(2*J_CH)"),
            Pulse(source, angle, "y"), Pulse(target, 180, "x"),
            Delay("1/(2*J_CH)"),
            Acquire(target, 0, decouple=[source]),
        ],
        [Dimension(target, 0)],
        description=f"DEPT-{angle} multiplicity-edited {target}",
    )


@register("apt", aliases=("jmod", "jmodecho"), category="1D")
def apt(source: str = "1H", target: str = "13C", **_) -> Sequence:
    """Attached proton test: a J-modulated spin echo, quaternaries included."""
    return Sequence(
        "apt", [source, target],
        [
            Pulse(target, 90, "x"),
            Delay("1/J_CH"),
            Pulse(target, 180, "x"),
            Delay("1/J_CH"),
            Acquire(target, 0, decouple=[source]),
        ],
        [Dimension(target, 0)],
        description="attached proton test (J-modulated spin echo)",
    )


@register("selnoesy", aliases=("selectivenoesy", "noesy1d", "selnogp"), category="1D")
def selnoesy(nucleus: str = "1H", target_ppm=(0.0, 0.0), mixing="tau_m", **_) -> Sequence:
    """Selective 1D NOESY: excite one resonance, watch where the NOE goes."""
    return Sequence(
        "selnoesy", [nucleus],
        [
            Pulse(nucleus, 90, "x"),
            Purge(),
            Pulse(nucleus, 90, "x", selective=tuple(target_ppm)),
            Mixing("noe", mixing),
            Pulse(nucleus, 90, "x"),
            Acquire(nucleus, 0),
        ],
        [Dimension(nucleus, 0)],
        description=f"selective 1D NOESY on {target_ppm} ppm",
    )


@register("seltocsy", aliases=("selectivetocsy", "tocsy1d", "selmlgp"), category="1D")
def seltocsy(nucleus: str = "1H", target_ppm=(0.0, 0.0), mixing="tau_tocsy", **_) -> Sequence:
    """Selective 1D TOCSY: excite one resonance, read out its whole spin system."""
    return Sequence(
        "seltocsy", [nucleus],
        [
            Pulse(nucleus, 90, "x", selective=tuple(target_ppm)),
            Mixing("isotropic", mixing, channel=nucleus),
            Acquire(nucleus, 0),
        ],
        [Dimension(nucleus, 0)],
        description=f"selective 1D TOCSY on {target_ppm} ppm",
    )


@register("inadequate1d", aliases=("inad1d",), category="1D")
def inadequate1d(nucleus: str = "13C", decouple=("1H",), **_) -> Sequence:
    """1D INADEQUATE: double-quantum filtered, only 13C-13C pairs survive."""
    return Sequence(
        "inadequate1d", [nucleus, *decouple],
        [
            Pulse(nucleus, 90, "x"), Delay("1/(4*J_CC)"),
            Pulse(nucleus, 180, "x"), Delay("1/(4*J_CC)"),
            Pulse(nucleus, 90, "x"),
            Select({nucleus: [2, -2]}),
            Pulse(nucleus, 90, "x"),
            Acquire(nucleus, 0, decouple=list(decouple)),
        ],
        [Dimension(nucleus, 0)],
        description="1D INADEQUATE (13C-13C double-quantum filter)",
    )


# ===========================================================================
# 2D homonuclear
# ===========================================================================


@register("cosy", aliases=("cosygp", "cosyqf", "gcosy", "magcosy"), category="2D-homo")
def cosy(nucleus: str = "1H", **_) -> Sequence:
    """The original 2D experiment: cross peaks wherever two spins are J coupled."""
    return Sequence(
        "cosy", [nucleus],
        [Pulse(nucleus, 90, "x"), Evolve(dim=1), Pulse(nucleus, 90, "x"),
         Acquire(nucleus, 0)],
        [Dimension(nucleus, 0), Dimension(nucleus, 1, quadrature="magnitude")],
        description="homonuclear correlation through J coupling",
    )


@register("cosy45", category="2D-homo")
def cosy45(nucleus: str = "1H", **_) -> Sequence:
    """COSY-45: the reduced mixing angle tilts cross peaks so the sign of J shows."""
    s = cosy(nucleus)
    s.events[2] = Pulse(nucleus, 45, "x")
    s.name = "cosy45"
    s.description = "COSY with a 45 deg mixing pulse (relative sign of J)"
    return s


@register("dqfcosy", aliases=("cosydqf", "dqcosy", "cosygpmfphpp"), category="2D-homo")
def dqfcosy(nucleus: str = "1H", **_) -> Sequence:
    """Double-quantum-filtered COSY: phase sensitive, and singlets are suppressed."""
    return Sequence(
        "dqfcosy", [nucleus],
        [Pulse(nucleus, 90, "x"), Evolve(dim=1), Pulse(nucleus, 90, "x"),
         Select({nucleus: [2, -2]}), Pulse(nucleus, 90, "x"), Acquire(nucleus, 0)],
        [Dimension(nucleus, 0), Dimension(nucleus, 1)],
        description="double-quantum-filtered COSY",
    )


@register("tocsy", aliases=("mlevph", "dipsi2ph", "hohaha", "tocsygp"), category="2D-homo")
def tocsy(nucleus: str = "1H", mixing="tau_tocsy", **_) -> Sequence:
    """TOCSY: relayed transfer through an entire coupled network."""
    return Sequence(
        "tocsy", [nucleus],
        [Pulse(nucleus, 90, "x"), Evolve(dim=1),
         Mixing("isotropic", mixing, channel=nucleus), Acquire(nucleus, 0)],
        [Dimension(nucleus, 0), Dimension(nucleus, 1)],
        description="total correlation spectroscopy (isotropic mixing)",
    )


@register("noesy", aliases=("noesyph", "noesygpph"), category="2D-homo")
def noesy(nucleus: str = "1H", mixing="tau_m", **_) -> Sequence:
    """NOESY: cross peaks report through-space proximity, not bonds."""
    return Sequence(
        "noesy", [nucleus],
        [Pulse(nucleus, 90, "x"), Evolve(dim=1), Pulse(nucleus, 90, "x"),
         Purge(), Mixing("noe", mixing), Pulse(nucleus, 90, "x"), Acquire(nucleus, 0)],
        [Dimension(nucleus, 0), Dimension(nucleus, 1)],
        description="nuclear Overhauser effect spectroscopy",
    )


@register("roesy", aliases=("roesyph", "roesyadjsphpr"), category="2D-homo")
def roesy(nucleus: str = "1H", mixing="tau_roesy", spin_lock_hz: float = 3000.0, **_) -> Sequence:
    """ROESY: rotating-frame NOE, always positive, for mid-sized molecules."""
    return Sequence(
        "roesy", [nucleus],
        [Pulse(nucleus, 90, "x"), Evolve(dim=1),
         Mixing("roe", mixing, channel=nucleus, spin_lock_hz=spin_lock_hz),
         Acquire(nucleus, 0)],
        [Dimension(nucleus, 0), Dimension(nucleus, 1)],
        description="rotating-frame NOE spectroscopy",
    )


@register("exsy", category="2D-homo")
def exsy(nucleus: str = "1H", mixing="tau_m", **_) -> Sequence:
    """EXSY: same sequence as NOESY, read for chemical exchange."""
    s = noesy(nucleus, mixing)
    s.events[4] = Mixing("exchange", mixing)
    s.name = "exsy"
    s.description = "exchange spectroscopy"
    return s


@register("jres", aliases=("jresqf", "homojres", "jresolved"), category="2D-homo")
def jres(nucleus: str = "1H", **_) -> Sequence:
    """2D J-resolved: shift along F2, multiplet structure along F1."""
    return Sequence(
        "jres", [nucleus],
        [Pulse(nucleus, 90, "x"), Evolve(dim=1, refocus=[nucleus]),
         Acquire(nucleus, 0)],
        [Dimension(nucleus, 0),
         Dimension(nucleus, 1, quadrature="magnitude", unit="hz")],
        description="homonuclear 2D J-resolved",
    )


@register("inadequate", aliases=("inad", "inadph", "inadequate2d"), category="2D-homo")
def inadequate(nucleus: str = "13C", decouple=("1H",), **_) -> Sequence:
    """2D INADEQUATE: the carbon skeleton, one bond at a time.

    Definitive for connectivity and hopeless in sensitivity: it needs two
    adjacent 13C in the same molecule, which is one in ten thousand at
    natural abundance.
    """
    return Sequence(
        "inadequate", [nucleus, *decouple],
        [Pulse(nucleus, 90, "x"), Delay("1/(4*J_CC)"), Pulse(nucleus, 180, "x"),
         Delay("1/(4*J_CC)"), Pulse(nucleus, 90, "x"),
         Select({nucleus: [2, -2]}), Evolve(dim=1),
         Pulse(nucleus, 90, "x"), Acquire(nucleus, 0, decouple=list(decouple))],
        [Dimension(nucleus, 0), Dimension("DQ-" + nucleus, 1)],
        description="2D INADEQUATE: double-quantum vs single-quantum 13C",
    )


# ===========================================================================
# 2D heteronuclear
# ===========================================================================


@register("hsqc", aliases=("hsqcetgpsisp", "hsqcetgpsi", "hsqcph", "ghsqc"),
          category="2D-hetero")
def hsqc(source: str = "1H", target: str = "13C", multiplicity_edited: bool = False,
         decouple_direct: bool = True, **_) -> Sequence:
    """HSQC: one cross peak per directly bonded X-H pair.

    The workhorse.  Built from two INEPT transfers around an incremented
    period on the heteronucleus, with a 180 deg proton pulse in the middle
    of t1 so the 13C dimension shows chemical shift only.
    """
    ev = [
        Pulse(source, 90, "x"),
        Delay("1/(4*J_CH)"), Pulse(source, 180, "x"), Pulse(target, 180, "x"),
        Delay("1/(4*J_CH)"),
        Pulse(source, 90, "y"), Pulse(target, 90, "x"),
        Select({target: [1, -1]}),
        Evolve(dim=1, refocus=[source]),
    ]
    if multiplicity_edited:
        ev += [Delay("1/(2*J_CH)"), Pulse(source, 180, "x"), Pulse(target, 180, "x"),
               Delay("1/(2*J_CH)")]
    ev += [
        Pulse(target, 90, "x"), Pulse(source, 90, "x"),
        Delay("1/(4*J_CH)"), Pulse(source, 180, "x"), Pulse(target, 180, "x"),
        Delay("1/(4*J_CH)"),
        Acquire(source, 0, decouple=[target] if decouple_direct else []),
    ]
    return Sequence(
        "hsqc" + ("_me" if multiplicity_edited else ""), [source, target], ev,
        [Dimension(source, 0), Dimension(target, 1, quadrature="echo-antiecho")],
        description=("multiplicity-edited " if multiplicity_edited else "")
        + f"HSQC: one-bond {source}-{target}",
    )


# Bruker's "ed" programs are the multiplicity-edited ones; they used to be
# registered under plain hsqc, so asking for hsqcedetgpsisp silently gave an
# unedited spectrum.
@register("hsqcedited", aliases=("hsqcme", "editedhsqc", "hsqcedetgp", "hsqcedetgpsisp",
                                 "hsqcedetgpsisp23"), category="2D-hetero")
def hsqcedited(source: str = "1H", target: str = "13C", **_) -> Sequence:
    """Multiplicity-edited HSQC: CH/CH3 one sign, CH2 the other."""
    return hsqc(source, target, multiplicity_edited=True)


@register("hmqc", aliases=("hmqcgp", "ghmqc", "hmqcph"), category="2D-hetero")
def hmqc(source: str = "1H", target: str = "13C", **_) -> Sequence:
    """HMQC: the same correlation as HSQC via multiple-quantum coherence.

    Simpler and more robust to pulse imperfection than HSQC, at the cost of
    homonuclear proton coupling broadening the indirect dimension.
    """
    return Sequence(
        "hmqc", [source, target],
        [
            Pulse(source, 90, "x"),
            Delay("1/(2*J_CH)"),
            Pulse(target, 90, "x"),
            Select({target: [1, -1]}),
            Evolve(dim=1, refocus=[source]),
            Pulse(target, 90, "x"),
            Delay("1/(2*J_CH)"),
            Acquire(source, 0, decouple=[target]),
        ],
        [Dimension(source, 0), Dimension(target, 1)],
        description=f"HMQC: one-bond {source}-{target}",
    )


@register("hmbc", aliases=("hmbcgplpndqf", "ghmbc", "hmbcetgpl3nd"), category="2D-hetero")
def hmbc(source: str = "1H", target: str = "13C", **_) -> Sequence:
    """HMBC: two- and three-bond correlations, including to quaternary carbons.

    Tuned for a small long-range coupling (``J_LR``, typically 8 Hz), which
    is why the preparation delay is long and one-bond correlations break
    through as doublets.  Deliberately not decoupled in F2.
    """
    return Sequence(
        "hmbc", [source, target],
        [
            Pulse(source, 90, "x"),
            Delay("1/(2*J_LR)"),
            Pulse(target, 90, "x"),
            Select({target: [1, -1]}),
            # the 180 on the proton at the midpoint of t1 removes the proton
            # shift from the heteronuclear multiple-quantum coherence, which
            # is what makes F1 a pure heteronuclear axis
            Evolve(dim=1, refocus=[source]),
            Pulse(target, 90, "x"),
            Acquire(source, 0),
        ],
        [Dimension(source, 0), Dimension(target, 1, quadrature="magnitude")],
        description=f"HMBC: long-range {source}-{target} (2-3 bonds)",
    )


@register("h2bc", category="2D-hetero")
def h2bc(source: str = "1H", target: str = "13C", **_) -> Sequence:
    """H2BC: two-bond correlations only, via the proton-proton coupling."""
    s = hmbc(source, target)
    s.events[1] = Delay("1/(2*J_HH)")
    s.name = "h2bc"
    s.description = "H2BC: strictly two-bond H-C correlation"
    return s


@register("hetcor", aliases=("hxco", "hetcorgp"), category="2D-hetero")
def hetcor(source: str = "1H", target: str = "13C", **_) -> Sequence:
    """HETCOR: the carbon-detected ancestor of HSQC (F2 = 13C)."""
    return Sequence(
        "hetcor", [source, target],
        [
            Pulse(source, 90, "x"),
            Evolve(dim=1, refocus=[target]),
            Delay("1/(2*J_CH)"),
            Pulse(source, 90, "x"), Pulse(target, 90, "x"),
            Delay("1/(2*J_CH)"),
            Acquire(target, 0, decouple=[source]),
        ],
        [Dimension(target, 0), Dimension(source, 1)],
        description="heteronuclear correlation, X detected",
    )


@register("hsqctocsy", aliases=("hsqcdipsi", "hsqctocsyetgpsi"), category="2D-hetero")
def hsqctocsy(source: str = "1H", target: str = "13C", mixing="tau_tocsy", **_) -> Sequence:
    """HSQC-TOCSY: each carbon correlates to its whole proton spin system."""
    s = hsqc(source, target)
    idx = next(i for i, e in enumerate(s.events) if isinstance(e, Acquire))
    s.events.insert(idx, Mixing("isotropic", mixing, channel=source))
    s.name = "hsqctocsy"
    s.description = "HSQC followed by proton isotropic mixing"
    return s


@register("hsqcnoesy", category="2D-hetero")
def hsqcnoesy(source: str = "1H", target: str = "13C", mixing="tau_m", **_) -> Sequence:
    """HSQC-NOESY: carbon-resolved through-space proton correlations."""
    s = hsqc(source, target)
    idx = next(i for i, e in enumerate(s.events) if isinstance(e, Acquire))
    s.events[idx:idx] = [Pulse(source, 90, "x"), Purge(), Mixing("noe", mixing),
                         Pulse(source, 90, "x")]
    s.name = "hsqcnoesy"
    s.description = "HSQC followed by a NOESY mixing period"
    return s


@register("adequate", aliases=("hsqcadequate", "adequate11"), category="2D-hetero")
def adequate(source: str = "1H", target: str = "13C", **_) -> Sequence:
    """1,1-ADEQUATE: H-C-C connectivity with INADEQUATE's certainty and better sensitivity."""
    return Sequence(
        "adequate", [source, target],
        [
            Pulse(source, 90, "x"),
            Delay("1/(4*J_CH)"), Pulse(source, 180, "x"), Pulse(target, 180, "x"),
            Delay("1/(4*J_CH)"),
            Pulse(source, 90, "y"), Pulse(target, 90, "x"),
            Delay("1/(4*J_CC)"), Pulse(target, 180, "x"), Delay("1/(4*J_CC)"),
            Pulse(target, 90, "x"),
            Select({target: [2, -2]}),
            Evolve(dim=1),
            Pulse(target, 90, "x"),
            Delay("1/(4*J_CC)"), Pulse(target, 180, "x"), Delay("1/(4*J_CC)"),
            Pulse(target, 90, "x"), Pulse(source, 90, "x"),
            Delay("1/(4*J_CH)"), Pulse(source, 180, "x"), Pulse(target, 180, "x"),
            Delay("1/(4*J_CH)"),
            Acquire(source, 0, decouple=[target]),
        ],
        [Dimension(source, 0), Dimension(target, 1)],
        description="1,1-ADEQUATE: H-C-C correlation via 1J(CC)",
    )


@register("hsqc15n", aliases=("nhsqc", "hsqcn15", "hn"), category="2D-hetero")
def hsqc15n(source: str = "1H", target: str = "15N", **_) -> Sequence:
    """15N-HSQC: the amide fingerprint."""
    s = hsqc(source, target)
    for e in s.events:
        if isinstance(e, Delay):
            e.duration = str(e.duration).replace("J_CH", "J_NH")
    s.name = "hsqc15n"
    s.description = "15N-1H HSQC"
    return s


# ===========================================================================
# 3D and 4D
# ===========================================================================


@register("noesyhsqc", aliases=("noesyhsqc3d", "hsqcnoesy3d"), category="3D")
def noesyhsqc(source: str = "1H", target: str = "15N", mixing="tau_m", **_) -> Sequence:
    """3D NOESY-HSQC: proton-proton NOEs dispersed by the attached heteronucleus.

    The experiment that makes NOEs usable on anything crowded: the two
    proton dimensions would overlap hopelessly in 2D, and the heteronuclear
    dimension pulls them apart.
    """
    return Sequence(
        "noesyhsqc", [source, target],
        [
            Pulse(source, 90, "x"),
            Evolve(dim=2),
            Pulse(source, 90, "x"), Purge(), Mixing("noe", mixing),
            Pulse(source, 90, "x"),
            Delay("1/(4*J_NH)"), Pulse(source, 180, "x"), Pulse(target, 180, "x"),
            Delay("1/(4*J_NH)"),
            Pulse(source, 90, "y"), Pulse(target, 90, "x"),
            Select({target: [1, -1]}),
            Evolve(dim=1, refocus=[source]),
            Pulse(target, 90, "x"), Pulse(source, 90, "x"),
            Delay("1/(4*J_NH)"), Pulse(source, 180, "x"), Pulse(target, 180, "x"),
            Delay("1/(4*J_NH)"),
            Acquire(source, 0, decouple=[target]),
        ],
        [Dimension(source, 0), Dimension(target, 1), Dimension(source, 2)],
        description="3D NOESY-HSQC",
    )


@register("tocsyhsqc", aliases=("tocsyhsqc3d", "hsqctocsy3d"), category="3D")
def tocsyhsqc(source: str = "1H", target: str = "15N", mixing="tau_tocsy", **_) -> Sequence:
    """3D TOCSY-HSQC: spin systems dispersed by the heteronucleus."""
    s = noesyhsqc(source, target)
    # replace the NOE block with isotropic mixing
    s.events[2:6] = [Mixing("isotropic", mixing, channel=source)]
    s.name = "tocsyhsqc"
    s.description = "3D TOCSY-HSQC"
    return s


@register("hsqctocsy3d", aliases=("hcch", "hcchtocsy"), category="3D")
def hsqctocsy3d(source: str = "1H", target: str = "13C", mixing="tau_tocsy", **_) -> Sequence:
    """3D HSQC-TOCSY on a small molecule: 1H-1H-13C.

    Rarely run on small molecules because it is slow, but it resolves the
    kind of proton overlap that defeats a 2D TOCSY, and it is a good test
    of whether a 3D simulation is worth the acquisition time.
    """
    return Sequence(
        "hsqctocsy3d", [source, target],
        [
            Pulse(source, 90, "x"),
            Evolve(dim=2),
            Mixing("isotropic", mixing, channel=source),
            Delay("1/(4*J_CH)"), Pulse(source, 180, "x"), Pulse(target, 180, "x"),
            Delay("1/(4*J_CH)"),
            Pulse(source, 90, "y"), Pulse(target, 90, "x"),
            Select({target: [1, -1]}),
            Evolve(dim=1, refocus=[source]),
            Pulse(target, 90, "x"), Pulse(source, 90, "x"),
            Delay("1/(4*J_CH)"), Pulse(source, 180, "x"), Pulse(target, 180, "x"),
            Delay("1/(4*J_CH)"),
            Acquire(source, 0, decouple=[target]),
        ],
        [Dimension(source, 0), Dimension(target, 1), Dimension(source, 2)],
        description="3D 1H-13C HSQC-TOCSY",
    )


@register("hnco", category="3D")
def hnco(**_) -> Sequence:
    """3D HNCO: amide H and N to the *preceding* residue's carbonyl.

    A triple-resonance backbone experiment.  Simulating one is only
    meaningful on an isotopically labelled spin system, which is the point:
    the sequence is just data, and the spin system decides whether it has
    anything to say.
    """
    return Sequence(
        "hnco", ["1H", "15N", "13C"],
        [
            Pulse("1H", 90, "x"),
            Delay("1/(4*J_NH)"), Pulse("1H", 180, "x"), Pulse("15N", 180, "x"),
            Delay("1/(4*J_NH)"),
            Pulse("1H", 90, "y"), Pulse("15N", 90, "x"),
            Select({"15N": [1, -1]}),
            Evolve(dim=2, refocus=["1H"]),
            Delay("1/(4*J_NCO)"), Pulse("15N", 180, "x"), Pulse("13C", 180, "x"),
            Delay("1/(4*J_NCO)"),
            Pulse("15N", 90, "x"), Pulse("13C", 90, "x"),
            Select({"13C": [1, -1]}),
            Evolve(dim=1, refocus=["1H", "15N"]),
            Pulse("13C", 90, "x"), Pulse("15N", 90, "x"),
            Delay("1/(4*J_NCO)"), Pulse("15N", 180, "x"), Pulse("13C", 180, "x"),
            Delay("1/(4*J_NCO)"),
            Pulse("15N", 90, "y"), Pulse("1H", 90, "x"),
            Delay("1/(4*J_NH)"), Pulse("1H", 180, "x"), Pulse("15N", 180, "x"),
            Delay("1/(4*J_NH)"),
            Acquire("1H", 0, decouple=["15N"]),
        ],
        [Dimension("1H", 0), Dimension("13C", 1), Dimension("15N", 2)],
        description="3D HNCO backbone triple-resonance",
    )


@register("hnca", category="3D")
def hnca(**_) -> Sequence:
    """3D HNCA: amide H/N to the intra- and inter-residue alpha carbon."""
    s = hnco()
    for e in s.events:
        if isinstance(e, Delay):
            e.duration = str(e.duration).replace("J_NCO", "J_NCA")
    s.name = "hnca"
    s.description = "3D HNCA backbone triple-resonance"
    return s


@register("noesyhsqchsqc", aliases=("noesy4d", "hsqcnoesyhsqc"), category="4D")
def noesyhsqchsqc(mixing="tau_m", nuc_a: str = "13C", nuc_b: str = "15N", **_) -> Sequence:
    """4D HSQC-NOESY-HSQC: both NOE partners resolved by their own heteronucleus.

    Four dimensions exist because in 3D the two proton shifts still
    collide.  This is where non-uniform sampling stops being optional --
    which is precisely the acquisition problem worth optimising against a
    simulation.
    """
    return Sequence(
        "noesyhsqchsqc", ["1H", nuc_a, nuc_b],
        [
            Pulse("1H", 90, "x"),
            Delay("1/(4*J_CH)"), Pulse("1H", 180, "x"), Pulse(nuc_a, 180, "x"),
            Delay("1/(4*J_CH)"),
            Pulse("1H", 90, "y"), Pulse(nuc_a, 90, "x"),
            Select({nuc_a: [1, -1]}),
            Evolve(dim=3, refocus=["1H"]),
            Pulse(nuc_a, 90, "x"), Pulse("1H", 90, "x"),
            Delay("1/(4*J_CH)"), Pulse("1H", 180, "x"), Pulse(nuc_a, 180, "x"),
            Delay("1/(4*J_CH)"),
            Evolve(dim=2),
            Pulse("1H", 90, "x"), Purge(), Mixing("noe", mixing), Pulse("1H", 90, "x"),
            Delay("1/(4*J_NH)"), Pulse("1H", 180, "x"), Pulse(nuc_b, 180, "x"),
            Delay("1/(4*J_NH)"),
            Pulse("1H", 90, "y"), Pulse(nuc_b, 90, "x"),
            Select({nuc_b: [1, -1]}),
            Evolve(dim=1, refocus=["1H"]),
            Pulse(nuc_b, 90, "x"), Pulse("1H", 90, "x"),
            Delay("1/(4*J_NH)"), Pulse("1H", 180, "x"), Pulse(nuc_b, 180, "x"),
            Delay("1/(4*J_NH)"),
            Acquire("1H", 0, decouple=[nuc_b]),
        ],
        [Dimension("1H", 0), Dimension(nuc_b, 1), Dimension("1H", 2), Dimension(nuc_a, 3)],
        description="4D HSQC-NOESY-HSQC",
    )
