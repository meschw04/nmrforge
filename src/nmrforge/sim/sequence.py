"""A declarative data model for pulse sequences.

The goal is that *every* experiment -- from a 1D pulse-acquire to a 4D
HCC(CO)NH -- is a list of events plus a description of its dimensions, not
a hand-written simulation routine.  Adding an experiment then means adding
data, and the simulator never changes.

An event list is read left to right.  Durations may be numbers (seconds)
or strings naming a parameter, optionally as a simple arithmetic
expression over parameters (``"1/(2*J_CH)"``), resolved at build time
against the sequence's parameter dictionary.

Example: a gradient-selected HSQC in full::

    Sequence(
        name="hsqc",
        channels=["1H", "13C"],
        dimensions=[Dimension("13C", index=1), Dimension("1H", index=0)],
        events=[
            Pulse("1H", 90, "x"),
            Delay("1/(4*J_CH)"), Pulse("1H", 180, "x"), Pulse("13C", 180, "x"),
            Delay("1/(4*J_CH)"),
            Pulse("1H", 90, "y"), Pulse("13C", 90, "x"),
            Select({"13C": [-1]}),
            Evolve(dim=1, refocus=["1H"]),
            Pulse("13C", 90, "x"), Pulse("1H", 90, "x"),
            Delay("1/(4*J_CH)"), Pulse("1H", 180, "x"), Pulse("13C", 180, "x"),
            Delay("1/(4*J_CH)"),
            Acquire("1H", dim=0, decouple=["13C"]),
        ],
    )
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Literal

__all__ = [
    "Event", "Pulse", "Delay", "Evolve", "Acquire", "Select", "Mixing",
    "Decouple", "Purge", "Dimension", "Sequence", "resolve",
]

PHASES = {"x": 0.0, "y": 90.0, "-x": 180.0, "-y": 270.0,
          "X": 0.0, "Y": 90.0, "_x": 180.0, "_y": 270.0}

_ALLOWED_NAMES = {
    "pi": math.pi, "sqrt": math.sqrt, "abs": abs, "min": min, "max": max,
}


def resolve(value, params: dict) -> float:
    """Resolve a duration/angle that may be a number, a parameter name, or an expression.

    Expressions are evaluated with a restricted namespace containing only
    the sequence parameters and a few maths helpers -- no builtins.
    """
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    expr = str(value).strip()
    if expr in params:
        return float(params[expr])
    if not re.fullmatch(r"[A-Za-z0-9_+\-*/(). ]+", expr):
        raise ValueError(f"unsafe or unparseable duration expression: {expr!r}")
    ns = {**_ALLOWED_NAMES, **{k: float(v) for k, v in params.items()
                              if isinstance(v, (int, float))}}
    try:
        return float(eval(expr, {"__builtins__": {}}, ns))  # noqa: S307 - restricted ns
    except Exception as exc:
        raise ValueError(
            f"could not evaluate {expr!r}; available parameters: {sorted(ns)}"
        ) from exc


def resolve_phase(phase, params: dict) -> float:
    """Phase in radians from 'x'/'y'/'-x'/'-y', degrees, or an expression."""
    if isinstance(phase, str) and phase in PHASES:
        return math.radians(PHASES[phase])
    return math.radians(resolve(phase, params))


# ---------------------------------------------------------------------------
# events
# ---------------------------------------------------------------------------


@dataclass
class Event:
    """Base class for sequence events."""

    def describe(self, params: dict | None = None) -> str:  # pragma: no cover
        return self.__class__.__name__.lower()


@dataclass
class Pulse(Event):
    """A radiofrequency pulse on one channel.

    ``flip`` is the nutation angle in degrees.  By default the pulse is
    treated as an ideal hard pulse: instantaneous, non-selective within the
    channel, and perfectly on-resonance.  Give ``nutation_hz`` to simulate a
    pulse of finite length (offset effects and coupling evolution during the
    pulse are then included), or ``selective`` to restrict it to a subset of
    spins, which is how selective 1D TOCSY/NOESY and band-selective
    experiments are built.
    """

    channel: str
    flip: float | str = 90.0
    phase: float | str = "x"
    nutation_hz: float | None = None
    selective: tuple[float, float] | list[int] | None = None  # ppm window or spin indices
    label: str = ""

    def describe(self, params=None) -> str:
        return f"{self.flip}({self.phase}) on {self.channel}"


@dataclass
class Delay(Event):
    """A fixed period of free evolution."""

    duration: float | str = 0.0
    decouple: list[str] = field(default_factory=list)
    label: str = ""

    def describe(self, params=None) -> str:
        return f"delay {self.duration}"


@dataclass
class Evolve(Event):
    """An incremented evolution period: this is what creates a dimension.

    ``dim`` indexes into the sequence's ``dimensions``.

    ``refocus`` names the channels that receive a 180 deg pulse at the
    midpoint of the period.  Everything else follows from the physics of a
    spin echo and is derived by the simulator, not specified by hand:

    * the offset of every spin on a pulsed channel is refocused;
    * a coupling is refocused when *exactly one* of its two partners is
      pulsed, and survives when both are (or neither is).

    That single rule gives the right answer for every case.  Pulsing 1H
    during a 13C evolution period removes the 1J(CH) splitting but leaves
    13C-13C couplings, as in HSQC.  Pulsing 1H during a 1H evolution period
    removes the shifts but leaves the homonuclear couplings, which is
    exactly what a 2D J-resolved experiment is.

    ``decouple`` is different and stronger: it removes a channel's offset
    *and* all of its couplings, modelling broadband decoupling.

    ``constant_time`` turns the period into a constant-time evolution of the
    given total length, in which J evolution is fixed and only the chemical
    shift is modulated.
    """

    dim: int = 1
    refocus: list[str] = field(default_factory=list)
    decouple: list[str] = field(default_factory=list)
    constant_time: float | str | None = None
    scale: float = 1.0  # e.g. 0.5 for a folded/scaled evolution
    label: str = ""

    def describe(self, params=None) -> str:
        return f"t{self.dim}" + (" (CT)" if self.constant_time else "")


@dataclass
class Acquire(Event):
    """Detection.  The last event of every sequence."""

    channel: str = "1H"
    dim: int = 0
    decouple: list[str] = field(default_factory=list)
    detect: Literal["+", "-"] = "+"
    label: str = ""

    def describe(self, params=None) -> str:
        d = f" {{{','.join(self.decouple)}}}" if self.decouple else ""
        return f"acquire {self.channel} as t{self.dim}{d}"


@dataclass
class Select(Event):
    """Coherence-pathway selection.

    ``orders`` maps a channel name to the coherence orders retained on that
    channel; the key ``"total"`` selects on the sum over all channels.  This
    is the idealised limit of a phase cycle or a gradient pair, and it is
    both exact and far cheaper than simulating either literally -- a 16-step
    phase cycle costs 16 simulations, this costs one mask.

    Give a list with more than one order (e.g. ``[-2, 2]``) for the
    echo/anti-echo pair that produces a phase-sensitive indirect dimension.
    """

    orders: dict[str, list[int]] = field(default_factory=dict)
    label: str = ""

    def describe(self, params=None) -> str:
        return "select " + ", ".join(f"p({k})={v}" for k, v in self.orders.items())


@dataclass
class Purge(Event):
    """Destroy all transverse magnetisation (a z-filter / purge gradient)."""

    keep_zero_quantum: bool = False
    label: str = ""


@dataclass
class Mixing(Event):
    """A mixing period that transfers magnetisation.

    ``kind``:
        ``"isotropic"``  -- TOCSY: a Hartmann-Hahn spin lock under which
        chemical shifts are suppressed and ``J I.I`` drives relayed transfer.
        ``"noe"``        -- NOESY: longitudinal cross-relaxation via the
        Solomon equations, using internuclear distances.
        ``"roe"``        -- ROESY: rotating-frame cross-relaxation, same
        machinery with the rotating-frame spectral densities.
        ``"exchange"``   -- chemical exchange with a user-supplied rate matrix.
        ``"hartmann-hahn"`` -- heteronuclear cross polarisation.
    """

    kind: Literal["isotropic", "noe", "roe", "exchange", "hartmann-hahn"] = "isotropic"
    duration: float | str = 0.0
    channel: str | None = None
    spin_lock_hz: float | None = None
    label: str = ""

    def describe(self, params=None) -> str:
        return f"{self.kind} mixing {self.duration}"


@dataclass
class Decouple(Event):
    """Turn broadband decoupling on or off on a channel (affects later events)."""

    channels: list[str] = field(default_factory=list)
    on: bool = True
    label: str = ""


# ---------------------------------------------------------------------------
# dimensions and sequences
# ---------------------------------------------------------------------------


@dataclass
class Dimension:
    """One spectral dimension.

    ``index`` 0 is always the directly detected dimension; 1, 2, ... are
    indirect dimensions in the order they are incremented.

    ``quadrature`` controls how a phase-sensitive indirect dimension is
    built: ``"states"`` / ``"states-tppi"`` acquire a cosine- and a
    sine-modulated dataset, ``"echo-antiecho"`` acquires the two coherence
    orders separately, and ``"magnitude"`` takes the absolute value (what a
    classic magnitude-mode COSY does).
    """

    nucleus: str
    index: int = 0
    label: str = ""
    sweep_ppm: tuple[float, float] | None = None  # (low, high); auto if None
    points: int = 0  # 0 -> chosen automatically
    quadrature: Literal["states", "states-tppi", "echo-antiecho", "magnitude", "tppi"] = "states"
    carrier_ppm: float | None = None
    #: Display unit for this axis.  Almost every axis is in ppm, but a
    #: J-resolved or DOSY indirect dimension is not a chemical shift axis at
    #: all and is meaningless in ppm.
    unit: Literal["ppm", "hz"] = "ppm"

    @property
    def is_direct(self) -> bool:
        return self.index == 0


@dataclass
class Sequence:
    """A complete pulse sequence."""

    name: str
    channels: list[str]
    events: list[Event]
    dimensions: list[Dimension] = field(default_factory=list)
    parameters: dict = field(default_factory=dict)
    description: str = ""
    references: list[str] = field(default_factory=list)
    #: Extra couplings to consider "active" for this experiment, e.g. HMBC
    #: is built around long-range couplings that HSQC deliberately suppresses.
    notes: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.dimensions:
            acq = [e for e in self.events if isinstance(e, Acquire)]
            nuc = acq[0].channel if acq else self.channels[0]
            self.dimensions = [Dimension(nuc, index=0)]
        self.dimensions = sorted(self.dimensions, key=lambda d: d.index)

    @property
    def ndim(self) -> int:
        return len(self.dimensions)

    @property
    def acquire(self) -> Acquire:
        for e in reversed(self.events):
            if isinstance(e, Acquire):
                return e
        raise ValueError(f"sequence {self.name!r} has no Acquire event")

    def dimension(self, index: int) -> Dimension:
        for d in self.dimensions:
            if d.index == index:
                return d
        raise KeyError(f"sequence {self.name!r} has no dimension {index}")

    def with_params(self, **kwargs) -> Sequence:
        from dataclasses import replace as _replace

        return _replace(self, parameters={**self.parameters, **kwargs})

    def required_isotopes(self) -> list[str]:
        out: list[str] = []
        for c in self.channels:
            if c not in out:
                out.append(c)
        return out

    def pretty(self, params: dict | None = None) -> str:
        p = {**self.parameters, **(params or {})}
        lines = [f"{self.name}  ({self.ndim}D, channels: {', '.join(self.channels)})"]
        if self.description:
            lines.append(f"  {self.description}")
        for d in self.dimensions:
            lines.append(f"  dim {d.index}: {d.nucleus} ({d.quadrature})")
        lines.append("  events:")
        for i, e in enumerate(self.events):
            lines.append(f"    {i:>3}. {e.describe(p)}")
        return "\n".join(lines)

    def __repr__(self) -> str:  # pragma: no cover
        return f"Sequence({self.name!r}, {self.ndim}D, {len(self.events)} events)"
