"""The spin-dynamics simulator.

The engine works in the *eigenbasis of each evolution period* rather than
stepping a time-domain FID.  Walking the sequence produces a tree: each
incremented evolution period splits the density operator into its
eigen-coherences, each of which carries one frequency in that dimension and
propagates onward independently.  At detection, the remaining density
operator is decomposed once more against the detection operator.  What
falls out is an exact analytic list of nD transitions.

This buys three things over stepping an FID:

* **Dimensionality is free.**  A 4D experiment is four levels of recursion,
  not a quadruply nested acquisition loop.  There is no ``t1`` grid to
  choose and no truncation wiggles to apodise away.
* **Pruning is principled.**  A branch whose amplitude is already negligible
  cannot contribute to any later dimension, so it is dropped at the point
  it appears rather than being propagated and then thresholded.
* **Every peak is assigned.**  A transition remembers the eigenstate pair
  that produced it in every dimension.

The cost is that genuinely time-dependent effects during an incremented
period -- relaxation that is not exponential, evolution under a shaped
pulse train -- have to be folded in as per-coherence decay rates rather
than simulated literally.  :class:`TimeDomainSimulator` exists for those
cases and is used to validate this engine.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from ..core.nuclei import field_from_proton_frequency, get_isotope
from ..core.spin_system import SpinSystem
from .coherence import Stack, channel_m_values, group_by_m
from .hamiltonian import HamiltonianBuilder
from .linalg import eigh as _eigh_backend
from .linalg import expm_herm as _expm_backend
from .operators import SpinOperators, single_spin_operators
from .peaks import PeakList
from .sequence import (
    Acquire,
    Decouple,
    Delay,
    Dimension,
    Evolve,
    Mixing,
    Pulse,
    Purge,
    Select,
    Sequence,
    resolve,
    resolve_phase,
)

__all__ = ["SimulationConfig", "Simulator", "simulate"]

TWO_PI = 2.0 * np.pi


@dataclass
class SimulationConfig:
    """Everything about the spectrometer and the numerics.

    Parameters
    ----------
    field_mhz:
        Spectrometer 1H frequency in MHz (400, 600, 900, ...).
    carriers_ppm:
        Transmitter position per nucleus.  Defaults to the middle of the
        usual window for that nucleus, which keeps offsets small and makes
        the ideal-pulse approximation better.
    linewidth_hz:
        Default Lorentzian FWHM, per nucleus or a single number for all.
    temperature:
        Kelvin, used for equilibrium populations.
    amplitude_threshold:
        Branches weaker than this fraction of the strongest branch at the
        same level are discarded.  Lower it if weak long-range cross peaks
        go missing; raise it for speed.
    max_branches:
        Safety valve on the number of coherence branches carried through
        any one evolution period.
    tau_c:
        Rotational correlation time in seconds, for NOE/ROE mixing.
    """

    field_mhz: float = 400.0
    carriers_ppm: dict[str, float] = field(default_factory=dict)
    linewidth_hz: float | dict[str, float] = 1.0
    temperature: float = 298.15
    amplitude_threshold: float = 1e-5
    max_branches: int = 200_000
    tau_c: float = 100e-12
    weak_coupling: str | bool = "auto"
    #: Where the heavy eigendecompositions run: ``"auto"`` uses a GPU when
    #: one is present, ``"cpu"`` forces numpy.  See
    #: :mod:`nmrforge.sim.linalg` for why this is worth a tenfold speedup
    #: even in full double precision.
    device: str = "auto"
    #: Matrix elements of the detection operator below this fraction of the
    #: largest one are not transitions.  Formally every element is nonzero;
    #: in a weakly coupled system all but a few are vanishing.
    detection_threshold: float = 1e-9
    #: Frequencies closer than this are treated as one line.  It fuses
    #: degenerate coherence branches, which is what keeps 3D and 4D
    #: experiments tractable; make it much smaller than any linewidth.
    frequency_bin_hz: float = 1e-4
    #: Roughly how many complex numbers to hold at once during detection.
    #: Lower it on a memory-constrained machine; it does not change results.
    detection_block: int = 4_000_000
    detect: str = "-"  # detection operator: sum of I- picks out I+ coherence
    #: Zero-order receiver phase, degrees.  The default of -90 is the
    #: convention that makes a plain 90x pulse-acquire come out as pure
    #: positive absorption, which is how a spectrum is always displayed.
    receiver_phase: float = -90.0

    #: Default carrier positions, ppm.  These are the middle of the range a
    #: chemist actually uses, not the reference position.
    DEFAULT_CARRIERS = {
        "1H": 5.0, "13C": 100.0, "15N": 120.0, "19F": -120.0, "31P": 0.0,
        "11B": 0.0, "29Si": 0.0, "17O": 100.0, "77Se": 400.0, "2H": 5.0,
    }

    @property
    def field_tesla(self) -> float:
        return field_from_proton_frequency(self.field_mhz)

    def carrier(self, nucleus: str) -> float:
        if nucleus in self.carriers_ppm:
            return float(self.carriers_ppm[nucleus])
        return float(self.DEFAULT_CARRIERS.get(nucleus, 0.0))

    def all_carriers(self, nuclei) -> dict[str, float]:
        return {n: self.carrier(n) for n in nuclei}

    def width(self, nucleus: str) -> float:
        if isinstance(self.linewidth_hz, dict):
            return float(self.linewidth_hz.get(nucleus, 1.0))
        return float(self.linewidth_hz)


# ---------------------------------------------------------------------------
# compiled representation
# ---------------------------------------------------------------------------


@dataclass
class _Segment:
    """A run of non-incremented events, plus the evolution period that ends it."""

    events: list
    terminator: Evolve | Acquire


class Simulator:
    """Simulate a pulse sequence on a spin system."""

    def __init__(self, system: SpinSystem, config: SimulationConfig | None = None):
        self.system = system
        self.config = config or SimulationConfig()
        self.ops = SpinOperators(system.isotopes)
        nuclei = [iso.name for iso in system.distinct_isotopes()]
        self.carriers = self.config.all_carriers(nuclei)
        self.hb = HamiltonianBuilder(
            system,
            self.config.field_tesla,
            self.carriers,
            weak_coupling=self.config.weak_coupling,
            operators=self.ops,
        )
        from .linalg import set_device

        set_device(self.config.device)
        self._eig_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        self._group_cache: dict[str | None, tuple] = {}
        # Pulse and delay propagators recur constantly -- an HSQC applies the
        # same 90 deg proton pulse four times and the same 1/(4J) delay four
        # times -- and each one costs an eigendecomposition of the full
        # Hamiltonian.  Caching them is the difference between seventeen
        # matrix diagonalisations and four.
        self._prop_cache: dict[tuple, np.ndarray] = {}

    # -- public -----------------------------------------------------------

    def run(self, sequence: Sequence, params: dict | None = None, **kwargs) -> PeakList:
        """Simulate ``sequence`` and return an nD peak list."""
        p = {**sequence.parameters, **(params or {}), **kwargs}
        seq = _apply_quadrature(sequence)
        segments = _compile(seq)
        n_indirect = sum(1 for g in segments if isinstance(g.terminator, Evolve))

        state = Stack.from_operator(_densify(self.hb.equilibrium()))
        remaining = n_indirect
        for seg in segments:
            state = self._apply_events(state, seg.events, p)
            if isinstance(seg.terminator, Evolve):
                remaining -= 1
                # Fusing branches only pays off if another evolution period
                # follows; before detection the peak binning does the same
                # job without the padding.
                state = self._split_evolution(state, seg.terminator, p,
                                              fuse=remaining > 0)
            if len(state) == 0:
                break
        return self._finalize(state, seq, n_indirect + 1)

    # -- evolution --------------------------------------------------------

    def _split_evolution(self, state: Stack, ev: Evolve, params,
                         fuse: bool = False) -> Stack:
        """Decompose the state into eigen-coherences of the evolution Hamiltonian.

        Each surviving matrix element becomes its own branch carrying one
        frequency in this dimension.  Amplitudes for all ``d^2`` elements are
        computed first and thresholded, so only the branches that matter are
        ever materialised as vectors.
        """
        h = self._evolution_hamiltonian(ev, params)
        w, v = self._eigh(h, ("evolve", id(ev)))
        freq = (w[:, None] - w[None, :]) / TWO_PI * ev.scale

        d = v.shape[0]
        block = max(1, int(self.config.detection_block / max(d * d, 1)))
        parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        peak = 0.0
        for sl, chunk in state.chunks(block):
            if chunk.dense is not None:
                amp = v.conj().T @ chunk.dense @ v  # (nb, d, d)
            else:
                ke = chunk.projected(v, "ket")
                be = chunk.projected(v, "bra")
                amp = np.einsum("bt,bta,btc->bac", chunk.coef, ke, be.conj(),
                                optimize=True)
            peak = max(peak, float(np.abs(amp).max(initial=0.0)))
            thr = self.config.amplitude_threshold * (peak or 1.0)
            b, a, c = np.nonzero(np.abs(amp) > thr)
            if len(b):
                parts.append((b + sl.start, a, c, amp[b, a, c]))
            del amp
        if not parts:
            return state.empty()
        bi = np.concatenate([p[0] for p in parts])
        ai = np.concatenate([p[1] for p in parts])
        ci = np.concatenate([p[2] for p in parts])
        vals = np.concatenate([p[3] for p in parts])
        keep = np.abs(vals) > self.config.amplitude_threshold * (peak or 1.0)
        bi, ai, ci, vals = bi[keep], ai[keep], ci[keep], vals[keep]
        if len(bi) == 0:
            return state.empty()
        if len(bi) > self.config.max_branches:
            keep = np.argsort(-np.abs(vals))[: self.config.max_branches]
            warnings.warn(
                f"evolution period t{ev.dim} produced {len(bi)} coherence branches; "
                f"keeping the strongest {self.config.max_branches}. Weak cross peaks "
                "may be missing -- raise max_branches or amplitude_threshold.",
                RuntimeWarning, stacklevel=3,
            )
            bi, ai, ci, vals = bi[keep], ai[keep], ci[keep], vals[keep]

        coef = vals.reshape(-1, 1)
        freqs = np.column_stack([state.freqs[bi], freq[ai, ci]])
        # Every branch is one eigen-coherence of the same Hamiltonian, so
        # keep them as indices into the shared eigenvector matrix rather
        # than materialising a quarter of a million explicit vectors, then
        # fuse the ones that will land on the same peak.
        out = Stack(coef, None, None, freqs,
                    ket_idx=ai.reshape(-1, 1), bra_idx=ci.reshape(-1, 1),
                    basis_k=v, basis_b=v)
        if fuse:
            out = out.group_by_frequency(self.config.frequency_bin_hz)
        return out

    def _evolution_hamiltonian(self, ev: Evolve, params):
        """Hamiltonian in force during an incremented evolution period.

        A 180 deg pulse on a set of channels inverts those spins halfway
        through, which over the whole period refocuses their offsets and any
        coupling to a partner that was *not* inverted.  Couplings with both
        partners inverted are untouched.  This is derived here rather than
        hard-coded per experiment.
        """
        n = self.system.n_spins
        decouple = set(ev.decouple)
        pulsed_channels = set(ev.refocus)
        pulsed = np.array(
            [self.system.spins[i].isotope.name in pulsed_channels for i in range(n)]
        )
        live = [i for i in range(n) if self.system.spins[i].isotope.name not in decouple]
        off = self.hb.offsets.copy()
        for i in range(n):
            if pulsed[i] or self.system.spins[i].isotope.name in decouple:
                off[i] = 0.0
        mask = ~(pulsed[:, None] ^ pulsed[None, :])
        # Inside a spin echo the period is described by the average of the
        # Hamiltonian and its 180-degree-conjugated partner.  That average is
        # only the true propagator where the two commute, which for a
        # homonuclear pair with both partners inverted means dropping the
        # flip-flop part of the coupling.  Keeping the full bilinear form
        # here would be worse than useless: with the offsets refocused the
        # spins would look magnetically equivalent and the coupling would
        # vanish from the spectrum entirely, which is not what a J-resolved
        # experiment shows.  Genuinely strongly coupled pairs therefore lose
        # their second-order echo artefacts; see docs/limitations.md.
        weak_pairs = pulsed[:, None] & pulsed[None, :]
        if ev.constant_time is not None:
            h = self.hb.zeeman(off)
        else:
            h = self.hb.zeeman(off) + self.hb.j_coupling(
                only_spins=live, mask=mask, weak_pairs=weak_pairs
            )
            if self.system.dipolar is not None:
                h = h + self.hb.dipolar()
        return _densify(h)

    # -- fixed blocks -----------------------------------------------------

    def _apply_events(self, state: Stack, events, params) -> Stack:
        decoupled: set[str] = set()
        for e in events:
            if len(state) == 0:
                return state
            if isinstance(e, Pulse):
                u = self._pulse_propagator(e, params)
                state = state.conjugate(u) if u is not None else state
            elif isinstance(e, Delay):
                u = self._delay_propagator(e, params, decoupled)
                state = state.conjugate(u) if u is not None else state
            elif isinstance(e, Select):
                state = self._select(state, e)
            elif isinstance(e, Purge):
                state = self._purge(state, e)
            elif isinstance(e, Mixing):
                state = self._mixing(state, e, params)
            elif isinstance(e, Decouple):
                decoupled = (decoupled | set(e.channels)) if e.on else (decoupled - set(e.channels))
            else:
                raise TypeError(f"unhandled event type {type(e).__name__}")
        return state

    def _pulse_propagator(self, p: Pulse, params):
        flip = np.radians(resolve(p.flip, params))
        if flip == 0.0:
            return None
        phase = resolve_phase(p.phase, params)
        spins = self._pulse_spins(p)
        if not spins:
            return None
        key = ("pulse", tuple(spins), round(flip, 12), round(phase, 12),
               p.nutation_hz, p.channel)
        if key in self._prop_cache:
            return self._prop_cache[key]
        u = self._build_pulse(p, flip, phase, spins)
        self._prop_cache[key] = u
        return u

    def _build_pulse(self, p: Pulse, flip, phase, spins):
        if p.nutation_hz:
            # Finite pulse: offsets and couplings evolve during it, so the
            # rotation is imperfect off-resonance -- which is the point.
            duration = np.degrees(flip) / 360.0 / p.nutation_hz
            h = _densify(self.hb.free()) + _densify(
                self.hb.rf(p.channel, p.nutation_hz, phase)
            )
            return _expm_herm(h, duration)
        return _hard_pulse(self.ops, spins, flip, phase)

    def _pulse_spins(self, p: Pulse) -> list[int]:
        spins = self.ops.channel_spins(get_isotope(p.channel).name)
        if p.selective is None:
            return spins
        if isinstance(p.selective, (list, tuple)) and p.selective and isinstance(
            p.selective[0], (int, np.integer)
        ):
            return [i for i in spins if i in set(p.selective)]
        lo, hi = sorted(p.selective)
        return [i for i in spins if lo <= self.system.spins[i].shift <= hi]

    def _delay_propagator(self, d: Delay, params, decoupled: set[str]):
        t = resolve(d.duration, params)
        if t == 0.0:
            return None
        dec = tuple(sorted(set(d.decouple) | decoupled))
        key = ("delay", dec, round(t, 15))
        if key in self._prop_cache:
            return self._prop_cache[key]
        # reuse the cached eigendecomposition rather than rebuilding H
        w, v = self._free_eig(dec)
        u = (v * np.exp(-1j * w * t)) @ v.conj().T
        self._prop_cache[key] = u
        return u

    def _free_eig(self, decouple: tuple):
        key = ("free-eig", decouple)
        if key not in self._eig_cache:
            h = _densify(self.hb.free(decouple=list(decouple)))
            self._eig_cache[key] = _eigh_backend(h)
        return self._eig_cache[key]

    # -- coherence selection ----------------------------------------------

    def _groups(self, channel: str | None):
        if channel not in self._group_cache:
            m = channel_m_values(self.system.isotopes, channel)
            self._group_cache[channel] = group_by_m(m)
        return self._group_cache[channel]

    def _select(self, state: Stack, s: Select) -> Stack:
        channels = list(s.orders)
        keys = []
        for ch in channels:
            name = None if ch == "total" else get_isotope(ch).name
            vals, groups = self._groups(name)
            keys.append((vals, groups, set(s.orders[ch])))
        # build a joint partition over all constrained channels
        joint: dict[tuple, list[int]] = {}
        dim = self.ops.dim
        per_state = []
        for _vals, groups, _orders in keys:
            lab = np.empty(dim, int)
            for gi, g in enumerate(groups):
                lab[g] = gi
            per_state.append(lab)
        labels = list(zip(*per_state, strict=True)) if per_state else [()] * dim
        for i, lab in enumerate(labels):
            joint.setdefault(lab, []).append(i)
        keys_list = list(joint)
        groups_j = [np.array(joint[k]) for k in keys_list]
        allowed = []
        for gi, ka in enumerate(keys_list):
            for gj, kb in enumerate(keys_list):
                ok = True
                for c, (vals, _g, orders) in enumerate(keys):
                    p = vals[ka[c]] - vals[kb[c]]
                    if not any(abs(p - o) < 1e-9 for o in orders):
                        ok = False
                        break
                if ok:
                    allowed.append((gi, gj))
        return state.mask(groups_j, allowed)

    def _purge(self, state: Stack, p: Purge) -> Stack:
        vals, groups = self._groups(None)
        allowed = [(i, i) for i in range(len(groups))]
        return state.mask(groups, allowed)

    # -- mixing -----------------------------------------------------------

    def _mixing(self, state: Stack, m: Mixing, params) -> Stack:
        tau = resolve(m.duration, params)
        if m.kind in ("isotropic", "hartmann-hahn"):
            h = _densify(self.hb.isotropic_mixing(
                m.channel if m.kind == "isotropic" else None, m.spin_lock_hz))
            return state.conjugate(_expm_herm(h, tau))
        if m.kind in ("noe", "roe", "exchange"):
            # cross relaxation is not a unitary, so this branch falls back to
            # dense operators; a purge has normally just collapsed the state
            from .relaxation import apply_cross_relaxation, apply_exchange

            dense = state.to_dense()
            out = np.empty_like(dense)
            for i in range(dense.shape[0]):
                if m.kind == "exchange":
                    out[i] = apply_exchange(self, dense[i], tau,
                                            params.get("exchange_matrix"))
                else:
                    # each row is one t1 branch: only the t1-encoded part
                    # survives into the spectrum (see apply_cross_relaxation)
                    out[i] = apply_cross_relaxation(
                        self, dense[i], tau, rotating_frame=(m.kind == "roe"),
                        recover=False,
                    )
            # the operator is no longer a sum of rank-one terms, so the
            # explicit vectors are dropped and the dense form carries on
            return Stack(np.ones((len(out), 1), complex), None, None,
                         state.freqs, dense=out)
        raise ValueError(f"unknown mixing kind {m.kind!r}")

    # -- detection --------------------------------------------------------

    def _finalize(self, state: Stack, sequence: Sequence, ndim: int) -> PeakList:
        acq = sequence.acquire
        iso = get_isotope(acq.channel).name
        spins = self.ops.channel_spins(iso)
        dims = sequence.dimensions
        dim_by_index = {d.index: d for d in dims}
        nuclei = [dim_by_index.get(i, Dimension(acq.channel, i)).nucleus for i in range(ndim)]
        bases = [
            abs(get_isotope(n.removeprefix("DQ-")).gamma_mhz_per_t) * self.config.field_tesla
            * (2.0 if n.startswith("DQ-") else 1.0)
            for n in nuclei
        ]
        carriers = [self.config.carrier(n.removeprefix("DQ-")) for n in nuclei]
        units = [dim_by_index[i].unit if i in dim_by_index else "ppm" for i in range(ndim)]
        meta = {
            "sequence": sequence.name,
            "field_mhz": self.config.field_mhz,
            "system": self.system.name,
            "quadrature": [
                dim_by_index[i].quadrature if i in dim_by_index else "states"
                for i in range(ndim)
            ],
        }
        if not spins:
            raise ValueError(
                f"sequence {sequence.name!r} detects {acq.channel} but the spin "
                f"system contains no {acq.channel} spins"
            )
        empty = PeakList(np.zeros((0, ndim)), np.zeros(0, complex), nuclei=nuclei,
                         base_frequencies=bases, carriers_ppm=carriers, units=units,
                         metadata={**meta, "empty": True})
        if len(state) == 0:
            return empty

        w, v = self._eigh(
            _densify(self.hb.free(decouple=list(acq.decouple))),
            ("acq", tuple(sorted(acq.decouple)), acq.channel),
        )
        comp = "m" if self.config.detect == "-" else "p"
        d_e = v.conj().T @ _densify(self.ops.sum_op(comp, spins)) @ v
        # In the eigenbasis of a coupled Hamiltonian the detection operator
        # is formally dense, so an absolute cutoff keeps ~d^2 "transitions",
        # almost all of them numerical dust.  The cutoff has to be relative:
        # a pair contributes at most |rho|max * |D[d,c]|, so anything far
        # below the largest matrix element cannot reach the amplitude
        # threshold and is not a transition at all.
        d_max = float(np.abs(d_e).max(initial=0.0))
        if d_max == 0.0:
            return empty
        d_cut = max(self.config.detection_threshold * d_max, 1e-14)
        dd, cc = np.nonzero(np.abs(d_e) > d_cut)  # d_e[dd, cc]
        if len(cc) == 0:
            return empty
        dvals = d_e[dd, cc]
        f_direct = (w[cc] - w[dd]) / TWO_PI

        # Detection is worked through in blocks of branches, and each block
        # is collapsed onto a frequency grid before the next is started.
        # A coupled spin system produces enormous numbers of exactly
        # degenerate transitions -- millions for a nine-spin HSQC, against
        # the dozen lines a spectrometer would show -- so binning as we go
        # bounds both the memory and the size of the answer without
        # approximating anything: degenerate amplitudes simply add.
        # Indirect frequencies are stacked in the order the sequence reaches
        # its evolution periods, but dimensions are labelled by Evolve.dim.
        # A sequence that evolves t2 before t1 (NOESY-HSQC does) would
        # otherwise put each dimension's frequencies under another's
        # nucleus. Column k of the result is dimension k.
        order = [0] + [e.dim for e in sequence.events if isinstance(e, Evolve)]
        to_dim = np.argsort(order)
        widths = np.array([self.config.width(n.removeprefix("DQ-")) for n in nuclei])
        bin_hz = np.maximum(widths / 200.0, 1e-9)
        block = max(1, int(self.config.detection_block / max(len(cc), 1)))
        key_parts: list[np.ndarray] = []
        val_parts: list[np.ndarray] = []
        peak_amp = 0.0

        for _sl, chunk in state.chunks(block):
            if chunk.dense is not None:
                rho_e = np.einsum("ij,bjk,kl->bil", v.conj().T, chunk.dense, v,
                                  optimize=True)
                amps = rho_e[:, cc, dd] * dvals[None, :]
            else:
                ke = chunk.projected(v, "ket", cc)
                be = chunk.projected(v, "bra", dd)
                amps = np.einsum("bt,btp,btp->bp", chunk.coef, ke, be.conj(),
                                 optimize=True) * dvals[None, :]
            peak_amp = max(peak_amp, float(np.abs(amps).max(initial=0.0)))
            thr = max(self.config.amplitude_threshold * peak_amp, 1e-14)
            bi, pi = np.nonzero(np.abs(amps) > thr)
            if len(bi) == 0:
                continue
            f_all = np.column_stack([f_direct[pi], chunk.freqs[bi]])[:, to_dim]
            keys = np.round(f_all / bin_hz).astype(np.int64)
            k, vals = _bin_sum(keys, amps[bi, pi])
            key_parts.append(k)
            val_parts.append(vals)
            del amps

        if not key_parts:
            return empty
        keys, amplitudes = _bin_sum(np.vstack(key_parts), np.concatenate(val_parts))
        keep = np.abs(amplitudes) > self.config.amplitude_threshold * (
            np.abs(amplitudes).max() or 1.0
        )
        phase_factor = np.exp(1j * np.radians(self.config.receiver_phase))
        pl = PeakList(
            frequencies=keys[keep] * bin_hz,
            amplitudes=amplitudes[keep] * phase_factor,
            nuclei=nuclei, base_frequencies=bases, carriers_ppm=carriers,
            units=units, metadata=meta,
        )
        pl.widths = np.tile(widths, (len(pl), 1))
        return pl

    # -- helpers ----------------------------------------------------------

    def _eigh(self, h, key):
        if key in self._eig_cache:
            return self._eig_cache[key]
        w, v = _eigh_backend(h)
        self._eig_cache[key] = (w, v)
        return w, v


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _compile(sequence: Sequence) -> list[_Segment]:
    """Split an event list into segments terminated by Evolve or Acquire."""
    segments: list[_Segment] = []
    buf: list = []
    for e in sequence.events:
        if isinstance(e, (Evolve, Acquire)):
            segments.append(_Segment(buf, e))
            buf = []
        else:
            buf.append(e)
    if not segments or not isinstance(segments[-1].terminator, Acquire):
        raise ValueError(
            f"sequence {sequence.name!r} must end with an Acquire event "
            "(found trailing events after the last Acquire)"
        )
    return segments


#: Coherence order retained in an indirect dimension by quadrature
#: detection.  Every phase-sensitive scheme -- States, States-TPPI,
#: echo-antiecho -- exists to discriminate the sign of the evolution
#: frequency, and all of them end up equivalent to keeping one coherence
#: order and displaying it in pure absorption.  Selecting the pathway
#: directly reproduces that in a single simulation instead of two.
QUADRATURE_ORDER = +1


def _apply_quadrature(sequence: Sequence) -> Sequence:
    """Insert the pathway selection that quadrature detection implies.

    A sequence that does not select a coherence order before an incremented
    period produces peaks at both ``+Omega`` and ``-Omega`` -- the axial
    mirror images that a real experiment removes with a gradient pair or a
    phase cycle.  Rather than making every experiment in the library spell
    that out, it is added here, and skipped where the sequence already
    selects for itself (a double-quantum filter, for instance).

    Set a dimension's ``quadrature`` to ``"none"`` to keep both images, which
    is what you want when studying folding or axial artefacts.
    """
    from dataclasses import replace as _replace

    dim_by_index = {d.index: d for d in sequence.dimensions}
    events: list = []
    changed = False
    for e in sequence.events:
        if isinstance(e, Evolve):
            dim = dim_by_index.get(e.dim)
            if dim is not None and dim.quadrature != "none":
                nuc = dim.nucleus.removeprefix("DQ-")
                prev = events[-1] if events else None
                if isinstance(prev, Select) and nuc in prev.orders:
                    # the sequence already selects here (an echo/anti-echo pair
                    # or a multiple-quantum filter); narrow it to the single
                    # order of the right sign rather than adding a second one
                    orders = prev.orders[nuc]
                    keep = [o for o in orders if o * QUADRATURE_ORDER > 0]
                    if keep and len(keep) < len(orders):
                        events[-1] = Select(
                            {**prev.orders, nuc: [max(keep, key=abs)]}, label=prev.label
                        )
                        changed = True
                elif not isinstance(prev, Select):
                    events.append(Select({nuc: [QUADRATURE_ORDER]}))
                    changed = True
        events.append(e)
    if not changed:
        return sequence
    return _replace(sequence, events=events)


def _bin_sum(keys: np.ndarray, values: np.ndarray):
    """Sum complex values over identical integer key rows.

    Multi-column keys are packed into one integer per row before the unique
    pass, because ``np.unique`` on a 1D array is far faster than on rows and
    a coupled spin system routinely produces millions of exactly degenerate
    transitions that all collapse onto the same key.  The packing falls back
    to a row-wise unique if the ranges are too wide to pack safely.
    """
    if len(keys) == 0:
        return keys, values
    if keys.shape[1] == 1:
        packed = keys[:, 0]
    else:
        lo = keys.min(axis=0)
        span = keys.max(axis=0) - lo + 1
        total = 1.0
        for sp in span:
            total *= float(sp)
        if total >= 9.0e18:  # would overflow int64
            uniq, index, inverse = np.unique(
                keys, axis=0, return_index=True, return_inverse=True
            )
            out = np.zeros(len(uniq), complex)
            np.add.at(out, inverse.ravel(), values)
            return keys[index], out
        packed = np.zeros(len(keys), dtype=np.int64)
        for d in range(keys.shape[1]):
            packed = packed * np.int64(span[d]) + (keys[:, d] - lo[d])
    _uniq, index, inverse = np.unique(packed, return_index=True, return_inverse=True)
    out = np.zeros(len(index), complex)
    np.add.at(out, inverse.ravel(), values)
    return keys[index], out


def _densify(a):
    if hasattr(a, "toarray"):
        return a.toarray()
    return np.asarray(a)


def _hard_pulse(ops, spins, flip: float, phase: float):
    """Propagator for an ideal hard pulse, as a Kronecker product.

    The generator is a *sum* of single-spin operators acting on different
    spins, and those commute, so the exponential factorises into one small
    rotation per spin.  Building it that way costs O(d^2); diagonalising
    the full generator would cost O(d^3), which for a twelve-spin system is
    the difference between milliseconds and half a minute.
    """
    sel = set(spins)
    blocks = []
    for k, iso in enumerate(ops.isotopes):
        d = iso.multiplicity
        if k not in sel:
            blocks.append(np.eye(d, dtype=complex))
            continue
        o = single_spin_operators(int(2 * iso.spin))
        gen = np.cos(phase) * o["x"] + np.sin(phase) * o["y"]
        w, v = np.linalg.eigh(gen)
        blocks.append((v * np.exp(-1j * w * flip)) @ v.conj().T)
    out = blocks[0]
    for b in blocks[1:]:
        out = np.kron(out, b)
    return out


def _expm_herm(h, t: float):
    """exp(-i h t) for Hermitian h, via eigendecomposition."""
    return _expm_backend(h, t)


def simulate(
    system: SpinSystem,
    sequence: Sequence,
    config: SimulationConfig | None = None,
    **params,
) -> PeakList:
    """Simulate one sequence on one spin system."""
    return Simulator(system, config).run(sequence, params)
