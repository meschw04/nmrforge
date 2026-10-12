"""Construction of the rotating-frame NMR Hamiltonian.

Units: all Hamiltonians are returned in **rad/s**, so the propagator is
``exp(-i H t)`` with ``t`` in seconds.  Frequencies handed in by the user
are in Hz or ppm and converted here, once.

Sign conventions
----------------
The offset of spin *i* from the carrier is taken as

    Omega_i [Hz] = (delta_i - delta_carrier) * nu_ref

with ``nu_ref`` the magnitude of that isotope's Larmor frequency in MHz.
This is the spectrometer convention: larger chemical shift means larger
offset means further left in the displayed spectrum, for every nucleus
regardless of the sign of gamma.  The physical sense of precession (which
does depend on sign(gamma)) is retained separately on the isotope and is
what matters for NOE signs and for gradient/echo-antiecho selection.

Strong versus weak coupling
---------------------------
Couplings between spins of the *same* isotope are kept in full bilinear
form ``J I_i . I_j``, which is what produces second-order (roofing, AB,
ABX) effects.  Couplings between *different* isotopes are truncated to
``J I_zi I_zj``; the neglected flip-flop terms are non-secular because the
isotope frequency difference is megahertz against a coupling of hertz.
"""

from __future__ import annotations

import numpy as np

from ..core.nuclei import PROTON_MHZ_PER_TESLA, Isotope
from ..core.spin_system import SpinSystem
from .operators import SpinOperators

__all__ = [
    "HamiltonianBuilder",
    "offsets_hz",
    "free_hamiltonian",
]

TWO_PI = 2.0 * np.pi


def offsets_hz(
    system: SpinSystem,
    field_tesla: float,
    carriers_ppm: dict[str, float] | None = None,
) -> np.ndarray:
    """Per-spin offset from the carrier, in Hz."""
    carriers_ppm = carriers_ppm or {}
    out = np.empty(system.n_spins)
    for i, s in enumerate(system.spins):
        nu_ref = abs(s.isotope.gamma_mhz_per_t) * field_tesla  # MHz
        carrier = carriers_ppm.get(s.isotope.name, 0.0)
        out[i] = (s.shift - carrier) * nu_ref
    return out


class HamiltonianBuilder:
    """Builds rotating-frame Hamiltonians for one spin system at one field.

    Parameters
    ----------
    system:
        The spin system.
    field_tesla:
        Static field.  Use :func:`nmrforge.core.nuclei.field_from_proton_frequency`
        to get this from a spectrometer's quoted proton frequency.
    carriers_ppm:
        Transmitter offset per isotope, in ppm.  Defaults to 0 ppm for every
        channel, i.e. the rotating frame sits at the reference frequency.
    weak_coupling:
        ``"auto"`` (default) truncates only heteronuclear couplings;
        ``True`` truncates everything to ``I_z I_z`` (first-order spectra,
        much cheaper and block-diagonal); ``False`` keeps everything.
    """

    def __init__(
        self,
        system: SpinSystem,
        field_tesla: float,
        carriers_ppm: dict[str, float] | None = None,
        weak_coupling: str | bool = "auto",
        operators: SpinOperators | None = None,
    ):
        self.system = system
        self.field_tesla = float(field_tesla)
        self.carriers_ppm = dict(carriers_ppm or {})
        self.weak_coupling = weak_coupling
        self.ops = operators or SpinOperators(system.isotopes)
        self.offsets = offsets_hz(system, self.field_tesla, self.carriers_ppm)
        self._m: np.ndarray | None = None
        self._ladder_cache: dict[int, tuple] = {}

    # -- pieces -----------------------------------------------------------

    @property
    def m_vectors(self) -> np.ndarray:
        """Per-spin magnetic quantum numbers, cached."""
        if self._m is None:
            from .operators import spin_m_vectors

            self._m = spin_m_vectors(self.system.isotopes)
        return self._m

    def zeeman(self, offsets_override: np.ndarray | None = None):
        """Chemical-shift / offset term, rad/s.

        Diagonal in the product basis, so it is built from the magnetic
        quantum numbers directly rather than by summing dense matrices.
        """
        off = self.offsets if offsets_override is None else np.asarray(offsets_override)
        diag = TWO_PI * (off[:, None] * self.m_vectors).sum(axis=0)
        return np.diag(diag.astype(complex))

    def j_coupling(self, scale: float = 1.0, only_spins=None, mask=None,
                   weak_pairs=None):
        """Scalar coupling term, rad/s.

        ``mask`` is an optional boolean ``(n, n)`` matrix; a ``False`` entry
        switches that coupling off, which is how refocusing by a 180 deg
        pulse is represented.  ``weak_pairs`` forces the secular
        ``I_z I_z`` form for particular pairs regardless of isotope, which
        is needed inside spin echoes.

        Built from structure rather than from matrix products: the
        ``I_z I_z`` part is diagonal, and the flip-flop part has exactly one
        nonzero per column.  Multiplying the dense operators together
        instead would cost ``O(n^2 d^3)`` -- minutes for a twelve-spin
        system, against milliseconds here.
        """
        from .operators import raising_indices

        n = self.system.n_spins
        dim = self.ops.dim
        sel = None if only_spins is None else set(only_spins)
        m = self.m_vectors
        diag = np.zeros(dim)
        rows: list[np.ndarray] = []
        cols: list[np.ndarray] = []
        vals: list[np.ndarray] = []

        for i in range(n):
            for j in range(i + 1, n):
                jij = self.system.j_matrix[i, j] * scale
                if jij == 0.0:
                    continue
                if sel is not None and (i not in sel or j not in sel):
                    continue
                if mask is not None and not mask[i, j]:
                    continue
                diag += (TWO_PI * jij) * m[i] * m[j]
                if self._is_weak(i, j) or (weak_pairs is not None and weak_pairs[i, j]):
                    continue
                # (I+_i I-_j + I-_i I+_j) / 2 -- the flip-flop part that makes
                # a coupling "strong" and produces second-order spectra
                r, c, v = _flip_flop(self.ops.isotopes, i, j, self._ladder_cache,
                                     raising_indices)
                rows.append(r)
                cols.append(c)
                vals.append((TWO_PI * jij * 0.5) * v)

        h = np.diag(diag.astype(complex))
        if rows:
            r = np.concatenate(rows)
            c = np.concatenate(cols)
            v = np.concatenate(vals).astype(complex)
            np.add.at(h, (r, c), v)
            np.add.at(h, (c, r), v.conj())
        return h

    def _is_weak(self, i: int, j: int) -> bool:
        if self.weak_coupling is True:
            return True
        if self.weak_coupling is False:
            return False
        return self.system.spins[i].isotope.name != self.system.spins[j].isotope.name

    def dipolar(self, order_parameter: float = 1.0):
        """Secular dipolar term (residual or solid-state), rad/s.

        Uses the truncated forms: ``2 I_zi I_zj`` between unlike spins and
        ``2 I_zi I_zj - (I_xi I_xj + I_yi I_yj)`` between like spins.  The
        angular dependence is assumed already folded into
        ``system.dipolar`` as an effective coupling in Hz.
        """
        if self.system.dipolar is None:
            return self.ops.zeros()
        h = self.ops.zeros()
        d = self.system.dipolar * order_parameter
        n = self.system.n_spins
        for i in range(n):
            for j in range(i + 1, n):
                if d[i, j] == 0.0:
                    continue
                zz = self.ops.op(i, "z") @ self.ops.op(j, "z")
                if self.system.spins[i].isotope.name == self.system.spins[j].isotope.name:
                    ff = (
                        self.ops.op(i, "x") @ self.ops.op(j, "x")
                        + self.ops.op(i, "y") @ self.ops.op(j, "y")
                    )
                    h = h + (TWO_PI * d[i, j]) * (2.0 * zz - ff)
                else:
                    h = h + (TWO_PI * d[i, j]) * (2.0 * zz)
        return h

    # -- assembled Hamiltonians -------------------------------------------

    def free(
        self,
        *,
        j_scale: float = 1.0,
        decouple: list[str] | None = None,
        include_dipolar: bool = True,
    ):
        """Free-evolution Hamiltonian.

        ``decouple`` names isotopes whose offset and couplings are removed,
        which is how broadband decoupling is modelled in the ideal limit:
        an isotope being decoupled contributes neither a chemical shift nor
        any coupling to anything else.
        """
        decouple = set(decouple or ())
        off = self.offsets.copy()
        keep = [
            i for i, s in enumerate(self.system.spins) if s.isotope.name not in decouple
        ]
        for i, s in enumerate(self.system.spins):
            if s.isotope.name in decouple:
                off[i] = 0.0
        h = self.zeeman(off) + self.j_coupling(j_scale, only_spins=keep)
        if include_dipolar and self.system.dipolar is not None:
            h = h + self.dipolar()
        return h

    def isotropic_mixing(self, channel: str | None = None, strength_hz: float | None = None):
        """Hamiltonian for a TOCSY spin-lock (isotropic/Hartmann-Hahn mixing).

        Under an ideal isotropic mixing sequence (DIPSI, MLEV) the chemical
        shifts are suppressed and the coupling becomes fully isotropic
        ``J I_i . I_j``, which is what lets magnetisation relay along a whole
        coupling network rather than to the immediate neighbour only.
        """
        h = self.ops.zeros()
        n = self.system.n_spins
        sel = (
            list(range(n))
            if channel is None
            else [i for i, s in enumerate(self.system.spins) if s.isotope.name == channel]
        )
        sset = set(sel)
        for i in range(n):
            for j in range(i + 1, n):
                if i not in sset or j not in sset:
                    continue
                jij = self.system.j_matrix[i, j]
                if jij == 0.0:
                    continue
                h = h + (TWO_PI * jij) * (
                    self.ops.op(i, "x") @ self.ops.op(j, "x")
                    + self.ops.op(i, "y") @ self.ops.op(j, "y")
                    + self.ops.op(i, "z") @ self.ops.op(j, "z")
                )
        if strength_hz:  # spin-lock field along x, for ROESY-like behaviour
            h = h + (TWO_PI * strength_hz) * self.ops.sum_op("x", sel)
        return h

    def rf(self, channel: str, nutation_hz: float, phase_rad: float = 0.0):
        """Radiofrequency term for a pulse of given nutation frequency and phase."""
        spins = self.ops.channel_spins(channel)
        if not spins:
            return self.ops.zeros()
        cx, cy = np.cos(phase_rad), np.sin(phase_rad)
        return (TWO_PI * nutation_hz) * (
            cx * self.ops.sum_op("x", spins) + cy * self.ops.sum_op("y", spins)
        )

    # -- thermal equilibrium ----------------------------------------------

    def equilibrium(self, *, high_temperature: bool = True, temperature: float = 298.15):
        """Equilibrium density operator, in the reduced (traceless) form.

        In the high-temperature approximation the interesting part of the
        equilibrium density matrix is ``sum_i gamma_i I_zi``, normalised so
        that a 1H spin contributes 1.  This automatically gives 13C a
        quarter of the polarisation of 1H and 15N a tenth, with the right
        sign for negative-gamma nuclei -- which is exactly what makes
        INEPT/HSQC worth doing.

        The result is divided by the Hilbert dimension, which is the ``1/Z``
        of the proper density operator.  Without it the overall signal
        scales as ``2^N`` and spectra of spin systems of *different sizes*
        cannot be added together -- which is exactly what happens when
        natural-abundance isotopomers or weakly coupled fragments are
        summed.  Relative intensities within one system are unaffected;
        intensities *between* systems only mean anything with it.
        """
        weights = np.array([
            (s.isotope.gamma_mhz_per_t / PROTON_MHZ_PER_TESLA) * s.population
            for s in self.system.spins
        ])
        diag = (weights[:, None] * self.m_vectors).sum(axis=0) / self.ops.dim
        return np.diag(diag.astype(complex))


def _flip_flop(isotopes, i: int, j: int, cache: dict, raising_indices):
    """Nonzeros of ``I+_i I-_j``, as (row, col, value) vectors.

    ``I+_i`` and ``I-_j`` each have one nonzero per column, so their
    product does too: state *a* goes to exactly one state with spin *i*
    raised and spin *j* lowered, when both moves are possible.
    """
    if i not in cache:
        cache[i] = raising_indices(isotopes, i)
    if j not in cache:
        cache[j] = raising_indices(isotopes, j)
    si, ti, vi = cache[i]
    sj, tj, vj = cache[j]
    # I+_i maps si -> ti; I-_j maps tj -> sj.  Compose on the shared state.
    up = np.full(int(np.prod([iso.multiplicity for iso in isotopes])), -1, dtype=np.int64)
    amp = np.zeros(up.shape[0])
    up[si] = ti
    amp[si] = vi
    down = np.full_like(up, -1)
    damp = np.zeros_like(amp)
    down[tj] = sj
    damp[tj] = vj
    src = np.flatnonzero((up >= 0) & (down >= 0))
    if len(src) == 0:
        return np.array([], int), np.array([], int), np.array([])
    # apply I-_j first, then I+_i: both act on different spins so they commute
    mid = down[src]
    ok = up[mid] >= 0
    src = src[ok]
    tgt = up[down[src]]
    val = amp[down[src]] * damp[src]
    return tgt, src, val


def free_hamiltonian(
    system: SpinSystem,
    field_tesla: float,
    carriers_ppm: dict[str, float] | None = None,
    **kwargs,
):
    """Convenience wrapper returning just the free-evolution Hamiltonian."""
    return HamiltonianBuilder(system, field_tesla, carriers_ppm, **kwargs).free()


def isotope_base_frequency(isotope: Isotope, field_tesla: float) -> float:
    """Magnitude of the Larmor frequency in MHz."""
    return abs(isotope.gamma_mhz_per_t) * field_tesla
