"""The n-dimensional peak list: the native output of the simulator.

Rather than producing a time-domain FID and transforming it, the simulator
emits an exact analytic list of transitions: for an n-dimensional
experiment, each entry carries n frequencies and one complex amplitude.

This is a strictly better intermediate than an FID.  It is resolution
independent (a spectrum can be rendered on any grid afterwards), it is
orders of magnitude smaller, it makes peak assignment trivial because each
transition remembers which eigenstates produced it, and it is the natural
object for the downstream questions -- isospectrality, information content,
which cross peak to measure next -- that motivated this package.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["PeakList", "Transition"]


@dataclass(frozen=True)
class Transition:
    """One resolved transition of an nD experiment."""

    frequencies: tuple[float, ...]  # Hz, one per dimension (index 0 = direct)
    amplitude: complex
    widths: tuple[float, ...] = ()  # Hz FWHM per dimension
    states: tuple[tuple[int, int], ...] = ()  # (bra, ket) eigenstate pair per dimension
    assignment: tuple[str, ...] = ()

    @property
    def intensity(self) -> float:
        return float(abs(self.amplitude))


@dataclass
class PeakList:
    """A set of transitions plus the axis metadata needed to render them.

    ``frequencies`` has shape ``(n_peaks, ndim)`` in Hz, with column 0 the
    directly detected dimension.  ``amplitudes`` is complex: the modulus is
    the intensity and the phase distinguishes absorptive from dispersive and
    in-phase from antiphase, which is what makes a simulated COSY cross peak
    look like a real one.
    """

    frequencies: np.ndarray  # (n, ndim) Hz
    amplitudes: np.ndarray  # (n,) complex
    widths: np.ndarray | None = None  # (n, ndim) Hz FWHM
    nuclei: list[str] = field(default_factory=list)  # per dimension
    base_frequencies: list[float] = field(default_factory=list)  # MHz, per dimension
    carriers_ppm: list[float] = field(default_factory=list)
    units: list[str] = field(default_factory=list)  # "ppm" or "hz", per dimension
    states: np.ndarray | None = None  # (n, ndim, 2) eigenstate indices
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.frequencies = np.atleast_2d(np.asarray(self.frequencies, float))
        if self.frequencies.size == 0:
            self.frequencies = self.frequencies.reshape(0, max(1, len(self.nuclei)))
        self.amplitudes = np.asarray(self.amplitudes, complex).ravel()
        if len(self.amplitudes) != len(self.frequencies):
            raise ValueError(
                f"{len(self.frequencies)} frequency rows but {len(self.amplitudes)} amplitudes"
            )
        if self.widths is not None:
            self.widths = np.atleast_2d(np.asarray(self.widths, float))

    # -- basics -----------------------------------------------------------

    def __len__(self) -> int:
        return len(self.amplitudes)

    @property
    def ndim(self) -> int:
        return self.frequencies.shape[1] if len(self.frequencies) else len(self.nuclei)

    @property
    def intensities(self) -> np.ndarray:
        return np.abs(self.amplitudes)

    def ppm(self, dim: int) -> np.ndarray:
        """Frequencies of one dimension converted to ppm."""
        base = self.base_frequencies[dim]
        carrier = self.carriers_ppm[dim] if self.carriers_ppm else 0.0
        return self.frequencies[:, dim] / base + carrier

    def unit(self, dim: int) -> str:
        return self.units[dim] if dim < len(self.units) else "ppm"

    def axis_values(self, dim: int) -> np.ndarray:
        """Displayed coordinates of one dimension, in that axis's own unit.

        A J-resolved indirect axis measures a coupling, not a chemical
        shift, so it stays in hertz; every other axis becomes ppm.
        """
        return self.frequencies[:, dim] if self.unit(dim) == "hz" else self.ppm(dim)

    def ppm_all(self) -> np.ndarray:
        """Displayed coordinates for every dimension, each in its own unit."""
        return np.column_stack([self.axis_values(d) for d in range(self.ndim)])

    # -- reduction --------------------------------------------------------

    def prune(self, rel_threshold: float = 1e-4, abs_threshold: float = 0.0) -> PeakList:
        """Drop transitions below a fraction of the strongest one."""
        if len(self) == 0:
            return self
        inten = self.intensities
        cut = max(rel_threshold * inten.max(), abs_threshold)
        keep = inten > cut
        return self._select(keep)

    def merge(self, tol_hz: float | list[float] = 0.1) -> PeakList:
        """Combine transitions that coincide to within ``tol_hz`` in every dimension.

        Degenerate transitions are extremely common -- every equivalent
        nucleus produces them -- and merging them turns thousands of
        entries into the handful of lines a spectroscopist would report.
        Amplitudes add coherently, so cancellation between antiphase
        components is preserved.
        """
        if len(self) == 0:
            return self
        tols = [tol_hz] * self.ndim if np.isscalar(tol_hz) else list(tol_hz)
        keys = np.column_stack(
            [np.round(self.frequencies[:, d] / tols[d]).astype(np.int64) for d in range(self.ndim)]
        )
        _, inverse = np.unique(keys, axis=0, return_inverse=True)
        n_out = inverse.max() + 1 if len(inverse) else 0
        amps = np.zeros(n_out, complex)
        np.add.at(amps, inverse, self.amplitudes)
        # intensity-weighted mean position, so a merged group sits at its centroid
        w = np.abs(self.amplitudes)
        wsum = np.zeros(n_out)
        np.add.at(wsum, inverse, w)
        wsum[wsum == 0] = 1.0
        freqs = np.zeros((n_out, self.ndim))
        for d in range(self.ndim):
            acc = np.zeros(n_out)
            np.add.at(acc, inverse, w * self.frequencies[:, d])
            freqs[:, d] = acc / wsum
        widths = None
        if self.widths is not None:
            widths = np.zeros((n_out, self.ndim))
            for d in range(self.ndim):
                acc = np.zeros(n_out)
                np.add.at(acc, inverse, w * self.widths[:, d])
                widths[:, d] = acc / wsum
        return PeakList(
            frequencies=freqs, amplitudes=amps, widths=widths,
            nuclei=list(self.nuclei), base_frequencies=list(self.base_frequencies),
            carriers_ppm=list(self.carriers_ppm), units=list(self.units),
            metadata={**self.metadata, "merged": True},
        )

    def _select(self, mask) -> PeakList:
        mask = np.asarray(mask)
        return PeakList(
            frequencies=self.frequencies[mask],
            amplitudes=self.amplitudes[mask],
            widths=None if self.widths is None else self.widths[mask],
            nuclei=list(self.nuclei),
            base_frequencies=list(self.base_frequencies),
            carriers_ppm=list(self.carriers_ppm), units=list(self.units),
            states=None if self.states is None else self.states[mask],
            metadata=dict(self.metadata),
        )

    def autophase(self, reference: str = "strongest") -> PeakList:
        """Apply a single global zero-order phase correction.

        Different pulse sequences leave the detected magnetisation along
        different axes, so the raw amplitudes carry a constant phase offset
        that has nothing to do with the chemistry -- on a spectrometer it is
        removed by setting the receiver phase, and here by rotating every
        amplitude by the same angle.

        Because the rotation is *global*, relative signs survive it.  That
        matters: the whole content of a multiplicity-edited HSQC is that CH2
        has the opposite sign to CH and CH3, and of a COSY cross peak that
        its components are antiphase.

        ``reference="strongest"`` phases on the most intense transition,
        which is right when there is a dominant in-phase signal.
        ``reference="sum"`` phases on the coherent sum, which is more robust
        when the strongest line belongs to an antiphase pair.
        """
        if len(self) == 0:
            return self
        if reference == "sum":
            ref = self.amplitudes.sum()
            if abs(ref) < 1e-12 * self.intensities.max():
                ref = self.amplitudes[int(np.argmax(self.intensities))]
        else:
            ref = self.amplitudes[int(np.argmax(self.intensities))]
        if abs(ref) < 1e-30:
            return self
        out = self._select(np.ones(len(self), bool))
        out.amplitudes = self.amplitudes * np.exp(-1j * np.angle(ref))
        out.metadata = {**self.metadata, "phase0_deg": float(np.degrees(np.angle(ref)))}
        return out

    def scaled(self, factor: float) -> PeakList:
        out = self._select(np.ones(len(self), bool))
        out.amplitudes = out.amplitudes * factor
        return out

    def normalized(self) -> PeakList:
        m = self.intensities.max() if len(self) else 1.0
        return self.scaled(1.0 / m if m else 1.0)

    def with_widths(self, widths) -> PeakList:
        out = self._select(np.ones(len(self), bool))
        if np.isscalar(widths):
            out.widths = np.full((len(self), self.ndim), float(widths))
        else:
            w = np.asarray(widths, float)
            out.widths = np.tile(w, (len(self), 1)) if w.ndim == 1 else w
        return out

    @classmethod
    def concatenate(cls, lists: list[PeakList]) -> PeakList:
        lists = [pl for pl in lists if len(pl) or True]
        if not lists:
            raise ValueError("nothing to concatenate")
        ref = lists[0]
        return cls(
            frequencies=np.vstack([pl.frequencies for pl in lists]),
            amplitudes=np.concatenate([pl.amplitudes for pl in lists]),
            widths=(
                np.vstack([
                    pl.widths if pl.widths is not None else np.zeros((len(pl), pl.ndim))
                    for pl in lists
                ])
                if any(pl.widths is not None for pl in lists) else None
            ),
            nuclei=list(ref.nuclei),
            base_frequencies=list(ref.base_frequencies),
            carriers_ppm=list(ref.carriers_ppm), units=list(ref.units),
            metadata={**ref.metadata, "concatenated": len(lists)},
        )

    # -- reporting --------------------------------------------------------

    def table(self, top: int = 30, ppm: bool = True) -> str:
        if len(self) == 0:
            return "(no transitions)"
        order = np.argsort(-self.intensities)[:top]
        cols = self.ppm_all() if ppm else self.frequencies
        units = [self.unit(d).replace("hz", "Hz") if ppm else "Hz" for d in range(self.ndim)]
        head = "  ".join(
            f"{self.nuclei[d] if self.nuclei else d:>10}/{units[d]}"
            for d in range(self.ndim)
        )
        lines = [f"{head}  {'intensity':>11}  {'phase/deg':>9}"]
        for i in order:
            pos = "  ".join(f"{cols[i, d]:>14.4f}" for d in range(self.ndim))
            ph = np.degrees(np.angle(self.amplitudes[i]))
            lines.append(f"{pos}  {self.intensities[i]:>11.5g}  {ph:>9.1f}")
        if len(self) > top:
            lines.append(f"... {len(self) - top} more of {len(self)} transitions")
        return "\n".join(lines)

    def __repr__(self) -> str:  # pragma: no cover
        return f"PeakList({len(self)} transitions, {self.ndim}D, nuclei={self.nuclei})"
