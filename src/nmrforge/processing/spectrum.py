"""Rendering peak lists into spectra you can look at.

The simulator produces an analytic peak list; this module puts it on a
grid with realistic lineshapes.  Keeping those two steps apart means the
resolution, window and lineshape are display choices made after the physics
rather than acquisition parameters baked in before it.

Above two dimensions a full hypercube stops being sensible -- a 4D at 256
points per axis is 34 GB -- so :class:`Spectrum` is built for 1D and 2D,
and higher-dimensional data stays a peak list until a plane is asked for.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..sim.peaks import PeakList

__all__ = ["Axis", "Spectrum", "render", "lorentzian", "gaussian", "pseudo_voigt"]


def lorentzian(delta: np.ndarray, fwhm: float) -> np.ndarray:
    """Absorption-mode Lorentzian, unit height at the centre."""
    h = 0.5 * fwhm
    return h * h / (delta * delta + h * h)


def dispersion(delta: np.ndarray, fwhm: float) -> np.ndarray:
    """Dispersion-mode partner of :func:`lorentzian`."""
    h = 0.5 * fwhm
    return delta * h / (delta * delta + h * h)


def gaussian(delta: np.ndarray, fwhm: float) -> np.ndarray:
    """Gaussian lineshape, unit height at the centre."""
    sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return np.exp(-0.5 * (delta / sigma) ** 2)


def pseudo_voigt(delta: np.ndarray, fwhm: float, eta: float = 0.5) -> np.ndarray:
    """Linear combination of Lorentzian and Gaussian of the same width.

    ``eta`` is the Lorentzian fraction.  Real lines are neither pure shape:
    the natural lineshape is Lorentzian and the apodisation and field
    inhomogeneity are closer to Gaussian, so fitted spectra -- GISSMO's
    among them -- report a mixing coefficient.
    """
    return eta * lorentzian(delta, fwhm) + (1.0 - eta) * gaussian(delta, fwhm)


@dataclass
class Axis:
    """One spectral axis, in ppm, ordered the way NMR is always displayed."""

    nucleus: str
    ppm: np.ndarray  # axis coordinates, in `unit`
    base_frequency: float  # MHz
    label: str = ""
    unit: str = "ppm"

    @property
    def limits(self) -> tuple[float, float]:
        return float(self.ppm[0]), float(self.ppm[-1])

    @property
    def size(self) -> int:
        return len(self.ppm)

    @property
    def hz(self) -> np.ndarray:
        return self.ppm if self.unit == "hz" else self.ppm * self.base_frequency

    def index_of(self, ppm: float) -> int:
        return int(np.argmin(np.abs(self.ppm - ppm)))

    def __repr__(self) -> str:  # pragma: no cover
        lo, hi = self.limits
        return f"Axis({self.nucleus}, {lo:.2f}..{hi:.2f} ppm, n={self.size})"


@dataclass
class Spectrum:
    """A rendered 1D or 2D spectrum.

    ``data`` is indexed ``[indirect, direct]`` for 2D, matching the way the
    axes are listed: ``axes[0]`` is the directly detected dimension and is
    the *last* array index, which is the convention every NMR program uses.
    """

    data: np.ndarray
    axes: list[Axis]
    peaks: PeakList | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def ndim(self) -> int:
        return len(self.axes)

    @property
    def nuclei(self) -> list[str]:
        return [a.nucleus for a in self.axes]

    def normalized(self) -> Spectrum:
        m = np.abs(self.data).max() or 1.0
        return Spectrum(self.data / m, self.axes, self.peaks, dict(self.metadata))

    def projection(self, axis: int = 0, mode: str = "max") -> Spectrum:
        """Project a 2D spectrum onto one axis (a skyline projection)."""
        if self.ndim != 2:
            raise ValueError("projection is defined for 2D spectra")
        other = 1 - axis
        arr_axis = self.ndim - 1 - other
        fn = {"max": np.max, "sum": np.sum, "mean": np.mean}[mode]
        return Spectrum(
            fn(self.data, axis=arr_axis), [self.axes[axis]], None,
            {**self.metadata, "projection": mode},
        )

    def trace(self, ppm: float, axis: int = 1) -> Spectrum:
        """Extract a 1D trace through a 2D spectrum at a given position."""
        if self.ndim != 2:
            raise ValueError("trace is defined for 2D spectra")
        idx = self.axes[axis].index_of(ppm)
        data = self.data[idx, :] if axis == 1 else self.data[:, idx]
        keep = 0 if axis == 1 else 1
        return Spectrum(data, [self.axes[keep]], None,
                        {**self.metadata, "trace_at_ppm": ppm})

    def integrate(self, lo: float, hi: float, axis: int = 0) -> float:
        """Integral of a 1D spectrum between two ppm values."""
        if self.ndim != 1:
            raise ValueError("integrate is defined for 1D spectra")
        a = self.axes[0].ppm
        m = (a >= min(lo, hi)) & (a <= max(lo, hi))
        # the ppm axis runs downwards, so integrate against its reverse to
        # get a positive integral for a positive peak
        return float(abs(np.trapezoid(self.data[m], a[m])))

    def plot(self, **kwargs):
        """Plot the spectrum (see :mod:`nmrforge.processing.plot`)."""
        from .plot import plot_spectrum

        return plot_spectrum(self, **kwargs)

    def __repr__(self) -> str:  # pragma: no cover
        shape = "x".join(str(a.size) for a in self.axes)
        nuc = "/".join(self.nuclei)
        return f"Spectrum({self.ndim}D {nuc}, {shape})"


# ---------------------------------------------------------------------------


def render(
    peaks: PeakList,
    *,
    points: int | tuple[int, ...] = 0,
    limits: list[tuple[float, float]] | None = None,
    margin_ppm: float | None = None,
    lineshape: str = "lorentzian",
    linewidth_hz: float | list[float] | None = None,
    mode: str = "auto",
    max_points: int = 4_194_304,
    merge_tol_hz: float | None = None,
    window_widths: float = 40.0,
    eta: float = 0.5,
) -> Spectrum:
    """Render a peak list onto a grid.

    Parameters
    ----------
    points:
        Points per axis; a single number applies to every axis.  The default
        resolves the narrowest line with about eight points across it,
        capped so the grid stays under ``max_points`` in total.
    limits:
        Per-axis ``(low_ppm, high_ppm)`` windows.  Defaults to the range the
        peaks occupy plus a margin.
    mode:
        ``"absorption"`` uses the complex peak phases and can go negative,
        which is what shows multiplicity editing and antiphase COSY
        structure.  ``"magnitude"`` takes the modulus.  ``"auto"`` follows
        what the sequence declared for each dimension.
    merge_tol_hz:
        Exactly coincident transitions are combined before rendering.  A
        coupled spin system produces enormous numbers of degenerate
        transitions -- a six-spin COSY has around twenty thousand, most of
        them duplicates -- and merging first is both exact and the
        difference between milliseconds and minutes.  Defaults to a
        fiftieth of the linewidth.
    window_widths:
        Each peak is only evaluated within this many linewidths of its
        centre.  Beyond that a Lorentzian contributes less than one part in
        a thousand of its height, so the truncation is invisible and the
        cost becomes proportional to the number of peaks rather than to
        peaks times grid points.
    """
    ndim = peaks.ndim
    if ndim > 2:
        raise ValueError(
            f"render() builds 1D and 2D grids; this peak list is {ndim}D. "
            "Plot it as a peak map with nmrforge.processing.plot.plot_peaks(), "
            "or take a plane first."
        )
    if len(peaks) == 0:
        raise ValueError("cannot render an empty peak list")

    widths = _resolve_widths(peaks, linewidth_hz, ndim)
    tol = merge_tol_hz if merge_tol_hz is not None else float(widths.min()) / 50.0
    if len(peaks) > 64:
        peaks = peaks.merge(max(tol, 1e-6)).prune(1e-6)
        widths = _resolve_widths(peaks, linewidth_hz, ndim)

    ppm = peaks.ppm_all()
    lims = limits or _auto_limits(peaks, ppm, margin_ppm)
    npts = _auto_points(peaks, lims, points, max_points, ndim)

    axes = [
        Axis(
            nucleus=peaks.nuclei[d] if peaks.nuclei else str(d),
            # NMR axes run from high ppm on the left to low on the right
            ppm=np.linspace(lims[d][1], lims[d][0], npts[d]),
            base_frequency=peaks.base_frequencies[d],
            unit=peaks.unit(d),
        )
        for d in range(ndim)
    ]

    quad = peaks.metadata.get("quadrature", ["states"] * ndim)
    if len(quad) < ndim:
        quad = list(quad) + ["states"] * (ndim - len(quad))
    magnitude = mode == "magnitude" or (
        mode == "auto" and any(quad[d] == "magnitude" for d in range(ndim))
    )
    if lineshape == "pseudo-voigt":
        def shape_fn(d, w):
            return pseudo_voigt(d, w, eta)
    else:
        shape_fn = {"lorentzian": lorentzian, "gaussian": gaussian}[lineshape]

    out = np.zeros(tuple(npts[d] for d in range(ndim - 1, -1, -1)), dtype=float)
    # ppm per grid step, per axis (positive; the axis itself descends)
    step = [abs(axes[d].ppm[1] - axes[d].ppm[0]) if npts[d] > 1 else 1.0
            for d in range(ndim)]

    for k in range(len(peaks)):
        amp = peaks.amplitudes[k]
        abs_prof: list[np.ndarray] = []
        dsp_prof: list[np.ndarray] = []
        slices: list[slice] = []
        inside = True
        for d in range(ndim):
            scale = 1.0 if axes[d].unit == "hz" else peaks.base_frequencies[d]
            w_ppm = max(widths[k, d] / scale, 1e-12)
            reach = window_widths * w_ppm
            # the axis descends, so the high-ppm end is index 0
            lo_i = int(np.floor((axes[d].ppm[0] - (ppm[k, d] + reach)) / step[d]))
            hi_i = int(np.ceil((axes[d].ppm[0] - (ppm[k, d] - reach)) / step[d]))
            lo_i, hi_i = max(0, lo_i), min(npts[d], hi_i + 1)
            if lo_i >= hi_i:
                inside = False
                break
            sl = slice(lo_i, hi_i)
            delta = axes[d].ppm[sl] - ppm[k, d]
            abs_prof.append(shape_fn(delta, w_ppm))
            dsp_prof.append(dispersion(delta, w_ppm))
            slices.append(sl)
        if not inside:
            continue
        view = out[tuple(reversed(slices))]
        if magnitude:
            view += abs(amp) * _outer(abs_prof)
        else:
            view += (np.real(amp) * _outer(abs_prof)
                     - np.imag(amp) * _outer(dsp_prof))

    return Spectrum(
        data=out, axes=axes, peaks=peaks,
        metadata={**peaks.metadata, "lineshape": lineshape,
                  "mode": "magnitude" if magnitude else "absorption"},
    )


def _resolve_widths(peaks, linewidth_hz, ndim) -> np.ndarray:
    """Per-peak, per-dimension linewidths in Hz.

    Explicit widths win; otherwise the widths the simulator attached to the
    peak list are used; otherwise a nucleus-appropriate default.
    """
    n = len(peaks)
    if linewidth_hz is not None:
        w = np.atleast_1d(np.asarray(linewidth_hz, float))
        if w.size == 1:
            return np.full((n, ndim), float(w[0]))
        if w.size != ndim:
            raise ValueError(f"linewidth_hz must be a scalar or {ndim} values, got {w.size}")
        return np.tile(w, (n, 1))
    if peaks.widths is not None and peaks.widths.shape == (n, ndim):
        return np.maximum(peaks.widths, 1e-3)
    defaults = np.array([
        {"1H": 1.0, "13C": 3.0, "15N": 5.0, "19F": 2.0, "31P": 3.0}.get(
            peaks.nuclei[d] if peaks.nuclei else "1H", 2.0
        )
        for d in range(ndim)
    ])
    return np.tile(defaults, (n, 1))


def _outer(vectors):
    """Outer product ordered so the direct dimension is the last array index."""
    out = vectors[0]
    for v in vectors[1:]:
        out = np.multiply.outer(v, out)
    return out


def _auto_limits(peaks, ppm, margin_ppm):
    lims = []
    for d in range(peaks.ndim):
        lo, hi = float(ppm[:, d].min()), float(ppm[:, d].max())
        span = hi - lo
        if margin_ppm is not None:
            m = margin_ppm
        elif peaks.unit(d) == "hz":
            m = max(0.15 * span, 2.0)
        else:
            m = max(0.1 * span, _default_margin(peaks, d))
        lims.append((lo - m, hi + m))
    return lims


def _default_margin(peaks, d):
    nuc = peaks.nuclei[d] if peaks.nuclei else "1H"
    return {"1H": 0.5, "13C": 5.0, "15N": 5.0, "19F": 5.0, "31P": 5.0}.get(nuc, 1.0)


def _auto_points(peaks, lims, points, max_points, ndim):
    if isinstance(points, (tuple, list)):
        return list(points)
    if points:
        return [points] * ndim
    # a 1D spectrum can afford to be finely sampled; a 2D one is a grid, so
    # the same per-axis resolution would be a hundred times the memory
    cap = 65536 if ndim == 1 else 2048
    floor = 4096 if ndim == 1 else 512
    npts = []
    for d in range(ndim):
        scale = 1.0 if peaks.unit(d) == "hz" else peaks.base_frequencies[d]
        span_hz = abs(lims[d][1] - lims[d][0]) * scale
        w = float(np.median(peaks.widths[:, d])) if peaks.widths is not None else 1.0
        n = int(np.clip(8 * span_hz / max(w, 1e-3), floor, cap))
        npts.append(int(2 ** np.ceil(np.log2(n))))
    while int(np.prod(npts)) > max_points:
        i = int(np.argmax(npts))
        npts[i] //= 2
    return npts
