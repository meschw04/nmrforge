"""Plotting spectra the way spectroscopists expect to see them.

Conventions this module enforces, because they are not matplotlib's
defaults and getting them wrong makes a spectrum unreadable to anyone who
reads spectra:

* ppm axes increase to the **left**, on every dimension;
* 1D spectra have no y axis frame and no grid -- the baseline is the axis;
* 2D spectra are contour plots, never heatmaps, with positive and negative
  contours in two different hues and no filled colour ramp;
* contour levels are geometric, not linear, because peak intensities in a
  2D spectrum span orders of magnitude.

Colour is a diverging pair with a neutral midpoint: positive intensity in
blue, negative in vermillion.  That pairing is from the Okabe-Ito set and
is distinguishable under all common forms of colour vision deficiency,
which matters here because the *sign* of a contour is chemical information
-- it is the entire content of a multiplicity-edited HSQC.
"""

from __future__ import annotations

import numpy as np

__all__ = ["plot_spectrum", "plot_result", "plot_peaks", "PALETTE"]

#: Okabe-Ito, a categorical order chosen for colour-vision-deficiency
#: separation.  Assigned in fixed order and never cycled.
PALETTE = {
    "positive": "#0072B2",   # blue
    "negative": "#D55E00",   # vermillion
    "trace": "#0072B2",
    "series": ["#0072B2", "#D55E00", "#009E73", "#CC79A7",
               "#E69F00", "#56B4E9", "#F0E442", "#000000"],
    "ink": "#1a1a1a",
    "muted": "#6b6b6b",
    "grid": "#e0e0e0",
}


def _style(ax, dark: bool):
    ink = "#e8e8e8" if dark else PALETTE["ink"]
    muted = "#9a9a9a" if dark else PALETTE["muted"]
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(muted)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=muted, labelcolor=ink, width=0.8, labelsize=9)
    ax.xaxis.label.set_color(ink)
    ax.yaxis.label.set_color(ink)
    ax.title.set_color(ink)
    return ink, muted


def plot_spectrum(
    spectrum,
    *,
    ax=None,
    levels: int = 14,
    base_level: float = 0.02,
    factor: float = 1.35,
    show_negative: bool = True,
    color: str | None = None,
    label: str | None = None,
    dark: bool = False,
    title: str | None = None,
    figsize=None,
    projections: bool = False,
):
    """Plot a 1D or 2D :class:`~nmrforge.processing.spectrum.Spectrum`."""

    if spectrum.ndim == 1:
        return _plot_1d(spectrum, ax=ax, color=color, label=label, dark=dark,
                        title=title, figsize=figsize)
    if spectrum.ndim == 2:
        return _plot_2d(spectrum, ax=ax, levels=levels, base_level=base_level,
                        factor=factor, show_negative=show_negative, dark=dark,
                        title=title, figsize=figsize, projections=projections)
    raise ValueError(f"cannot plot a {spectrum.ndim}D grid; use plot_peaks()")


def _plot_1d(spectrum, *, ax, color, label, dark, title, figsize):
    import matplotlib.pyplot as plt

    if ax is None:
        _fig, ax = plt.subplots(figsize=figsize or (9, 3.2))
    ink, muted = _style(ax, dark)
    a = spectrum.axes[0]
    y = np.real(spectrum.data)
    ax.plot(a.ppm, y, lw=1.0, color=color or PALETTE["trace"], label=label)
    ax.axhline(0.0, lw=0.6, color=muted, alpha=0.5)
    ax.set_xlim(a.ppm[0], a.ppm[-1])  # already high -> low
    span = (y.max() - min(0.0, y.min())) or 1.0
    ax.set_ylim(min(0.0, y.min()) - 0.04 * span, y.max() + 0.12 * span)
    ax.set_xlabel(f"{_nuc(a.nucleus)}  /  {a.unit.replace('hz', 'Hz')}")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    if title:
        ax.set_title(title, fontsize=11, loc="left")
    if label:
        ax.legend(frameon=False, fontsize=9, labelcolor=ink)
    return ax


def _plot_2d(spectrum, *, ax, levels, base_level, factor, show_negative,
             dark, title, figsize, projections):
    import matplotlib.pyplot as plt

    data = np.real(spectrum.data)
    peak = np.abs(data).max() or 1.0
    lv = base_level * peak * factor ** np.arange(levels)
    lv = lv[lv < peak * 1.2]
    if len(lv) == 0:
        lv = np.array([0.5 * peak])

    f2, f1 = spectrum.axes[0], spectrum.axes[1]
    if ax is None:
        if projections:
            fig = plt.figure(figsize=figsize or (7.2, 7.2))
            gs = fig.add_gridspec(2, 2, width_ratios=(5, 1), height_ratios=(1, 5),
                                  wspace=0.04, hspace=0.04)
            ax = fig.add_subplot(gs[1, 0])
            ax_top = fig.add_subplot(gs[0, 0], sharex=ax)
            ax_right = fig.add_subplot(gs[1, 1], sharey=ax)
            for a_, d_, horiz in ((ax_top, 0, True), (ax_right, 1, False)):
                pr = spectrum.projection(axis=d_, mode="max")
                _style(a_, dark)
                if horiz:
                    a_.plot(pr.axes[0].ppm, np.real(pr.data), lw=0.8,
                            color=PALETTE["trace"])
                else:
                    a_.plot(np.real(pr.data), pr.axes[0].ppm, lw=0.8,
                            color=PALETTE["trace"])
                a_.set_xticks([])
                a_.set_yticks([])
                for s in a_.spines.values():
                    s.set_visible(False)
        else:
            _fig, ax = plt.subplots(figsize=figsize or (6.4, 6.0))
    _style(ax, dark)

    ax.contour(f2.ppm, f1.ppm, data, levels=lv,
               colors=PALETTE["positive"], linewidths=0.6)
    if show_negative and data.min() < -base_level * peak:
        ax.contour(f2.ppm, f1.ppm, data, levels=-lv[::-1],
                   colors=PALETTE["negative"], linewidths=0.6)
    ax.set_xlim(f2.ppm[0], f2.ppm[-1])
    ax.set_ylim(f1.ppm[0], f1.ppm[-1])
    ax.set_xlabel(f"{_nuc(f2.nucleus)}  /  {f2.unit.replace('hz', 'Hz')}")
    ax.set_ylabel(f"{_nuc(f1.nucleus)}  /  {f1.unit.replace('hz', 'Hz')}")
    if title:
        ax.set_title(title, fontsize=11, loc="left")
    if show_negative and data.min() < -base_level * peak:
        from matplotlib.lines import Line2D

        ax.legend(
            handles=[
                Line2D([], [], color=PALETTE["positive"], lw=1.2, label="Positive"),
                Line2D([], [], color=PALETTE["negative"], lw=1.2, label="Negative"),
            ],
            frameon=False, fontsize=9, loc="upper right",
        )
    return ax


def plot_peaks(peaks, *, dims=(0, 1), ax=None, dark=False, title=None,
               size_scale: float = 260.0, figsize=None, annotate: int = 0):
    """Scatter a peak list, for dimensionalities a grid cannot hold.

    Above 2D there is no hypercube to contour, so the honest display is the
    peak list itself: two chosen dimensions as position, intensity as area,
    and sign as hue.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _fig, ax = plt.subplots(figsize=figsize or (6.4, 6.0))
    ink, muted = _style(ax, dark)
    ppm = peaks.ppm_all()
    x, y = ppm[:, dims[0]], ppm[:, dims[1]]
    inten = peaks.intensities
    sign = np.sign(np.real(peaks.amplitudes))
    s = size_scale * inten / (inten.max() or 1.0)
    for sgn, col, lab in ((1, PALETTE["positive"], "Positive"),
                          (-1, PALETTE["negative"], "Negative")):
        m = sign == sgn
        if m.any():
            ax.scatter(x[m], y[m], s=s[m], facecolors="none",
                       edgecolors=col, linewidths=1.0, label=lab)
    nx = peaks.nuclei[dims[0]] if peaks.nuclei else str(dims[0])
    ny = peaks.nuclei[dims[1]] if peaks.nuclei else str(dims[1])
    ax.set_xlabel(f"{_nuc(nx)}  /  {peaks.unit(dims[0]).replace('hz', 'Hz')}")
    ax.set_ylabel(f"{_nuc(ny)}  /  {peaks.unit(dims[1]).replace('hz', 'Hz')}")
    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.grid(True, lw=0.4, color=PALETTE["grid"], alpha=0.6)
    ax.set_axisbelow(True)
    if annotate:
        for i in np.argsort(-inten)[:annotate]:
            ax.annotate(f"{x[i]:.2f}, {y[i]:.1f}", (x[i], y[i]), fontsize=7,
                        color=muted, xytext=(4, 4), textcoords="offset points")
    if (sign > 0).any() and (sign < 0).any():
        ax.legend(frameon=False, fontsize=9)
    if title:
        ax.set_title(title, fontsize=11, loc="left")
    return ax


def plot_result(result, **kwargs):
    """Plot a :class:`~nmrforge.api.Result`, choosing a sensible display."""
    title = kwargs.pop("title", None)
    if title is None:
        title = (
            f"{result.experiment.name.upper()}   {result.molecule.formula}"
            f"   {result.config.field_mhz:.0f} MHz" if result.config else
            result.experiment.name
        )
    if result.ndim <= 2:
        render_kw = {k: kwargs.pop(k) for k in ("points", "limits", "linewidth_hz",
                                                "lineshape", "mode", "margin_ppm")
                     if k in kwargs}
        return plot_spectrum(result.spectrum(**render_kw), title=title, **kwargs)
    return plot_peaks(result.peaks, title=title + "  (peak map)", **kwargs)


def _nuc(name: str) -> str:
    """Render '13C' as a superscripted label."""
    if name.startswith("DQ-"):
        return "DQ " + _nuc(name[3:])
    i = 0
    while i < len(name) and name[i].isdigit():
        i += 1
    return f"$^{{{name[:i]}}}${name[i:]}" if i else name
