"""Plots follow NMR display conventions, not matplotlib's defaults.

Asserted: ppm axes run high to low on every dimension, axis labels name the
nucleus with a superscripted mass number, 1D traces have no y ticks, 2D
spectra are contoured with positive and negative levels in separate hues,
and a 3D result falls back to a peak map.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402

from nmrforge.api import Result  # noqa: E402
from nmrforge.core.molecule import from_smiles  # noqa: E402
from nmrforge.experiments.library import get as get_experiment  # noqa: E402
from nmrforge.processing.plot import PALETTE, _nuc, plot_peaks, plot_spectrum  # noqa: E402
from nmrforge.processing.spectrum import Axis, Spectrum, render  # noqa: E402
from nmrforge.sim.peaks import PeakList  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _peaks(ppm_rows, amps, nuclei, field=400.0):
    gamma = {"1H": 1.0, "13C": 0.25145, "15N": -0.10136}
    base = [field * gamma[n] for n in nuclei]
    freqs = np.asarray(ppm_rows, float) * np.asarray(base)
    return PeakList(freqs, np.asarray(amps, complex), nuclei=list(nuclei),
                    base_frequencies=base, carriers_ppm=[0.0] * len(nuclei),
                    widths=np.full((len(amps), len(nuclei)), 5.0))


def _left_title(ax):
    return ax.get_title(loc="left")


def _contour_hexes(ax):
    return {to_hex(c.get_edgecolor()[0]) for c in ax.collections}


def test_nucleus_label_superscripts_the_mass_number():
    assert _nuc("13C") == "$^{13}$C"
    assert _nuc("1H") == "$^{1}$H"
    assert _nuc("DQ-1H") == "DQ $^{1}$H"
    assert _nuc("X") == "X"


def test_1d_axis_runs_high_to_low_and_has_no_intensity_ticks():
    sp = render(_peaks([[1.2], [3.7]], [1.0, 2.0], ["1H"]), points=2048)
    ax = plot_spectrum(sp, title="ethanol", label="sim")

    lo, hi = ax.get_xlim()
    assert lo > hi
    assert lo >= 3.7 and hi <= 1.2
    assert "$^{1}$H" in ax.get_xlabel() and "ppm" in ax.get_xlabel()
    assert len(ax.get_yticks()) == 0
    assert not ax.spines["left"].get_visible()
    trace = ax.lines[0]
    assert to_hex(trace.get_color()) == PALETTE["trace"].lower()
    # the tallest point of the drawn trace sits on the stronger peak
    x, y = trace.get_data()
    assert abs(x[np.argmax(y)] - 3.7) < 0.02
    assert _left_title(ax) == "ethanol"
    assert ax.get_legend() is not None


def test_1d_hz_axis_is_labelled_in_hertz():
    sp = Spectrum(np.exp(-np.linspace(-3, 3, 64) ** 2),
                  [Axis("1H", np.linspace(20, -20, 64), 400.0, unit="hz")])
    ax = plot_spectrum(sp)
    assert ax.get_xlabel().endswith("Hz")


def test_2d_contours_have_separate_positive_and_negative_hues():
    # a multiplicity-edited HSQC in miniature: CH3 up, CH2 down
    pl = _peaks([[1.2, 18.0], [3.7, 58.0]], [1.0, -1.0], ["1H", "13C"])
    sp = render(pl, points=(256, 128))
    ax = plot_spectrum(sp, title="edited")

    assert ax.xaxis_inverted() and ax.yaxis_inverted()
    assert "$^{1}$H" in ax.get_xlabel()
    assert "$^{13}$C" in ax.get_ylabel()
    assert _contour_hexes(ax) == {PALETTE["positive"].lower(), PALETTE["negative"].lower()}
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == ["Positive", "Negative"]


def test_2d_without_negative_signal_draws_one_contour_set_and_no_legend():
    sp = render(_peaks([[1.2, 18.0]], [1.0], ["1H", "13C"]), points=(128, 64))
    ax = plot_spectrum(sp)
    assert _contour_hexes(ax) == {PALETTE["positive"].lower()}
    assert ax.get_legend() is None


def test_2d_contour_levels_are_geometric():
    pl = _peaks([[1.2, 18.0]], [1.0], ["1H", "13C"])
    ax = plot_spectrum(render(pl, points=(128, 64)), base_level=0.05, factor=2.0)
    lv = np.asarray(ax.collections[0].levels)
    assert len(lv) > 2
    assert np.allclose(lv[1:] / lv[:-1], 2.0)


def test_2d_projections_add_skyline_panels():
    sp = render(_peaks([[1.2, 18.0], [3.7, 58.0]], [1.0, 0.5], ["1H", "13C"]),
                points=(128, 64))
    ax = plot_spectrum(sp, projections=True)
    fig = ax.figure
    assert len(fig.axes) == 3
    top, right = fig.axes[1], fig.axes[2]
    assert len(top.lines) == 1 and len(right.lines) == 1
    # the top projection is along the 1H axis, the side one along 13C
    assert np.allclose(top.lines[0].get_xdata(), sp.axes[0].ppm)
    assert np.allclose(right.lines[0].get_ydata(), sp.axes[1].ppm)


def test_spectrum_plot_method_and_dark_mode():
    sp = render(_peaks([[2.0]], [1.0], ["1H"]), points=512)
    ax = sp.plot(dark=True)
    assert to_hex(ax.xaxis.label.get_color()) == "#e8e8e8"


def test_plot_spectrum_rejects_3d_grids():
    a = Axis("1H", np.linspace(5, 0, 4), 400.0)
    sp = Spectrum(np.zeros((4, 4, 4)), [a, a, a])
    with pytest.raises(ValueError, match="plot_peaks"):
        plot_spectrum(sp)


def test_peak_map_inverts_both_axes_and_scales_area_by_intensity():
    pl = _peaks([[1.2, 18.0], [3.7, 58.0], [3.7, 58.0]], [2.0, -1.0, 0.5],
                ["1H", "13C"])
    ax = plot_peaks(pl, annotate=1, title="map")
    assert ax.xaxis_inverted() and ax.yaxis_inverted()
    pos, neg = ax.collections
    assert to_hex(pos.get_edgecolor()[0]) == PALETTE["positive"].lower()
    assert to_hex(neg.get_edgecolor()[0]) == PALETTE["negative"].lower()
    # area is proportional to |amplitude|, the strongest at the full scale
    assert np.allclose(sorted(pos.get_sizes()), [65.0, 260.0])
    assert np.allclose(neg.get_sizes(), [130.0])
    assert len(ax.texts) == 1 and ax.texts[0].get_text() == "1.20, 18.0"
    assert ax.get_legend() is not None


def test_result_plot_renders_1d_and_2d_and_titles_with_formula():
    import nmrforge as nf

    r = nf.predict("CCO", "cosy", field=400)
    ax = r.plot(points=(128, 128))
    assert _left_title(ax).startswith("COSY") and "C2H6O" in _left_title(ax)
    assert "400 MHz" in _left_title(ax)
    assert ax.xaxis_inverted() and ax.yaxis_inverted()
    assert "$^{1}$H" in ax.get_xlabel() and "$^{1}$H" in ax.get_ylabel()
    assert len(ax.collections) >= 1


def test_3d_result_is_drawn_as_a_peak_map():
    pl = _peaks([[1.2, 50.0, 3.4], [3.4, 50.0, 3.4]], [1.0, 0.4], ["1H", "13C", "1H"])
    r = Result(molecule=from_smiles("CO"), experiment=get_experiment("hsqctocsy3d"),
               peaks=pl)
    ax = r.plot(dims=(0, 1))
    assert _left_title(ax).endswith("(peak map)")
    assert "$^{13}$C" in ax.get_ylabel()
    assert ax.xaxis_inverted() and ax.yaxis_inverted()
    offsets = ax.collections[0].get_offsets()
    assert np.allclose(sorted(offsets[:, 0]), [1.2, 3.4])
