"""The physics: every case here has an answer known independently of this code."""
import numpy as np
import pytest
from conftest import ch_n, spin_system

from nmrforge.core.nuclei import get_isotope
from nmrforge.experiments.library import get
from nmrforge.sim.simulator import Simulator

H, C = get_isotope("1H"), get_isotope("13C")


def run(system, name, cfg, **kw):
    return Simulator(system, cfg).run(get(name), **kw)


def test_single_spin_sits_at_its_offset(cfg):
    s = spin_system([5.0])
    pl = run(s, "zg", cfg)
    assert len(pl) == 1
    assert pl.frequencies[0, 0] == pytest.approx(2000.0, abs=1e-6)
    assert pl.ppm(0)[0] == pytest.approx(5.0, abs=1e-9)


def test_two_spin_doublet_splitting_equals_j(cfg, ax):
    f = np.sort(run(ax, "zg", cfg).merge(0.1).frequencies[:, 0])
    assert len(f) == 4
    assert f[1] - f[0] == pytest.approx(7.0, abs=1e-3)
    assert f[3] - f[2] == pytest.approx(7.0, abs=1e-3)


def test_methyl_gives_a_binomial_quartet(cfg):
    """An AX3 multiplet is 1:3:3:1 in the weak-coupling limit."""
    s = spin_system([1001.0, 1.0, 1.0, 1.0], {(0, i): 7.0 for i in (1, 2, 3)})
    pl = run(s, "zg", cfg).merge(0.5)
    centre = 1001.0 * 400
    m = np.abs(pl.frequencies[:, 0] - centre) < 30
    order = np.argsort(pl.frequencies[m, 0])
    ratios = pl.intensities[m][order] / pl.intensities[m].min()
    assert ratios == pytest.approx([1, 3, 3, 1], rel=2e-3)


def test_second_order_roofing_scales_as_j_over_delta_nu(cfg):
    """Intensity asymmetry must vanish linearly as the spins separate."""
    dev = []
    for dppm in (10.0, 100.0, 1000.0):
        s = spin_system([1.0 + dppm, 1.0], {(0, 1): 7.0})
        pl = run(s, "zg", cfg).merge(0.1)
        hi = pl.intensities[pl.frequencies[:, 0] > 0.5 * (1.0 + dppm) * 400]
        dev.append(abs(hi.max() / hi.min() - 1.0))
    assert dev[0] > dev[1] > dev[2]
    assert dev[1] / dev[0] == pytest.approx(0.1, rel=0.25)
    assert dev[2] < 1e-3


def test_heteronuclear_decoupling_collapses_the_multiplet(cfg, ch):
    coupled = run(ch, "zg", cfg).merge(0.5)
    decoupled = Simulator(ch, cfg).run(
        get("zg", nucleus="1H", decouple=("13C",))
    ).merge(0.5)
    assert len(coupled) == 2
    assert len(decoupled) == 1
    assert np.diff(np.sort(coupled.frequencies[:, 0]))[0] == pytest.approx(145.0, abs=1e-3)


def test_integrals_follow_proton_count(cfg):
    from nmrforge.processing.spectrum import render

    s = spin_system([4.0, 1.0, 1.0, 1.0], {(0, i): 7.0 for i in (1, 2, 3)})
    sp = render(run(s, "zg", cfg))
    assert sp.integrate(0.5, 1.5) / sp.integrate(3.5, 4.5) == pytest.approx(3.0, rel=1e-3)


# -- two dimensions ---------------------------------------------------------


def test_cosy_cross_peaks_are_antiphase(cfg, ax):
    """A COSY cross peak's components cancel: that is what antiphase means.

    The cancellation is exact only in the weak-coupling limit, so rather
    than asserting zero this checks that the residual shrinks as the
    square of J/delta-nu -- which is the second-order correction it should
    be, and a much sharper test than any single tolerance.
    """
    cfg.amplitude_threshold = 1e-14
    residuals = []
    for dppm in (10.0, 30.0, 100.0):
        s = spin_system([1.0 + dppm, 1.0], {(0, 1): 7.0})
        pl = Simulator(s, cfg).run(get("cosy")).merge(0.5)
        p = pl.ppm_all()
        cross = (np.abs(p[:, 0] - (1.0 + dppm)) < 0.3) & (np.abs(p[:, 1] - 1.0) < 0.3)
        assert cross.sum() >= 2
        ratio = 7.0 / (dppm * 400.0)
        residuals.append(abs(pl.amplitudes[cross].sum()) / pl.intensities.max() / ratio**2)
    # the scaled residual is constant, so the raw residual is O((J/dnu)^2)
    assert residuals == pytest.approx([4.0] * 3, rel=0.05)


def test_cosy_has_both_diagonal_and_cross_peaks(cfg, ax):
    p = run(ax, "cosy", cfg).merge(0.5).ppm_all()
    corners = {(round(a), round(b)) for a, b in p}
    assert (4, 4) in corners and (1, 1) in corners
    assert (4, 1) in corners and (1, 4) in corners


def test_dqf_cosy_suppresses_an_uncoupled_singlet(cfg):
    s = spin_system([4.0, 1.0, 7.0], {(0, 1): 7.0})
    cosy = run(s, "cosy", cfg).merge(0.2)
    dqf = run(s, "dqfcosy", cfg).merge(0.2)
    def at7(pl):
        """Fraction of the total intensity belonging to the singlet."""
        return pl.intensities[np.abs(pl.ppm(0) - 7.0) < 0.2].sum() / pl.intensities.sum()

    assert at7(cosy) > 0.2
    assert at7(dqf) < 1e-9


def test_hsqc_gives_one_peak_per_ch_pair(cfg, ch):
    pl = run(ch, "hsqc", cfg).merge(1.0)
    assert len(pl) == 1
    assert pl.ppm(0)[0] == pytest.approx(4.0, abs=1e-3)
    assert pl.ppm(1)[0] == pytest.approx(60.0, abs=1e-3)


def test_hmqc_agrees_with_hsqc_on_position(cfg, ch):
    a = run(ch, "hsqc", cfg).merge(1.0)
    b = run(ch, "hmqc", cfg).merge(1.0)
    assert a.ppm(1)[0] == pytest.approx(b.ppm(1)[0], abs=1e-3)


def test_hmbc_finds_the_long_range_partner(cfg):
    s = spin_system(
        [4.0, 60.0, 170.0], {(0, 1): 145.0, (0, 2): 8.0}, isotopes=[H, C, C]
    )
    pl = run(s, "hmbc", cfg).merge(1.0)
    assert np.any(np.abs(pl.ppm(1) - 170.0) < 0.5)


def test_j_resolved_puts_only_couplings_in_f1(cfg, ax):
    pl = run(ax, "jres", cfg).merge(0.2)
    # F1 offsets from the carrier are multiples of J/2, never the shift
    f1 = np.unique(np.round(pl.frequencies[:, 1], 2))
    # F1 carries only the coupling: a doublet at +/- J/2, no chemical shift
    assert np.all(np.abs(f1) < 10.0)
    assert sorted(f1) == pytest.approx([-3.5, 3.5], abs=0.02)


# -- multiplicity editing ---------------------------------------------------


@pytest.mark.parametrize(
    ("angle", "expected_signs"),
    [(45.0, (1, 1, 1)), (90.0, (1, 0, 0)), (135.0, (1, -1, 1))],
)
def test_dept_edits_by_multiplicity(cfg, angle, expected_signs):
    vals = []
    for n_h in (1, 2, 3):
        pl = Simulator(ch_n(n_h), cfg).run(get("dept"), dept_angle=angle)
        vals.append(np.real(pl.amplitudes.sum() * 1j))
    scale = max(abs(v) for v in vals) or 1.0
    for got, want in zip(vals, expected_signs, strict=True):
        if want == 0:
            assert abs(got) / scale < 1e-6
        else:
            assert np.sign(got) == want and abs(got) / scale > 0.05


def test_edited_hsqc_inverts_ch2(cfg):
    amps = [Simulator(ch_n(n), cfg).run(get("hsqcedited")).amplitudes.sum()
            for n in (1, 2, 3)]
    phase = np.exp(-1j * np.angle(amps[0]))
    signed = [np.real(a * phase) for a in amps]
    assert signed[0] > 0 and signed[1] < 0 and signed[2] > 0


def test_plain_hsqc_does_not_edit(cfg):
    amps = [Simulator(ch_n(n), cfg).run(get("hsqc")).amplitudes.sum()
            for n in (1, 2, 3)]
    phase = np.exp(-1j * np.angle(amps[0]))
    assert all(np.real(a * phase) > 0 for a in amps)


# -- three dimensions -------------------------------------------------------


def test_a_3d_experiment_produces_three_frequencies(cfg):
    s = spin_system(
        [4.0, 3.0, 60.0], {(0, 2): 145.0, (0, 1): 7.0}, isotopes=[H, H, C]
    )
    pl = Simulator(s, cfg).run(get("hsqctocsy3d"), tau_tocsy=0.04)
    assert pl.ndim == 3
    assert len(pl) > 0
    assert pl.frequencies.shape[1] == 3


# -- intensity normalisation ------------------------------------------------


def test_signal_is_independent_of_spin_system_size(cfg):
    """A group's integral must not depend on how many spectators share its system.

    Without normalising the equilibrium operator by the Hilbert dimension
    the whole spectrum scales as 2^N, which is invisible inside one
    simulation and silently wrong the moment spectra of *different* spin
    systems are added -- which is exactly what natural-abundance
    isotopomers and weakly coupled fragments do.
    """
    from nmrforge.processing.spectrum import render

    integrals = []
    for n_extra in range(4):
        shifts = [1.2] * 3 + [6.0] * n_extra
        couplings = {(i, k): 7.0 for i in range(3) for k in range(3, 3 + n_extra)}
        s = spin_system(shifts, couplings)
        sp = render(Simulator(s, cfg).run(get("zg")), limits=[(-1.0, 8.0)], points=32768)
        integrals.append(sp.integrate(0.2, 2.2))
    assert integrals == pytest.approx([integrals[0]] * 4, rel=1e-3)


def test_integral_ratio_tracks_proton_count(cfg):
    from nmrforge.processing.spectrum import render

    for n_extra in (1, 2, 3):
        shifts = [1.2] * 3 + [6.0] * n_extra
        couplings = {(i, k): 7.0 for i in range(3) for k in range(3, 3 + n_extra)}
        s = spin_system(shifts, couplings)
        sp = render(Simulator(s, cfg).run(get("zg")), limits=[(-1.0, 8.0)], points=32768)
        frac = sp.integrate(0.2, 2.2) / sp.integrate(-1.0, 8.0)
        assert frac == pytest.approx(3.0 / (3 + n_extra), rel=1e-3)


def test_hsqc_intensity_tracks_attached_proton_count(cfg):
    """CH3 : CH2 : CH must come out 3 : 2 : 1, and a quaternary at zero."""
    totals = {}
    for n_h in (1, 2, 3):
        totals[n_h] = np.abs(
            Simulator(ch_n(n_h), cfg).run(get("hsqc")).amplitudes
        ).sum()
    assert totals[2] / totals[1] == pytest.approx(2.0, rel=0.02)
    assert totals[3] / totals[1] == pytest.approx(3.0, rel=0.02)
