"""The turnkey path, end to end."""
import numpy as np
import pytest

import nmrforge as nf


def test_one_liner_works():
    r = nf.predict("CCO", "1h")
    assert r.ndim == 1
    assert len(r.peaks) > 0
    assert r.molecule.formula == "C2H6O"


def test_ethanol_1h_has_three_resonances():
    r = nf.predict("CCO", "1h", field=400)
    groups = r.peaks.merge(2.0).prune(0.02)
    centres = sorted({round(v, 0) for v in groups.ppm(0)})
    assert len(centres) == 3


def test_integrals_recover_the_proton_count():
    sp = nf.predict("CCO", "1h", field=400).spectrum()
    ch3 = sp.integrate(0.8, 1.7)
    ch2 = sp.integrate(3.3, 4.3)
    assert ch3 / ch2 == pytest.approx(1.5, rel=0.05)


@pytest.mark.parametrize("experiment", ["1h", "cosy", "hsqc", "hmbc", "tocsy", "jres"])
def test_common_experiments_run_from_smiles(experiment):
    r = nf.predict("CC(=O)C", experiment, field=400)
    assert len(r.peaks) > 0
    assert r.ndim == nf.experiment(experiment).ndim


def test_hsqc_correlates_protons_with_their_own_carbons():
    r = nf.predict("CCO", "hsqc", field=400)
    pk = r.peaks.merge(5.0).prune(0.05)
    p = pk.ppm_all()
    # the OCH2 proton near 3.8 must pair with a carbon well downfield of the CH3
    ch2 = p[np.argmin(np.abs(p[:, 0] - 3.8))]
    ch3 = p[np.argmin(np.abs(p[:, 0] - 1.2))]
    assert ch2[1] > ch3[1] + 20


def test_natural_abundance_weighting_is_applied():
    """13C is 1.07 % abundant, so a natural-abundance HSQC is weak."""
    a = nf.predict("CCO", "hsqc", isotopomers="natural")
    b = nf.predict("CCO", "hsqc", isotopomers="labeled")
    assert a.peaks.intensities.max() < 0.1 * b.peaks.intensities.max()


def test_results_carry_provenance():
    r = nf.predict("CCO", "cosy")
    assert r.parameters.level
    assert r.config.field_mhz == 400.0
    assert "cosy" in r.summary()
    assert r.peaks.metadata["formula"] == "C2H6O"


def test_unknown_level_is_reported():
    with pytest.raises(KeyError, match="unknown level"):
        nf.predict("CCO", "1h", level="magic")


def test_a_custom_sequence_can_be_simulated():
    seq = nf.Sequence(
        "spin-echo", ["1H"],
        [nf.Pulse("1H", 90, "x"), nf.Delay(0.01), nf.Pulse("1H", 180, "x"),
         nf.Delay(0.01), nf.Acquire("1H", 0)],
        [nf.Dimension("1H", 0)],
    )
    assert len(nf.predict("CCO", seq).peaks) > 0


def test_parameters_alone():
    p = nf.parameters("c1ccccc1", "fast")
    carbons = [p.shifts[a] for a in p.shifts if p.molecule.symbols[a] == "C"]
    assert all(120 < c < 140 for c in carbons)


def test_symmetrization_makes_equivalent_protons_equal():
    p = nf.parameters("CC(C)C", "fast", symmetrize=True)
    methyl_h = [p.shifts[a] for a in p.shifts if p.molecule.symbols[a] == "H"]
    assert len(set(round(v, 6) for v in methyl_h)) <= 2


def test_3d_experiment_returns_a_peak_list_not_a_grid():
    # a small molecule keeps this quick; 3D on a full spin system is slow
    # by nature and is covered by the marked test below
    r = nf.predict("CO", "hsqctocsy3d", field=400, tau_tocsy=0.03)
    assert r.ndim == 3
    assert len(r.peaks) > 0
    assert r.peaks.frequencies.shape[1] == 3
    with pytest.raises(ValueError, match="1D and 2D"):
        r.spectrum()


@pytest.mark.slow
def test_3d_on_a_full_spin_system():
    """Seven coupled spins in three dimensions: minutes, not seconds."""
    r = nf.predict("CCO", "hsqctocsy3d", field=400, tau_tocsy=0.03)
    assert r.ndim == 3 and len(r.peaks) > 0


@pytest.mark.slow
def test_4d_experiment_runs():
    # a 13C/15N 4D needs both heteronuclei in the same molecule, which only
    # happens in a labelled sample
    r = nf.predict("CN", "noesyhsqchsqc", field=600, tau_m=0.1,
                   isotopomers="labeled")
    assert r.ndim == 4
    assert r.peaks.frequencies.shape[1] == 4
    assert len(r.peaks) > 0


def test_missing_channel_is_reported_clearly():
    """A 15N experiment on a molecule with no nitrogen should say so."""
    with pytest.raises(ValueError, match="produced no signal"):
        nf.predict("CO", "noesyhsqchsqc", field=600)


def test_double_labelling_requirement_is_explained():
    """At natural abundance a triple-resonance experiment sees nothing."""
    with pytest.raises(ValueError, match="isotopically enriched"):
        nf.predict("CN", "noesyhsqchsqc", field=600)


def test_experiment_listing_is_not_empty():
    names = nf.experiments()
    assert "hsqc" in names and "noesy" in names and "hnco" in names
    assert len(names) > 25
