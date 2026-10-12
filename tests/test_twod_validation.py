"""HMBC and COSY against the assigned NMReDATA correlations."""

from __future__ import annotations

import pytest

pytest.importorskip("rdkit")

from nmrforge.validate.nmredata import (  # noqa: E402
    fixture_dir,
    iter_fixtures,
    read_records,
    resolve_labels,
)

pytestmark = pytest.mark.skipif(not fixture_dir().is_dir(),
                                reason="NMReDATA fixtures not vendored")


def test_the_fixtures_carry_assigned_two_dimensional_correlations():
    counts = {}
    for record in iter_fixtures():
        for experiment in record.experiments:
            counts[experiment] = counts.get(experiment, 0) + len(
                record.by_experiment(experiment))
    assert counts.get("hmbc", 0) > 50
    assert counts.get("cosy", 0) > 20
    assert counts.get("hsqc", 0) > 20


def test_labels_resolve_onto_the_right_atoms():
    """A bare number is a molfile index and H<n> is a proton on atom n.
    Verified rather than assumed: the convention does not hold for every
    label, and the ones it fails for must be refused, not guessed."""
    resolved = refused = 0
    for record in iter_fixtures():
        ok, no = resolve_labels(record)
        rd = record.molecule().rdkit_mol
        for label, atoms in ok.items():
            want = "H" if label.upper().startswith(("H", "ME")) else "C"
            for a in atoms:
                assert rd.GetAtomWithIdx(a).GetSymbol() == want, label
        resolved += len(ok)
        refused += len(no)
    assert resolved > 250
    assert refused > 0, "refusing nothing means the check is not checking"


def test_diastereotopic_partners_get_different_atoms():
    """H8a and H8b are the two protons of one CH2 with different measured
    shifts. Handing both every hydrogen on the carbon gives them the same
    shift, which puts their cross peak on the diagonal and loses it --
    that cost nine correlations before it was fixed."""
    record = next(r for r in iter_fixtures() if r.has_known_error)
    resolved, _ = resolve_labels(record)
    pairs = [(a, b) for a in resolved for b in resolved
             if a != b and a.rstrip("ab") == b.rstrip("ab")
             and a.endswith("a") and b.endswith("b")]
    assert pairs, "no diastereotopic pair found to check"
    for a, b in pairs:
        assert set(resolved[a]).isdisjoint(resolved[b]), f"{a} and {b} overlap"


def test_the_file_with_a_planted_error_is_caught():
    """One fixture deliberately contains an error. A validator that calls
    it clean is not validating anything."""
    record = next(r for r in iter_fixtures() if r.has_known_error)
    _, refused = resolve_labels(record)
    assert refused, "the deliberate error went unnoticed"
    assert any("bears no hydrogen" in why for why in refused.values())


def test_a_clean_record_reproduces_every_short_range_correlation():
    """The engine has to transfer through the couplings it was given: two
    and three bonds. Four-bond HMBC correlations are real but have no
    coupling in the model, so they are excluded here and reported
    separately by examples/validate_2d.py."""
    from rdkit.Chem import rdmolops

    from nmrforge.validate.twod import score_record

    record = next(r for r in read_records(
        fixture_dir() / "arborinine_full_assignments__compound1.nmredata.sdf"))
    resolved, _ = resolve_labels(record)
    rd = record.molecule().rdkit_mol
    dist = rdmolops.GetDistanceMatrix(rd)

    score = score_record(record, "hmbc")
    assert not score.error
    for label in score.missed:
        a, b = label.split("/")
        sep = min(int(dist[resolved[a][0], h]) for h in resolved[b])
        assert sep > 3, f"{label} is {sep} bonds and should have been found"


def test_hsqc_relay_peaks_are_weak_antiphase_physics():
    """3J(HH) evolving in the INEPT delays leaks ~1% onto a neighbour proton.

    The HSQC validation counts these as peaks with no assignment; they are
    real, weak and antiphase, so they must stay weak and must vanish
    without the homonuclear coupling.
    """
    import numpy as np

    from nmrforge.core.nuclei import get_isotope
    from nmrforge.core.spin_system import Spin, SpinSystem
    from nmrforge.experiments.library import get
    from nmrforge.sim.simulator import SimulationConfig, Simulator

    h, c = get_isotope("1H"), get_isotope("13C")
    cfg = SimulationConfig(field_mhz=500.0, linewidth_hz=2.0,
                           carriers_ppm={"1H": 5.0, "13C": 100.0})

    def ratio(jhh):
        j = np.zeros((3, 3))
        j[0, 1] = j[1, 0] = 145.0
        j[1, 2] = j[2, 1] = jhh
        pl = Simulator(SpinSystem([Spin(c, 40.0, "C1"), Spin(h, 2.0, "H1"), Spin(h, 3.0, "H2")], j),
                       cfg).run(get("hsqc"))
        pp, amp = pl.ppm_all(), pl.amplitudes
        relay = np.abs(pp[:, 0] - 3.0) < 0.1
        main = np.abs(amp[np.abs(pp[:, 0] - 2.0) < 0.1]).sum()
        return np.abs(amp[relay]).sum() / main, abs(amp[relay].sum()) / main

    assert ratio(0.0)[0] == 0.0
    gross, net = ratio(7.0)
    assert 0.005 < gross < 0.02
    assert net < 0.002
