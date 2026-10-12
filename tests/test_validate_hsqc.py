"""HSQC reference peaks from assigned shifts, and scoring a simulation on them.

The cross peaks an HSQC must show are read off the assignments: one per
observable C-H position, so a methyl gives one peak and a CH2 with
diastereotopic protons gives two. Simulating from the measured shifts of
an NMReDATA fixture must then put a cross peak on every one of them.
"""

from __future__ import annotations

import pytest

pytest.importorskip("rdkit")

from rdkit import Chem  # noqa: E402
from rdkit.Chem import AllChem  # noqa: E402

from nmrforge.validate import hsqc  # noqa: E402
from nmrforge.validate.nmredata import (  # noqa: E402
    fixture_dir,
    iter_fixtures,
    resolve_labels,
)


def ethanol():
    """CH3 C0 (H3-H5), CH2 C1 (H6, H7), OH O2 (H8)."""
    from nmrforge.core.molecule import from_smiles

    mol = from_smiles("CCO")
    assert mol.symbols[:3] == ["C", "C", "O"]
    return mol


def fixture_reference(prefix: str) -> tuple[hsqc.HsqcReference, object]:
    record = next(r for r in iter_fixtures("hsqc") if r.name.startswith(prefix))
    mol = record.molecule()
    resolved, _ = resolve_labels(record)
    shifts: dict[str, dict[int, float]] = {"13C": {}, "1H": {}}
    for label, atoms in resolved.items():
        element = mol.symbols[atoms[0]]
        if element not in ("H", "C"):
            continue
        for a in atoms:
            shifts["1H" if element == "H" else "13C"][a] = record.assignments[label].shift
    peaks = hsqc.reference_peaks(mol, shifts)
    return hsqc.HsqcReference(mol, peaks, entry_id=record.name, shifts=shifts), record


def test_a_methyl_gives_one_cross_peak_and_inequivalent_ch2_protons_two():
    mol = ethanol()
    shifts = {"13C": {0: 18.4, 1: 58.3},
              "1H": {3: 1.22, 4: 1.22, 5: 1.22, 6: 3.65, 7: 3.72, 8: 2.6}}
    peaks = hsqc.reference_peaks(mol, shifts)
    assert sorted((h, c) for h, c, _, _ in peaks) == [(1.22, 18.4), (3.65, 58.3), (3.72, 58.3)]
    # every peak pairs a proton with the carbon it is bonded to
    rd = mol.rdkit_mol
    for _, _, h, c in peaks:
        assert rd.GetBondBetweenAtoms(h, c) is not None
    # the hydroxyl proton has no carbon and no cross peak
    assert all(h != 8 for _, _, h, _ in peaks)


def test_a_proton_indexed_by_its_carbon_is_read_too():
    """nmrshiftdb2 files a proton signal under its carbon when the
    hydrogen is implicit; that convention must give the same peak."""
    mol = ethanol()
    peaks = hsqc.reference_peaks(mol, {"13C": {0: 18.4, 1: 58.3}, "1H": {0: 1.22, 1: 3.69}})
    assert sorted((h, c, ci) for h, c, _, ci in peaks) == [(1.22, 18.4, 0), (3.69, 58.3, 1)]
    assert {hi for *_, hi, ci in peaks if ci == 0} <= {3, 4, 5}


def test_implicit_hydrogens_still_give_a_peak_with_no_proton_index():
    from nmrforge.core.molecule import Molecule

    rd = Chem.MolFromSmiles("CO")
    AllChem.Compute2DCoords(rd)
    mol = Molecule(symbols=["C", "O"], coords=rd.GetConformer().GetPositions(), rdkit_mol=rd)
    assert hsqc.reference_peaks(mol, {"13C": {0: 50.4}, "1H": {0: 3.43}}) == [(3.43, 50.4, -1, 0)]


def test_unassigned_or_out_of_range_atoms_give_nothing():
    mol = ethanol()
    assert hsqc.reference_peaks(mol, {"13C": {0: 18.4}, "1H": {}}) == []
    assert hsqc.reference_peaks(mol, {"1H": {3: 1.22}}) == []
    # proton on C0 but only C1 assigned; and an index past the molecule
    assert hsqc.reference_peaks(mol, {"13C": {1: 58.3}, "1H": {3: 1.22, 99: 2.0}}) == []


@pytest.mark.skipif(not fixture_dir().is_dir(), reason="NMReDATA fixtures not vendored")
def test_every_assigned_hsqc_correlation_is_a_reference_peak():
    """Caryophyllene oxide's file lists its HSQC correlations explicitly,
    so the peaks derived from the assignments must contain every one whose
    labels resolve, including both protons of each diastereotopic CH2."""
    ref, record = fixture_reference("caryophyllene_oxide")
    resolved, _ = resolve_labels(record)
    checked = 0
    for corr in record.by_experiment("hsqc"):
        if corr.label_1 not in resolved or corr.label_2 not in resolved:
            continue
        # resolve_labels puts primed labels on the unprimed atom, but this
        # file's 5' is atom 6, so C5 and its methyl take 5''s shifts
        if corr.label_1.rstrip("'") == "5":
            continue
        assert any(abs(h - corr.shift_2) < 1e-3 and abs(c - corr.shift_1) < 1e-2
                   for h, c, _, _ in ref.peaks), (corr.label_1, corr.label_2)
        checked += 1
    assert checked >= 14
    on_c2 = sorted(h for h, c, _, _ in ref.peaks if abs(c - 39.7568) < 1e-3)
    assert on_c2 == pytest.approx([1.6399, 1.7034])
    assert ref.n_peaks == len(ref.peaks)


@pytest.mark.skipif(not fixture_dir().is_dir(), reason="NMReDATA fixtures not vendored")
def test_simulating_from_measured_shifts_recovers_every_cross_peak():
    """With the shifts fed in, a cross peak away from its measured
    position can only come from the pulse sequence or the spin dynamics."""
    ref, _ = fixture_reference("caryophyllene_oxide")
    score = hsqc.score_hsqc(ref)
    assert score.error == ""
    assert score.n_expected == ref.n_peaks
    assert score.matched == ref.n_peaks
    assert score.missing == 0
    assert score.recall == 1.0
    assert score.spurious == 0
    assert score.max_h_ppm < 0.01
    assert score.max_c_ppm < 0.01


def test_ethanol_shows_its_two_cross_peaks_and_nothing_else():
    """The CH3 and CH2 couple to each other through 3J(HH), which splits
    each cross peak into a multiplet; that must still count as one peak."""
    ref = hsqc.HsqcReference(ethanol(), [(1.22, 18.4, 3, 0), (3.69, 58.3, 6, 1)])
    score = hsqc.score_hsqc(ref)
    assert (score.matched, score.missing, score.spurious) == (2, 0, 0)
    assert score.n_simulated > 2
    assert score.mae_h_ppm < 0.01 and score.mae_c_ppm < 0.01
    assert score.seconds > 0


def test_recall_is_undefined_without_expected_peaks():
    score = hsqc.HsqcScore("x", 0, 0)
    assert score.recall != score.recall


def test_clustering_merges_a_multiplet_but_not_distinct_resonances():
    lines = [(3.690, 58.3), (3.704, 58.3), (3.676, 58.3)]
    methoxys = [(3.80, 55.2), (3.80, 56.0)]
    out = hsqc._cluster(lines + methoxys, 0.04, 0.30)
    assert len(out) == 3
    assert any(h == pytest.approx(3.69) and c == pytest.approx(58.3) for h, c in out)
    assert hsqc._cluster([], 0.04, 0.3) == []


def test_bond_helpers_follow_the_graph():
    mol = ethanol()
    assert hsqc._bonded(mol, 0, 1)
    assert not hsqc._bonded(mol, 0, 2)
    assert hsqc._bonds_apart(mol, 3, 2) == 3
    assert hsqc._bonds_apart(mol, 3, 8) == 4
