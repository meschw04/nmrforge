"""The CHESHIRE, ADEQUATE-SI and DELTA50 readers, on small inline inputs.

The publisher files these normally read are not redistributable, so the
tests build miniature copies in the same layout. Asserted: slopes,
intercepts and RMSDs land on the right nucleus, coupling matrices keep the
paper's labels and drop the diagonal, and DELTA50's factors, shieldings
and geometries come back as written and compose correctly with an
ORCA/NWChem bridge.
"""

from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest

from nmrforge.validate import adequate, cheshire, delta50

# ---------------------------------------------------------------- CHESHIRE


def _cell(text: str) -> str:
    return f'<td style="border-bottom-style: solid"><p>{text}</p></td>'


def _row(cells) -> str:
    return "<tr>" + "".join(_cell(c) for c in cells) + "</tr>"


def _caption(label: str, nuclei: str, source: str) -> str:
    return (f'<a name="h"><p><b><u>Table #{label}</u></b><br /></a>'
            f"<b>Nuclei:</b> {nuclei}<br /><b>Source:</b> {source}<br />"
            f"<b>Databases:</b> Test Set<br /></p>")


CHESHIRE_PAGE = (
    "<html><body>"
    '<p><a href="#t1">Table #1a:</a> contents entry, no Nuclei line</p>'
    + _caption("1a", "<sup>1</sup>H and <sup>13</sup>C", "Tantillo et al.")
    + "<table>"
    + _row(["G09 Methods", "", "Scaling Factors", "", "Performance"])
    + _row(["<b>Geometry</b>", "<b>NMR</b>", "<b><sup>1</sup>H</b>", "<b><sup>13</sup>C</b>",
            "<sup>1</sup>H Probe Set", "<sup>1</sup>H Test Set",
            "<sup>13</sup>C Test Set", "<sup>13</sup>C Probe Set"])
    + _row(["B3LYP/6-31G(d)<br />\n\t\t(gas phase)", "B3LYP/6-31G(d)<br />\n(giao, gas phase)",
            "slope: -0.9957<br />intercept: 32.2884",
            "slope: -0.9269<br />intercept: 187.4743",
            "RMSD: 0.1974", "RMSD: 0.1870<br />R<sup>2</sup>: 0.9944",
            "RMSD: 2.3581<br />R<sup>2</sup>: 0.9983", "RMSD: 3.6561"])
    + _row(["B3LYP/6-31+G(d,p)", "PBE0/6-311+G(2d,p) (giao, scrf=(solvent=chloroform))",
            "slope: -1.0500<br />intercept: 31.80",
            "slope: -1.0400<br />intercept: 182.00",
            "RMSD: 0.20", "RMSD: 0.10<br />R<sup>2</sup>: 0.9990",
            "RMSD: 1.50<br />R<sup>2</sup>: 0.9990", "RMSD: 2.00"])
    + "</table>"
    + _caption("11a", "<sup>15</sup>N", "Yu, H.; Gao, P; Wang, X.")
    + "<table>"
    + _row(["G09 Methods", "", "Scaling Factors", "Performance"])
    + _row(["Geometry", "NMR", "<sup>15</sup>N", ""])
    + _row(["B3LYP/6-31+G(d,p)", "mPW1PW91/6-311+G(2d,p) (giao, scrf)",
            "slope: \n -1.0180<br />intercept: -152.60", "RMSD: \n 6.11<br />R<sup>2</sup>: 0.9912"])
    + "</table>"
    + "<table><tr><td>a layout table with no factors</td></tr><tr><td>x</td></tr></table>"
    + "</body></html>"
)


@pytest.fixture
def cheshire_entries(tmp_path):
    path = tmp_path / "cheshire_data.htm"
    path.write_text(CHESHIRE_PAGE, encoding="utf-8")
    return cheshire.load_entries(path)


def test_cheshire_reads_every_factor_with_its_own_nucleus(cheshire_entries):
    got = [(e.table, e.nucleus, e.slope, e.intercept) for e in cheshire_entries]
    assert got == [
        ("Table 1a", "1H", -0.9957, 32.2884),
        ("Table 1a", "13C", -0.9269, 187.4743),
        ("Table 1a", "1H", -1.05, 31.80),
        ("Table 1a", "13C", -1.04, 182.0),
        ("Table 11a", "15N", -1.018, -152.6),
    ]
    first = cheshire_entries[0]
    assert first.geometry == "B3LYP/6-31G(d) (gas phase)"
    assert first.method == "B3LYP/6-31G(d) (giao, gas phase)"
    assert first.source == "Tantillo et al."
    assert cheshire_entries[-1].source == "Yu, H.; Gao, P; Wang, X."


def test_cheshire_pairs_rmsd_with_the_test_set_of_the_same_nucleus(cheshire_entries):
    """The probe-set column comes first in this table, so taking the
    nearest performance column would quote the wrong number; and the 13C
    factors must not pick up a proton RMSD."""
    by = {(e.method[:4], e.nucleus): (e.rmsd, e.r2) for e in cheshire_entries}
    assert by[("B3LY", "1H")] == (0.1870, 0.9944)
    assert by[("B3LY", "13C")] == (2.3581, 0.9983)
    assert by[("PBE0", "1H")] == (0.10, 0.999)
    assert by[("mPW1", "15N")] == (6.11, 0.9912)


def test_cheshire_shift_inverts_the_scaling(cheshire_entries):
    """sigma = intercept + slope * delta, so benzene's carbon at 128.4 ppm
    should come back from the shielding the fit predicts for it."""
    e = cheshire_entries[1]
    sigma = e.intercept + e.slope * 128.4
    assert e.shift(sigma) == pytest.approx(128.4)


def test_cheshire_solvent_is_read_from_the_label():
    def entry(table="Table 1a", method=""):
        return cheshire.ScalingEntry(table, "13C", "", method, -1.0, 180.0)

    assert entry(method="(giao, gas phase)").solvent == "gas"
    assert entry(method="scrf=(solvent=chloroform)").solvent == "chloroform"
    assert entry(table="Table 5 - Toluene").solvent == "toluene"
    assert entry(method="(giao, scrf)").solvent == "solution"
    assert entry(method="SMD").solvent == "solution"


def test_cheshire_comparable_filters_and_sorts_best_first(cheshire_entries):
    carbon = cheshire.comparable("13 C", entries=cheshire_entries)
    assert [e.rmsd for e in carbon] == [1.50, 2.3581]
    assert [e.method[:4] for e in cheshire.comparable(
        "13C", functional="pbe-0", entries=cheshire_entries)] == ["PBE0"]
    assert cheshire.comparable("1H", basis="6-311+G(2d,p)", entries=cheshire_entries)[0].rmsd == 0.10
    assert [e.solvent for e in cheshire.comparable(
        "1H", solvent="chloroform", entries=cheshire_entries)] == ["chloroform"]
    assert cheshire.comparable("19F", entries=cheshire_entries) == []


def test_cheshire_nucleus_heading_lookup():
    header = ["Geometry", "NMR", "1H", "13 C Test Set", ""]
    assert cheshire._nucleus_at(header, 2) == "1H"
    assert cheshire._nucleus_at(header, 3) == "13C"
    assert cheshire._nucleus_at(header, 4) is None
    assert cheshire._nucleus_at(header, 9) is None


# ---------------------------------------------------------------- ADEQUATE

JCC_BLOCK = """
                                       Carbons
Carbons        1       2        3        4
      1        -   59.10    -1.34     7.12
      2    59.10       -    59.85    -2.27
      3    -1.34   59.85        -    59.02
      4     7.12   -2.27    59.02        -
                                                    S5
"""

JCH_BLOCK = """
                                       Protons
Carbons        1      2    11a    11b
      1   162.83   2.61   0.08  -0.18
     11     0.04   0.04 141.77 131.85
     12    -0.01  -0.05  -0.61  -6.74   9.99
     13a    1.00   2.00   3.00
"""


def test_jcc_block_keeps_labels_and_leaves_the_diagonal_out():
    t = adequate._parse_block(JCC_BLOCK.splitlines(), "Strychnine", "JCC")
    assert t.columns == ["1", "2", "3", "4"]
    assert t.rows == ["1", "2", "3", "4"]
    assert t.get("1", "2") == 59.10 == t.get(2, 1)
    assert t.get("1", "4") == 7.12
    assert t.get("3", "3") is None
    assert len(t) == 12
    assert t.one_bond == {("1", "2"): 59.10, ("2", "1"): 59.10, ("2", "3"): 59.85,
                          ("3", "2"): 59.85, ("3", "4"): 59.02, ("4", "3"): 59.02}


def test_jch_block_reads_diastereotopic_columns_and_skips_ragged_rows():
    t = adequate._parse_block(JCH_BLOCK.splitlines(), "Strychnine", "JCH")
    assert t.columns == ["1", "2", "11a", "11b"]
    assert t.rows == ["1", "11"]
    assert t.get("11", "11a") == 141.77
    assert t.get("11", "11b") == 131.85
    assert set(t.one_bond) == {("1", "1"), ("11", "11a"), ("11", "11b")}
    # a 2.61 Hz two-bond coupling is not one-bond
    assert ("1", "2") not in t.one_bond


def test_a_block_with_no_numbers_is_no_table():
    assert adequate._parse_block(["Carbons 1 2", "  1  x  y"], "X", "JCC") is None
    assert adequate._parse_block(["  1  1.00  2.00"], "X", "JCC") is None


def test_load_tables_splits_the_text_at_each_table_heading(monkeypatch, tmp_path):
    pdf = tmp_path / "si.pdf"
    pdf.write_bytes(b"%PDF-1.4 placeholder")
    text = ("Supporting information\n"
            "Table 1. DFT calculated JCH couplings (Hz) for Strychnine\n" + JCH_BLOCK
            + "Table 2. DFT calculated JCC couplings (Hz) for Strychnine\n" + JCC_BLOCK
            + "Table 3. DFT calculated JCC couplings (Hz) for Cervinomycin A2   \n"
            "nothing tabulated here\n")
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=text, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    tables = adequate.load_tables(pdf)
    assert calls and calls[0][:2] == ["pdftotext", "-layout"]
    assert [(t.molecule, t.kind, len(t)) for t in tables] == [
        ("Strychnine", "JCH", 8), ("Strychnine", "JCC", 12)]


def test_load_tables_without_the_pdf_is_empty(tmp_path):
    assert adequate.load_tables(tmp_path / "absent.pdf") == []


# ---------------------------------------------------------------- DELTA50

SCALING_CSV = """functional,basis_set,nucleus,solvent,slope,intercept,r_squared,mae,rmsd,n_points,outliers_removed
B3LYP,"6-311+G(2d,p)",1H,CHCl3,-0.9375,29.9176,0.9952,0.1242,0.1631,335,7
B3LYP,"6-311+G(2d,p)",13C,CHCl3,-0.9497,172.6893,0.9978,1.9491,2.6905,219,2
B3LYP,"6-311+G(2d,p)",13C,vacuum,-0.9600,173.5000,0.9970,2.1000,2.9000,219,2
"""

MOLECULES_CSV = """compound_id,name,smiles,inchi,inchikey,molecular_formula,num_h_atoms,num_c_atoms
compound_01,Nitromethane,[H]C([H])([H])[N+](=O)[O-],InChI=1S/CH3NO2/c1-2(3)4/h1H3,X,CH3NO2,3,1
compound_05,Acetone,CC(C)=O,InChI=1S/C3H6O/c1-3(2)4/h1-2H3,Y,C3H6O,6,3
"""

NITROMETHANE_NW = """start molecule
title "NMR Shielding Calculation"

geometry units angstrom noautosym
C     -1.325474   -0.000005   -0.002538
N      0.174089    0.000000   -0.011776
O      0.731302    1.092955    0.003254
O      0.731302   -1.092950    0.003254
H     -1.665785   -0.906616   -0.499708
H     -1.665789    0.906569   -0.499774
H     -1.635114    0.000035    1.045083
end

basis spherical
  * library "6-311+G(2d,p)"
end
"""


@pytest.fixture
def delta50_root(tmp_path, monkeypatch):
    monkeypatch.setenv("NMRFORGE_DATA", str(tmp_path))
    root = tmp_path / "delta50" / "extracted" / "dataset"
    (root / "scaling_factors").mkdir(parents=True)
    (root / "scaling_factors" / "scaling_factors.csv").write_text(SCALING_CSV)
    (root / "molecules").mkdir()
    (root / "molecules" / "molecules.csv").write_text(MOLECULES_CSV)
    (root / "shielding_tensors").mkdir()
    (root / "shielding_tensors" / "shielding_tensors.json").write_text(json.dumps({
        "compound_01": {"chloroform": {"solvent": "Chloroform", "shielding_data": {
            "atom": ["C", "N", "O", "O", "H", "H", "H"],
            "shielding": [114.94, -172.86, -343.46, -343.41, 27.36, 27.36, 27.20]}}}}))
    calc = root / "calculations" / "compound_01" / "chloroform"
    calc.mkdir(parents=True)
    (calc / "shielding.nw").write_text(NITROMETHANE_NW)
    for fn in (delta50.load_molecules, delta50.load_shieldings, delta50.load_scaling_factors):
        fn.cache_clear()
    yield root
    for fn in (delta50.load_molecules, delta50.load_shieldings, delta50.load_scaling_factors):
        fn.cache_clear()


def test_delta50_finds_the_extracted_dataset(delta50_root):
    assert delta50.dataset_root() == delta50_root


def test_delta50_without_the_archive_says_where_it_goes(tmp_path, monkeypatch):
    monkeypatch.setenv("NMRFORGE_DATA", str(tmp_path))
    delta50.load_molecules.cache_clear()
    assert delta50.dataset_root() == tmp_path / "delta50"
    with pytest.raises(FileNotFoundError, match="molecules.csv"):
        delta50.load_molecules()
    delta50.load_molecules.cache_clear()


def test_delta50_molecules_and_factors_read_as_written(delta50_root):
    mols = delta50.load_molecules()
    assert sorted(mols) == ["compound_01", "compound_05"]
    assert mols["compound_05"].name == "Acetone"
    assert (mols["compound_05"].n_h, mols["compound_05"].n_c) == (6, 3)
    rows = delta50.load_scaling_factors()
    assert [(r.nucleus, r.solvent) for r in rows] == [
        ("1H", "CHCl3"), ("13C", "CHCl3"), ("13C", "vacuum")]
    assert rows[1].basis_set == "6-311+G(2d,p)"
    assert rows[1].slope == -0.9497 and rows[1].n_points == 219
    assert delta50.load_shieldings()["compound_01"]["chloroform"]["shielding_data"]["atom"][0] == "C"


def test_delta50_factors_key_on_the_level_they_were_fitted_at(delta50_root):
    lib = delta50.scaling_library_entries()
    assert set(lib) == {("1H", "nwchem/B3LYP/6-311+G(2d,p)/COSMO(chloroform)"),
                        ("13C", "nwchem/B3LYP/6-311+G(2d,p)/COSMO(chloroform)"),
                        ("13C", "nwchem/B3LYP/6-311+G(2d,p)")}
    carbon = lib[("13C", "nwchem/B3LYP/6-311+G(2d,p)/COSMO(chloroform)")]
    assert carbon.rmsd == 2.6905
    assert "219 shifts" in carbon.source
    # TMS-like carbon shielding near the intercept maps to about 0 ppm, and
    # benzene's 128.4 ppm round-trips through the fit
    assert carbon.to_shift(carbon.intercept) == pytest.approx(0.0)
    assert carbon.to_shift(carbon.intercept + carbon.slope * 128.4) == pytest.approx(128.4)


def test_delta50_solvent_matching_accepts_all_three_spellings():
    entry = {"chloroform": {"solvent": "Chloroform"}, "dmso_run": {"solvent": "DMSO"}}
    assert delta50._match_solvent(entry, "CHCl3") == "chloroform"
    assert delta50._match_solvent(entry, "chloroform") == "chloroform"
    assert delta50._match_solvent(entry, "DMSO") == "dmso_run"
    assert delta50._match_solvent(entry, "Water") is None


def test_delta50_published_geometry_is_the_nwchem_input(delta50_root):
    mol = delta50.published_geometry("compound_01", "chloroform")
    assert mol.symbols == ["C", "N", "O", "O", "H", "H", "H"]
    assert mol.coords.shape == (7, 3)
    assert mol.coords[1] == pytest.approx([0.174089, 0.0, -0.011776])
    # a C-N bond of about 1.50 A, as in nitromethane
    assert np.linalg.norm(mol.coords[0] - mol.coords[1]) == pytest.approx(1.50, abs=0.01)
    assert mol.source == "delta50:chloroform"
    # another solvent falls back to whichever calculation exists
    assert delta50.published_geometry("compound_01", "water").symbols == mol.symbols
    assert delta50.published_geometry("compound_99") is None


def test_delta50_composes_nwchem_factors_onto_orca(delta50_root):
    """sigma_ORCA = a*sigma_NW + b and sigma_NW = m*delta + c compose to
    slope a*m and intercept a*c + b, and the bridge's scatter adds to the
    fit's in quadrature."""
    cross = {"solvent": "CHCl3",
             "C": {"slope_orca_vs_nwchem": 1.02, "intercept": -3.0,
                   "residual_rmsd_ppm": 2.0, "n": 300, "r": 0.9999}}
    out = delta50.compose_with_cross_check(cross)
    assert {k[0] for k in out} == {"13C"}
    f = out[("13C", "orca/B3LYP/6-311+G(2d,p)/CPCM(chloroform)")]
    assert f.slope == pytest.approx(1.02 * -0.9497)
    assert f.intercept == pytest.approx(1.02 * 172.6893 - 3.0)
    assert f.rmsd == pytest.approx(np.hypot(2.6905, 2.0))
    # a molecule's ORCA shielding goes back to the shift NWChem's fit gives
    delta = 77.0
    sigma_nw = -0.9497 * delta + 172.6893
    assert f.to_shift(1.02 * sigma_nw - 3.0) == pytest.approx(delta)
    assert ("13C", "orca/B3LYP/6-311+G(2d,p)") in out


def test_delta50_element_and_shipped_cross_check():
    assert delta50._element_of("13C") == "C"
    assert delta50._element_of("1H") == "H"
    shipped = delta50.load_cross_check()
    if shipped is not None:
        assert {"H", "C"} <= set(shipped)
        assert 0.9 < shipped["C"]["slope_orca_vs_nwchem"] < 1.1
