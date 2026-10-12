"""Reading nmrshiftdb2 SD records, from small synthetic files in its format.

Each spectrum is a ``Spectrum <nucleus> <n>`` field of
``shift;intensity+multiplicity;atom`` triples. Asserted: parsed shifts
are the ones written, the multiplicity letters give the attached-proton
count, computed spectra and other solvents are filtered out, and the
records feed the HSQC reference builder under both of nmrshiftdb2's
proton-indexing conventions.
"""

from __future__ import annotations

import pytest

pytest.importorskip("rdkit")

from rdkit import Chem  # noqa: E402
from rdkit.Chem import AllChem  # noqa: E402

from nmrforge.validate import hsqc, nmrshiftdb  # noqa: E402

#: ethanol with explicit hydrogens: C0 (H3-H5), C1 (H6, H7), O2 (H8)
ETHANOL_13C = "18.4;0.0Q;0|58.3;0.0T;1|"
ETHANOL_1H = "1.22;0.0;3|1.22;0.0;4|1.22;0.0;5|3.69;0.0;6|3.69;0.0;7|"
#: toluene with implicit hydrogens, so 1H signals sit on their carbons
TOLUENE_13C = ("21.5;0.0Q;0|137.9;0.0S;1|129.1;0.0D;2|128.3;0.0D;3|"
               "125.4;0.0D;4|128.3;0.0D;5|129.1;0.0D;6|")
TOLUENE_1H = "2.34;0.0;0|7.17;0.0;2|7.25;0.0;3|7.15;0.0;4|7.25;0.0;5|7.17;0.0;6|"


def _mol(smiles: str, explicit_h: bool, **props) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    if explicit_h:
        mol = Chem.AddHs(mol)
    AllChem.Compute2DCoords(mol)
    for key, value in props.items():
        mol.SetProp(key, value)
    return mol


@pytest.fixture
def sd_file(tmp_path):
    path = tmp_path / "nmrshiftdb2_mini.sd"
    writer = Chem.SDWriter(str(path))
    for mol in [
        _mol("CCO", True, **{"nmrshiftdb2 ID": "10001", "CHEMNAME": "ethanol",
                             "Spectrum 13C 0": ETHANOL_13C, "Spectrum 1H 1": ETHANOL_1H,
                             "Solvent": "Chloroform-D1 (CDCl3)",
                             "Field Strength [MHz]": "500", "Temperature [K]": "298 K",
                             "INChI": "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3"}),
        _mol("CCO", True, **{"nmrshiftdb2 ID": "10002", "CHEMNAME": "ethanol (DFT)",
                             "Spectrum 13C 0": "20.1;0.0Q;0|60.0;0.0T;1|",
                             "Solvent": "Chloroform-D1 (CDCl3)",
                             "NMRMethod": "GIAO", "NMRProgram": "Gaussian"}),
        _mol("Cc1ccccc1", False, **{"nmrshiftdb2 ID": "10003", "CHEMNAME": "toluene",
                                    "Spectrum 13C 0": TOLUENE_13C,
                                    "Spectrum 1H 2": TOLUENE_1H,
                                    "Solvent": "Chloroform-D1 (CDCl3)"}),
        _mol("CC(C)=O", True, **{"nmrshiftdb2 ID": "10004", "CHEMNAME": "acetone",
                                 "Spectrum 13C 0": "30.8;0.0Q;0|206.7;0.0S;1|30.8;0.0Q;2|",
                                 "Solvent": "Dimethylsulphoxide-D6 (DMSO-D6)"}),
        _mol("CO", True, **{"nmrshiftdb2 ID": "10005", "CHEMNAME": "no spectrum"}),
    ]:
        writer.write(mol)
    writer.close()
    return path


def test_parse_spectrum_reads_shift_intensity_multiplicity_and_atom():
    sig = nmrshiftdb.parse_spectrum("17.6;0.0Q;10|18.3;1.5T;0|\n131.2;0.0s;4|")
    assert [(s.shift, s.atom_index) for s in sig] == [(17.6, 10), (18.3, 0), (131.2, 4)]
    assert [s.multiplicity for s in sig] == ["Q", "T", "S"]
    assert sig[1].intensity == 1.5
    assert [s.n_attached_protons for s in sig] == [3, 2, 0]


def test_parse_spectrum_tolerates_missing_letters_and_skips_junk():
    sig = nmrshiftdb.parse_spectrum("7.26;;5|-0.5;Q;2|abc;0.0;1|3.1;0.0;x|4.0;0.0|  |")
    assert [(s.shift, s.atom_index, s.multiplicity) for s in sig] == [
        (7.26, 5, ""), (-0.5, 2, "Q")]
    assert sig[0].n_attached_protons is None
    assert sig[1].intensity == 0.0


def test_records_carry_the_written_shifts_and_metadata(sd_file):
    recs = list(nmrshiftdb.iter_records(sd_file))
    assert [r.entry_id for r in recs] == ["10001", "10003", "10004"]
    eth = recs[0]
    assert eth.name == "ethanol"
    assert eth.nuclei() == ["13C", "1H"]
    assert eth.shifts("13C") == {0: 18.4, 1: 58.3}
    assert eth.shifts("1H") == {3: 1.22, 4: 1.22, 5: 1.22, 6: 3.69, 7: 3.69}
    assert eth.attached_protons() == {0: 3, 1: 2}
    assert eth.field_mhz == 500.0
    assert eth.temperature_k == 298.0
    assert eth.inchi.startswith("InChI=1S/C2H6O")
    assert eth.solvent.startswith("Chloroform")
    assert not eth.computed
    assert eth.signals("15N") == [] and eth.shifts("15N") == {}
    assert eth.molecule.symbols.count("H") == 6
    assert eth.molecule.source == "nmrshiftdb2"


def test_multiplicity_agrees_with_the_structure(sd_file):
    """S/D/T/Q is the number of protons on the carbon, so it has to match
    the hydrogen count RDKit sees on each assigned atom."""
    for rec in nmrshiftdb.iter_records(sd_file):
        rd = rec.molecule.rdkit_mol
        for idx, n in rec.attached_protons().items():
            assert rd.GetAtomWithIdx(idx).GetTotalNumHs(includeNeighbors=True) == n


def test_computed_spectra_are_dropped_unless_asked_for(sd_file):
    ids = [r.entry_id for r in nmrshiftdb.iter_records(sd_file, experimental_only=False)]
    assert "10002" in ids
    dft = next(r for r in nmrshiftdb.iter_records(sd_file, experimental_only=False)
               if r.entry_id == "10002")
    assert dft.computed and dft.method == "GIAO"


def test_filters(sd_file):
    def ids(**kw):
        return [r.entry_id for r in nmrshiftdb.iter_records(sd_file, **kw)]

    assert ids(solvent="cdcl3") == ["10001", "10003"]
    assert ids(solvent="DMSO") == ["10004"]
    assert ids(nuclei=["1H"]) == ["10001", "10003"]
    assert ids(nuclei=["15N"]) == []
    assert ids(require_hydrogens=True) == ["10001", "10004"]
    assert ids(limit=2) == ["10001", "10003"]
    assert ids(skip=1) == ["10003", "10004"]


def test_a_missing_file_says_so(tmp_path):
    with pytest.raises(FileNotFoundError, match="nmrforge data"):
        next(nmrshiftdb.iter_records(tmp_path / "absent.sd"))


def test_maybe_float():
    assert nmrshiftdb._maybe_float("400 MHz") == 400.0
    assert nmrshiftdb._maybe_float(298) == 298.0
    assert nmrshiftdb._maybe_float("") is None
    assert nmrshiftdb._maybe_float(None) is None
    assert nmrshiftdb._maybe_float("unknown") is None


def test_hsqc_references_cover_both_proton_conventions(sd_file):
    """Ethanol's protons are indexed by the hydrogen and toluene's by the
    carbon; both must yield one cross peak per observable C-H position."""
    refs = {r.entry_id: r for r in hsqc.iter_references(path=str(sd_file),
                                                        solvent="CDCl3")}
    assert sorted(refs) == ["10001", "10003"]
    eth = sorted((h, c) for h, c, _, _ in refs["10001"].peaks)
    assert eth == [(1.22, 18.4), (3.69, 58.3)]
    tol = sorted((h, c) for h, c, _, _ in refs["10003"].peaks)
    assert tol == [(2.34, 21.5), (7.15, 125.4), (7.17, 129.1), (7.25, 128.3)]
    # the ipso carbon carries no proton and gives no cross peak
    assert all(c != 137.9 for _, c in tol)
    assert refs["10003"].shifts["1H"][0] == 2.34


def test_hsqc_reference_limits(sd_file):
    assert len(list(hsqc.iter_references(path=str(sd_file), limit=1))) == 1
    assert list(hsqc.iter_references(path=str(sd_file), min_peaks=5)) == []
    assert list(hsqc.iter_references(path=str(sd_file), max_heavy_atoms=3)) != []
    assert [r.entry_id for r in hsqc.iter_references(path=str(sd_file),
                                                     max_heavy_atoms=3)] == ["10001"]
