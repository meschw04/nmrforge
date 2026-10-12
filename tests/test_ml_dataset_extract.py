"""Extracting training records from an nmrshiftdb2-style SD file.

Asserted on a two-molecule file written here: carbon shifts land on carbons
of the stored SMILES after canonical renumbering, a proton signal indexed by
its carbon is spread over that carbon's hydrogens, implausible shifts and
computed spectra are dropped, and records survive a JSONL round trip.
"""

import pytest

from nmrforge.ml.dataset import extract, load_jsonl, parse_smiles, write_jsonl

rdkit = pytest.importorskip("rdkit")
from rdkit import Chem  # noqa: E402


def _write_sdf(path):
    w = Chem.SDWriter(str(path))
    # ethanol, heavy atoms only, as most nmrshiftdb2 molfiles are: C0 C1 O2
    m = Chem.MolFromSmiles("OCC")
    m = Chem.RenumberAtoms(m, [2, 1, 0])
    assert [a.GetSymbol() for a in m.GetAtoms()] == ["C", "C", "O"]
    m.SetProp("nmrshiftdb2 ID", "100")
    m.SetProp("Solvent", "Chloroform-D1 (CDCl3)")
    m.SetProp("Spectrum 13C 0", "18.1;0.0Q;0|58.3;0.0T;1|")
    # proton signals indexed by the carbon they sit on, plus the OH by oxygen
    m.SetProp("Spectrum 1H 0", "1.22;0.0;0|3.69;0.0;1|2.6;0.0;2|")
    w.write(m)

    comp = Chem.MolFromSmiles("CC")
    comp.SetProp("nmrshiftdb2 ID", "200")
    comp.SetProp("NMRProgram", "Gaussian")
    comp.SetProp("Spectrum 13C 0", "7.0;0.0Q;0|7.0;0.0Q;1|")
    w.write(comp)

    # a carbon shift no real molecule has, so nothing of this record survives
    bad = Chem.MolFromSmiles("C")
    bad.SetProp("nmrshiftdb2 ID", "300")
    bad.SetProp("Spectrum 13C 0", "999.0;0.0Q;0|")
    w.write(bad)
    w.close()


@pytest.fixture
def sdf(tmp_path):
    p = tmp_path / "mini.sd"
    _write_sdf(p)
    return p


def test_extract_keeps_only_the_experimental_plausible_record(sdf, capsys):
    recs = list(extract(path=str(sdf), progress_every=1))
    assert [r.entry_id for r in recs] == ["100"]
    assert recs[0].solvent == "Chloroform-D1 (CDCl3)"
    assert "scanned 2, kept 1" in capsys.readouterr().out


def test_carbon_shifts_follow_the_written_atom_order(sdf):
    (rec,) = extract(path=str(sdf), progress_every=0)
    mol = parse_smiles(rec.smiles)
    c = rec.shifts["13C"]
    assert sorted(c.values()) == [18.1, 58.3]
    for idx, shift in c.items():
        atom = mol.GetAtomWithIdx(idx)
        assert atom.GetSymbol() == "C"
        oxygen_bonded = any(n.GetSymbol() == "O" for n in atom.GetNeighbors())
        # the carbon bearing the oxygen is the deshielded one
        assert oxygen_bonded == (shift == 58.3)


def test_proton_signals_spread_over_the_hydrogens_they_were_indexed_by(sdf):
    (rec,) = extract(path=str(sdf), progress_every=0)
    mol = parse_smiles(rec.smiles)
    h = rec.shifts["1H"]
    assert sorted(h.values()) == [1.22] * 3 + [2.6] + [3.69] * 2
    for idx, shift in h.items():
        atom = mol.GetAtomWithIdx(idx)
        assert atom.GetSymbol() == "H"
        parent = atom.GetNeighbors()[0]
        if shift == 2.6:
            assert parent.GetSymbol() == "O"
        else:
            n_h = sum(nb.GetSymbol() == "H" for nb in parent.GetNeighbors())
            assert n_h == (3 if shift == 1.22 else 2)


def test_extract_limit_and_nuclei_filter(sdf):
    assert len(list(extract(path=str(sdf), limit=1, progress_every=0))) == 1
    (rec,) = extract(path=str(sdf), nuclei=("13C",), progress_every=0)
    assert set(rec.shifts) == {"13C"}


def test_jsonl_round_trip(sdf, tmp_path):
    out = tmp_path / "sub" / "records.jsonl"
    n = write_jsonl(extract(path=str(sdf), progress_every=0), out)
    assert n == 1
    back = load_jsonl(out)
    (orig,) = extract(path=str(sdf), progress_every=0)
    assert back[0] == orig
    with out.open("a") as fh:
        fh.write("\n" + orig.to_json() + "\n")
    assert len(load_jsonl(out)) == 2
    assert len(load_jsonl(out, limit=1)) == 1
