"""The atom ordering a stored SMILES implies must match its shift indices."""

from __future__ import annotations

import pytest

from nmrforge.ml.dataset import ShiftRecord, parse_smiles

rdkit = pytest.importorskip("rdkit")
from rdkit import Chem  # noqa: E402


@pytest.mark.parametrize("smiles", [
    "CC(=O)Oc1ccccc1C(=O)O", "c1ccccc1", "CC[C@H](N)C(=O)O",
    "OC1=CC=CC=C1Br", "CCO", "C1CCCCC1", "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
])
def test_parse_smiles_preserves_every_atom_and_its_position(smiles):
    """Round-tripping through the writer must not renumber or drop atoms.

    RDKit's parser strips explicit hydrogens by default, which renumbers
    everything after the first one; parse_smiles turns that off.
    """
    original = Chem.AddHs(Chem.MolFromSmiles(smiles))
    written = Chem.MolToSmiles(original)
    order = list(map(int, original.GetProp("_smilesAtomOutputOrder")
                     .strip("[],").split(",")))
    back = parse_smiles(written)

    assert back is not None
    assert back.GetNumAtoms() == original.GetNumAtoms()
    for new_i, old_i in enumerate(order):
        assert (back.GetAtomWithIdx(new_i).GetSymbol()
                == original.GetAtomWithIdx(old_i).GetSymbol())


def test_stored_record_indices_land_on_the_right_element():
    """A 13C index must name a carbon once the record is read back."""
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    smiles = Chem.MolToSmiles(mol)
    order = list(map(int, mol.GetProp("_smilesAtomOutputOrder")
                     .strip("[],").split(",")))
    carbons = {new_i: 20.0 for new_i, old_i in enumerate(order)
               if mol.GetAtomWithIdx(old_i).GetSymbol() == "C"}

    record = ShiftRecord.from_json(
        ShiftRecord(smiles=smiles, shifts={"13C": carbons}).to_json())
    back = parse_smiles(record.smiles)

    assert len(record.shifts["13C"]) == 2
    for idx in record.shifts["13C"]:
        assert back.GetAtomWithIdx(idx).GetSymbol() == "C"


def _record(smiles):
    return ShiftRecord(smiles=smiles, shifts={"13C": {0: 20.0}})


def test_structure_key_ignores_how_the_smiles_was_written():
    from nmrforge.ml.dataset import structure_key

    assert (structure_key("CCO")
            == structure_key("[H]C([H])([H])C([H])([H])O[H]")
            == structure_key("OCC"))


def test_structure_key_can_fold_stereoisomers_together():
    from nmrforge.ml.dataset import structure_key

    a, b = "C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O"
    assert structure_key(a) != structure_key(b)
    assert structure_key(a, ignore_stereo=True) == structure_key(b, ignore_stereo=True)


def test_split_never_puts_one_structure_in_two_sets():
    from nmrforge.ml.dataset import split_by_molecule, structure_key

    # the same compound written three ways, plus filler to make a real split
    records = [_record("CCO"), _record("OCC"), _record("[H]OC([H])([H])C([H])([H])[H]")]
    records += [_record(s) for s in
                ("CCC", "CCCC", "c1ccccc1", "CCN", "CCCl", "CC=O", "CC#N",
                 "CCBr", "CCI", "CC(C)C", "CCCCC", "c1ccncc1", "CCOC")]
    split = split_by_molecule(records)
    seen = {}
    for name, bucket in (("train", split.train), ("val", split.val),
                         ("test", split.test)):
        for r in bucket:
            key = structure_key(r.smiles)
            assert seen.setdefault(key, name) == name


def test_exclude_structures_matches_on_structure_not_spelling():
    from nmrforge.ml.dataset import exclude_structures

    records = [_record("CCO"), _record("CCC"), _record("c1ccccc1")]
    kept, dropped = exclude_structures(records, ["OCC"])   # ethanol, written differently
    assert dropped == 1
    assert {r.smiles for r in kept} == {"CCC", "c1ccccc1"}


def test_proton_assignments_need_a_molecule_that_has_protons():
    """nmrshiftdb2 indexes most proton signals by the heavy atom they hang
    off, and the resolver spreads such a signal over that atom's
    hydrogens. Handing it a molecule with implicit hydrogens leaves
    nothing to spread onto, and the assignment is silently lost -- which
    discarded 96% of the database's proton data while carbon came through
    untouched, because AddHs leaves heavy-atom indices where they were.
    """
    from dataclasses import replace

    import numpy as np

    from nmrforge.core.molecule import Molecule
    from nmrforge.validate.fitset import _resolve_assignments

    heavy = Chem.MolFromSmiles("CCO")            # implicit hydrogens
    implicit = Molecule(symbols=[a.GetSymbol() for a in heavy.GetAtoms()],
                        coords=np.zeros((heavy.GetNumAtoms(), 3)),
                        rdkit_mol=heavy)
    # the database indexes the methyl protons by their carbon, atom 0
    raw = {0: 1.2}

    assert _resolve_assignments(implicit, raw, "H") == {}

    with_h = Chem.AddHs(heavy)
    explicit = replace(implicit,
                       symbols=[a.GetSymbol() for a in with_h.GetAtoms()],
                       coords=np.zeros((with_h.GetNumAtoms(), 3)),
                       rdkit_mol=with_h)
    got = _resolve_assignments(explicit, raw, "H")
    assert len(got) == 3                                  # one per methyl proton
    assert all(with_h.GetAtomWithIdx(i).GetSymbol() == "H" for i in got)
    assert set(got.values()) == {1.2}
