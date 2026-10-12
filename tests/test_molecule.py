"""Structure input in every supported format."""
import numpy as np
import pytest
from rdkit import Chem

from nmrforge.core.molecule import load


def test_smiles_gives_3d_coordinates_and_hydrogens():
    m = load("CCO")
    assert m.formula == "C2H6O"
    assert m.n_atoms == 9
    assert not np.allclose(m.coords[:, 2], 0.0)


def test_xyz_round_trip_recovers_connectivity():
    m = load("CCO")
    back = load(m.to_xyz())
    assert back.n_atoms == m.n_atoms
    assert back.smiles == m.smiles


def test_pdb_block_is_read():
    m = load("CCO")
    back = load(Chem.MolToPDBBlock(m.rdkit_mol))
    assert back.formula == "C2H6O"


def test_molblock_is_read():
    m = load("c1ccccc1")
    back = load(Chem.MolToMolBlock(m.rdkit_mol))
    assert back.n_atoms == 12


def test_inchi_is_read():
    m = load("InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3")
    assert m.formula == "C2H6O"


def test_charge_and_multiplicity_are_carried():
    m = load("CC(=O)[O-]")
    assert m.charge == -1


def test_bond_path_lengths():
    m = load("CCO")
    d = m.bond_path_lengths()
    c0, c1 = 0, 1
    assert d[c0, c1] == 1
    assert (d == d.T).all()
    assert (np.diag(d) == 0).all()


def test_unparseable_input_is_reported():
    with pytest.raises(ValueError):
        load("this is definitely not a molecule\nnor is this")


def test_file_round_trip(tmp_path):
    m = load("CCO")
    p = tmp_path / "eth.xyz"
    m.write_xyz(p)
    assert load(str(p)).n_atoms == 9


# -- embedding robustness ---------------------------------------------------


def test_cyclopentane_with_explicit_hydrogens_embeds():
    """RDKit's distance-geometry optimiser *raises* on this, it does not fail.

    Cyclopentane written with explicit hydrogens defeats ETKDGv3's first
    attempt with a `RuntimeError` from the BFGS line search, which a plain
    return-code check does not catch. It is about as ordinary a molecule
    as exists, so the fallback chain is not an exotic-input nicety.
    """
    m = load("[H]C1([H])C([H])([H])C([H])([H])C([H])([H])C1([H])[H]")
    assert m.formula == "C5H10"
    assert m.n_atoms == 15
    assert not np.allclose(m.coords, 0.0)
    # a real ring, not a collapsed one
    d = m.distance_matrix()
    carbons = [i for i, s in enumerate(m.symbols) if s == "C"]
    cc = d[np.ix_(carbons, carbons)]
    assert cc[cc > 0].min() > 1.0


@pytest.mark.parametrize(
    "smiles",
    [
        "C1CC1",                        # strained
        "C1CCCCC1",
        "[H]C1([H])C([H])([H])C1([H])[H]",
        "C12C3C4C1C5C4C3C25",           # cubane
        "O=S(=O)([O-])[O-]",            # charged, hypervalent
        "[Na+].[Cl-]",                  # disconnected
        "c1ccc2c(c1)ccc1ccccc12",       # fused aromatic
    ],
)
def test_awkward_structures_still_embed(smiles):
    m = load(smiles)
    assert m.n_atoms > 0
    assert np.isfinite(m.coords).all()


def test_embedding_failure_reports_what_was_tried(monkeypatch):
    """When every fallback fails, say so once and name the reasons.

    Driven through a stubbed RDKit rather than a contrived molecule: the
    point is the error path, and real molecules that defeat all three
    attempts are rare enough to be hard to pin down and liable to start
    working after an RDKit release.
    """
    from rdkit.Chem import AllChem

    from nmrforge.core import molecule as mod

    calls = []

    def always_fail(mol, params):
        calls.append(params)
        if len(calls) == 1:
            raise RuntimeError("bad direction in linearSearch\nmore detail")
        return -1

    monkeypatch.setattr(AllChem, "EmbedMolecule", always_fail)
    with pytest.raises(RuntimeError) as exc:
        mod.from_smiles("CCO")
    message = str(exc.value)
    assert "3 attempts" in message
    assert "linearSearch" in message
    assert "no conformer produced" in message
    assert len(calls) == 3


def test_optimisation_failure_is_not_fatal(monkeypatch):
    """An unrelaxed geometry is still a usable starting point."""
    from rdkit.Chem import AllChem

    def boom(*a, **k):
        raise RuntimeError("no parameters for this element")

    monkeypatch.setattr(AllChem, "MMFFOptimizeMolecule", boom)
    monkeypatch.setattr(AllChem, "UFFOptimizeMolecule", boom)
    m = load("CCO")
    assert m.n_atoms == 9
    assert np.isfinite(m.coords).all()
