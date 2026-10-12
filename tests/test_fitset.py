"""Curating molecules to fit scaling factors against."""

from nmrforge.core.molecule import load
from nmrforge.validate.fitset import (
    PLAUSIBLE_SHIELDING,
    _add_hydrogens,
    implausible_shieldings,
)


def test_partially_hydrogenated_molecules_are_completed():
    """Some database records carry *some* hydrogens, not none.

    Testing "are there any hydrogens" lets such a record through with
    most of its hydrogens missing. It then gets computed with broken
    valences and returns shieldings that are not inaccurate but
    impossible -- carbon at -452 ppm against a measured 18.7. Four of
    eighty molecules in a real fit set hit this, and between them they
    dragged the regression from MAE 2.8 ppm to 24.
    """
    from rdkit import Chem

    full = load("CCO")
    # strip all but one hydrogen, the way a partial database record looks
    rw = Chem.RWMol(full.rdkit_mol)
    hydrogens = [a.GetIdx() for a in rw.GetAtoms() if a.GetSymbol() == "H"]
    for idx in sorted(hydrogens[1:], reverse=True):
        rw.RemoveAtom(idx)
    partial = load(rw.GetMol())
    assert sum(1 for s in partial.symbols if s == "H") < 6

    grown = _add_hydrogens(partial)
    assert grown is not None
    assert sum(1 for s in grown.symbols if s == "H") == 6
    assert grown.formula == "C2H6O"


def test_already_saturated_molecules_are_returned_unchanged():
    m = load("CCO")
    grown = _add_hydrogens(m)
    assert grown.n_atoms == m.n_atoms


def test_heavy_atom_indices_survive_hydrogen_addition():
    """Shift assignments index heavy atoms, so their order must not move."""
    from rdkit import Chem

    m = load("CC(=O)OCC")
    rw = Chem.RWMol(m.rdkit_mol)
    for idx in sorted((a.GetIdx() for a in rw.GetAtoms() if a.GetSymbol() == "H"),
                      reverse=True):
        rw.RemoveAtom(idx)
    stripped = load(rw.GetMol())
    heavy_before = list(stripped.symbols)
    grown = _add_hydrogens(stripped)
    assert grown.symbols[: len(heavy_before)] == heavy_before


def test_impossible_shieldings_are_detected():
    m = load("CCO")
    ok = {i: 150.0 for i, s in enumerate(m.symbols) if s == "C"}
    ok.update({i: 30.0 for i, s in enumerate(m.symbols) if s == "H"})
    assert implausible_shieldings(m, ok) == []

    broken = dict(ok)
    carbon = next(i for i, s in enumerate(m.symbols) if s == "C")
    broken[carbon] = -452.0
    flagged = implausible_shieldings(m, broken)
    assert len(flagged) == 1
    assert flagged[0][0] == carbon
    assert flagged[0][2] == -452.0


def test_plausible_bounds_bracket_real_chemistry():
    """The guard must not reject legitimate extremes."""
    lo, hi = PLAUSIBLE_SHIELDING["C"]
    # a carbonyl carbon near 200 ppm shift sits near zero shielding;
    # a shielded alkane carbon sits near 190
    assert lo < 0.0 < hi
    assert lo < 190.0 < hi
    lo_h, hi_h = PLAUSIBLE_SHIELDING["H"]
    assert lo_h < 32.0 < hi_h        # TMS protons
    assert lo_h < 20.0 < hi_h        # a very deshielded proton
