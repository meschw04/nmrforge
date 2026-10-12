"""The pySCF engine: shieldings and the atomic-unit to hertz coupling conversion."""

import numpy as np
import pytest

pytest.importorskip("pyscf.prop.nmr")


def _methane():
    from nmrforge.core.molecule import Molecule

    xyz = [[0, 0, 0], [.63, .63, .63], [-.63, -.63, .63], [-.63, .63, -.63], [.63, -.63, -.63]]
    return Molecule(symbols=["C", "H", "H", "H", "H"], coords=np.array(xyz, float),
                    name="methane")


@pytest.mark.pyscf
def test_methane_couplings_are_in_hertz():
    """pySCF returns couplings in atomic units; 1J(CH) in methane is ~125 Hz."""
    from nmrforge.engines.pyscf_engine import PySCFEngine, PySCFSettings

    p = PySCFEngine(PySCFSettings(basis="pcseg-1", couplings=True,
                                  geometry_protocol="none", threads=2)).compute(_methane())
    assert 115 < p.j_matrix[0, 1] < 140
    assert -16 < p.j_matrix[1, 2] < -8
    assert 190 < p.shieldings[0] < 205 and 30 < p.shieldings[1] < 33


@pytest.mark.pyscf
def test_couplings_work_when_atoms_appear_only_second_in_pairs():
    """pySCF crashed on any molecule bigger than methane before the pairs were mirrored."""
    from nmrforge.core.molecule import from_smiles
    from nmrforge.engines.pyscf_engine import PySCFEngine, PySCFSettings

    mol = from_smiles("CCO")
    p = PySCFEngine(PySCFSettings(basis="pcseg-0", couplings=True, geometry_protocol="none",
                                  threads=2)).compute(mol)
    c, h = 0, next(i for i, s in enumerate(mol.symbols) if s == "H"
                   and mol.rdkit_mol.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx() == 0)
    assert 100 < p.j_matrix[c, h] < 160


def test_memory_budget_follows_the_environment(monkeypatch):
    """A small server lowers pySCF's working memory without code changes."""
    from nmrforge.engines.pyscf_engine import PySCFSettings

    monkeypatch.delenv("NMRFORGE_PYSCF_MEMORY_MB", raising=False)
    assert PySCFSettings().max_memory_mb == 4000
    monkeypatch.setenv("NMRFORGE_PYSCF_MEMORY_MB", "1000")
    assert PySCFSettings().max_memory_mb == 1000
