"""Spin-system bookkeeping: fragments, equivalence, and construction.

Asserted: an asymmetric J matrix is rejected and the diagonal ignored;
fragmenting splits only along absent couplings unless a size cap forces the
weakest ones to be cut, which is recorded; a methyl is magnetically
equivalent while the AA'XX' protons of a para-disubstituted ring are only
chemically equivalent; a system built from a molecule keeps atom labels,
isotopes and coordinates.
"""

import numpy as np
import pytest
from conftest import C, H, N, spin_system

from nmrforge.core.molecule import from_smiles
from nmrforge.core.spin_system import SpinSystem, spin_system_from_molecule


def test_asymmetric_couplings_are_rejected_and_the_diagonal_ignored():
    spins = spin_system([1.0, 2.0]).spins
    with pytest.raises(ValueError, match="symmetric"):
        SpinSystem(spins, np.array([[0.0, 7.0], [6.0, 0.0]]))
    s = SpinSystem(spins, np.array([[5.0, 7.0], [7.0, 3.0]]))
    assert np.allclose(np.diag(s.j_matrix), 0.0)


def test_basic_accessors_for_a_heteronuclear_system():
    s = spin_system([60.0, 4.0, 4.0, 120.0], {(0, 1): 145.0, (0, 2): 145.0},
                    isotopes=[C, H, H, N])
    assert s.indices_of("1H") == [1, 2]
    assert s.indices_of(N) == [3]
    assert [i.name for i in s.distinct_isotopes()] == ["13C", "1H", "15N"]
    assert s.hilbert_dim == 16 and s.liouville_dim == 256
    assert s.labels == ["S0", "S1", "S2", "S3"]
    moved = s.with_shifts([61.0, 4.1, 4.1, 121.0])
    assert np.allclose(moved.shifts, [61.0, 4.1, 4.1, 121.0])
    assert np.allclose(s.shifts, [60.0, 4.0, 4.0, 120.0])
    assert np.array_equal(moved.j_matrix, s.j_matrix)


def test_fragment_is_exact_along_absent_couplings():
    # ethyl (A3X2 in miniature) plus an isolated singlet
    s = spin_system([1.2, 3.7, 7.3], {(0, 1): 7.0})
    frags = s.fragment()
    assert [f.n_spins for f in frags] == [2, 1]
    assert frags[0].metadata["parent_indices"] == [0, 1]
    assert "truncated_at_hz" not in frags[0].metadata
    assert frags[0].j_matrix[0, 1] == 7.0


def test_size_cap_cuts_the_weakest_coupling_and_records_it():
    # a three-spin chain: 7 Hz vicinal and a 1 Hz long-range coupling
    s = spin_system([1.0, 2.0, 3.0], {(0, 1): 7.0, (1, 2): 1.0},
                    coords=np.arange(9.0).reshape(3, 3))
    frags = s.fragment(max_spins=2)
    assert sorted(f.n_spins for f in frags) == [1, 2]
    for f in frags:
        assert f.metadata["truncated_at_hz"] == 1.0
    pair = next(f for f in frags if f.n_spins == 2)
    assert pair.j_matrix[0, 1] == 7.0
    assert np.allclose(pair.coordinates, [[0, 1, 2], [3, 4, 5]])
    # a cap the fragment already meets changes nothing
    assert [f.n_spins for f in s.fragment(max_spins=3)] == [3]


def test_a_capped_split_maps_fragments_back_to_the_original_spins():
    # two pairs, the second joined to a fifth spin by 1 Hz; a cap of two
    # splits only the second component, and its pieces must still name
    # spins of the whole system rather than of the component
    s = spin_system([1, 2, 3, 4, 5], {(0, 1): 7.0, (2, 3): 7.0, (3, 4): 1.0})
    got = sorted(f.metadata["parent_indices"] for f in s.fragment(max_spins=2))
    assert got == [[0, 1], [2, 3], [4]]


def test_subsystem_carries_dipolar_and_csa_terms():
    s = spin_system([1.0, 2.0, 3.0], {(0, 1): 7.0})
    s.dipolar = np.arange(9.0).reshape(3, 3)
    s.csa = np.stack([np.eye(3) * k for k in range(3)])
    sub = s.subsystem([0, 2])
    assert np.array_equal(sub.dipolar, [[0.0, 2.0], [6.0, 8.0]])
    assert np.array_equal(sub.csa[1], 2 * np.eye(3))


def test_methyl_protons_are_magnetically_equivalent():
    # CH3-CH2: all three methyl protons share every coupling to the CH2
    j = {(a, b): 7.0 for a in range(3) for b in (3, 4)}
    s = spin_system([1.2, 1.2, 1.2, 3.7, 3.7], j)
    groups = s.group_equivalent()
    assert [g.indices for g in groups] == [(0, 1, 2), (3, 4)]
    assert all(g.magnetically_equivalent for g in groups)
    assert groups[0].size == 3 and groups[0].shift == pytest.approx(1.2)


def test_aa_xx_protons_are_only_chemically_equivalent():
    # para-disubstituted benzene: ortho 8.5 Hz, para 0.3 Hz, meta 2.5 Hz
    j = {(0, 2): 8.5, (1, 3): 8.5, (0, 3): 0.3, (1, 2): 0.3,
         (0, 1): 2.5, (2, 3): 2.5}
    s = spin_system([7.0, 7.0, 7.8, 7.8], j)
    groups = s.group_equivalent()
    assert [g.indices for g in groups] == [(0, 1), (2, 3)]
    assert not any(g.magnetically_equivalent for g in groups)


def test_different_isotopes_at_the_same_shift_are_not_grouped():
    s = spin_system([5.0, 5.0], isotopes=[H, C])
    assert [g.indices for g in s.group_equivalent()] == [(0,), (1,)]


def test_summary_lists_spins_and_largest_couplings():
    s = spin_system([60.0, 4.0, 1.2], {(0, 1): 145.0, (1, 2): 7.0, (0, 2): 0.2},
                    isotopes=[C, H, H])
    s.name = "ethanol-ish"
    text = s.summary(max_rows=2)
    assert "3 spins, Hilbert dim 8" in text
    assert "1x13C, 2x1H" in text
    assert "... 1 more" in text
    assert "2 couplings with |J| > 0.5 Hz" in text
    lines = [ln for ln in text.splitlines() if ln.strip().startswith("J(")]
    assert "145.00" in lines[0] and "7.00" in lines[1]


def test_from_molecule_with_a_dense_matrix_keeps_atom_identity():
    mol = from_smiles("CO")
    n = mol.n_atoms
    full = np.zeros((n, n))
    h = [i for i, s in enumerate(mol.symbols) if s == "H"]
    full[0, h[0]] = full[h[0], 0] = 140.0
    shifts = {0: 50.0, h[0]: 3.4, 1: 0.0}
    s = spin_system_from_molecule(mol, shifts, full, isotopes={1: "17O"})

    assert [sp.atom_index for sp in s.spins] == sorted(shifts)
    assert [sp.isotope.name for sp in s.spins] == ["13C", "17O", "1H"]
    assert s.labels == ["C0", "O1", f"H{h[0]}"]
    assert s.j_matrix[0, 2] == 140.0
    assert np.allclose(s.coordinates, mol.coords[sorted(shifts)])
    assert s.name == mol.name


def test_from_molecule_with_sparse_couplings_drops_pairs_outside_the_system():
    mol = from_smiles("CO")
    h = [i for i, s in enumerate(mol.symbols) if s == "H"]
    s = spin_system_from_molecule(
        mol, {0: 50.0, h[0]: 3.4}, {(0, h[0]): 140.0, (0, h[1]): 140.0},
        name="methanol", metadata={"level": "fast"})
    assert s.n_spins == 2
    assert s.j_matrix[0, 1] == s.j_matrix[1, 0] == 140.0
    assert s.name == "methanol" and s.metadata == {"level": "fast"}
