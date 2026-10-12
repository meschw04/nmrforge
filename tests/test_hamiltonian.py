"""Hamiltonian and propagator construction.

These are the pieces that were rewritten for speed, so each is checked
against the slow, obviously-correct construction it replaced: summing and
multiplying dense operators built by Kronecker product. Agreement has to
be to machine precision, because the rewrite is meant to be exact and not
an approximation.
"""
import numpy as np
import pytest
from conftest import spin_system

from nmrforge.core.nuclei import get_isotope
from nmrforge.sim.hamiltonian import HamiltonianBuilder
from nmrforge.sim.operators import SpinOperators, raising_indices, spin_m_vectors
from nmrforge.sim.simulator import _expm_herm, _hard_pulse

H, C, D, B = (get_isotope(n) for n in ("1H", "13C", "2H", "11B"))


def reference_hamiltonian(system, builder):
    """The slow construction: dense operators, summed and multiplied."""
    ops = SpinOperators(system.isotopes)
    n = system.n_spins
    h = np.zeros((ops.dim,) * 2, complex)
    for i, off in enumerate(builder.offsets):
        h += 2 * np.pi * off * np.asarray(ops.op(i, "z"))
    for i in range(n):
        for j in range(i + 1, n):
            j_ij = system.j_matrix[i, j]
            if j_ij == 0.0:
                continue
            like = system.spins[i].isotope.name == system.spins[j].isotope.name
            comps = "xyz" if like else "z"
            h += 2 * np.pi * j_ij * sum(
                np.asarray(ops.op(i, c)) @ np.asarray(ops.op(j, c)) for c in comps
            )
    return h


ISOTOPE_SETS = [
    [H, H], [H, H, H], [H, C], [H, C, H], [H, H, C, H], [H, D], [D, D], [H, B], [H, D, C],
]


@pytest.mark.parametrize("isotopes", ISOTOPE_SETS, ids=lambda s: "".join(i.name for i in s))
def test_structural_hamiltonian_matches_dense_construction(isotopes):
    rng = np.random.default_rng(0)
    n = len(isotopes)
    j = rng.normal(size=(n, n)) * 10.0
    j = j + j.T
    np.fill_diagonal(j, 0.0)
    s = spin_system(rng.normal(size=n) * 3 + 3, isotopes=isotopes)
    s.j_matrix = j
    hb = HamiltonianBuilder(s, 9.4)
    assert np.abs(hb.free() - reference_hamiltonian(s, hb)).max() < 1e-9


@pytest.mark.parametrize("isotopes", ISOTOPE_SETS, ids=lambda s: "".join(i.name for i in s))
def test_equilibrium_matches_dense_construction(isotopes):
    from nmrforge.core.nuclei import PROTON_MHZ_PER_TESLA

    s = spin_system(np.linspace(1.0, 5.0, len(isotopes)), isotopes=isotopes)
    hb = HamiltonianBuilder(s, 9.4)
    ops = SpinOperators(isotopes)
    ref = sum(
        (sp.isotope.gamma_mhz_per_t / PROTON_MHZ_PER_TESLA) * np.asarray(ops.op(i, "z"))
        for i, sp in enumerate(s.spins)
    ) / ops.dim
    assert np.abs(hb.equilibrium() - ref).max() < 1e-12


@pytest.mark.parametrize("isotopes", ISOTOPE_SETS, ids=lambda s: "".join(i.name for i in s))
def test_hard_pulse_factorisation_is_exact(isotopes):
    """A hard pulse factorises because its generator's terms commute."""
    ops = SpinOperators(isotopes)
    for spins in (list(range(len(isotopes))), [0]):
        fx = np.asarray(ops.sum_op("x", spins))
        fy = np.asarray(ops.sum_op("y", spins))
        for flip, phase in ((np.pi / 2, 0.0), (np.pi, np.pi / 2), (0.7, 1.3)):
            ref = _expm_herm(np.cos(phase) * fx + np.sin(phase) * fy, flip)
            got = _hard_pulse(ops, spins, flip, phase)
            assert np.abs(got - ref).max() < 1e-11


@pytest.mark.parametrize("isotopes", ISOTOPE_SETS, ids=lambda s: "".join(i.name for i in s))
def test_m_vectors_match_the_operator_diagonals(isotopes):
    ops = SpinOperators(isotopes)
    m = spin_m_vectors(isotopes)
    for i in range(len(isotopes)):
        assert np.allclose(m[i], np.real(np.diag(np.asarray(ops.op(i, "z")))))


@pytest.mark.parametrize("isotopes", ISOTOPE_SETS, ids=lambda s: "".join(i.name for i in s))
def test_raising_indices_match_the_ladder_operator(isotopes):
    ops = SpinOperators(isotopes)
    for i in range(len(isotopes)):
        src, tgt, val = raising_indices(isotopes, i)
        built = np.zeros((ops.dim,) * 2, complex)
        built[tgt, src] = val
        assert np.allclose(built, np.asarray(ops.op(i, "p")))
