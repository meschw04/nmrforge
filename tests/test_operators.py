"""Spin operator algebra."""
import numpy as np
import pytest

from nmrforge.core.nuclei import get_isotope
from nmrforge.sim.operators import SpinOperators, single_spin_operators


@pytest.mark.parametrize("two_i", [1, 2, 3, 4, 5, 6])
def test_angular_momentum_algebra(two_i):
    o = single_spin_operators(two_i)
    spin = two_i / 2
    assert np.allclose(o["x"] @ o["y"] - o["y"] @ o["x"], 1j * o["z"])
    assert np.allclose(o["y"] @ o["z"] - o["z"] @ o["y"], 1j * o["x"])
    assert np.allclose(o["z"] @ o["x"] - o["x"] @ o["z"], 1j * o["y"])
    casimir = o["x"] @ o["x"] + o["y"] @ o["y"] + o["z"] @ o["z"]
    assert np.allclose(casimir, spin * (spin + 1) * np.eye(two_i + 1))


@pytest.mark.parametrize("two_i", [1, 2, 3])
def test_ladder_operators(two_i):
    o = single_spin_operators(two_i)
    assert np.allclose(o["p"], o["x"] + 1j * o["y"])
    assert np.allclose(o["m"], o["x"] - 1j * o["y"])
    assert np.allclose(o["p"].conj().T, o["m"])


def test_operators_commute_on_different_spins():
    H = get_isotope("1H")
    ops = SpinOperators([H, H, H])
    a, b = ops.op(0, "x"), ops.op(2, "y")
    assert np.allclose(a @ b, b @ a)


def test_coherence_orders_are_per_channel():
    H, C = get_isotope("1H"), get_isotope("13C")
    ops = SpinOperators([H, H, C])
    p_all = ops.coherence_orders()
    p_h = ops.coherence_orders("1H")
    assert set(np.unique(p_all)) == {-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0}
    assert set(np.unique(p_h)) == {-2.0, -1.0, 0.0, 1.0, 2.0}


def test_hilbert_dimension():
    H, D = get_isotope("1H"), get_isotope("2H")
    assert SpinOperators([H] * 5).dim == 32
    assert SpinOperators([H, D]).dim == 6
