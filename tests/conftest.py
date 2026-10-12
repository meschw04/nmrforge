import numpy as np
import pytest

from nmrforge.core.nuclei import get_isotope
from nmrforge.core.spin_system import Spin, SpinSystem
from nmrforge.sim.simulator import SimulationConfig

H = get_isotope("1H")
C = get_isotope("13C")
N = get_isotope("15N")


@pytest.fixture
def cfg():
    """A 400 MHz spectrometer with carriers at 0 ppm, so Hz == ppm * 400."""
    return SimulationConfig(
        field_mhz=400.0, linewidth_hz=1.0,
        carriers_ppm={"1H": 0.0, "13C": 0.0, "15N": 0.0},
    )


def spin_system(shifts, couplings=None, isotopes=None, coords=None):
    """Build a spin system from shifts and a dict of {(i, j): J}."""
    isos = isotopes or [H] * len(shifts)
    spins = [Spin(iso, s, f"S{i}") for i, (iso, s) in enumerate(zip(isos, shifts, strict=True))]
    n = len(shifts)
    j = np.zeros((n, n))
    for (a, b), v in (couplings or {}).items():
        j[a, b] = j[b, a] = v
    return SpinSystem(spins, j, coordinates=None if coords is None else np.asarray(coords))


@pytest.fixture
def ax():
    """Two coupled protons, 4.0 and 1.0 ppm, J = 7 Hz."""
    return spin_system([4.0, 1.0], {(0, 1): 7.0})


@pytest.fixture
def ch():
    """One C-H pair, 1J = 145 Hz."""
    return spin_system([4.0, 60.0], {(0, 1): 145.0}, isotopes=[H, C])


def ch_n(n_h, shift_h=4.0, shift_c=60.0, j=145.0):
    """A CHn group: one carbon and n equivalent protons."""
    shifts = [shift_c] + [shift_h] * n_h
    return spin_system(
        shifts, {(0, i): j for i in range(1, n_h + 1)}, isotopes=[C] + [H] * n_h
    )
