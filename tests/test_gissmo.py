"""Parsing and simulating GISSMO's refined spin Hamiltonians.

These run offline against three vendored parameter files. The full
library comparison lives in `examples/validate_gissmo.py` and needs a
network.
"""
from pathlib import Path

import numpy as np
import pytest

from nmrforge.validate import gissmo

DATA = Path(__file__).parent / "data" / "gissmo"


def load(name: str) -> gissmo.GissmoEntry:
    entry = gissmo.parse_spin_simulation((DATA / f"{name}.xml").read_text())
    entry.entry_id = name
    return entry


def test_parses_shifts_and_couplings():
    e = load("bmse000001")
    assert e.name == "1-3-Diaminopropane"
    assert e.field_mhz == pytest.approx(499.84)
    assert len(e.systems) == 1
    s = e.systems[0]
    assert s.n_spins == 6
    assert sorted({round(x, 4) for x in s.shifts}) == [2.0779, 3.1054]
    # geminal couplings are negative and the matrix is symmetric
    assert s.j_matrix[0, 1] == pytest.approx(-14.2142, abs=1e-3)
    assert np.allclose(s.j_matrix, s.j_matrix.T)
    assert np.allclose(np.diag(s.j_matrix), 0.0)


def test_lineshape_parameters_are_read():
    e = load("bmse000001")
    assert e.linewidths[0] == pytest.approx(0.692)
    assert e.lorentzian_fraction[0] == pytest.approx(0.382)


def test_additional_couplings_become_real_spins():
    """ATP's protons couple to 31P, which GISSMO records out of band.

    The phosphorus is invisible in a 1H spectrum but splits it, so it has
    to be in the spin system even though it is not in the shift list.
    """
    e = load("bmse000006")
    s = e.systems[0]
    isotopes = {sp.isotope.name for sp in s.spins}
    assert "31P" in isotopes
    assert sum(sp.isotope.name == "31P" for sp in s.spins) == 2
    assert s.n_spins == 10
    p_idx = [i for i, sp in enumerate(s.spins) if sp.isotope.name == "31P"]
    assert np.abs(s.j_matrix[p_idx]).max() > 1.0


def test_phosphorus_is_not_detected_in_a_proton_spectrum():
    from nmrforge.experiments.library import get
    from nmrforge.sim.simulator import SimulationConfig, Simulator

    e = load("bmse000006")
    cfg = SimulationConfig(field_mhz=e.field_mhz, carriers_ppm={"1H": 0.0})
    pl = Simulator(e.systems[0], cfg).run(get("zg"))
    # every line must sit in the proton window, not at the 31P shift
    assert pl.ppm(0).min() > 3.0
    assert pl.ppm(0).max() < 9.5


def test_split_matrices_are_alternatives_not_addends():
    """`merged` and `sub_matrix_*` describe the same molecule two ways.

    GISSMO can record both the whole spin system and the pieces it split
    that system into. Adding them counts every proton twice, which is the
    kind of mistake that looks like a physics bug: several entries scored
    r < 0.6 until it was spotted. GISSMO simulates the split version, so
    that is what `systems` holds, and the whole-molecule matrix is kept
    separately.
    """
    e = load("bmse001141")
    assert e.n_split == 2
    assert len(e.systems) == 2
    assert all(lab.startswith("sub_matrix") for lab in e.labels)
    assert e.merged is not None
    assert e.merged.n_spins == sum(s.n_spins for s in e.systems)
    assert len(e.linewidths) == len(e.systems)
    assert len(e.lorentzian_fraction) == len(e.systems)


def test_single_matrix_entries_keep_no_merged_alternative():
    e = load("bmse000001")
    assert e.merged is None
    assert len(e.systems) == 1


def test_a_fragment_of_only_phantom_spins_is_skipped():
    """An 'additional coupling' spin can end up alone after fragmentation.

    It splits the proton spectrum but has nothing of its own to detect, so
    simulating it must be skipped rather than raising.
    """
    e = load("bmse000006")
    grid, y = gissmo.simulate(e, points=4096, max_spins=4)
    assert y.max() > 0


@pytest.mark.parametrize("name", ["bmse000001", "bmse000003", "bmse000006", "bmse001141"])
def test_entries_simulate(name):
    e = load(name)
    grid, y = gissmo.simulate(e, points=8192)
    assert y.max() > 0
    assert np.isfinite(y).all()


def test_simulated_lines_land_on_the_recorded_shifts():
    """Every resonance must appear within a linewidth of where GISSMO put it."""
    from scipy.signal import find_peaks

    e = load("bmse000001")
    grid, y = gissmo.simulate(e, points=32768)
    idx, _ = find_peaks(y, height=0.1 * y.max())
    found = grid[idx]
    for shift in {round(x, 4) for x in e.systems[0].shifts}:
        assert np.min(np.abs(found - shift)) < 0.05


@pytest.mark.network
def test_fetch_round_trip():
    e = gissmo.fetch("bmse000001")
    assert e.n_spins == 6
    assert e.experimental is not None
    c = gissmo.compare(e)
    assert c.correlation_reference > 0.99
