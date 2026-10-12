"""The experiment library: every registered sequence must be well formed."""
import pytest
from conftest import spin_system

from nmrforge.core.nuclei import get_isotope
from nmrforge.experiments.library import REGISTRY, available, get
from nmrforge.sim.sequence import Acquire, Evolve
from nmrforge.sim.simulator import Simulator

H, C, N = get_isotope("1H"), get_isotope("13C"), get_isotope("15N")


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_every_sequence_builds(name):
    s = get(name)
    assert s.name
    assert s.channels
    assert s.description


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_every_sequence_ends_in_acquire(name):
    assert isinstance(get(name).events[-1], Acquire)


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_dimensions_match_evolution_periods(name):
    s = get(name)
    n_evolve = sum(1 for e in s.events if isinstance(e, Evolve))
    assert s.ndim == n_evolve + 1, f"{name}: {s.ndim} dims but {n_evolve} Evolve events"
    assert sorted(d.index for d in s.dimensions) == list(range(s.ndim))


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_evolution_periods_reference_real_dimensions(name):
    s = get(name)
    valid = {d.index for d in s.dimensions}
    for e in s.events:
        if isinstance(e, Evolve):
            assert e.dim in valid, f"{name}: Evolve targets dimension {e.dim}"


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_delays_resolve_against_default_parameters(name):
    from nmrforge.sim.sequence import Delay, resolve

    s = get(name)
    for e in s.events:
        if isinstance(e, Delay):
            assert resolve(e.duration, s.parameters) >= 0.0


def test_vendor_pulse_program_names_resolve():
    assert get("hsqcedetgpsisp").name.startswith("hsqc")
    assert get("cosygp").name == "cosy"
    assert get("noesyph").name == "noesy"
    assert get("dipsi2ph").name == "tocsy"
    assert get("zgpg30").name == "zgdc"


def test_unknown_experiment_lists_alternatives():
    with pytest.raises(KeyError, match="Available"):
        get("definitely-not-an-experiment")


def test_categories_are_populated():
    for cat in ("1D", "2D-homo", "2D-hetero", "3D", "4D"):
        assert available(cat), f"no experiments registered in {cat}"


@pytest.mark.parametrize(
    "name", ["zg", "cosy", "dqfcosy", "tocsy", "jres", "hsqc", "hmqc", "hmbc", "hetcor"]
)
def test_two_dimensional_experiments_run(cfg, name):
    s = spin_system([4.0, 3.0, 60.0], {(0, 1): 7.0, (0, 2): 145.0, (1, 2): 5.0},
                    isotopes=[H, H, C])
    pl = Simulator(s, cfg).run(get(name))
    assert len(pl) > 0
    assert pl.frequencies.shape[1] == get(name).ndim


def test_noesy_needs_coordinates_and_says_so(cfg):
    s = spin_system([4.0, 3.0], {(0, 1): 7.0})  # no coordinates
    with pytest.raises(ValueError, match="coordinates"):
        Simulator(s, cfg).run(get("noesy"))


def test_noesy_runs_with_coordinates(cfg):
    s = spin_system([4.0, 3.0], {(0, 1): 7.0}, coords=[[0, 0, 0], [2.2, 0, 0]])
    pl = Simulator(s, cfg).run(get("noesy"), tau_m=0.5)
    assert len(pl) > 0


def test_noesy_cross_peaks_change_sign_with_tumbling():
    """Small molecules give negative NOEs, macromolecules positive ones."""
    import numpy as np

    from nmrforge.sim.simulator import SimulationConfig

    s = spin_system([4.0, 1.0], coords=[[0, 0, 0], [2.2, 0, 0]])
    signs = []
    for tau_c in (20e-12, 10e-9):
        cfg = SimulationConfig(field_mhz=600.0, tau_c=tau_c, carriers_ppm={"1H": 0.0})
        pl = Simulator(s, cfg).run(get("noesy"), tau_m=0.3).merge(1.0)
        p = pl.ppm_all()
        diag = np.abs(p[:, 0] - p[:, 1]) < 0.2
        cross = ~diag
        ref = np.real(pl.amplitudes[diag]).sum()
        signs.append(np.sign(np.real(pl.amplitudes[cross]).sum() * np.sign(ref)))
    assert signs[0] != signs[1]


def test_roesy_keeps_one_sign_at_all_correlation_times():
    """The NOE changes sign with tumbling; the ROE never does.

    That is the entire reason ROESY exists: a molecule near
    ``omega tau_c = 1.12`` has no NOE at all, and the ROE is still there.
    """
    import numpy as np

    from nmrforge.sim.simulator import SimulationConfig

    s = spin_system([4.0, 1.0], coords=[[0, 0, 0], [2.2, 0, 0]])
    ratios = {}
    for name, kw in (("noesy", {"tau_m": 0.4}), ("roesy", {"tau_roesy": 0.2})):
        signs = []
        for tau_c in (30e-12, 5e-9):
            cfg = SimulationConfig(field_mhz=600.0, tau_c=tau_c,
                                   carriers_ppm={"1H": 0.0})
            pl = Simulator(s, cfg).run(get(name), **kw).merge(1.0)
            p = pl.ppm_all()
            diag = np.abs(p[:, 0] - p[:, 1]) < 0.2
            signs.append(np.sign(np.real(pl.amplitudes[~diag]).sum()
                                 * np.real(pl.amplitudes[diag]).sum()))
        ratios[name] = signs
    assert ratios["noesy"][0] != ratios["noesy"][1]
    assert ratios["roesy"][0] == ratios["roesy"][1]


def test_fluorine_always_splits_the_proton_spectrum():
    """19F is spin-1/2 and 100 % abundant, so it is never absent."""
    import nmrforge as nf

    assert len(nf.predict("CF", "1h").peaks.merge(1.0)) == 2
    assert len(nf.predict("CO", "1h").peaks.merge(1.0).prune(0.1)) >= 1
