"""The isospectrality funnel."""

from __future__ import annotations

import numpy as np
import pytest

from nmrforge.twins import (
    Spectrum,
    candidate_pairs,
    find_twins,
    spectral_radius,
    transport_distance,
)


def test_the_radius_cannot_hide_a_near_neighbour():
    """The window is a bound, not a heuristic: moving every peak by at
    most d changes the radius by at most d*sqrt(n), so sorting on the
    radius and sweeping provably keeps every true twin."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(3, 12))
        a = rng.uniform(0, 200, n)
        d = rng.uniform(0, 2.0)
        b = a + rng.uniform(-d, d, n)
        assert abs(spectral_radius(a) - spectral_radius(b)) <= d * np.sqrt(n) + 1e-9


def test_distance_is_the_mean_peak_movement():
    assert transport_distance((1.0, 2.0), (1.0, 2.0)) == 0.0
    assert transport_distance((1.0, 2.0), (1.5, 2.5)) == pytest.approx(0.5)
    # order must not matter; a multiset has none
    assert transport_distance((2.0, 1.0), (1.0, 2.0)) == 0.0


def test_different_carbon_counts_are_never_twins():
    """Carbon count is the one thing a 13C spectrum reports without
    ambiguity, so a mismatch is not a near miss -- it is a refusal."""
    assert transport_distance((1.0, 2.0), (1.0, 2.0, 3.0)) == float("inf")


def test_the_funnel_finds_a_planted_twin():
    a = Spectrum("a", (20.0, 60.0, 130.0), formula="C3H8O")
    b = Spectrum("b", (20.1, 60.1, 130.1), formula="C3H8O")
    far = Spectrum("c", (10.0, 60.0, 130.0), formula="C3H8O")
    twins = find_twins([a, b, far], threshold=0.2)
    assert [(t.a.identifier, t.b.identifier) for t in twins] == [("a", "b")]


def test_molecules_of_different_formula_are_not_compared():
    """The funnel takes the formula as given, as the rotational work takes
    it from a co-run mass spectrum."""
    a = Spectrum("a", (20.0, 60.0), formula="C2H6O")
    b = Spectrum("b", (20.0, 60.0), formula="C2H6S")
    assert find_twins([a, b], threshold=1.0) == []
    assert list(candidate_pairs([a, b], threshold=1.0)) == []


def test_the_window_loses_nothing_a_full_search_would_find():
    """The whole point of sorting is to avoid the O(n^2) comparison, so
    it has to give the same answer."""
    rng = np.random.default_rng(1)
    corpus = [Spectrum(str(i), tuple(rng.uniform(0, 200, 5)), formula="C5")
              for i in range(300)]
    threshold = 3.0
    windowed = {(t.a.identifier, t.b.identifier)
                for t in find_twins(corpus, threshold=threshold)}
    brute = set()
    for i, x in enumerate(corpus):
        for y in corpus[i + 1:]:
            if transport_distance(x.shifts, y.shifts) <= threshold:
                brute.add(tuple(sorted((x.identifier, y.identifier), key=int)))
    assert {tuple(sorted(p, key=int)) for p in windowed} == brute


def test_the_default_metric_is_the_worst_peak_not_the_mean():
    """Selecting pairs on the mean and then testing separation on the
    worst peak made 1D 13C appear to separate 95% of the pairs it had
    just called twins. One peak far out means the spectra are
    distinguishable, however well the rest agree."""
    a = (10.0, 20.0, 30.0)
    b = (10.0, 20.0, 35.0)          # one peak 5 ppm out, the rest identical
    assert transport_distance(a, b) == pytest.approx(5.0)
    assert transport_distance(a, b, metric="mean") == pytest.approx(5.0 / 3)

    x = Spectrum("x", a, formula="C3")
    y = Spectrum("y", b, formula="C3")
    assert find_twins([x, y], threshold=2.0) == []
    assert len(find_twins([x, y], threshold=2.0, metric="mean")) == 1


def test_the_ladder_covers_nitrogen():
    """Amide chemistry was the worst class in the sweep and is where
    protein work lives; 15N is the mode that addresses it."""
    from nmrforge.twins.dimensions import LADDER, TOLERANCE

    assert "15N" in LADDER and "hsqc15n" in LADDER
    assert TOLERANCE["15N"] > TOLERANCE["13C"], (
        "15N comes from a nine-compound fit, not a trained network, and its "
        "error should not be quoted as if it were the better-measured ones")


def test_nitrogen_peaks_are_found_and_paired():
    from rdkit import Chem

    from nmrforge.twins.dimensions import cross_peaks

    mol = Chem.AddHs(Chem.MolFromSmiles("CC(N)=O"))
    shifts = {i: {"C": 60.0, "H": 3.0, "N": -270.0}[a.GetSymbol()]
              for i, a in enumerate(mol.GetAtoms())
              if a.GetSymbol() in ("C", "H", "N")}
    assert len(cross_peaks(mol, shifts, "15N")) == 1
    assert len(cross_peaks(mol, shifts, "hsqc15n")) == 1   # the N-H pair


def test_the_shipped_factors_carry_a_reference_for_nitrogen():
    """A 15N shift is meaningless without saying what it is referenced to;
    nmrshiftdb2 mixes the nitromethane and ammonia scales and that is why
    its 15N could not be used to fit these."""
    import json
    from pathlib import Path

    blob = json.loads((Path(__file__).resolve().parents[1]
                       / "src/nmrforge/data/fitted_scaling.json").read_text())
    n15 = blob["factors"]["15N"]
    assert "nitromethane" in n15["reference"].lower()
    assert n15["n_points"] < 20, "the fit is small and should say so"


def test_the_forward_map_cannot_see_stereochemistry():
    """Why the twin sweeps score only different-skeleton pairs.

    The graph network has no stereo features, so two diastereomers get
    the same predicted spectrum and no experiment built on those
    predictions can separate them. Pooled in, they dragged every
    separating-power figure down: on nmrshiftdb2, HMBC broke 97% of
    different-skeleton twins and 10% of same-skeleton ones.
    """
    pytest.importorskip("torch")
    from rdkit import Chem

    from nmrforge.ml.features import featurize

    a = featurize(Chem.AddHs(Chem.MolFromSmiles("C[C@H](O)[C@@H](C)Cl")))
    b = featurize(Chem.AddHs(Chem.MolFromSmiles("C[C@H](O)[C@H](C)Cl")))
    assert np.array_equal(a.x, b.x) and np.array_equal(a.edge_attr, b.edge_attr), (
        "the featuriser now distinguishes stereoisomers; the same-skeleton "
        "pairs the twin sweeps set aside may be worth scoring again")


def test_loading_a_model_makes_inference_deterministic():
    """GPU index_add_ is order-dependent; flipped tolerance-boundary twins before."""
    import torch

    from nmrforge.ml.pretrained import load_pretrained

    load_pretrained("13C")
    assert torch.are_deterministic_algorithms_enabled()


def test_intensity_rungs():
    """1H integrals by resolvable signal, 13C with DEPT multiplicity."""
    import nmrforge as nf
    from nmrforge.twins.dimensions import axes_for, cross_peaks, peaks_separable

    p = nf.parameters("CC(=O)OCC", level="fast")
    mol = p.molecule.rdkit_mol
    integrals = sorted(n for _, n in cross_peaks(mol, p.shifts, "1h_int"))
    assert integrals == [2.0, 3.0, 3.0]
    dept = sorted(n for _, n in cross_peaks(mol, p.shifts, "13c_dept"))
    assert dept == [0.0, 2.0, 3.0, 3.0]

    # two methyls closer than the tolerance read as one 6H signal
    shifts = dict(p.shifts)
    for i in (6, 7, 8):
        shifts[i] = 1.25
    merged = cross_peaks(mol, shifts, "1h_int", cluster_ppm=0.134)
    assert any(n == 6.0 for _, n in merged)

    ax = axes_for()
    assert peaks_separable([(20.0, 2.0)], [(20.3, 1.0)], ax["13c_dept"])[0]
    assert not peaks_separable([(20.0, 2.0)], [(20.3, 2.0)], ax["13c_dept"])[0]
    assert not peaks_separable([(20.0,)], [(20.3,)], ax["13C"])[0]


def test_peaks_separable_uses_bottleneck_matching():
    """Eq. (1) minimises the worst-matched peak, not the summed distance.

    In the matrix below the min-sum matching (diagonal, total 1.5) leaves a
    peak 1.5 tolerances away, while pairing crosswise keeps every peak
    within 0.9: not separable.
    """
    import numpy as np

    from nmrforge.twins.dimensions import _bottleneck, axes_for, peaks_separable

    assert _bottleneck(np.array([[0.0, 0.9], [0.9, 1.5]])) == 0.9
    # Both matchings sum to 2, but only the straight one keeps the worst
    # peak at 1, and d == 1 is not separated
    assert peaks_separable([(0.0,), (1.0,)], [(1.0,), (2.0,)], (1.0,)) == (False, 1.0)
    # The count axis (tolerance 1/2) decides the pairing: matching by count
    # costs 1/1.344, matching by shift alone would cost a count difference of 2
    sep, d = peaks_separable([(20.0, 2.0), (21.0, 3.0)], [(21.0, 2.0), (20.0, 3.0)],
                             axes_for()["13c_dept"])
    assert not sep and abs(d - 1 / 1.344) < 1e-12
    assert peaks_separable([], [], (1.0,)) == (False, 0.0)
    assert peaks_separable([(0.0,)], [], (1.0,)) == (True, float("inf"))


def test_bottleneck_matches_brute_force_with_ties():
    """Exhaustive check on small lists, rounded so that ties are common."""
    import itertools

    import numpy as np

    from nmrforge.twins.dimensions import peaks_separable

    rng = np.random.default_rng(1)
    for _ in range(400):
        n = int(rng.integers(1, 7))
        x = np.round(rng.normal(size=(n, 2)), 1)
        y = np.round(rng.normal(size=(n, 2)), 1)
        cost = np.linalg.norm(x[:, None] - y[None], ord=np.inf, axis=-1)
        brute = min(max(cost[i, p[i]] for i in range(n)) for p in itertools.permutations(range(n)))
        sep, d = peaks_separable([tuple(r) for r in x], [tuple(r) for r in y], (1.0, 1.0))
        assert d == brute and sep == (brute > 1.0)


def test_peaks_separable_verdict_is_stable_under_rounding_noise():
    """Float32-sized perturbations change a verdict only right at d = 1."""
    import numpy as np

    from nmrforge.twins.dimensions import peaks_separable

    rng = np.random.default_rng(2)
    for _ in range(300):
        n = int(rng.integers(2, 12))
        x, y = rng.normal(size=(n, 2)), rng.normal(size=(n, 2)) * 0.5
        sep, d = peaks_separable([tuple(r) for r in x], [tuple(r) for r in y], (1.0, 1.0))
        if abs(d - 1.0) < 1e-5:
            continue
        xn = x + rng.uniform(-1e-6, 1e-6, size=x.shape)
        assert peaks_separable([tuple(r) for r in xn], [tuple(r) for r in y], (1.0, 1.0))[0] == sep


def test_peaks_separable_rejects_bad_input():
    import numpy as np
    import pytest

    from nmrforge.twins.dimensions import _bottleneck, peaks_separable

    with pytest.raises(ValueError):
        peaks_separable([(1.0,), (float("nan"),)], [(1.0,), (50.0,)], (1.344,))
    with pytest.raises(ValueError):
        peaks_separable([(0.0, 0.0)], [(0.2, 5.0)], (1.344,))  # one tolerance, two axes
    with pytest.raises(ValueError):
        _bottleneck(np.ones((2, 3)))


def _fake_shifts(mol):
    # distinct, deterministic shifts per atom, keyed by a renumbering-invariant label
    from rdkit import Chem

    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=True))
    return {i: (10.0 + ranks[i] if a.GetSymbol() == "C" else 1.0 + 0.3 * ranks[i])
            for i, a in enumerate(mol.GetAtoms()) if a.GetSymbol() in ("C", "H")}


def test_cosy_peaks_do_not_depend_on_atom_order():
    import random

    from rdkit import Chem

    from nmrforge.twins.dimensions import cross_peaks

    mol = Chem.AddHs(Chem.MolFromSmiles("CCC(C)CC=O"))
    order = list(range(mol.GetNumAtoms()))
    random.Random(1).shuffle(order)
    other = Chem.RenumberAtoms(mol, order)
    for experiment in ("cosy", "hmbc", "hsqc", "1H"):
        x = np.array(cross_peaks(mol, _fake_shifts(mol), experiment))
        y = np.array(cross_peaks(other, _fake_shifts(other), experiment))
        assert x.shape == y.shape and np.allclose(x, y), experiment
    assert all(lo <= hi for lo, hi in cross_peaks(mol, _fake_shifts(mol), "cosy"))


def test_exchangeable_protons_are_left_out_by_default():
    from rdkit import Chem

    from nmrforge.twins.dimensions import cross_peaks

    mol = Chem.AddHs(Chem.MolFromSmiles("NCCO"))
    shifts = _fake_shifts(mol)
    assert len(cross_peaks(mol, shifts, "1H")) == 2            # the two CH2 groups
    assert len(cross_peaks(mol, shifts, "1H", exchangeable=True)) == 4
    assert len(cross_peaks(mol, {**shifts, 0: 40.0}, "hsqc15n")) == 1   # NH2 still seen


def test_check_candidates_finds_a_known_twin_and_what_separates_it():
    import pytest

    pytest.importorskip("torch")
    from nmrforge.twins import check_candidates

    # a GEOM-Drug constitutional twin pair from the study (worst 13C 0.04 ppm)
    a = "CCOC(=O)c1[nH]c(C)c(C(=O)OCc2ccc(C)cc2)c1C"
    b = "CCOC(=O)c1c(C)[nH]c(C(=O)OCc2ccc(C)cc2)c1C"
    twins = check_candidates([a, b, "CCCCCCO"])
    assert len(twins) == 1
    t = twins[0]
    assert {t.a, t.b} == {a, b} and t.worst_13c_ppm < 0.1
    assert t.separated_by == "hmbc"
    assert [r.experiment for r in t.ladder] == ["13C", "1H", "hsqc", "cosy", "hmbc"]
