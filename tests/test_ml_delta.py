"""The delta-learning join and its scaled-DFT baseline.

Asserted: pairs join onto atoms by measured shift, never twice onto one
atom, with every dropped pair counted; the baseline is the inverted
``sigma = intercept + slope * delta`` fit and the residual is measured
minus baseline; the summary reports per-element mean absolute error.
"""

import json

import pytest

from nmrforge.ml.dataset import ShiftRecord
from nmrforge.ml.delta import (
    DeltaRecord,
    JoinReport,
    baseline_shifts,
    join_to_graphs,
    load_pairs,
    residual_targets,
    summarise_baseline,
)

# a slope of -1 and an intercept at TMS makes the baseline easy to read off
FACTORS = {"13C": {"slope": -1.0, "intercept": 186.0},
           "1H": {"slope": -1.0, "intercept": 31.5}}


def _records():
    # acetone: the two methyl carbons are equivalent and share 30.8 ppm
    acetone = ShiftRecord(smiles="CC(C)=O", entry_id="A",
                          shifts={"13C": {0: 30.8, 1: 206.7, 2: 30.8}})
    ethanol = ShiftRecord(smiles="CCO", entry_id="E",
                          shifts={"13C": {0: 18.1, 1: 58.3}, "1H": {3: 1.22}})
    return {"A": acetone, "E": ethanol}


def _pairs():
    return [
        {"entry": "A", "nucleus": "13C", "delta": 30.8, "sigma": 155.0},
        {"entry": "A", "nucleus": "13C", "delta": 30.8, "sigma": 155.2},
        {"entry": "A", "nucleus": "13C", "delta": 206.7, "sigma": -18.0},
        {"entry": "A", "nucleus": "13C", "delta": 30.8, "sigma": 155.1},  # a third methyl?
        {"entry": "E", "nucleus": "13C", "delta": 58.3, "sigma": 126.0},
        {"entry": "E", "nucleus": "1H", "delta": 1.22, "sigma": 30.1},
        {"entry": "E", "nucleus": "13C", "delta": 99.0, "sigma": 80.0},   # filtered out
        {"entry": "Z", "nucleus": "13C", "delta": 10.0, "sigma": 170.0},  # no record
        {"entry": "Z", "nucleus": "1H", "delta": 1.0, "sigma": 30.0},
    ]


def test_join_attaches_shieldings_by_shift_and_counts_every_loss():
    joined, report = join_to_graphs(_pairs(), _records())
    by_id = {r.entry_id: r for r in joined}

    acetone = by_id["A"]
    # the two equivalent methyls each get one shielding, the carbonyl its own
    assert acetone.shieldings == {0: 155.0, 2: 155.2, 1: -18.0}
    assert acetone.shifts == {0: 30.8, 2: 30.8, 1: 206.7}
    assert by_id["E"].shieldings == {1: 126.0, 3: 30.1}

    assert report == JoinReport(pairs=9, joined=5, no_record=2,
                                no_matching_shift=2, ambiguous=1, molecules=2)
    text = str(report)
    assert "joined 5/9 pairs (55.6%) over 2 molecules" in text
    assert "1 resolved by symmetry" in text


def test_join_tolerance_is_honoured():
    pairs = [{"entry": "E", "nucleus": "13C", "delta": 58.31, "sigma": 126.0}]
    assert join_to_graphs(pairs, _records())[1].joined == 0
    assert join_to_graphs(pairs, _records(), tolerance=0.05)[1].joined == 1


def test_empty_join_report_reads_zero_percent():
    assert "joined 0/0 pairs (0.0%)" in str(JoinReport())


def test_load_pairs_reads_pairs_and_level(tmp_path):
    p = tmp_path / "campaign.json"
    p.write_text(json.dumps({"pairs": _pairs(), "level": "orca/PBE0/pcSseg-2"}))
    pairs, level = load_pairs(p)
    assert pairs == _pairs() and level == "orca/PBE0/pcSseg-2"
    p.write_text(json.dumps({"pairs": []}))
    assert load_pairs(p) == ([], "")


def _ethanol():
    return DeltaRecord(smiles="CCO", entry_id="E",
                       shifts={0: 18.1, 1: 58.3, 3: 1.22, 2: -60.0},
                       shieldings={0: 168.0, 1: 128.0, 3: 30.0, 2: 330.0})


ELEMENTS = {0: "C", 1: "C", 2: "O", 3: "H"}


def test_baseline_is_the_inverted_scaling_and_skips_unscaled_nuclei():
    base = baseline_shifts(_ethanol(), FACTORS, ELEMENTS)
    assert base == pytest.approx({0: 18.0, 1: 58.0, 3: 1.5})
    # no factors for oxygen, so it is neither baselined nor a training target
    assert 2 not in base
    assert baseline_shifts(_ethanol(), {"13C": FACTORS["13C"]}, ELEMENTS).keys() == {0, 1}


def test_residual_is_measured_minus_baseline():
    res = residual_targets(_ethanol(), FACTORS, ELEMENTS)
    assert res == pytest.approx({0: 0.1, 1: 0.3, 3: -0.28})
    base = baseline_shifts(_ethanol(), FACTORS, ELEMENTS)
    for i, r in res.items():
        assert base[i] + r == pytest.approx(_ethanol().shifts[i])


def test_residual_with_a_non_unit_slope():
    f = {"13C": {"slope": -1.1, "intercept": 185.0}}
    rec = DeltaRecord("C", "M", shifts={0: 50.0}, shieldings={0: 185.0 - 1.1 * 48.0})
    assert residual_targets(rec, f, {0: "C"}) == pytest.approx({0: 2.0})


def test_summarise_baseline_reports_mae_and_count_per_element():
    other = DeltaRecord("CC", "X", shifts={0: 7.0}, shieldings={0: 180.0})
    lookup = {"CCO": ELEMENTS, "CC": {0: "C"}}.__getitem__
    summary = summarise_baseline([_ethanol(), other], FACTORS, lookup)
    assert list(summary) == ["C", "H"]
    mae_c, n_c = summary["C"]
    assert n_c == 3 and mae_c == pytest.approx((0.1 + 0.3 + 1.0) / 3)
    assert summary["H"] == pytest.approx((0.28, 1))
