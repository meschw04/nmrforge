"""Parsing the published DFT coupling matrices for strychnine."""

from __future__ import annotations

import pytest

from nmrforge.validate import adequate

pytestmark = pytest.mark.skipif(
    not adequate.source_path().exists(),
    reason="np500445s supporting information not present in data/raw/papers")


@pytest.fixture(scope="module")
def tables():
    return adequate.load_tables()


def test_finds_all_four_published_tables(tables):
    got = {(t.molecule, t.kind) for t in tables}
    assert ("Strychnine", "JCH") in got
    assert ("Strychnine", "JCC") in got
    assert len(tables) == 4


def test_one_bond_couplings_are_in_the_textbook_range(tables):
    """1JCH runs 120-180 Hz and 1JCC 30-80 in a skeleton like this, so a
    parse that had slipped a column would show up here immediately."""
    for t in tables:
        values = [abs(v) for v in t.one_bond.values()]
        assert values, f"{t.molecule} {t.kind} has no one-bond couplings"
        if t.kind == "JCH":
            assert 115.0 < min(values) and max(values) < 190.0
        else:
            assert 28.0 < min(values) and max(values) < 85.0


def test_long_range_couplings_are_small(tables):
    """Everything that is not one-bond should be a few Hz."""
    for t in tables:
        one_bond = set(t.one_bond)
        rest = [abs(v) for k, v in t.values.items() if k not in one_bond]
        assert rest
        assert sorted(rest)[len(rest) // 2] < 1.0


def test_jcc_diagonal_is_absent_rather_than_zero(tables):
    """The paper prints a dash where a carbon would couple to itself, and
    a dash is not a measurement of zero."""
    jcc = next(t for t in tables if t.molecule == "Strychnine" and t.kind == "JCC")
    shared = set(jcc.rows) & set(jcc.columns)
    assert shared
    for label in shared:
        assert jcc.get(label, label) is None


def test_matrix_is_symmetric_where_both_halves_are_printed(tables):
    """JCC is a symmetric property; the table prints both triangles."""
    jcc = next(t for t in tables if t.molecule == "Strychnine" and t.kind == "JCC")
    checked = 0
    for (row, col), value in jcc.values.items():
        mirror = jcc.get(col, row)
        if mirror is not None:
            assert value == pytest.approx(mirror, abs=0.15)
            checked += 1
    assert checked > 50
