"""Parsing the CHESHIRE scaling-factor tables."""

from __future__ import annotations

import pytest

from nmrforge.validate import cheshire

pytestmark = pytest.mark.skipif(
    not cheshire.source_path().exists(),
    reason="CHESHIRE repository page not present in data/raw/papers")


@pytest.fixture(scope="module")
def entries():
    return cheshire.load_entries()


def test_reads_entries_for_every_nucleus_the_page_covers(entries):
    found = {e.nucleus for e in entries}
    assert {"1H", "13C", "11B", "15N"} <= found
    assert len(entries) > 500


def test_slopes_and_intercepts_are_physically_sensible(entries):
    """A shielding-to-shift slope is near -1 and the intercept near the
    reference compound's own shielding: about 32 ppm for TMS protons and
    about 186 ppm for its carbons.

    Asserted on the bulk rather than on every row, because a handful of
    published combinations really are far out -- VSXC with the CSGT gauge
    gives a proton slope of -0.66 -- and the point of the check is to
    catch a column shifting under the parser, which would move the whole
    distribution rather than one entry.
    """
    for nucleus, lo, hi in (("1H", 25.0, 40.0), ("13C", 170.0, 210.0)):
        rows = [e for e in entries if e.nucleus == nucleus]
        assert len(rows) > 100
        sane = [e for e in rows if 0.75 <= abs(e.slope) <= 1.6]
        assert len(sane) / len(rows) > 0.98
        typical = sorted(e.intercept for e in rows)[len(rows) // 2]
        assert lo < typical < hi


def test_performance_is_paired_with_the_right_nucleus(entries):
    """The header names a nucleus over both its factors and its RMSD, so
    the two are easy to cross-wire; a proton RMSD near 2 ppm would mean
    it had picked up carbon's column."""
    proton = [e.rmsd for e in entries if e.nucleus == "1H" and e.rmsd]
    carbon = [e.rmsd for e in entries if e.nucleus == "13C" and e.rmsd]
    assert proton and carbon
    assert max(proton) < 1.0
    assert min(carbon) > 1.0


def test_comparable_filters_on_protocol(entries):
    pbe0 = cheshire.comparable("13C", functional="PBE0", entries=entries)
    assert pbe0
    assert all("pbe0" in e.method.lower() for e in pbe0)
    # sorted best-first
    rmsds = [e.rmsd for e in pbe0 if e.rmsd is not None]
    assert rmsds == sorted(rmsds)


def test_shift_inverts_the_scaling(entries):
    e = next(x for x in entries if x.nucleus == "13C")
    assert e.shift(e.intercept) == pytest.approx(0.0)
