"""Isotope data and unit conversions."""
import pytest

from nmrforge.core.nuclei import (
    ISOTOPES,
    field_from_proton_frequency,
    get_isotope,
    larmor_frequency,
)


def test_lookup_forms_agree():
    assert get_isotope("13C") is get_isotope("C13") is get_isotope("C")
    assert get_isotope("1H").name == "1H"


def test_unknown_nucleus_is_an_error():
    with pytest.raises(KeyError, match="unknown nucleus"):
        get_isotope("unobtainium")


def test_field_conversion_round_trips():
    assert field_from_proton_frequency(600.0) * 42.577478461 == pytest.approx(600.0)


@pytest.mark.parametrize(
    ("iso", "mhz"),
    [("1H", 600.0), ("13C", 150.9), ("15N", 60.8), ("19F", 564.6), ("31P", 242.9)],
)
def test_larmor_frequencies_at_600(iso, mhz):
    b = field_from_proton_frequency(600.0)
    assert abs(larmor_frequency(iso, b)) == pytest.approx(mhz, abs=0.1)


def test_negative_gamma_nuclei_keep_their_sign():
    # 15N, 29Si and 17O precess the other way; the sign drives NOE and
    # coherence-transfer signs and must not be discarded
    for name in ("15N", "29Si", "17O", "119Sn"):
        assert ISOTOPES[name].gamma_mhz_per_t < 0


def test_multiplicity_matches_spin():
    assert ISOTOPES["1H"].multiplicity == 2
    assert ISOTOPES["2H"].multiplicity == 3
    assert ISOTOPES["11B"].multiplicity == 4
    assert ISOTOPES["17O"].multiplicity == 6


def test_abundances_are_fractions():
    assert all(0.0 <= i.abundance <= 1.0 for i in ISOTOPES.values())
