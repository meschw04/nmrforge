"""Reading HMDB's 1D and 2D peak lists from a small synthetic archive.

The records follow the layout of the real archive's XML, trimmed to the
tags the reader uses (plus a nested reference block that repeats
``database-id``). Asserted: peaks come back as
written, the experiment and metadata are read, hertz-valued records are
skipped, predicted 1D spectra are excluded by default, and DSS-referenced
13C shifts move onto the TMS scale by -2.15 ppm while 1H stays put.
"""

from __future__ import annotations

import zipfile

import pytest

from nmrforge.validate import hmdb

#: L-alanine in D2O: CH3 1.47/18.9 and CA 3.77/53.2 ppm against DSS
ALANINE_HSQC = """<?xml version="1.0" encoding="UTF-8"?>
<nmr-two-d>
  <id>1001</id>
  <notes>HSQC</notes>
  <sample-temperature>25.0</sample-temperature>
  <sample-ph>7.00</sample-ph>
  <solvent>H2O</solvent>
  <frequency>600 MHz</frequency>
  <chemical-shift-reference>DSS</chemical-shift-reference>
  <references><reference><database-id>HMDB00161</database-id></reference></references>
  <database-id>HMDB0000161</database-id>
  <nucleus-x>1H</nucleus-x>
  <nucleus-y>13C</nucleus-y>
  <spectra-assessment>Good</spectra-assessment>
  <nmr-two-d-peaks>
    <nmr-two-d-peak><chemical-shift-x>1.47</chemical-shift-x><chemical-shift-y>18.9</chemical-shift-y></nmr-two-d-peak>
    <nmr-two-d-peak><chemical-shift-x>3.77</chemical-shift-x><chemical-shift-y>53.2</chemical-shift-y></nmr-two-d-peak>
    <nmr-two-d-peak><chemical-shift-x>n/a</chemical-shift-x><chemical-shift-y>1.0</chemical-shift-y></nmr-two-d-peak>
  </nmr-two-d-peaks>
</nmr-two-d>
"""

#: the same spectrum stored in hertz at 600/150 MHz, with no flag saying so
ALANINE_HSQC_HZ = ALANINE_HSQC.replace("1001", "1002").replace(
    "<chemical-shift-x>1.47", "<chemical-shift-x>882.0").replace(
    "<chemical-shift-y>18.9", "<chemical-shift-y>2835.0")

TOCSY = """<nmr-two-d>
  <id>1003</id>
  <notes>TOCSY. Unexported temporarily by a curator, Oct 15, 2021</notes>
  <database-id>HMDB0000190</database-id>
  <nucleus-x>1H</nucleus-x>
  <nucleus-y>1H</nucleus-y>
  <chemical-shift-reference>TMS</chemical-shift-reference>
  <nmr-two-d-peaks>
    <nmr-two-d-peak><chemical-shift-x>1.33</chemical-shift-x><chemical-shift-y>4.11</chemical-shift-y></nmr-two-d-peak>
  </nmr-two-d-peaks>
</nmr-two-d>
"""

ONE_D = """<nmr-one-d>
  <id>{id}</id>
  <notes>{notes}</notes>
  <predicted>{predicted}</predicted>
  <nucleus>{nucleus}</nucleus>
  <frequency>{freq}</frequency>
  <solvent>D2O</solvent>
  <chemical-shift-reference>DSS</chemical-shift-reference>
  <database-id>HMDB0000161</database-id>
  <nmr-one-d-peaks>{peaks}</nmr-one-d-peaks>
</nmr-one-d>
"""


def _peak(shift, intensity=None):
    inten = "" if intensity is None else f"<intensity>{intensity}</intensity>"
    return f"<nmr-one-d-peak><chemical-shift>{shift}</chemical-shift>{inten}</nmr-one-d-peak>"


@pytest.fixture
def archive(tmp_path):
    path = tmp_path / "hmdb_nmr_spectra.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("spectra/HMDB0000161_nmr_two_d_1001.xml", ALANINE_HSQC)
        zf.writestr("spectra/HMDB0000161_nmr_two_d_1002.xml", ALANINE_HSQC_HZ)
        zf.writestr("spectra/HMDB0000190_nmr_two_d_1003.xml", TOCSY)
        zf.writestr("spectra/HMDB0000999_nmr_two_d_1004.xml", "<nmr-two-d><broken")
        zf.writestr("spectra/HMDB0000161_nmr_two_d_1005.txt", "not xml")
        zf.writestr("spectra/HMDB0000161_nmr_one_d_2001.xml", ONE_D.format(
            id=2001, notes="", predicted="", nucleus="1H", freq="500 MHz",
            peaks=_peak(1.47, 3.0) + _peak(3.77, 1.0)))
        zf.writestr("spectra/HMDB0000161_nmr_one_d_2002.xml", ONE_D.format(
            id=2002, notes="Predicted 1D 13C spectrum for HMDB compound", predicted="true", nucleus="13C", freq="100 MHz",
            peaks=_peak(19.0) + _peak(53.0) + _peak(178.0)))
        zf.writestr("spectra/HMDB0000161_nmr_one_d_2003.xml", ONE_D.format(
            id=2003, notes="", predicted="", nucleus="13C", freq="",
            peaks=_peak(18.9) + _peak(53.2) + _peak(178.5) + _peak("bad")))
        zf.writestr("spectra/HMDB0000161_nmr_one_d_2004.xml", ONE_D.format(
            id=2004, notes="", predicted="", nucleus="1H", freq="", peaks=""))
    return path


def test_reads_an_hsqc_peak_list_and_its_conditions(archive):
    spectra = list(hmdb.iter_2d(archive))
    assert [s.spectrum_id for s in spectra] == ["1001", "1003"]
    s = spectra[0]
    assert s.hmdb_id == "HMDB0000161"
    assert s.experiment == "HSQC"
    assert (s.nucleus_x, s.nucleus_y) == ("1H", "13C")
    assert s.peaks == [(1.47, 18.9), (3.77, 53.2)]
    assert s.n_peaks == 2
    assert s.field_mhz == 600.0
    assert s.ph == 7.0
    assert s.temperature_c == 25.0
    assert s.solvent == "H2O"
    assert s.reference == "DSS"
    assert s.assessment == "Good"


def test_dss_referenced_carbon_moves_onto_the_tms_scale(archive):
    s = next(hmdb.iter_2d(archive, experiment="hsqc"))
    tms = s.referenced_to_tms()
    assert [h for h, _ in tms] == [1.47, 3.77]
    assert [c for _, c in tms] == pytest.approx([16.75, 51.05])


def test_a_tms_referenced_spectrum_is_left_alone(archive):
    s = next(hmdb.iter_2d(archive, experiment="TOCSY"))
    assert s.experiment == "TOCSY"
    assert s.referenced_to_tms() == s.peaks == [(1.33, 4.11)]
    assert s.field_mhz is None and s.ph is None


def test_hertz_valued_records_are_skipped_unless_asked_for(archive):
    assert "1002" not in [s.spectrum_id for s in hmdb.iter_2d(archive)]
    raw = [s.spectrum_id for s in hmdb.iter_2d(archive, require_ppm=False)]
    assert raw == ["1001", "1002", "1003"]


def test_two_d_filters(archive):
    assert [s.spectrum_id for s in hmdb.iter_2d(archive, min_peaks=2)] == ["1001"]
    assert len(list(hmdb.iter_2d(archive, limit=1))) == 1
    assert list(hmdb.iter_2d(archive, experiment="NOESY")) == []


def test_ppm_check_uses_each_nucleus_ceiling():
    assert hmdb._looks_like_ppm([(9.9, 210.0)], "1H", "13C")
    assert not hmdb._looks_like_ppm([(30.0, 50.0)], "1H", "13C")
    assert not hmdb._looks_like_ppm([(4.0, 260.0)], "1H", "13C")
    assert hmdb._looks_like_ppm([(8.2, 120.0)], "1H", "15N")


def test_one_d_spectra_exclude_predictions_by_default(archive):
    got = list(hmdb.iter_1d(archive))
    assert [s.spectrum_id for s in got] == ["2001", "2003"]
    proton = got[0]
    assert proton.nucleus == "1H"
    assert proton.peaks == [(1.47, 3.0), (3.77, 1.0)]
    assert proton.field_mhz == 500.0
    assert not proton.predicted
    carbon = got[1]
    assert [p for p, _ in carbon.peaks] == [18.9, 53.2, 178.5]
    assert all(i == 0.0 for _, i in carbon.peaks)


def test_one_d_filters(archive):
    assert [s.spectrum_id for s in hmdb.iter_1d(archive, nucleus="13c")] == ["2003"]
    every = list(hmdb.iter_1d(archive, experimental_only=False))
    assert [s.spectrum_id for s in every] == ["2001", "2002", "2003"]
    assert every[1].predicted
    assert len(list(hmdb.iter_1d(archive, limit=1))) == 1


def test_a_missing_archive_says_so(tmp_path):
    with pytest.raises(FileNotFoundError, match="nmrforge data"):
        next(hmdb.iter_2d(tmp_path / "absent.zip"))


def test_default_archive_lives_under_the_data_root(monkeypatch, tmp_path):
    monkeypatch.setenv("NMRFORGE_DATA", str(tmp_path))
    assert hmdb.archive_path() == tmp_path / "hmdb" / "hmdb_nmr_spectra.zip"


def test_number_extraction():
    import xml.etree.ElementTree as ET

    root = ET.fromstring("<r><a>pH 7.4</a><b>-5 C</b><c>none</c><d/></r>")
    assert hmdb._number(root, "a") == 7.4
    assert hmdb._number(root, "b") == -5.0
    assert hmdb._number(root, "c") is None
    assert hmdb._number(root, "d") is None
    assert hmdb._number(root, "missing") is None
