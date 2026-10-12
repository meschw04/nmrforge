"""HMDB: experimental 1D and, unexpectedly, 2D spectra.

The Human Metabolome Database's spectral archive turns out to contain
**1,059 two-dimensional spectra** -- 896 of them HSQC -- as peak lists
with the solvent, pH, temperature, field and referencing recorded.  That
matters because the survey that started this project concluded no
permissive experimental 2D peak-list corpus existed.  One does; it is
just filed under metabolomics rather than under NMR.

Two things have to be got right before the data is usable.

**Referencing.**  HMDB references aqueous spectra to DSS, not TMS.  For
13C that is a systematic offset of about +2.1 ppm, consistent across
every metabolite checked, and comparing a TMS-referenced prediction
against it without correcting would put a fixed bias into every number.

**Units.**  Ten of the 1,059 records store shifts in hertz rather than
ppm, with no flag saying so.  They are detected by range and skipped.

Licence
-------
HMDB is free for academic use and **not redistributable**.  Keep derived
peak lists local; cite Wishart et al.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "TwoDSpectrum",
    "OneDSpectrum",
    "iter_2d",
    "iter_1d",
    "archive_path",
    "DSS_TO_TMS",
]

#: 13C shifts referenced to DSS run higher than TMS-referenced ones by
#: this much.  Measured here against alanine, glutamate and lactate, where
#: it came out at +2.0, +2.2 and +2.15 ppm -- consistent enough to correct
#: for rather than absorb into the error bars.  1H needs no correction at
#: this precision.
DSS_TO_TMS = {"13C": -2.15, "1H": 0.0}

#: Above this, a "ppm" value is really hertz.  No 1H sits at 25 ppm and
#: no 13C above 250, so the test is safe for both nuclei.
_PPM_CEILING = {"1H": 25.0, "13C": 250.0, "15N": 500.0}


def archive_path() -> Path:
    from .datasets import data_root

    return data_root() / "hmdb" / "hmdb_nmr_spectra.zip"


@dataclass
class TwoDSpectrum:
    """One HMDB 2D peak list."""

    hmdb_id: str
    experiment: str  # HSQC, TOCSY, ...
    nucleus_x: str  # the directly detected nucleus
    nucleus_y: str
    peaks: list[tuple[float, float]] = field(default_factory=list)  # (x, y) ppm
    field_mhz: float | None = None
    solvent: str = ""
    ph: float | None = None
    temperature_c: float | None = None
    reference: str = ""
    spectrum_id: str = ""
    assessment: str = ""

    @property
    def n_peaks(self) -> int:
        return len(self.peaks)

    def referenced_to_tms(self) -> list[tuple[float, float]]:
        """Peaks shifted onto the TMS scale predictions use."""
        dx = DSS_TO_TMS.get(self.nucleus_x, 0.0) if _is_dss(self.reference) else 0.0
        dy = DSS_TO_TMS.get(self.nucleus_y, 0.0) if _is_dss(self.reference) else 0.0
        return [(x + dx, y + dy) for x, y in self.peaks]

    def __repr__(self) -> str:  # pragma: no cover
        return (f"TwoDSpectrum({self.hmdb_id} {self.experiment} "
                f"{self.nucleus_x}/{self.nucleus_y}, {self.n_peaks} peaks, "
                f"{self.solvent})")


@dataclass
class OneDSpectrum:
    hmdb_id: str
    nucleus: str
    peaks: list[tuple[float, float]] = field(default_factory=list)  # (ppm, intensity)
    field_mhz: float | None = None
    solvent: str = ""
    reference: str = ""
    predicted: bool = False
    spectrum_id: str = ""


def _is_dss(reference: str) -> bool:
    return "dss" in (reference or "").lower()


def _text(root, tag, default=""):
    v = root.findtext(tag)
    return (v or default).strip()


def _number(root, tag):
    raw = _text(root, tag)
    if not raw:
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", raw)
    return float(m.group(0)) if m else None


def iter_2d(
    path: str | Path | None = None,
    *,
    experiment: str | None = None,
    require_ppm: bool = True,
    min_peaks: int = 1,
    limit: int | None = None,
) -> Iterator[TwoDSpectrum]:
    """Stream HMDB's 2D spectra straight from the zip.

    Parameters
    ----------
    experiment:
        Substring match on HMDB's free-text ``notes`` field, e.g.
        ``"HSQC"``.  The field is free text and some entries carry
        curation notes appended to the experiment name, so matching is
        deliberately loose.
    require_ppm:
        Skip the handful of records whose shifts are stored in hertz.
    """
    p = Path(path) if path else archive_path()
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found. Run `nmrforge data` to see where it goes."
        )
    seen = 0
    with zipfile.ZipFile(p) as zf:
        for name in zf.namelist():
            if "nmr_two_d" not in name or not name.endswith(".xml"):
                continue
            try:
                root = ET.fromstring(zf.read(name))
            except ET.ParseError:
                continue
            notes = _text(root, "notes")
            kind = re.split(r"[.,]", notes)[0].strip() or "?"
            if experiment and experiment.lower() not in notes.lower():
                continue
            nx, ny = _text(root, "nucleus-x"), _text(root, "nucleus-y")
            peaks = []
            for pk in root.findall(".//nmr-two-d-peak"):
                try:
                    peaks.append((float(pk.findtext("chemical-shift-x")),
                                  float(pk.findtext("chemical-shift-y"))))
                except (TypeError, ValueError):
                    continue
            if len(peaks) < min_peaks:
                continue
            if require_ppm and not _looks_like_ppm(peaks, nx, ny):
                continue
            yield TwoDSpectrum(
                hmdb_id=_text(root, "database-id"),
                experiment=kind, nucleus_x=nx, nucleus_y=ny, peaks=peaks,
                field_mhz=_number(root, "frequency"),
                solvent=_text(root, "solvent"),
                ph=_number(root, "sample-ph"),
                temperature_c=_number(root, "sample-temperature"),
                reference=_text(root, "chemical-shift-reference"),
                spectrum_id=_text(root, "id"),
                assessment=_text(root, "spectra-assessment"),
            )
            seen += 1
            if limit is not None and seen >= limit:
                return


def _looks_like_ppm(peaks, nucleus_x: str, nucleus_y: str) -> bool:
    xs = [abs(x) for x, _ in peaks]
    ys = [abs(y) for _, y in peaks]
    return (max(xs, default=0.0) <= _PPM_CEILING.get(nucleus_x, 400.0)
            and max(ys, default=0.0) <= _PPM_CEILING.get(nucleus_y, 400.0))


def iter_1d(
    path: str | Path | None = None,
    *,
    nucleus: str | None = None,
    experimental_only: bool = True,
    limit: int | None = None,
) -> Iterator[OneDSpectrum]:
    """Stream HMDB's 1D peak lists.

    HMDB holds far more *predicted* than measured spectra, and the
    predicted ones come from someone else's model, so they are excluded
    by default.
    """
    p = Path(path) if path else archive_path()
    seen = 0
    with zipfile.ZipFile(p) as zf:
        for name in zf.namelist():
            if "nmr_one_d" not in name or not name.endswith(".xml"):
                continue
            try:
                root = ET.fromstring(zf.read(name))
            except ET.ParseError:
                continue
            nuc = _text(root, "nucleus")
            if nucleus and nuc.upper() != nucleus.upper():
                continue
            predicted = "predicted" in _text(root, "notes").lower() or \
                        _text(root, "predicted").lower() == "true"
            if experimental_only and predicted:
                continue
            peaks = []
            for pk in root.findall(".//nmr-one-d-peak"):
                try:
                    peaks.append((float(pk.findtext("chemical-shift")),
                                  float(pk.findtext("intensity") or 0.0)))
                except (TypeError, ValueError):
                    continue
            if not peaks:
                continue
            yield OneDSpectrum(
                hmdb_id=_text(root, "database-id"), nucleus=nuc, peaks=peaks,
                field_mhz=_number(root, "frequency"),
                solvent=_text(root, "solvent"),
                reference=_text(root, "chemical-shift-reference"),
                predicted=predicted, spectrum_id=_text(root, "id"),
            )
            seen += 1
            if limit is not None and seen >= limit:
                return
