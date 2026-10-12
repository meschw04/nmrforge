"""Shieldings become shifts with the documented signs and factors.

Asserted: linear scaling inverts ``sigma = intercept + slope * delta``, so a
nucleus shielded exactly at the intercept sits at 0 ppm and a less shielded
one moves downfield; reference subtraction is ``delta = sigma_ref - sigma``;
the shipped fitted factors are registered under their own level and under
the J-suited basis a coupling run reports; reference shieldings are averaged
over the equivalent nuclei of the reference compound.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from nmrforge.core.molecule import from_smiles
from nmrforge.engines.base import NMRParameters
from nmrforge.engines.referencing import (
    SCALING_LIBRARY,
    ScalingFactors,
    _coupling_aliases,
    apply_scaling,
    compute_reference,
    reference_shifts,
)

FITTED = json.loads(
    (Path(__import__("nmrforge").__file__).parent / "data" / "fitted_scaling.json").read_text()
)
LEVEL = FITTED["level"]


def _params(smiles, shieldings, level="test/level"):
    return NMRParameters(molecule=from_smiles(smiles), shieldings=dict(shieldings),
                         level=level)


def test_to_shift_inverts_the_cheshire_regression():
    f = ScalingFactors("13C", slope=-1.05, intercept=185.0, level="x")
    assert f.to_shift(185.0) == pytest.approx(0.0)
    # sigma = intercept + slope * delta, round trip
    for delta in (-5.0, 20.0, 128.5, 210.0):
        assert f.to_shift(185.0 - 1.05 * delta) == pytest.approx(delta)
    # less shielding means a larger (downfield) shift
    sig = np.array([180.0, 120.0, 50.0])
    assert np.all(np.diff(f.to_shift(sig)) > 0)


def test_fitted_factors_are_registered_as_shipped():
    for nucleus, f in FITTED["factors"].items():
        got = SCALING_LIBRARY[(nucleus, LEVEL)]
        assert got.slope == f["slope"] and got.intercept == f["intercept"]
        assert got.rmsd == f["held_out_rmsd_ppm"]
        assert f"Fitted on {f['n_points']} shifts" in got.source
        # slopes near -1, as the docstring promises for a method that tracks experiment
        assert -1.2 < got.slope < -0.9


def test_fitted_factors_are_aliased_to_the_coupling_basis():
    assert _coupling_aliases(LEVEL) == [LEVEL.replace("pcSseg-2", "pcJ-2")]
    for nucleus in FITTED["factors"]:
        alias = SCALING_LIBRARY[(nucleus, LEVEL.replace("pcSseg-2", "pcJ-2"))]
        orig = SCALING_LIBRARY[(nucleus, LEVEL)]
        assert (alias.slope, alias.intercept) == (orig.slope, orig.intercept)
        assert alias.source.startswith("transferred from " + LEVEL)


@pytest.mark.parametrize("level, expected", [
    ("orca/PBE0", []),                    # too short to carry a basis
    ("orca/PBE0/pcJ-2/CPCM", []),          # already J-suited
    ("orca/B3LYP/pcS-1", ["orca/B3LYP/pcJ-1"]),
    ("orca/B3LYP/6-31G*//gfn2", ["orca/B3LYP/pcJ-2//gfn2"]),
])
def test_coupling_aliases(level, expected):
    assert _coupling_aliases(level) == expected


def test_fitted_carbon_factors_put_ethanol_in_the_right_places():
    # shieldings a PBE0/pcSseg-2 run would give, built from the fit itself
    f = SCALING_LIBRARY[("13C", LEVEL)]
    methyl, methylene = 18.0, 58.0
    sig = {0: f.intercept + f.slope * methyl, 1: f.intercept + f.slope * methylene}
    out = apply_scaling(_params("CCO", sig, level=LEVEL))
    assert out.shifts[0] == pytest.approx(methyl)
    assert out.shifts[1] == pytest.approx(methylene)
    assert out.metadata["referencing"] == "linear-scaling"
    # the O-bearing carbon is the less shielded one
    assert sig[1] < sig[0]


def test_explicit_factors_override_the_library_and_missing_ones_are_skipped():
    mine = {"1H": ScalingFactors("1H", -1.0, 31.0, "mine")}
    p = _params("CO", {0: 140.0, 2: 27.6}, level="nowhere/at/all")
    p.shifts = {0: 49.0}
    out = apply_scaling(p, mine)
    assert out.shifts[2] == pytest.approx(3.4)
    # no carbon factors at this level: the existing value is left alone
    assert out.shifts[0] == 49.0


def test_apply_scaling_strict_raises_for_a_nucleus_without_factors():
    with pytest.raises(KeyError, match="13C"):
        apply_scaling(_params("CO", {0: 140.0}, level="nowhere"), strict=True)


def test_reference_subtraction_sign():
    p = _params("CN", {0: 160.0, 1: 100.0, 2: 29.0}, level="any")
    out = reference_shifts(p, {"1H": 31.7, "13C": 186.4}, strict=False)
    assert out.shifts[0] == pytest.approx(186.4 - 160.0)   # 26.4 ppm, downfield of TMS
    assert out.shifts[2] == pytest.approx(31.7 - 29.0)
    assert 1 not in out.shifts                              # no 15N reference given
    assert out.metadata["referencing"] == "reference-compound"
    assert out.metadata["reference_shieldings"] == {"1H": 31.7, "13C": 186.4}


def test_reference_shifts_strict_names_the_missing_reference_compound():
    p = _params("CN", {1: 100.0}, level="any")
    with pytest.raises(KeyError, match="nitromethane"):
        reference_shifts(p, {"1H": 31.7}, strict=True)


class _FakeEngine:
    """Gives each atom a shielding that depends only on its element and index."""

    def __init__(self):
        self.calls = []

    def compute(self, mol, **kwargs):
        self.calls.append((mol.name, kwargs))
        base = {"H": 31.0, "C": 185.0, "Si": 330.0, "N": -130.0, "O": 300.0}
        sig = {i: base[s] + 0.01 * i for i, s in enumerate(mol.symbols)}
        return NMRParameters(molecule=mol, shieldings=sig)


def test_compute_reference_averages_the_equivalent_reference_nuclei():
    eng = _FakeEngine()
    ref = compute_reference(eng, ["1H", "13C", "2H"], level="x")

    tms = from_smiles("C[Si](C)(C)C")
    h = [i for i, s in enumerate(tms.symbols) if s == "H"]
    c = [i for i, s in enumerate(tms.symbols) if s == "C"]
    assert len(h) == 12 and len(c) == 4
    assert ref["1H"] == pytest.approx(31.0 + 0.01 * np.mean(h))
    assert ref["13C"] == pytest.approx(185.0 + 0.01 * np.mean(c))
    assert "2H" not in ref                     # no reference compound registered
    assert [k for _, k in eng.calls] == [{"level": "x"}] * 2
    assert eng.calls[0][0] == "ref_1H"


def test_nitrogen_factor_names_its_own_provenance():
    """15N was fitted on reference compounds, not on nmrshiftdb2 like 1H and 13C."""
    blob = json.loads((Path(__import__("nmrforge").__file__).parent / "data"
                       / "fitted_scaling.json").read_text())
    n15 = SCALING_LIBRARY[("15N", blob["level"])]
    assert "reference compounds" in n15.source
    assert "nmrshiftdb2" in SCALING_LIBRARY[("13C", blob["level"])].source
