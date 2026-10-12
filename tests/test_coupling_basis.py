"""A coupling calculation must not run in a shielding basis."""

from __future__ import annotations

from pathlib import Path

import pytest

from nmrforge.core.molecule import from_smiles
from nmrforge.engines.orca import OrcaEngine, OrcaSettings, j_suited_basis


@pytest.mark.parametrize("shielding,expected", [
    ("pcSseg-1", "pcJ-1"), ("pcSseg-2", "pcJ-2"), ("pcSseg-3", "pcJ-3"),
    ("def2-TZVP", "pcJ-2"), ("pcJ-2", "pcJ-2"), ("aug-pcJ-1", "aug-pcJ-1"),
])
def test_a_j_suited_basis_is_chosen(shielding, expected):
    assert j_suited_basis(shielding) == expected


def _header(**kw):
    engine = OrcaEngine.__new__(OrcaEngine)
    engine.settings = OrcaSettings(**kw)
    engine.executable = None
    return engine.build_input(from_smiles("C"), engine.settings).splitlines()[0]


def test_requesting_couplings_switches_the_basis():
    """A scalar coupling is dominated by the Fermi-contact term, which
    samples the density at the nucleus; the segmented shielding bases
    contract the core in a way that wrecks it. Measured, 1J(CC) in ethane
    is 34.6 Hz and pcSseg-2 gives 149.7 -- and pcSseg-1 gives 45.7, so
    the larger basis is the worse one, which is what a contraction
    artefact looks like.
    """
    assert "pcJ-2" in _header(basis="pcSseg-2", couplings=True)
    assert "pcSseg-2" not in _header(basis="pcSseg-2", couplings=True)


def test_shieldings_alone_keep_the_shielding_basis():
    """The switch must not cost anything when no coupling is wanted --
    pcSseg-2 is the right basis for a shift and the fitted scaling
    factors belong to it."""
    header = _header(basis="pcSseg-2", couplings=False)
    assert "pcSseg-2" in header
    assert "pcJ" not in header


def test_an_explicit_coupling_basis_is_honoured():
    assert "pcJ-1" in _header(basis="pcSseg-2", couplings=True,
                              j_basis="pcJ-1")


def test_the_level_string_names_the_basis_actually_used():
    """A scaling factor belongs to the protocol it was fitted on. A level
    string that names a basis the job did not run in is how the wrong
    factor gets applied with nothing to show for it."""
    shifts_only = OrcaSettings(basis="pcSseg-2", couplings=False)
    with_j = OrcaSettings(basis="pcSseg-2", couplings=True)
    assert "pcSseg-2" in shifts_only.level_string()
    assert "pcJ-2" in with_j.level_string()
    assert with_j.basis_used() == "pcJ-2"


def test_a_coupling_run_still_finds_scaling_factors():
    """Switching basis must not orphan the shifts: the same protocol
    arrives under a different level string and has to resolve."""
    from nmrforge.engines.referencing import SCALING_LIBRARY

    for couplings in (False, True):
        level = OrcaSettings(basis="pcSseg-2", couplings=couplings,
                             solvent="chloroform", geometry_protocol="gfn2"
                             ).level_string()
        assert ("13C", level) in SCALING_LIBRARY, level


def test_the_factor_loader_is_defined_once():
    """It was defined twice and called twice, the second shadowing the
    first -- debris from a bad search-and-replace. Harmless here, but it
    is exactly where a real divergence would hide."""
    source = (Path(__file__).resolve().parents[1]
              / "src/nmrforge/engines/referencing.py").read_text()
    assert source.count("def _load_fitted_factors") == 1
    assert source.count("\n_load_fitted_factors()") == 1
