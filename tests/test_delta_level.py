"""The learned correction, and the protocol it is only valid for."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")

import nmrforge as nf  # noqa: E402
from nmrforge.engines.base import EngineError, NMRParameters  # noqa: E402
from nmrforge.engines.delta import DeltaEngine  # noqa: E402
from nmrforge.ml import pretrained  # noqa: E402

TRAINED_ON = "orca/PBE0/pcSseg-2/CPCM(chloroform)//gfn2"


class _FakeBase:
    """Stands in for ORCA, so the correction can be tested without it."""

    def __init__(self, level=TRAINED_ON, shieldings=None):
        self.level = level
        self.shieldings = shieldings

    def available(self):
        return True

    def compute(self, molecule, **_):
        n = molecule.n_atoms
        sh = self.shieldings
        if sh is None:
            # plausible shieldings: carbons near 150, protons near 30
            sh = {i: (150.0 if molecule.symbols[i] == "C" else 30.0)
                  for i in range(n) if molecule.symbols[i] in ("C", "H")}
        p = NMRParameters(molecule=molecule, shieldings=sh, shifts={},
                          j_matrix=np.zeros((n, n)))
        p.level = self.level
        return p


def test_the_correction_ships():
    assert "delta" in pretrained.available()
    assert "delta" in nf.LEVELS
    assert nf.LEVELS["delta"]["measured_on"].startswith("DELTA50")


def test_it_refuses_shieldings_from_another_protocol():
    """A correction learns the errors of one functional, basis, solvent
    model and geometry. Applied to a different calculation it is
    correcting mistakes that calculation did not make, and the result
    would look plausible and be meaningless."""
    engine = DeltaEngine(_FakeBase(level="orca/B3LYP/6-31G*//mmff"))
    with pytest.raises(EngineError, match="trained on"):
        engine.compute(nf.load("CCO"))


def test_the_refusal_can_be_overridden_deliberately():
    engine = DeltaEngine(_FakeBase(level="orca/B3LYP/6-31G*//mmff"),
                         require_matching_level=False)
    params = engine.compute(nf.load("CCO"))
    assert params.shifts


def test_it_corrects_the_shifts_it_is_given():
    engine = DeltaEngine(_FakeBase())
    params = engine.compute(nf.load("CCO"))
    assert params.metadata["delta_corrected_atoms"] > 0
    assert params.level.endswith("+delta")
    carbons = [v for i, v in params.shifts.items()
               if params.molecule.symbols[i] == "C"]
    assert len(carbons) == 2
    assert all(-20 < v < 240 for v in carbons)


def test_couplings_are_supplied_because_the_correction_predicts_none():
    """The base runs shieldings only -- asking it for couplings would move
    its basis and break the protocol match -- so without a fallback there
    is no multiplet and no 2D transfer at all."""
    params = DeltaEngine(_FakeBase()).compute(nf.load("CCO"))
    assert abs(params.j_matrix).sum() > 0
    assert params.metadata["coupling_source"] == "empirical increments"

    bare = DeltaEngine(_FakeBase(), couplings_from_increments=False)
    assert abs(bare.compute(nf.load("CCO")).j_matrix).sum() == 0


def test_it_says_so_when_there_is_nothing_to_correct():
    engine = DeltaEngine(_FakeBase(shieldings={}))
    with pytest.raises(EngineError, match="no shieldings"):
        engine.compute(nf.load("CCO"))
