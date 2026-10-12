"""The paper's numbers must still be what the committed data files say.

``examples/reproduce.py check`` reads every claim from data/ in about a
second, so it runs on every test pass. A change to a results file that
moves a stated number, or to a committed input such as the shipped
weights, fails here rather than in a referee report.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def repro():
    spec = importlib.util.spec_from_file_location("reproduce", ROOT / "examples" / "reproduce.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["reproduce"] = mod  # dataclasses look their module up here
    spec.loader.exec_module(mod)
    return mod


def test_every_claim_reads_from_a_committed_file(repro):
    missing = sorted({c.file for c in repro.CLAIMS if not (ROOT / "data" / c.file).exists()})
    assert not missing, f"claims read from files that are not in data/: {missing}"


def test_every_claim_holds(repro, capsys):
    assert repro.evaluate(ROOT / "data") == 0, capsys.readouterr().out


def test_committed_inputs_match_their_frozen_hashes(repro):
    """Raw corpora are absent from a clone; everything committed must be unchanged."""
    frozen = json.loads(repro.FROZEN.read_text())
    changed = [rel for rel, digest in frozen.items()
               if (ROOT / rel).exists() and repro.sha256(ROOT / rel) != digest]
    assert not changed, f"committed inputs differ from data/frozen/inputs.json: {changed}"


def test_check_passes_on_a_fresh_clone(repro, capsys):
    """Missing raw corpora are reported but are not a failure of ``check``."""
    assert repro.main(["check"]) == 0, capsys.readouterr().out
