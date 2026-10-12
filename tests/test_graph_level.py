"""The shipped networks, reachable through the ordinary API."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
pytest.importorskip("rdkit")

import nmrforge as nf  # noqa: E402
from nmrforge.engines.graphnet import GraphNetEngine  # noqa: E402


def test_graph_is_a_level_like_any_other():
    """Weights that ship but cannot be reached from predict() are not
    shipped in any useful sense."""
    assert "graph" in nf.LEVELS
    meta = nf.LEVELS["graph"]
    assert meta["engine"] == "graphnet"
    assert meta["measured_on"].startswith("DELTA50")
    assert "CC BY-SA" in meta["notes"]


@pytest.mark.parametrize("smiles,element,expected,tol", [
    ("c1ccccc1", "C", 128.4, 4.0),
    ("CC(=O)C", "C", 206.3, 6.0),
    ("CCO", "C", 58.0, 5.0),
])
def test_the_level_predicts_real_chemistry(smiles, element, expected, tol):
    params = nf.parameters(smiles, level="graph")
    mol = params.molecule
    values = [v for i, v in params.shifts.items() if mol.symbols[i] == element]
    assert values
    assert min(abs(v - expected) for v in values) < tol


def test_couplings_come_from_the_increments():
    """The network predicts shifts and nothing else, so without a
    coupling source there is no multiplet and no 2D transfer at all."""
    params = nf.parameters("CCO", level="graph")
    assert abs(params.j_matrix).sum() > 0
    assert params.metadata["coupling_source"] == "empirical increments"

    bare = GraphNetEngine(couplings=False).compute(
        nf.load("CCO"))
    assert abs(bare.j_matrix).sum() == 0


def test_a_two_dimensional_experiment_runs_at_this_level():
    result = nf.predict("CCO", "hsqc", level="graph", field=400)
    assert len(result.peaks) > 0


def test_graph_level_keeps_nuclei_the_network_does_not_predict():
    """15N must survive level='graph', or every 15N experiment loses its channel."""
    import pytest

    import nmrforge as nf

    pytest.importorskip("torch")
    p = nf.parameters("CNC(C)=O", level="graph")
    assert any(p.molecule.symbols[i] == "N" for i in p.shifts)
    assert len(nf.predict("CNC(C)=O", "hsqc15n", level="graph").peaks) > 0


def test_no_signal_error_names_a_channel_without_shifts():
    import pytest

    import nmrforge as nf

    p = nf.parameters("CNC(C)=O", level="fast")
    p.shifts = {i: v for i, v in p.shifts.items() if p.molecule.symbols[i] != "N"}
    with pytest.raises(ValueError, match="no shifts for 15N"):
        nf.predict("CNC(C)=O", "hsqc15n", params=p)
