"""The models we ship, and the terms we ship them under."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
rdkit = pytest.importorskip("rdkit")

from nmrforge.ml import pretrained  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_the_expected_models_ship():
    """Two per-nucleus shift predictors, plus the correction that rides on
    top of a DFT shielding."""
    assert set(pretrained.available()) == {"13C", "1H", "delta"}


@pytest.mark.parametrize("nucleus,smiles,element,expected,tol", [
    ("13C", "c1ccccc1", "C", 128.4, 4.0),      # benzene
    ("13C", "CC(=O)C", "C", 206.3, 6.0),       # acetone carbonyl
    ("1H", "c1ccccc1", "H", 7.26, 0.5),        # benzene
])
def test_shipped_models_predict_known_shifts(nucleus, smiles, element, expected, tol):
    """A shipped model that loads but predicts nonsense is worse than a
    missing one, so check chemistry rather than just that a tensor came
    back."""
    from rdkit import Chem

    from nmrforge.ml.features import ATOM_TYPES, featurize

    model = pretrained.load_pretrained(nucleus)
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    graph = featurize(mol)
    with torch.no_grad():
        pred = model(torch.from_numpy(graph.x),
                     torch.from_numpy(graph.edge_index),
                     torch.from_numpy(graph.edge_attr),
                     torch.from_numpy(graph.element)).numpy()
    k = ATOM_TYPES.index(element)
    values = pred[graph.element == k]
    assert len(values)
    assert min(abs(v - expected) for v in values) < tol


def test_weights_carry_their_own_licence_not_the_code_s():
    """The code is MIT and the weights are not, because they were fitted
    to a share-alike dataset. Shipping them as MIT by omission would be
    a licence violation, so both files have to say so."""
    models = (ROOT / "LICENSE-MODELS").read_text()
    assert "CC BY-SA 4.0" in models
    assert "nmrshiftdb2" in models.lower() or "nmrshiftdb" in models.lower()

    code = (ROOT / "LICENSE").read_text()
    assert "MIT" in code
    assert "LICENSE-MODELS" in code, "the code licence must point at the other one"

    assert "CC BY-SA 4.0" in pretrained.WEIGHTS_LICENSE


def test_no_noncommercial_data_went_into_the_weights():
    """2DNMRGym and NP-MRD are NonCommercial. Keeping them out is what
    lets the weights be used commercially, and it is easy to forget."""
    card = (ROOT / "src/nmrforge/data/models/MODEL_CARD.md").read_text()
    assert "NonCommercial" in card
    for nucleus in pretrained.available():
        assert "nmrshiftdb2" in pretrained.describe(nucleus)["training_data"]


def test_the_card_records_where_the_models_fail():
    """A model card that only lists wins is marketing."""
    card = (ROOT / "src/nmrforge/data/models/MODEL_CARD.md").read_text()
    assert "cyclopropane" in card.lower()
    assert "DELTA50" in card


def test_the_card_does_not_quote_the_stale_fit(tmp_path):
    """Two scaling-factor files existed with different 1H slopes, and the
    benchmark defaulted to the one the package does not ship. It made DFT
    look 0.141 ppm on protons when the shipped factors give 0.081, which
    turned "DFT beats the network on 1H" into "they are level"."""
    import json

    shipped = json.loads(
        (ROOT / "src/nmrforge/data/fitted_scaling.json").read_text())["factors"]
    assert shipped["1H"]["slope"] == pytest.approx(-1.0653, abs=1e-3)

    card = (ROOT / "src/nmrforge/data/models/MODEL_CARD.md").read_text()
    assert "0.141" not in card.split("An earlier version")[0], \
        "the card is quoting the stale DFT proton figure again"


def test_the_benchmark_scores_against_the_shipped_factors():
    """Whatever evaluate_scaling defaults to must be the file the package
    loads at runtime, or the DFT column measures a protocol we do not ship."""
    script = (ROOT / "examples/evaluate_scaling.py").read_text()
    assert 'Path("src/nmrforge/data/fitted_scaling.json")' in script
    assert 'default=Path("data/scaling_fit_production.json")' not in script
