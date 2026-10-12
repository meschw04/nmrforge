"""What the featuriser must tell the network apart."""

from __future__ import annotations

import numpy as np
import pytest

rdkit = pytest.importorskip("rdkit")
from rdkit import Chem  # noqa: E402

from nmrforge.ml.features import (  # noqa: E402
    ATOM_FEATURE_DIM,
    BOND_FEATURE_DIM,
    featurize,
)


def _carbon_features(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    graph = featurize(mol)
    idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "C"][0]
    return graph.x[idx]


@pytest.mark.parametrize("a,b", [
    ("C1CC1", "C1CCCCC1"),      # cyclopropane vs cyclohexane
    ("C1CC1", "C1CCC1"),        # cyclopropane vs cyclobutane
    ("C1CCC1", "C1CCCC1"),      # cyclobutane vs cyclopentane
])
def test_ring_size_is_visible_in_the_features(a, b):
    """Rings of different size must not featurise identically.

    Every carbon in each of these is a CH2 flanked by two CH2, so without
    an explicit ring size their feature vectors coincide and the network
    cannot do better than predicting one value for all of them. It did
    exactly that -- 27 ppm for cyclopropane, cyclopentane and cyclohexane
    alike, against measured -3.15, 25.84 and 26.93.
    """
    assert not np.array_equal(_carbon_features(a), _carbon_features(b))


def test_a_large_ring_is_still_marked_as_a_ring():
    """Beyond the named sizes the atom is in no size-slot, so it needs a
    catch-all or a macrocycle reads as acyclic."""
    big = _carbon_features("C1CCCCCCCCCCC1")      # twelve-membered
    chain = _carbon_features("CCCCCCCCCCCC")
    assert not np.array_equal(big, chain)


def test_feature_widths_match_the_declared_dimensions():
    graph = featurize(Chem.AddHs(Chem.MolFromSmiles("C1CC1")))
    assert graph.x.shape[1] == ATOM_FEATURE_DIM
    assert graph.edge_attr.shape[1] == BOND_FEATURE_DIM


def test_a_checkpoint_from_older_features_is_refused_clearly(tmp_path):
    """Changing the features silently invalidates every checkpoint.

    Without a check, torch reports a list of size mismatches naming
    tensors the caller never chose; the actual cause is that the
    featuriser moved, and the only fix is to retrain.
    """
    import torch

    from nmrforge.ml.model import ShiftGNN, load_checkpoint

    model = ShiftGNN(width=16, depth=1)
    state = model.state_dict()
    # pretend it was trained when an atom was one feature narrower
    state["embed.0.weight"] = state["embed.0.weight"][:, :-1].clone()
    path = tmp_path / "stale.pt"
    torch.save({"state_dict": state, "width": 16, "depth": 1}, path)

    with pytest.raises(ValueError, match="atom_feature_dim"):
        load_checkpoint(path)
