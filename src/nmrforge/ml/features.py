"""Turning a molecule into the tensors a graph network consumes.

Deliberately plain: element, a few valence descriptors, bond types, and
the graph itself.  No learned embeddings of precomputed fingerprints, no
quantum-chemical features.  That is the point of the baseline -- it
establishes what the *structure alone* is worth before anything more
expensive is added, so that a later delta-learning model can be judged
on what it adds rather than on what it inherits.

Shifts are predicted per atom and masked: a molecule contributes a
training signal only at the atoms its spectrum actually assigns, which
is usually a minority of them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["ATOM_TYPES", "atom_features", "bond_features", "MolGraph", "featurize"]

#: Elements the model knows.  Anything else becomes the "other" slot
#: rather than silently taking a wrong embedding.
ATOM_TYPES = ("C", "H", "N", "O", "F", "P", "S", "Cl", "Br", "I", "Si", "B")

_HYBRID = ("SP", "SP2", "SP3", "SP3D", "SP3D2")
_BOND = ("SINGLE", "DOUBLE", "TRIPLE", "AROMATIC")
#: Ring sizes worth naming explicitly.  A network can in principle infer
#: ring size from messages returning to their origin, but in practice it
#: does not: without these, cyclopropane, cyclopentane and cyclohexane all
#: look like "a CH2 between two CH2" and the model predicted 27 ppm for all
#: three, against measured -3.15, 25.84 and 26.93.  Ring strain is a real
#: effect on the shift and it is cheap to hand over.
_RING_SIZES = (3, 4, 5, 6, 7)

ATOM_FEATURE_DIM = (len(ATOM_TYPES) + 1 + 6 + 5 + len(_HYBRID) + 4
                    + len(_RING_SIZES) + 1)
BOND_FEATURE_DIM = len(_BOND) + 2 + len(_RING_SIZES)


def _onehot(value, options) -> list[float]:
    v = [0.0] * (len(options) + 1)
    try:
        v[options.index(value)] = 1.0
    except ValueError:
        v[-1] = 1.0
    return v


def atom_features(atom) -> list[float]:
    f: list[float] = _onehot(atom.GetSymbol(), ATOM_TYPES)
    f += [float(atom.GetDegree() == d) for d in range(6)]
    f += [float(atom.GetTotalNumHs() == n) for n in range(5)]
    f += _onehot(str(atom.GetHybridization()), _HYBRID)[:-1]
    f += [
        float(atom.GetIsAromatic()),
        float(atom.IsInRing()),
        float(atom.GetFormalCharge()),
        float(atom.GetTotalValence()),
    ]
    f += [float(atom.IsInRingSize(n)) for n in _RING_SIZES]
    # a ring bigger than the largest named size is still not "no ring"
    f += [float(atom.IsInRing() and not any(
        atom.IsInRingSize(n) for n in _RING_SIZES))]
    return f


def bond_features(bond) -> list[float]:
    f = _onehot(str(bond.GetBondType()), _BOND)[:-1]
    f += [float(bond.GetIsConjugated()), float(bond.IsInRing())]
    f += [float(bond.IsInRingSize(n)) for n in _RING_SIZES]
    return f


@dataclass
class MolGraph:
    """One molecule as flat arrays, ready to batch."""

    x: np.ndarray            # (n_atoms, ATOM_FEATURE_DIM)
    edge_index: np.ndarray   # (2, n_edges) both directions
    edge_attr: np.ndarray    # (n_edges, BOND_FEATURE_DIM)
    target: np.ndarray       # (n_atoms,) shift, NaN where unassigned
    element: np.ndarray      # (n_atoms,) index into ATOM_TYPES, -1 if other
    n_atoms: int = 0

    @property
    def n_labelled(self) -> int:
        return int(np.isfinite(self.target).sum())


def featurize(mol, shifts: dict[int, float] | None = None) -> MolGraph | None:
    """Build a graph from an RDKit molecule and optional per-atom shifts."""
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    x = np.array([atom_features(a) for a in mol.GetAtoms()], dtype=np.float32)
    src, dst, attr = [], [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bf = bond_features(bond)
        src += [i, j]
        dst += [j, i]
        attr += [bf, bf]
    if not src:  # a lone atom has no message passing to do
        return None
    target = np.full(mol.GetNumAtoms(), np.nan, dtype=np.float32)
    for idx, value in (shifts or {}).items():
        if 0 <= idx < len(target):
            target[idx] = value
    element = np.array(
        [ATOM_TYPES.index(a.GetSymbol()) if a.GetSymbol() in ATOM_TYPES else -1
         for a in mol.GetAtoms()], dtype=np.int64)
    return MolGraph(
        x=x,
        edge_index=np.array([src, dst], dtype=np.int64),
        edge_attr=np.array(attr, dtype=np.float32),
        target=target, element=element, n_atoms=mol.GetNumAtoms(),
    )
