"""Shifts from the trained graph network, couplings from the increments.

The network predicts a chemical shift per atom and nothing else, so on
its own it cannot produce a spectrum: a multiplet needs couplings. This
engine takes the shifts from the network and the couplings from the
empirical engine, which derives them from geometry and substitution and
is the part of that engine which was always its stronger half.

On DELTA50, with the benchmark held out of training, the shifts are
better than PBE0/pcSseg-2 with fitted scaling factors on carbon -- 1.344
against 2.226 ppm -- and worse on proton, 0.134 against 0.081. The cost
is a forward pass rather than a self-consistent field, so this is the
rung to reach for when there are thousands of molecules, or when a
structure is being screened rather than confirmed.

Where it fails is documented with the weights: small strained rings are
its weak point, cyclopropane most of all.
"""

from __future__ import annotations

import numpy as np

from ..core.molecule import Molecule
from .base import Engine, EngineError, NMRParameters

__all__ = ["GraphNetEngine"]


class GraphNetEngine(Engine):
    """Per-atom shifts from the shipped networks."""

    name = "graphnet"
    #: (1H ppm, 13C ppm, J Hz) -- shifts measured on DELTA50, couplings
    #: inherited from the empirical engine
    typical_error = (0.13, 1.34, 1.5)

    def __init__(self, *, device: str = "cpu", couplings: bool = True):
        self.device = device
        self.couplings = couplings
        self._models: dict[str, object] = {}

    def available(self) -> bool:
        try:
            import torch  # noqa: F401

            from ..ml.pretrained import available as have
        except ImportError:
            return False
        return bool(have())

    def _model(self, nucleus: str):
        if nucleus not in self._models:
            from ..ml.pretrained import load_pretrained

            self._models[nucleus] = load_pretrained(nucleus, device=self.device)
        return self._models[nucleus]

    def compute(self, molecule: Molecule, **_) -> NMRParameters:
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - torch is optional
            raise EngineError(
                "the graph network needs PyTorch; pip install nmrforge[ml]") from exc

        from ..ml.features import ATOM_TYPES, featurize

        rd = molecule.rdkit_mol
        if rd is None:
            raise EngineError(
                "the graph network needs a bond graph; load the molecule from "
                "SMILES/SDF/PDB, or let XYZ bond perception succeed")
        graph = featurize(rd)
        if graph is None:
            raise EngineError(f"could not featurise {molecule.name!r}")

        shifts: dict[int, float] = {}
        tensors = (torch.from_numpy(graph.x), torch.from_numpy(graph.edge_index),
                   torch.from_numpy(graph.edge_attr),
                   torch.from_numpy(graph.element))
        for nucleus, element in (("13C", "C"), ("1H", "H")):
            k = ATOM_TYPES.index(element)
            if not (graph.element == k).any():
                continue
            with torch.no_grad():
                pred = self._model(nucleus)(*tensors).cpu().numpy()
            for i in range(graph.n_atoms):
                if graph.element[i] == k:
                    shifts[i] = float(pred[i])

        # The network covers 1H and 13C only. Every other NMR-active nucleus
        # (15N, 19F, 31P, ...) takes its shift from the increments; leaving it
        # out removed that channel, and every 15N experiment then returned
        # "no signal" on molecules that plainly have nitrogen.
        from .empirical import EmpiricalEngine

        fallback = EmpiricalEngine().compute(molecule)
        filled = sorted({molecule.symbols[i] for i in fallback.shifts if i not in shifts})
        for i, v in fallback.shifts.items():
            shifts.setdefault(i, v)

        n = molecule.n_atoms
        # the network has nothing to say about couplings; take them from the
        # increments, which is where they came from before any of this existed
        j = fallback.j_matrix if self.couplings else np.zeros((n, n))

        params = NMRParameters(molecule=molecule, shifts=shifts, j_matrix=j)
        params.level = "graphnet/nmrshiftdb2"
        params.metadata["shift_source"] = "graph network (CC BY-SA weights)" + (
            f"; {', '.join(filled)} from empirical increments" if filled else "")
        params.metadata["coupling_source"] = (
            "empirical increments" if self.couplings else "none")
        return params
