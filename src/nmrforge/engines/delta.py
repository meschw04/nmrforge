"""DFT, corrected by a network trained on what DFT gets wrong.

A scaled shielding already carries what a graph cannot easily learn --
ring strain, heavy-atom neighbours, anything whose effect on the shift is
electronic rather than topological. What it gets wrong is systematic: one
functional, one basis, an approximate solvent model, and a single
optimised geometry standing in for a conformer ensemble. Those are smooth
functions of structure, and a network learns them from far less data than
predicting a shift outright would need -- 1,775 molecules here against
the 34,000 behind the plain network.

On DELTA50, held out of training, this is the most accurate rung in the
package on both nuclei:

                            13C MAE   13C RMSD    1H MAE   1H RMSD
    DFT + fitted scaling      2.226      2.884     0.081     0.110
    graph network             1.344      1.721     0.134     0.205
    this                      1.158      1.977     0.064     0.083

Its carbon RMSD is worse than the plain network's, so it is the more
accurate of the two on a typical atom and the less reliable on a hard
one. And it costs a full DFT calculation, because that is its input --
this is the rung for when the answer matters more than the hour.

The correction is tied to the protocol it was trained on. Applying it to
shieldings from a different functional or basis would be correcting
errors the calculation did not make, so the engine checks and refuses.
"""

from __future__ import annotations

import numpy as np

from ..core.molecule import Molecule
from .base import Engine, EngineError, NMRParameters

__all__ = ["DeltaEngine"]

NUCLEUS_OF = {"C": "13C", "H": "1H"}


class DeltaEngine(Engine):
    """Wraps another engine and corrects its shifts."""

    name = "delta"
    #: (1H ppm, 13C ppm, J Hz) on DELTA50; couplings are the inner engine's
    typical_error = (0.064, 1.158, 1.5)

    def __init__(self, base_engine, *, device: str = "cpu",
                 require_matching_level: bool = True,
                 couplings_from_increments: bool = True):
        self.base = base_engine
        self.couplings_from_increments = couplings_from_increments
        self.device = device
        self.require_matching_level = require_matching_level
        self._model = None
        self._meta: dict = {}

    def available(self) -> bool:
        try:
            import torch  # noqa: F401
        except ImportError:
            return False
        from ..ml.pretrained import model_path

        try:
            model_path("delta")
        except (KeyError, FileNotFoundError):
            return False
        return getattr(self.base, "available", lambda: True)()

    def _load(self):
        if self._model is None:
            import torch

            from ..ml.model import load_checkpoint
            from ..ml.pretrained import model_path

            path = model_path("delta")
            self._meta = torch.load(path, map_location="cpu", weights_only=False)
            self._model = load_checkpoint(path, map_location=self.device)
            self._model.float().to(self.device).eval()
        return self._model

    def compute(self, molecule: Molecule, **kw) -> NMRParameters:
        import torch

        from ..ml.features import ATOM_TYPES, featurize

        model = self._load()
        params = self.base.compute(molecule, **kw)

        trained_on = self._meta.get("dft_level", "")
        if (self.require_matching_level and trained_on
                and params.level and params.level != trained_on):
            raise EngineError(
                f"the correction was trained on {trained_on!r} but these "
                f"shieldings came from {params.level!r}. It would be "
                f"correcting errors this calculation did not make; pass "
                f"require_matching_level=False to override.")

        rd = molecule.rdkit_mol
        if rd is None:
            raise EngineError("the correction needs a bond graph")
        graph = featurize(rd)
        if graph is None:
            raise EngineError(f"could not featurise {molecule.name!r}")

        factors = self._meta.get("factors", {})
        baseline: dict[int, float] = {}
        for i, sigma in (params.shieldings or {}).items():
            if i >= graph.n_atoms:
                continue
            f = factors.get(NUCLEUS_OF.get(molecule.symbols[i], ""))
            if f:
                baseline[i] = (sigma - f["intercept"]) / f["slope"]
        if not baseline:
            raise EngineError(
                "no shieldings to correct; the base engine produced none for "
                "the nuclei this correction covers (1H and 13C)")

        with torch.no_grad():
            residual = model(torch.from_numpy(graph.x),
                             torch.from_numpy(graph.edge_index),
                             torch.from_numpy(graph.edge_attr),
                             torch.from_numpy(graph.element)).cpu().numpy()

        known = {ATOM_TYPES.index(e) for e in ("C", "H")}
        shifts = dict(params.shifts or {})
        corrected = 0
        for i, base in baseline.items():
            if int(graph.element[i]) in known:
                shifts[i] = float(base + residual[i])
                corrected += 1

        # The base runs shieldings only -- asking it for couplings would
        # move its basis to the J-suited analogue and the correction would
        # no longer match the protocol it was trained on. So the couplings
        # come from the increments, and without them there is no multiplet
        # and no 2D transfer at all.
        j = params.j_matrix
        if (j is None or not np.any(j)) and self.couplings_from_increments:
            from .empirical import EmpiricalEngine

            j = EmpiricalEngine().compute(molecule).j_matrix
        if j is None:
            j = np.zeros((molecule.n_atoms, molecule.n_atoms))

        out = NMRParameters(
            molecule=molecule, shieldings=params.shieldings, shifts=shifts,
            j_matrix=j)
        out.level = f"{params.level}+delta"
        out.metadata.update(params.metadata)
        out.metadata.update({
            "delta_corrected_atoms": corrected,
            "delta_trained_on": trained_on,
            "shift_source": "DFT shielding plus learned correction",
            "coupling_source": ("empirical increments"
                                if self.couplings_from_increments else "base engine"),
        })
        return out
