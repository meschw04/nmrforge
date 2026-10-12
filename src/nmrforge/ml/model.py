"""A message-passing network for per-atom chemical shifts.

Edge-conditioned message passing with a gated residual update, and a
separate output head per element.  Three design choices are worth
stating because they are where this kind of model usually goes wrong.

**A head per element, not one head.**  Carbon spans about 220 ppm and
proton about 12.  A single regression head has to learn that scale
difference before it can learn any chemistry, and the loss is dominated
by carbon throughout.  Separate heads, each predicting a standardised
residual against that element's own mean and spread, removes the problem
rather than weighting around it.

**Masked loss.**  A spectrum assigns a minority of a molecule's atoms.
Unassigned atoms still participate in message passing -- they are part
of the molecule -- but contribute nothing to the loss.

**Huber, not squared error.**  nmrshiftdb2 is a community database with
real mis-assignments in it. Squared error lets a handful of wrong
entries dominate the gradient; Huber bounds their influence without
discarding data on suspicion.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .features import ATOM_FEATURE_DIM, ATOM_TYPES, BOND_FEATURE_DIM

__all__ = ["ShiftGNN", "masked_huber", "load_checkpoint"]


class EdgeConditionedLayer(nn.Module):
    """One round of message passing, conditioned on bond features."""

    def __init__(self, width: int, edge_dim: int):
        super().__init__()
        self.message = nn.Sequential(
            nn.Linear(width * 2 + edge_dim, width), nn.SiLU(),
            nn.Linear(width, width),
        )
        # a gate lets the network ignore a neighbour rather than being
        # forced to average it in, which matters for atoms whose shift is
        # set by one substituent and barely touched by the rest
        self.gate = nn.Sequential(nn.Linear(width, width), nn.Sigmoid())
        self.update = nn.Sequential(
            nn.Linear(width * 2, width), nn.SiLU(), nn.Linear(width, width),
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, h, edge_index, edge_attr):
        src, dst = edge_index[0], edge_index[1]
        msg = self.message(torch.cat([h[src], h[dst], edge_attr], dim=-1))
        msg = msg * self.gate(msg)
        agg = torch.zeros_like(h).index_add_(0, dst, msg)
        return self.norm(h + self.update(torch.cat([h, agg], dim=-1)))


class ShiftGNN(nn.Module):
    """Predict a chemical shift for every atom."""

    def __init__(self, width: int = 256, depth: int = 5, dropout: float = 0.1):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(ATOM_FEATURE_DIM, width), nn.SiLU(), nn.Linear(width, width),
        )
        self.layers = nn.ModuleList(
            EdgeConditionedLayer(width, BOND_FEATURE_DIM) for _ in range(depth)
        )
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Linear(width, width // 2), nn.SiLU(),
                          nn.Linear(width // 2, 1))
            for _ in ATOM_TYPES
        )
        # per-element standardisation, filled from the training set
        self.register_buffer("centre", torch.zeros(len(ATOM_TYPES)))
        self.register_buffer("scale", torch.ones(len(ATOM_TYPES)))

    def set_standardisation(self, centre: dict[int, float], scale: dict[int, float]):
        for k, v in centre.items():
            self.centre[k] = float(v)
        for k, v in scale.items():
            self.scale[k] = max(float(v), 1e-3)

    def forward(self, x, edge_index, edge_attr, element):
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)
        h = self.dropout(h)
        out = torch.zeros(h.shape[0], device=h.device, dtype=h.dtype)
        for k, head in enumerate(self.heads):
            mask = element == k
            if mask.any():
                z = head(h[mask]).squeeze(-1)
                out[mask] = z * self.scale[k] + self.centre[k]
        return out


def masked_huber(pred, target, delta: float = 2.0):
    """Huber loss over the atoms that carry a measurement."""
    mask = torch.isfinite(target)
    if not mask.any():
        return pred.sum() * 0.0
    return nn.functional.huber_loss(pred[mask], target[mask], delta=delta)


def load_checkpoint(path, *, map_location="cpu") -> ShiftGNN:
    """Rebuild a trained model, checking it was trained on these features.

    The featuriser and the weights have to agree on how wide an atom is.
    When they do not, torch reports a list of size mismatches naming
    tensors the caller has never heard of; what actually happened is that
    the features changed since the checkpoint was written, and the fix is
    to retrain rather than to go reading shapes.
    """
    import torch

    from .features import ATOM_FEATURE_DIM, BOND_FEATURE_DIM

    deterministic()
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    state = ckpt["state_dict"]
    # read the widths off the weights rather than off a recorded field, so
    # the check also works for checkpoints written before it existed
    trained = {
        "atom_feature_dim": (int(state["embed.0.weight"].shape[1])
                             if "embed.0.weight" in state else None),
        "bond_feature_dim": (int(state["layers.0.message.0.weight"].shape[1])
                             - 2 * int(ckpt.get("width", 256))
                             if "layers.0.message.0.weight" in state else None),
    }
    for name, current in (("atom_feature_dim", ATOM_FEATURE_DIM),
                          ("bond_feature_dim", BOND_FEATURE_DIM)):
        stored = trained[name] if trained[name] is not None else ckpt.get(name)
        if stored is not None and stored != current:
            raise ValueError(
                f"{path} was trained with {name}={stored}, but the featuriser "
                f"now produces {current}. The features changed after this "
                f"checkpoint was written; retrain it.")
    model = ShiftGNN(width=ckpt.get("width", 256), depth=ckpt.get("depth", 5))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def deterministic() -> None:
    """Make GPU inference bit-reproducible.

    Message aggregation uses index_add_, whose CUDA kernel sums in no fixed
    order: two identical runs differed by up to 3e-5 ppm, which flipped twin
    pairs sitting on a tolerance boundary (4 of 497 in one sweep, one
    stereo pair in another). Called on every model load, so every caller --
    the graph engine, the delta engine, the example scripts -- inherits it.
    The cuBLAS variable only takes effect before the first cuBLAS call.
    """
    import os

    import torch

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
