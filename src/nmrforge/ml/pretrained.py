"""The trained shift predictors that ship with the package.

One model per nucleus, because carbon and proton do not reach their best
at the same point in training and a single shared model is worse at both
than two models are at one each.

Licensing is worth stating here rather than only in a file nobody opens.
These weights were fitted to nmrshiftdb2, whose data license (an extension
of the ODbL) is share-alike, and are distributed under CC BY-SA 4.0: if you redistribute them, or a model
derived from them, it has to carry the same terms and credit
nmrshiftdb2. The package's own code is MIT and unaffected -- the two
travel together but are separate works. Nothing under a NonCommercial
licence went into them; 2DNMRGym and NP-MRD are deliberately absent, so
the weights carry no NonCommercial obligation.
"""

from __future__ import annotations

from pathlib import Path

__all__ = ["available", "model_path", "load_pretrained", "WEIGHTS_LICENSE"]

WEIGHTS_LICENSE = "CC BY-SA 4.0, from nmrshiftdb2"

#: nucleus -> shipped file
_MODELS = {"13C": "shift_gnn_13c.pt", "1H": "shift_gnn_1h.pt",
           "delta": "delta_gnn.pt"}


def _root() -> Path:
    return Path(__file__).resolve().parent.parent / "data" / "models"


def available() -> list[str]:
    """Models that ship: the two per-nucleus predictors, and
    "delta", the correction applied on top of a DFT shielding."""
    return [n for n, f in _MODELS.items() if (_root() / f).is_file()]


def model_path(nucleus: str) -> Path:
    try:
        name = _MODELS[nucleus]
    except KeyError:
        raise KeyError(
            f"no shipped model for {nucleus!r}; have {sorted(_MODELS)}") from None
    p = _root() / name
    if not p.is_file():
        raise FileNotFoundError(
            f"{p} is missing. The weights ship inside the package; a source "
            f"checkout without them can rebuild one with examples/train_gnn.py.")
    return p


def load_pretrained(nucleus: str, *, device: str = "cpu"):
    """Load the shipped model for a nucleus, ready to predict.

    The weights are stored at half precision, which costs 0.004 ppm on
    carbon and halves what has to be distributed; they are widened back
    to single precision on load so inference is unaffected.
    """

    from .model import load_checkpoint

    model = load_checkpoint(model_path(nucleus), map_location=device)
    model = model.float().to(device)
    model.eval()
    return model


def describe(nucleus: str) -> dict:
    """What a shipped model is and how well it did, straight from the file."""
    import torch

    ck = torch.load(model_path(nucleus), map_location="cpu", weights_only=False)
    return {"nucleus": ck.get("nucleus", nucleus),
            "metrics": ck.get("metrics", {}),
            "training_data": ck.get("training_data", ""),
            "license": WEIGHTS_LICENSE,
            "width": ck.get("width"), "depth": ck.get("depth")}
