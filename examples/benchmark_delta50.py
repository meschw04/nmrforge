"""Score DFT and the network against each other on DELTA50.

Two things make this comparison mean something, and both had to be
arranged rather than assumed.

The first is that DELTA50 must be unseen. 39 of its 50 molecules also
appear in nmrshiftdb2, so a network trained on the whole of nmrshiftdb2
would be reciting most of the benchmark rather than predicting it; the
checkpoint read here is the one trained with ``--hold-out-delta50``.

The second is that both methods must be scored on the same molecules and
the same resonances. The workbook lists one shift per resonance, so both
predictions are collapsed onto the molecular graph's equivalence classes
before anything is compared, and the network is only scored on molecules
the DFT run also managed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger

from nmrforge.core.conformers import fast_exchange_groups
from nmrforge.ml.dataset import parse_smiles
from nmrforge.ml.features import ATOM_TYPES, featurize
from nmrforge.ml.model import load_checkpoint

RDLogger.DisableLog("rdApp.*")


def predict(model, smiles: str, element: str, device) -> list[float] | None:
    """One predicted shift per resonance, in sorted order."""
    written = Chem.MolToSmiles(Chem.AddHs(Chem.MolFromSmiles(smiles)))
    mol = parse_smiles(written)
    graph = featurize(mol)
    if graph is None:
        return None

    with torch.no_grad():
        pred = model(
            torch.from_numpy(graph.x).to(device),
            torch.from_numpy(graph.edge_index).to(device),
            torch.from_numpy(graph.edge_attr).to(device),
            torch.from_numpy(graph.element).to(device),
        ).cpu().numpy()

    # collapse onto equivalence classes, exactly as the DFT side does
    representative: dict[int, int] = {}
    for group in fast_exchange_groups(mol):
        for atom in group:
            representative[atom] = group[0]
    k = ATOM_TYPES.index(element)
    classes: dict[int, list[float]] = {}
    for i in range(mol.GetNumAtoms()):
        if graph.element[i] == k:
            classes.setdefault(representative.get(i, i), []).append(float(pred[i]))
    return sorted(float(np.mean(v)) for v in classes.values())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dft", type=Path, default=Path("data/delta50_evaluation.json"))
    ap.add_argument("--checkpoint", type=Path,
                    default=Path("data/ml/shift_gnn_heldout.pt"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=Path("data/delta50_benchmark.json"))
    args = ap.parse_args(argv)

    dft = json.loads(args.dft.read_text())
    device = torch.device(args.device)
    model = load_checkpoint(args.checkpoint, map_location=device).to(device)

    summary = {}
    for nucleus, element in (("13C", "C"), ("1H", "H")):
        block = dft["results"].get(nucleus)
        if not block or not block.get("per_molecule"):
            continue
        dft_err, gnn_err, skipped = [], [], []
        for row in block["per_molecule"]:
            measured = row["measured"]
            ours = predict(model, row["smiles"], element, device)
            if ours is None or len(ours) != len(measured):
                skipped.append(row["name"])
                continue
            dft_err.extend(np.abs(np.array(row["computed"]) - np.array(measured)))
            gnn_err.extend(np.abs(np.array(ours) - np.array(measured)))

        if not gnn_err:
            continue
        d, g = np.array(dft_err), np.array(gnn_err)
        n_mol = len(block["per_molecule"]) - len(skipped)
        summary[nucleus] = {
            "n_molecules": n_mol, "n_shifts": len(g),
            "dft_mae_ppm": float(d.mean()), "dft_rmsd_ppm": float(np.sqrt((d**2).mean())),
            "gnn_mae_ppm": float(g.mean()), "gnn_rmsd_ppm": float(np.sqrt((g**2).mean())),
            "skipped": skipped,
        }
        print(f"=== {nucleus} on DELTA50 "
              f"({n_mol} molecules, {len(g)} resonances) ===")
        print(f"  DFT + fitted scaling   MAE {d.mean():6.3f}   "
              f"RMSD {np.sqrt((d**2).mean()):6.3f} ppm")
        print(f"  GNN (DELTA50 held out) MAE {g.mean():6.3f}   "
              f"RMSD {np.sqrt((g**2).mean()):6.3f} ppm")
        if skipped:
            print(f"  {len(skipped)} molecules not lined up: "
                  + ", ".join(skipped[:5]) + (" ..." if len(skipped) > 5 else ""))
        print()

    args.out.write_text(json.dumps(summary, indent=1))
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
