"""DFT, the graph network, and DFT-plus-correction, on the same molecules.

All three are scored on DELTA50, on the same resonances, with DELTA50
held out of every model's training. Shifts are collapsed onto the
molecular graph's equivalence classes first, so nothing is credited for
counting a methyl's three protons as three separate successes.

The delta model needs a baseline for every atom, not one per resonance,
so it works from the per-atom shieldings the evaluation records. Those
are indexed against the molecule the DFT ran on; the alignment is
checked against the stored element list rather than assumed, because
the two halves of this project have numbered atoms differently twice
already.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from rdkit import RDLogger

from nmrforge.core.conformers import fast_exchange_groups
from nmrforge.core.molecule import from_smiles
from nmrforge.ml.features import featurize
from nmrforge.ml.model import load_checkpoint
from nmrforge.ml.pretrained import load_pretrained

RDLogger.DisableLog("rdApp.*")
NUCLEUS_OF = {"C": "13C", "H": "1H"}


def _collapse(mol, values: dict[int, float], element: str) -> list[float]:
    """One value per resonance, averaged over equivalent atoms, sorted."""
    representative: dict[int, int] = {}
    for group in fast_exchange_groups(mol):
        for atom in group:
            representative[atom] = group[0]
    classes: dict[int, list[float]] = {}
    for i, v in values.items():
        if mol.GetAtomWithIdx(i).GetSymbol() == element:
            classes.setdefault(representative.get(i, i), []).append(v)
    return sorted(float(np.mean(v)) for v in classes.values())


def _predict_per_atom(model, rdmol, baseline=None):
    graph = featurize(rdmol)
    if graph is None:
        return None
    tensors = [torch.from_numpy(graph.x), torch.from_numpy(graph.edge_index),
               torch.from_numpy(graph.edge_attr), torch.from_numpy(graph.element)]
    with torch.no_grad():
        out = model(*tensors).numpy()
    if baseline is not None:
        out = out + baseline
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dft", type=Path, default=Path("data/delta50_evaluation.json"))
    ap.add_argument("--delta", type=Path, default=Path("src/nmrforge/data/models/delta_gnn.pt"))
    ap.add_argument("--factors", type=Path,
                    default=Path("src/nmrforge/data/fitted_scaling.json"))
    ap.add_argument("--out", type=Path, default=Path("data/delta50_three_way.json"))
    args = ap.parse_args(argv)

    dft = json.loads(args.dft.read_text())
    factors = json.loads(args.factors.read_text())["factors"]
    delta_model = load_checkpoint(args.delta)

    summary, misaligned = {}, []
    for nucleus, element in (("13C", "C"), ("1H", "H")):
        block = dft["results"].get(nucleus)
        if not block or not block.get("per_molecule"):
            continue
        if not block["per_molecule"][0].get("shieldings"):
            print(f"{args.dft} has no per-atom shieldings; re-run "
                  f"examples/evaluate_scaling.py", file=sys.stderr)
            return 1
        plain = load_pretrained(nucleus)
        f = factors[nucleus]
        errs = {"dft": [], "gnn": [], "delta": []}
        n_mol = 0

        for row in block["per_molecule"]:
            measured = np.array(row["measured"])
            mol = from_smiles(row["smiles"])
            rd = mol.rdkit_mol
            # the shieldings are numbered against the molecule the DFT ran
            # on; if that is not this molecule, everything below is noise
            if list(mol.symbols) != row.get("symbols", list(mol.symbols)):
                misaligned.append(row["name"])
                continue

            shieldings = {int(k): v for k, v in row["shieldings"].items()}
            baseline = np.full(rd.GetNumAtoms(), np.nan, dtype=np.float32)
            for i, sigma in shieldings.items():
                if i < len(baseline) and mol.symbols[i] == element:
                    baseline[i] = (sigma - f["intercept"]) / f["slope"]

            corrected = _predict_per_atom(delta_model, rd,
                                          np.nan_to_num(baseline, nan=0.0))
            bare = _predict_per_atom(plain, rd)
            if corrected is None or bare is None:
                continue

            keep = {i: float(baseline[i]) for i in range(len(baseline))
                    if np.isfinite(baseline[i])}
            if not keep:
                continue
            got = {
                "dft": _collapse(rd, keep, element),
                "gnn": _collapse(rd, {i: float(bare[i]) for i in keep}, element),
                "delta": _collapse(rd, {i: float(corrected[i]) for i in keep}, element),
            }
            if any(len(v) != len(measured) for v in got.values()):
                continue
            n_mol += 1
            for k, v in got.items():
                errs[k].extend(np.abs(np.array(v) - measured))

        if not errs["dft"]:
            continue
        summary[nucleus] = {"n_molecules": n_mol, "n_shifts": len(errs["dft"])}
        print(f"=== {nucleus} on DELTA50  ({n_mol} molecules, "
              f"{len(errs['dft'])} resonances) ===")
        for key, label in (("dft", "DFT + fitted scaling"),
                           ("gnn", "graph network"),
                           ("delta", "DFT + learned correction")):
            e = np.array(errs[key])
            summary[nucleus][key] = {"mae_ppm": float(e.mean()),
                                     "rmsd_ppm": float(np.sqrt((e**2).mean())),
                                     "max_ppm": float(e.max()),
                                     # every per-resonance error, for distributions
                                     "errors_ppm": [float(x) for x in e]}
            print(f"  {label:26s} MAE {e.mean():6.3f}   "
                  f"RMSD {np.sqrt((e**2).mean()):6.3f} ppm")
        print()

    if misaligned:
        print(f"skipped {len(misaligned)} molecules whose stored shieldings "
              f"did not line up: {', '.join(misaligned[:5])}")
    args.out.write_text(json.dumps(summary, indent=1))
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
