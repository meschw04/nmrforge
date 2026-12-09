"""Per-atom error of each forward map on held-out nmrshiftdb2 molecules.

Table 1 of the paper scores the forward maps on DELTA50, a small benchmark
measured carefully for the purpose. This scores them on the molecules each
model never saw in training, rebuilt with the same splits the training
scripts use, and atom by atom: every assigned atom is compared with the
prediction for that atom, not with the nearest value of a sorted list.

Two held-out sets:

  graph network       the test split of examples/train_gnn.py
                      (--hold-out-delta50 --ignore-stereo), all molecules
  DFT test split      the test split of examples/train_delta.py
                      (--hold-out-delta50), molecules with DFT shieldings;
                      the graph network, scaled DFT and DFT with the learned
                      correction are all scored here, on the same atoms;
                      some of these molecules were in the graph network's
                      training set, so it is also scored on the ones held
                      out from both models

Exchangeable protons (on O, N, S) are left out, as everywhere in the twin
analyses. Needs the shift table, data/delta_learning_set.json and the
shipped weights; about a minute on a GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from rdkit import RDLogger

from nmrforge.ml.dataset import exclude_structures, load_jsonl, parse_smiles, split_by_molecule
from nmrforge.ml.delta import join_to_graphs, load_pairs
from nmrforge.ml.features import ATOM_TYPES, featurize
from nmrforge.ml.model import load_checkpoint
from nmrforge.ml.pretrained import model_path
from nmrforge.validate import delta50 as d50

RDLogger.DisableLog("rdApp.*")
NUCLEUS = {"C": "13C", "H": "1H"}


def exchangeable(mol, i) -> bool:
    a = mol.GetAtomWithIdx(i)
    return a.GetSymbol() == "H" and any(n.GetSymbol() in ("O", "N", "S") for n in a.GetNeighbors())


def summarise(errors: dict[str, list[float]]) -> dict:
    return {NUCLEUS[el]: {"mae_ppm": round(float(np.mean(v)), 4), "atoms": len(v)}
            for el, v in errors.items() if v}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, default=Path("data/heldout_errors.json"))
    args = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).parent))
    from twin_ladder import predict_shifts

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    benchmark = [m.smiles for m in d50.load_molecules().values()]
    report = {}

    # ---- the graph network on its own test split
    records, _ = exclude_structures(load_jsonl(Path("data/ml/nmrshiftdb_shifts.jsonl")), benchmark)
    test = split_by_molecule(records, ignore_stereo=True).test
    mols = [parse_smiles(r.smiles) for r in test]
    keep = [k for k, m in enumerate(mols) if m is not None]
    pred = predict_shifts([mols[k] for k in keep], device)
    errors = {"C": [], "H": []}
    for k, p in zip(keep, pred, strict=True):
        r, m = test[k], mols[k]
        for nuc, el in (("13C", "C"), ("1H", "H")):
            for i, v in (r.shifts.get(nuc) or {}).items():
                i = int(i)
                if i in p and not exchangeable(m, i):
                    errors[el].append(abs(p[i] - v))
    report["graph network, its test split"] = {"molecules": len(keep), **summarise(errors)}
    gnn_test_ids = {r.entry_id for r in test}

    # ---- every map on the learned correction's test split
    pairs, _level = load_pairs(Path("data/delta_learning_set.json"))
    joined, _ = join_to_graphs(pairs, {r.entry_id: r for r in load_jsonl(Path("data/ml/nmrshiftdb_shifts.jsonl"))})
    joined, _ = exclude_structures(joined, benchmark)
    dtest = split_by_molecule(joined, ignore_stereo=True).test
    path = model_path("delta")
    meta = torch.load(path, map_location="cpu", weights_only=False)
    model = load_checkpoint(path, map_location=str(device)).float().to(device).eval()
    factors = meta["factors"]
    mols = [parse_smiles(r.smiles) for r in dtest]
    gnn = predict_shifts(mols, device)
    names = ("graph network", "DFT + scaling", "DFT + learned correction")
    errs = {name: {"C": [], "H": []} for name in names}
    # the same, on molecules held out from the graph network as well
    both = {name: {"C": [], "H": []} for name in names}
    for r, m, p in zip(dtest, mols, gnn, strict=True):
        unseen = r.entry_id in gnn_test_ids
        g = featurize(m)
        with torch.no_grad():
            residual = model(torch.from_numpy(g.x).to(device), torch.from_numpy(g.edge_index).to(device),
                             torch.from_numpy(g.edge_attr).to(device),
                             torch.from_numpy(g.element).to(device)).cpu().numpy()
        for i, measured in r.shifts.items():
            el = m.GetAtomWithIdx(i).GetSymbol()
            sigma = r.shieldings.get(i)
            if el not in NUCLEUS or sigma is None or i not in p or exchangeable(m, i):
                continue
            f = factors[NUCLEUS[el]]
            scaled = (sigma - f["intercept"]) / f["slope"]
            assert ATOM_TYPES[g.element[i]] == el
            for target in ((errs, both) if unseen else (errs,)):
                target["graph network"][el].append(abs(p[i] - measured))
                target["DFT + scaling"][el].append(abs(scaled - measured))
                target["DFT + learned correction"][el].append(abs(scaled + residual[i] - measured))
    report["DFT test split"] = {"molecules": len(dtest),
                                **{name: summarise(e) for name, e in errs.items()}}
    report["DFT test split, also held out from the graph network"] = {
        "molecules": sum(r.entry_id in gnn_test_ids for r in dtest),
        **{name: summarise(e) for name, e in both.items()}}

    print(json.dumps(report, indent=1))
    args.out.write_text(json.dumps(report, indent=1))
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
