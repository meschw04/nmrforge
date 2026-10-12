"""Where on the experiment ladder does each twin break?

Takes the pairs a 1D 13C spectrum cannot separate and asks which
experiment does separate them, at the accuracy this package actually
achieves rather than at what a spectrometer could resolve.

The question is deliberately the practical one: not which molecules are
genuinely isospectral, but which ones today's forward map cannot tell
apart -- and what it would take to tell them apart anyway.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from statistics import median

import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from nmrforge.ml.features import ATOM_TYPES, featurize
from nmrforge.ml.pretrained import load_pretrained
from nmrforge.twins import Spectrum, find_twins
from nmrforge.twins.dimensions import LADDER, TOLERANCE, first_separating

RDLogger.DisableLog("rdApp.*")


def predict_shifts(mols, device, batch=256):
    """Per-atom 13C and 1H shifts for a list of RDKit molecules.

    Deterministic on GPU: see nmrforge.ml.model.deterministic.
    """
    models = {n: load_pretrained(n, device=str(device)) for n in ("13C", "1H")}
    out: list[dict[int, float]] = [dict() for _ in mols]
    graphs = [featurize(m) for m in mols]
    for nucleus, element in (("13C", "C"), ("1H", "H")):
        k = ATOM_TYPES.index(element)
        for start in range(0, len(mols), batch):
            chunk = [(i, g) for i, g in enumerate(graphs[start:start + batch], start)
                     if g is not None]
            if not chunk:
                continue
            off, xs, eis, eas, els = 0, [], [], [], []
            for _i, g in chunk:
                xs.append(torch.from_numpy(g.x))
                eis.append(torch.from_numpy(g.edge_index) + off)
                eas.append(torch.from_numpy(g.edge_attr))
                els.append(torch.from_numpy(g.element))
                off += g.n_atoms
            with torch.no_grad():
                pred = models[nucleus](
                    torch.cat(xs).to(device), torch.cat(eis, dim=1).to(device),
                    torch.cat(eas).to(device), torch.cat(els).to(device)).cpu().numpy()
            pos = 0
            for i, g in chunk:
                for a in range(g.n_atoms):
                    if g.element[a] == k:
                        out[i][a] = float(pred[pos + a])
                pos += g.n_atoms
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("data/raw/qm9"))
    ap.add_argument("--limit", type=int, default=40000)
    ap.add_argument("--threshold", type=float, default=TOLERANCE["13C"],
                    help="13C twin threshold; defaults to our own 13C error")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-pairs", type=int, default=4000)
    ap.add_argument("--out", type=Path, default=Path("data/twin_ladder.json"))
    args = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).parent))
    from twins_qm9 import collapse, read_smiles

    files = sorted(args.root.glob("dsgdb9nsd_*.xyz"))[:args.limit]
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    mols, idents, smiles_list = [], [], []
    seen = set()
    for path in files:
        smi = read_smiles(path)
        heavy = Chem.MolFromSmiles(smi) if smi else None
        if heavy is None:
            continue
        key = Chem.MolToInchiKey(heavy)
        if key in seen:
            continue
        seen.add(key)
        mols.append(Chem.AddHs(heavy))
        idents.append(path.stem)
        smiles_list.append(smi)
    print(f"{len(mols)} structures [{time.time() - t0:.0f} s]", flush=True)

    shifts = predict_shifts(mols, device)
    print(f"shifts predicted [{time.time() - t0:.0f} s]", flush=True)

    corpus = []
    for i, mol in enumerate(mols):
        carbons = {a: v for a, v in shifts[i].items()
                   if mol.GetAtomWithIdx(a).GetSymbol() == "C"}
        if not carbons:
            continue
        corpus.append(Spectrum(
            idents[i], collapse(mol, carbons), smiles=smiles_list[i],
            formula=rdMolDescriptors.CalcMolFormula(Chem.RemoveHs(mol)),
            extra={"index": i}))

    pairs = find_twins(corpus, threshold=args.threshold)
    print(f"\n13C twins at {args.threshold:.3f} ppm (our own 13C error): "
          f"{len(pairs)} pairs over {len(corpus)} molecules "
          f"[{time.time() - t0:.0f} s]\n", flush=True)
    if not pairs:
        return 0
    pairs = pairs[:args.max_pairs]

    broken = {e: 0 for e in LADDER}
    survivors = []
    for p in pairs:
        ia, ib = p.a.extra["index"], p.b.extra["index"]
        steps = first_separating(mols[ia], shifts[ia], mols[ib], shifts[ib])
        last = steps[-1]
        if last.separated:
            broken[last.experiment] += 1
        else:
            survivors.append((p, steps))

    print(f"{'first experiment to separate':>30s} {'pairs':>7s} {'cumulative':>11s}")
    running = 0
    report = {"threshold_ppm": args.threshold, "pairs": len(pairs), "ladder": {}}
    for e in LADDER:
        running += broken[e]
        print(f"{e:>30s} {broken[e]:7d} {100 * running / len(pairs):10.1f}%")
        report["ladder"][e] = {"separated": broken[e],
                               "cumulative_pct": round(100 * running / len(pairs), 2)}
    print(f"{'still indistinguishable':>30s} {len(survivors):7d} "
          f"{100 * len(survivors) / len(pairs):10.1f}%")
    report["unseparated"] = len(survivors)
    report["survivor_examples"] = [
        {"a": p.a.smiles, "b": p.b.smiles, "formula": p.a.formula,
         "13c_w1_ppm": round(p.distance, 3)} for p, _ in survivors[:10]]

    # The ladder is sequential, so an experiment only ever sees the pairs
    # the ones before it failed to break. That understates what each is
    # worth on its own, which is the question actually being asked: how
    # much does a 2D experiment add over 1H alone?
    from nmrforge.twins.dimensions import cross_peaks, peaks_separable

    tol = TOLERANCE
    axes = {"1H": (tol["1H"],), "hsqc": (tol["1H"], tol["13C"]),
            "hmbc": (tol["1H"], tol["13C"]), "cosy": (tol["1H"], tol["1H"])}
    alone = {e: 0 for e in axes}
    sizes = []
    for p in pairs:
        ia, ib = p.a.extra["index"], p.b.extra["index"]
        sizes.append(sum(1 for a in mols[ia].GetAtoms() if a.GetSymbol() == "C"))
        for e, ax in axes.items():
            sep, _ = peaks_separable(cross_peaks(mols[ia], shifts[ia], e),
                                     cross_peaks(mols[ib], shifts[ib], e), ax)
            alone[e] += bool(sep)
    print(f"\n{'experiment on its own':>30s} {'separates':>10s} {'of pairs':>10s}")
    for e in ("1H", "hsqc", "cosy", "hmbc"):
        print(f"{e:>30s} {alone[e]:10d} {100 * alone[e] / len(pairs):9.1f}%")
    report["independent"] = {e: {"separated": alone[e],
                                 "pct": round(100 * alone[e] / len(pairs), 2)}
                             for e in alone}
    report["median_carbons"] = float(median(sizes)) if sizes else 0.0
    print(f"{'median carbons per twin':>30s} {median(sizes):10.0f}")

    if survivors:
        print("\nsurviving the whole ladder:")
        for p, _ in survivors[:5]:
            print(f"   {p.a.formula}   W1(13C) {p.distance:.3f} ppm")
            print(f"     {p.a.smiles}")
            print(f"     {p.b.smiles}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(f"\nwritten {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
