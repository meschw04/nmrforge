"""How many QM9 molecules share a predicted 13C spectrum.

QM9 is the corpus the rotational twins study used, so running the same
funnel over it makes the NMR number a like-for-like follow-on rather
than a separate result. It is also the harder case: nine heavy atoms at
most, so few carbons per molecule, and fewer peaks collide more easily.

Shifts are collapsed onto the molecular graph's equivalence classes
before anything is compared, because that is what an experiment
resolves. Counting a symmetric molecule's six equivalent carbons as six
peaks would make it look far more distinguishable than it is.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from nmrforge.core.conformers import fast_exchange_groups
from nmrforge.ml.features import ATOM_TYPES, featurize
from nmrforge.ml.pretrained import load_pretrained
from nmrforge.twins import Spectrum, find_twins

RDLogger.DisableLog("rdApp.*")


def read_smiles(path: Path) -> str | None:
    """QM9 puts two SMILES on the penultimate line: GDB-17, then relaxed."""
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return None
    if len(lines) < 3:
        return None
    parts = lines[-2].split()
    return parts[0] if parts else None


def collapse(mol, values: dict[int, float]) -> tuple[float, ...]:
    representative: dict[int, int] = {}
    for group in fast_exchange_groups(mol):
        for atom in group:
            representative[atom] = group[0]
    classes: dict[int, list[float]] = {}
    for i, v in values.items():
        classes.setdefault(representative.get(i, i), []).append(v)
    return tuple(sorted(float(np.mean(v)) for v in classes.values()))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("data/raw/qm9"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--thresholds", type=float, nargs="+",
                    default=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0])
    ap.add_argument("--out", type=Path, default=Path("data/twins_qm9.json"))
    args = ap.parse_args(argv)

    files = sorted(args.root.glob("dsgdb9nsd_*.xyz"))
    if args.limit:
        files = files[:args.limit]
    if not files:
        print(f"no QM9 files under {args.root}", file=sys.stderr)
        return 1
    print(f"{len(files)} QM9 structures", flush=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_pretrained("13C", device=str(device))
    carbon = ATOM_TYPES.index("C")

    t0 = time.time()
    corpus: list[Spectrum] = []
    seen: set[str] = set()
    graphs, meta = [], []
    skipped = 0

    def flush():
        """Predict a batch as one disconnected graph, then split it back."""
        if not graphs:
            return
        offset, xs, eis, eas, els = 0, [], [], [], []
        for g in graphs:
            xs.append(torch.from_numpy(g.x))
            eis.append(torch.from_numpy(g.edge_index) + offset)
            eas.append(torch.from_numpy(g.edge_attr))
            els.append(torch.from_numpy(g.element))
            offset += g.n_atoms
        with torch.no_grad():
            pred = model(torch.cat(xs).to(device),
                         torch.cat(eis, dim=1).to(device),
                         torch.cat(eas).to(device),
                         torch.cat(els).to(device)).cpu().numpy()
        start = 0
        for g, (ident, smiles, formula, mol) in zip(graphs, meta, strict=True):
            values = {i: float(pred[start + i]) for i in range(g.n_atoms)
                      if g.element[i] == carbon}
            start += g.n_atoms
            if values:
                corpus.append(Spectrum(ident, collapse(mol, values),
                                       formula=formula, smiles=smiles))
        graphs.clear()
        meta.clear()

    for n, path in enumerate(files, 1):
        smiles = read_smiles(path)
        if not smiles:
            skipped += 1
            continue
        heavy = Chem.MolFromSmiles(smiles)
        if heavy is None:
            skipped += 1
            continue
        try:
            key = Chem.MolToInchiKey(heavy)
        except Exception:
            key = smiles
        if key in seen:
            continue
        seen.add(key)
        mol = Chem.AddHs(heavy)
        g = featurize(mol)
        if g is None:
            skipped += 1
            continue
        graphs.append(g)
        meta.append((path.stem, smiles,
                     rdMolDescriptors.CalcMolFormula(heavy), mol))
        if len(graphs) >= args.batch:
            flush()
        if n % 20000 == 0:
            print(f"  {n}/{len(files)}  corpus {len(corpus)}  "
                  f"[{time.time() - t0:.0f} s]", flush=True)
    flush()

    print(f"\ncorpus: {len(corpus)} distinct structures, {skipped} skipped "
          f"[{time.time() - t0:.0f} s]", flush=True)

    groups: dict[tuple[str, int], int] = {}
    for s in corpus:
        groups[(s.formula, s.n)] = groups.get((s.formula, s.n), 0) + 1
    comparable = sum(v for v in groups.values() if v > 1)
    print(f"  {len(groups)} (formula, peak count) groups; {comparable} "
          f"structures have something to compare against\n")

    report = {"corpus": len(corpus), "comparable": comparable,
              "source": "QM9 (dsgdb9nsd), 13C predicted by the shipped network",
              "levels": {}}
    print(f"{'linewidth':>10s} {'pairs':>9s} {'molecules':>10s} {'% corpus':>9s} "
          f"{'diff skeleton':>14s}")
    for t in sorted(args.thresholds):
        pairs = find_twins(corpus, threshold=t)
        involved = {p.a.identifier for p in pairs} | {p.b.identifier for p in pairs}
        diff = sum(1 for p in pairs
                   if Chem.MolToInchiKey(Chem.MolFromSmiles(p.a.smiles)).split("-")[0]
                   != Chem.MolToInchiKey(Chem.MolFromSmiles(p.b.smiles)).split("-")[0])
        print(f"{t:10.3f} {len(pairs):9d} {len(involved):10d} "
              f"{100 * len(involved) / max(1, len(corpus)):8.2f}% {diff:14d}")
        report["levels"][str(t)] = {
            "pairs": len(pairs), "molecules": len(involved),
            "different_skeleton": diff,
            "examples": [{"a": p.a.smiles, "b": p.b.smiles,
                          "formula": p.a.formula,
                          "w1_ppm": round(p.distance, 4)} for p in pairs[:8]],
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(f"\nwritten {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
