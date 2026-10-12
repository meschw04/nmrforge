"""Is HMBC's separating power just peak counting?

``peaks_separable`` calls a pair separated outright when the two peak
lists differ in length. For a 2D experiment drawn from the graph that is
a structural statement -- one molecule has more two-to-three-bond C-H
correlations than the other -- and it assumes every one of them appears.
Real HMBC does not oblige: some 3J couplings pass near zero through a
Karplus minimum, some 4J ones show up, and weak peaks are lost in noise.
If HMBC's 93-96% rested on counts, it would not survive a real spectrum.

So each constitutional twin pair is rescored under rules that never look
at counts:

  counted     -- the rule used throughout (for reference).
  count-free  -- separated only if some peak of one molecule lies further
                 than the tolerance from *every* peak of the other
                 (Hausdorff distance in tolerance units > 1). Many-to-one
                 matching is allowed, so duplicated or merged peaks hide
                 nothing.
  dropout p   -- the assignment situation: an observed spectrum missing a
                 random fraction p of its correlations is compared with the
                 other candidate's full predicted list, and the candidate
                 is ruled out only if some *observed* peak cannot be
                 explained by it. Both directions, averaged over draws.

Pairs come from GEOM-Drug (predicted 13C finds the twins) at the nominal
tolerance, constitutional only, as in the report.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from nmrforge.twins import Spectrum, find_twins
from nmrforge.twins.dimensions import TOLERANCE, cross_peaks, peaks_separable

RDLogger.DisableLog("rdApp.*")
EXPERIMENTS = ("1H", "hsqc", "cosy", "hmbc")
ALLOWED = {"C", "H", "N", "O", "F", "P", "S", "Cl", "Br", "I", "Si", "B"}
AXES = {"1H": (TOLERANCE["1H"],), "hsqc": (TOLERANCE["1H"], TOLERANCE["13C"]),
        "cosy": (TOLERANCE["1H"], TOLERANCE["1H"]), "hmbc": (TOLERANCE["1H"], TOLERANCE["13C"])}


def unexplained(observed, candidate, tol) -> bool:
    """Whether some observed peak has no candidate peak within tolerance."""
    if not len(observed):
        return False
    if not len(candidate):
        return True
    x, y = np.asarray(observed, float), np.asarray(candidate, float)
    cost = np.linalg.norm((x[:, None, :] - y[None, :, :]) / np.asarray(tol), ord=np.inf, axis=-1)
    return bool(cost.min(axis=1).max() > 1.0)


def dropped(peaks, p, rng):
    kept = [q for q in peaks if rng.random() >= p]
    return kept or [rng.choice(peaks)] if peaks else []


def pair_rng(*keys) -> random.Random:
    """A generator seeded by the pair itself, not by the order pairs arrive in.

    One shared generator made the dropout estimate depend on iteration
    order, which is not fixed between runs, and moved it by half a point.
    """
    return random.Random(zlib.crc32("|".join(sorted(keys[:2])).encode() + "|".join(keys[2:]).encode()))


def rescore(pa, pb, tol, drops, draws, rng):
    out = {"counted": peaks_separable(pa, pb, tol)[0],
           "count-free": unexplained(pa, pb, tol) or unexplained(pb, pa, tol)}
    for p in drops:
        hits = sum(unexplained(dropped(pa, p, rng), pb, tol) or unexplained(dropped(pb, p, rng), pa, tol)
                   for _ in range(draws))
        out[f"dropout {p:.1f}"] = hits / draws
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--drops", type=float, nargs="+", default=[0.1, 0.3, 0.5])
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, default=Path("data/peak_count_robustness.json"))
    args = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).parent))
    from twin_ladder import predict_shifts
    from twins_qm9 import collapse

    t0 = time.time()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    mols, smiles, seen = [], [], set()
    for smi in json.loads(Path("data/raw/geom/summary_drugs.json").read_text()):
        m = Chem.MolFromSmiles(smi)
        if (m is None or Chem.GetFormalCharge(m) != 0 or len(Chem.GetMolFrags(m)) != 1
                or any(a.GetSymbol() not in ALLOWED for a in m.GetAtoms())):
            continue
        key = Chem.MolToInchiKey(m)
        if key and key not in seen:
            seen.add(key)
            mols.append(Chem.AddHs(m))
            smiles.append(smi)
    shifts = predict_shifts(mols, device)
    skeleton = [Chem.MolToInchiKey(Chem.RemoveHs(m)).split("-")[0] for m in mols]
    corpus = []
    for i, m in enumerate(mols):
        carbons = {a: v for a, v in shifts[i].items() if m.GetAtomWithIdx(a).GetSymbol() == "C"}
        if carbons:
            corpus.append(Spectrum(str(i), collapse(m, carbons), smiles=smiles[i],
                                   formula=rdMolDescriptors.CalcMolFormula(Chem.RemoveHs(m))))
    pairs = [p for p in find_twins(corpus, threshold=TOLERANCE["13C"])
             if skeleton[int(p.a.identifier)] != skeleton[int(p.b.identifier)]]
    print(f"GEOM: {len(pairs)} constitutional twin pairs [{time.time() - t0:.0f} s]", flush=True)

    rules = ["counted", "count-free"] + [f"dropout {p:.1f}" for p in args.drops]
    totals = {e: {r: 0.0 for r in rules} for e in EXPERIMENTS}
    same_count = {e: 0 for e in EXPERIMENTS}
    for p in pairs:
        a, b = int(p.a.identifier), int(p.b.identifier)
        for e in EXPERIMENTS:
            pa, pb = cross_peaks(mols[a], shifts[a], e), cross_peaks(mols[b], shifts[b], e)
            same_count[e] += len(pa) == len(pb)
            for r, v in rescore(pa, pb, AXES[e], args.drops, args.draws,
                                    pair_rng(smiles[a], smiles[b], e)).items():
                totals[e][r] += v
    n = len(pairs)
    report = {"tolerance": TOLERANCE, "drops": args.drops, "draws": args.draws,
              "GEOM-Drug": {"pairs": n, "same_peak_count_pct": {e: 100 * same_count[e] / n
                                                                 for e in EXPERIMENTS},
                            "separated_pct": {e: {r: 100 * v / n for r, v in totals[e].items()}
                                              for e in EXPERIMENTS}}}
    for e in EXPERIMENTS:
        print(f"  {e:5s} same count {100 * same_count[e] / n:5.1f}%  "
              + "  ".join(f"{r} {100 * v / n:5.1f}%" for r, v in totals[e].items()), flush=True)

    args.out.write_text(json.dumps(report, indent=1))
    print(f"written {args.out} [{time.time() - t0:.0f} s]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
