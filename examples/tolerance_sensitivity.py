"""How much do the twin conclusions depend on the tolerance we chose?

Every separation result uses DELTA50 absolute errors as its tolerance:
1.344 ppm for 13C and 0.134 for 1H with the graph network. That is a
defensible choice, not a derived one, so this scales it -- the twin-finding
threshold and the separation tolerances together, since both stand for
the same forward-map error -- by factors from 0.5 to 2 and repeats the
constitutional-twin sweep. A conclusion that survives the whole range
does not depend on having guessed the error right.

Each experiment is scored under the counting rule and the count-free
rule of peak_count_robustness.py. Two corpora, as in the report: GEOM-Drug with predicted 13C, and
nmrshiftdb2 with measured 13C for finding twins. Predictions are made
once and shared across every scale.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from nmrforge.ml.dataset import load_jsonl, parse_smiles
from nmrforge.twins import Spectrum, find_twins
from nmrforge.twins.dimensions import TOLERANCE, cross_peaks, peaks_separable

RDLogger.DisableLog("rdApp.*")
EXPERIMENTS = ("1H", "hsqc", "cosy", "hmbc")
ALLOWED = {"C", "H", "N", "O", "F", "P", "S", "Cl", "Br", "I", "Si", "B"}


def score(pairs, mols, shifts, index, k, cap, rng):
    """Separating power of each experiment at tolerance scale k."""
    th, tc = k * TOLERANCE["1H"], k * TOLERANCE["13C"]
    axes = {"1H": (th,), "hsqc": (th, tc), "cosy": (th, th), "hmbc": (th, tc)}
    from peak_count_robustness import unexplained

    sample = pairs if not cap or len(pairs) <= cap else rng.sample(pairs, cap)
    hits = {e: 0 for e in EXPERIMENTS}
    free = {e: 0 for e in EXPERIMENTS}
    n = 0
    for p in sample:
        ia, ib = index.get(p.a.identifier), index.get(p.b.identifier)
        if ia is None or ib is None:
            continue
        n += 1
        for e in EXPERIMENTS:
            pa = cross_peaks(mols[ia], shifts[ia], e)
            pb = cross_peaks(mols[ib], shifts[ib], e)
            hits[e] += peaks_separable(pa, pb, axes[e])[0]
            # the count-free rule: some peak of one has no peak of the other within tolerance
            free[e] += unexplained(pa, pb, axes[e]) or unexplained(pb, pa, axes[e])
    pct = (lambda h: 100 * h / n) if n else (lambda h: float("nan"))
    return n, {**{e: pct(hits[e]) for e in EXPERIMENTS},
               **{f"{e} count-free": pct(free[e]) for e in EXPERIMENTS}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scales", type=float, nargs="+", default=[0.5, 0.75, 1.0, 1.5, 2.0])
    ap.add_argument("--cap", type=int, default=0,
                    help="pairs scored per scale; 0 scores every pair. A cap samples "
                         "pairs, and the sample then depends on how near-tied float "
                         "distances sort, which differs between GPU and CPU")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, default=Path("data/tolerance_sensitivity.json"))
    args = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).parent))
    from find_twins import build_corpus, with_measured
    from twin_ladder import predict_shifts
    from twins_qm9 import collapse

    t0 = time.time()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    rng = random.Random(0)
    report = {"scales": args.scales, "base_tolerance": TOLERANCE, "corpora": {}}

    # ---- GEOM-Drug: predicted 13C finds the twins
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
    index = {str(i): i for i in range(len(mols))}
    print(f"GEOM: {len(corpus)} molecules predicted [{time.time() - t0:.0f} s]", flush=True)
    rows = {}
    for k in args.scales:
        pairs = [p for p in find_twins(corpus, threshold=k * TOLERANCE["13C"])
                 if skeleton[int(p.a.identifier)] != skeleton[int(p.b.identifier)]]
        n, power = score(pairs, mols, shifts, index, k, args.cap, rng)
        rows[str(k)] = {"twin_pairs": len(pairs), "scored": n, **power}
        print(f"  scale {k:4.2f}: {len(pairs):6d} constitutional pairs, scored {n:5d}  "
              + "  ".join(f"{e} {power[e]:5.1f}%" for e in EXPERIMENTS)
              + f"  (hmbc count-free {power['hmbc count-free']:5.1f}%)", flush=True)
    report["corpora"]["GEOM-Drug"] = rows

    # ---- nmrshiftdb2: measured 13C finds the twins, predictions separate them
    records = load_jsonl(Path("data/ml/nmrshiftdb_shifts.jsonl"))
    ncorp = build_corpus(records)
    by_id = {s.identifier: s for s in ncorp}

    def constitutional(a, b):
        return a.extra["inchikey"].split("-")[0] != b.extra["inchikey"].split("-")[0]

    all_pairs = {k: find_twins(ncorp, threshold=k * TOLERANCE["13C"],
                               require_distinct=constitutional) for k in args.scales}
    needed = sorted({s for ps in all_pairs.values() for p in ps
                     for s in (p.a.identifier, p.b.identifier)})
    nm = [parse_smiles(by_id[i].smiles) for i in needed]
    # carbons from measurement, protons from the network (find_twins.with_measured)
    nshifts = [with_measured(s, by_id[i]) for s, i in zip(predict_shifts(nm, device), needed, strict=True)]
    nindex = {ident: j for j, ident in enumerate(needed)}
    rows = {}
    for k in args.scales:
        n, power = score(all_pairs[k], nm, nshifts, nindex, k, args.cap, rng)
        rows[str(k)] = {"twin_pairs": len(all_pairs[k]), "scored": n, **power}
        print(f"  nmrshiftdb2 scale {k:4.2f}: {len(all_pairs[k]):5d} pairs  "
              + "  ".join(f"{e} {power[e]:5.1f}%" for e in EXPERIMENTS), flush=True)
    report["corpora"]["nmrshiftdb2"] = rows

    args.out.write_text(json.dumps(report, indent=1))
    print(f"written {args.out} [{time.time() - t0:.0f} s]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
