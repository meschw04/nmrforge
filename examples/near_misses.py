"""Twin pairs that no 2D experiment separates: the near misses.

HMBC separates most constitutional twins, which leaves the interesting
remainder: pairs whose 1H, HSQC, COSY and HMBC spectra all agree within the
prediction error. For each GEOM-Drug constitutional twin pair this records,
per experiment, whether it separates the pair under the counting rule and
under the count-free rule, and the worst-matched distance in tolerance
units (below 1 means indistinguishable), then lists the pairs that survive
everything.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

from nmrforge.twins import Spectrum, find_twins
from nmrforge.twins.dimensions import TOLERANCE, cross_peaks, peaks_separable

RDLogger.DisableLog("rdApp.*")
EXPERIMENTS = ("1H", "hsqc", "cosy", "hmbc")
ALLOWED = {"C", "H", "N", "O", "F", "P", "S", "Cl", "Br", "I", "Si", "B"}
AXES = {"1H": (TOLERANCE["1H"],), "hsqc": (TOLERANCE["1H"], TOLERANCE["13C"]),
        "cosy": (TOLERANCE["1H"], TOLERANCE["1H"]), "hmbc": (TOLERANCE["1H"], TOLERANCE["13C"])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, default=Path("data/near_misses.json"))
    args = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).parent))
    from peak_count_robustness import unexplained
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
    print(f"{len(pairs)} constitutional twin pairs [{time.time() - t0:.0f} s]", flush=True)

    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    rows = []
    for p in pairs:
        a, b = int(p.a.identifier), int(p.b.identifier)
        row = {"a": smiles[a], "b": smiles[b], "formula": p.a.formula,
               "n_carbon_resonances": len(p.a.shifts), "c13_worst_ppm": p.max_shift_gap,
               "tanimoto": DataStructs.TanimotoSimilarity(
                   fpgen.GetFingerprint(Chem.RemoveHs(mols[a])),
                   fpgen.GetFingerprint(Chem.RemoveHs(mols[b]))),
               "experiments": {}}
        for e in EXPERIMENTS:
            pa, pb = cross_peaks(mols[a], shifts[a], e), cross_peaks(mols[b], shifts[b], e)
            counted, dist = peaks_separable(pa, pb, AXES[e])
            free = unexplained(pa, pb, AXES[e]) or unexplained(pb, pa, AXES[e])
            row["experiments"][e] = {"counted": bool(counted), "count_free": bool(free),
                                     "peaks": [len(pa), len(pb)],
                                     "worst_tolerances": None if dist == float("inf") else dist}
        row["survives_counted"] = not any(v["counted"] for v in row["experiments"].values())
        row["survives_count_free"] = not any(v["count_free"] for v in row["experiments"].values())
        rows.append(row)

    survivors = [r for r in rows if r["survives_counted"]]
    survivors_free = [r for r in rows if r["survives_count_free"]]
    report = {"tolerance": TOLERANCE, "pairs": len(rows),
              "survive_all_2d_counted": len(survivors),
              "survive_all_2d_count_free": len(survivors_free),
              "survivors": sorted(survivors, key=lambda r: r["tanimoto"]),
              "rows": rows}
    print(f"no experiment separates {len(survivors)} pairs (counting rule), "
          f"{len(survivors_free)} (count-free)")
    for r in report["survivors"][:12]:
        print(f"  T={r['tanimoto']:.2f}  {r['a']}  |  {r['b']}  "
              + " ".join(f"{e}:{(v['worst_tolerances'] or 0):.2f}" for e, v in r["experiments"].items()))
    args.out.write_text(json.dumps(report, indent=1))
    print(f"written {args.out} [{time.time() - t0:.0f} s]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
