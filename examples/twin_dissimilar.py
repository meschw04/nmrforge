"""Structurally unlike molecules whose measured 13C spectra nearly coincide.

The twin sweeps count pairs; this ranks them by how *different* the two
structures are. Similarity is the Tanimoto coefficient on radius-2 Morgan
fingerprints, which asks how much local bonding environment two
molecules share. A low value alongside a near-identical spectrum is the
uncomfortable case: not a stereoisomer, not a tautomer, but a molecule a
13C spectrum confuses with something built quite differently.

The spectra here are measured nmrshiftdb2 values, so the "similar
spectra" half is experimental. Each pair is also checked against the 1H
the database records where both molecules have it, since a pair that
1H separates is a much weaker example.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from nmrforge.ml.dataset import load_jsonl
from nmrforge.twins import find_twins, transport_distance

RDLogger.DisableLog("rdApp.*")
_FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def tanimoto(smi_a: str, smi_b: str) -> float:
    a, b = Chem.MolFromSmiles(smi_a), Chem.MolFromSmiles(smi_b)
    if a is None or b is None:
        return float("nan")
    return DataStructs.TanimotoSimilarity(
        _FP.GetFingerprint(Chem.RemoveHs(a)), _FP.GetFingerprint(Chem.RemoveHs(b)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/ml/nmrshiftdb_shifts.jsonl"))
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.5, 1.344])
    ap.add_argument("--min-peaks", type=int, default=5,
                    help="fewer peaks than this and a coincidence proves little")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--out", type=Path, default=Path("data/twin_dissimilar.json"))
    args = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).parent))
    from find_twins import build_corpus

    records = load_jsonl(args.data)
    proton = {r.entry_id: tuple(sorted(r.shifts["1H"].values()))
              for r in records if r.shifts.get("1H")}
    corpus = [s for s in build_corpus(records) if s.n >= args.min_peaks]
    print(f"{len(corpus)} measured spectra with at least {args.min_peaks} "
          f"13C resonances", flush=True)

    def distinct(a, b):
        return (a.extra["inchikey"].split("-")[0]
                != b.extra["inchikey"].split("-")[0])   # different skeleton

    report = {}
    for t in args.thresholds:
        pairs = find_twins(corpus, threshold=t, require_distinct=distinct)
        rows = []
        for p in pairs:
            sim = tanimoto(p.a.smiles, p.b.smiles)
            ha, hb = proton.get(p.a.identifier), proton.get(p.b.identifier)
            h_gap = (transport_distance(ha, hb) if ha and hb and len(ha) == len(hb)
                     else None)
            rows.append({"a": p.a.smiles, "b": p.b.smiles, "formula": p.a.formula,
                         "n_peaks": p.a.n, "tanimoto": round(sim, 3),
                         "c13_worst_ppm": round(p.distance, 3),
                         "c13_a": list(p.a.shifts), "c13_b": list(p.b.shifts),
                         "h1_worst_ppm": None if h_gap is None else round(h_gap, 3),
                         "id_a": p.a.identifier, "id_b": p.b.identifier})
        rows.sort(key=lambda r: (r["tanimoto"], r["c13_worst_ppm"]))
        sims = np.array([r["tanimoto"] for r in rows]) if rows else np.array([])
        print(f"\n13C worst peak <= {t} ppm: {len(rows)} different-skeleton pairs; "
              f"Tanimoto median {np.median(sims):.2f}" if rows else f"\n{t}: none")
        print(f"  pairs below Tanimoto 0.3: {int((sims < 0.3).sum())}")
        for r in rows[:6]:
            h = "n/a" if r["h1_worst_ppm"] is None else f"{r['h1_worst_ppm']:.2f}"
            print(f"  T={r['tanimoto']:.2f}  13C worst {r['c13_worst_ppm']:.2f} ppm  "
                  f"1H worst {h}  {r['formula']}  ({r['n_peaks']} C peaks)")
            print(f"      {Chem.MolToSmiles(Chem.RemoveHs(Chem.MolFromSmiles(r['a'])))}")
            print(f"      {Chem.MolToSmiles(Chem.RemoveHs(Chem.MolFromSmiles(r['b'])))}")
        report[str(t)] = {"pairs": len(rows), "below_0.3": int((sims < 0.3).sum()),
                          "median_tanimoto": float(np.median(sims)) if rows else None,
                          "examples": rows[:args.top]}

    args.out.write_text(json.dumps(report, indent=1))
    print(f"\nwritten {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
