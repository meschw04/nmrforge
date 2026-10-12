"""How many molecules share a 13C spectrum, at a given linewidth.

Runs the funnel over a corpus of spectra and reports the twin rate as a
function of resolution. The threshold is a linewidth, not a tuning knob:
the claim a pair makes is that an experiment at that resolution could
not tell the two molecules apart.

Pairs that are the same compound under different database identifiers
are excluded by InChIKey, since a public corpus is full of them and they
are not twins, they are duplicates.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from nmrforge.ml.dataset import load_jsonl, parse_smiles
from nmrforge.twins import Spectrum, find_twins

RDLogger.DisableLog("rdApp.*")


def build_corpus(records, nucleus="13C", min_peaks=3, limit=None):
    """One spectrum per distinct structure, from measured shifts."""
    seen: dict[str, Spectrum] = {}
    for r in records:
        shifts = r.shifts.get(nucleus)
        if not shifts or len(shifts) < min_peaks:
            continue
        mol = parse_smiles(r.smiles)
        if mol is None:
            continue
        try:
            key = Chem.MolToInchiKey(Chem.RemoveHs(mol))
        except Exception:
            continue
        if not key or key in seen:
            continue
        seen[key] = Spectrum(
            identifier=r.entry_id or key, shifts=tuple(shifts.values()),
            formula=rdMolDescriptors.CalcMolFormula(Chem.RemoveHs(mol)),
            smiles=r.smiles, extra={"inchikey": key})
        if limit and len(seen) >= limit:
            break
    return list(seen.values())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path,
                    default=Path("data/ml/nmrshiftdb_shifts.jsonl"))
    ap.add_argument("--nucleus", default="13C")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--thresholds", type=float, nargs="+",
                    default=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0])
    ap.add_argument("--out", type=Path, default=Path("data/twins_nmrshiftdb.json"))
    ap.add_argument("--split-out", type=Path, default=Path("data/twin_skeleton_split.json"),
                    help="how many twin pairs share a skeleton (first InChIKey block)")
    args = ap.parse_args(argv)

    if not args.data.exists():
        print(f"no corpus at {args.data}", file=sys.stderr)
        return 1

    corpus = build_corpus(load_jsonl(args.data), args.nucleus, limit=args.limit)
    print(f"corpus: {len(corpus)} distinct structures with a {args.nucleus} "
          f"spectrum", flush=True)
    groups = {}
    for s in corpus:
        groups.setdefault((s.formula, s.n), 0)
        groups[(s.formula, s.n)] += 1
    comparable = sum(v for v in groups.values() if v > 1)
    print(f"  {len(groups)} (formula, peak count) groups; {comparable} "
          f"structures sit in a group with anything to compare against\n")

    def distinct(a, b):
        return a.extra["inchikey"] != b.extra["inchikey"]

    report = {"corpus": len(corpus), "comparable": comparable, "levels": {}}
    split = {}
    print(f"{'linewidth':>10s} {'twin pairs':>11s} {'molecules':>10s} "
          f"{'% of corpus':>12s}")
    for t in sorted(args.thresholds):
        pairs = find_twins(corpus, threshold=t, require_distinct=distinct)
        involved = {p.a.identifier for p in pairs} | {p.b.identifier for p in pairs}
        print(f"{t:10.3f} {len(pairs):11d} {len(involved):10d} "
              f"{100 * len(involved) / max(1, len(corpus)):11.2f}%")
        same = sum(p.a.extra["inchikey"].split("-")[0] == p.b.extra["inchikey"].split("-")[0]
                   for p in pairs)
        split[str(t)] = {"pairs": len(pairs), "same_connectivity": same,
                         "different_skeleton": len(pairs) - same}
        report["levels"][str(t)] = {
            "pairs": len(pairs), "molecules": len(involved),
            "examples": [{"a": p.a.smiles, "b": p.b.smiles,
                          "w1_ppm": round(p.distance, 4),
                          "worst_peak_ppm": round(p.max_shift_gap, 4),
                          "formula": p.a.formula}
                         for p in pairs[:8]],
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    args.split_out.write_text(json.dumps(split, indent=1))
    print(f"\nwritten {args.out} and {args.split_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
