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

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from nmrforge.ml.dataset import load_jsonl, parse_smiles
from nmrforge.twins import Spectrum, find_twins

RDLogger.DisableLog("rdApp.*")


def with_measured(predicted: dict, spectrum: Spectrum) -> dict:
    """Predicted per-atom shifts with the spectrum's measured nucleus put in.

    nmrshiftdb2 twins are found on measured 13C. Scoring their 2D peak lists
    on predicted 13C would let the network's error separate pairs whose
    measured carbons agree, so the carbon axis is taken from measurement and
    only the protons are predicted. Atom indices agree because both come from
    parse_smiles on the same stored SMILES.
    """
    out = dict(predicted)
    out.update(spectrum.extra.get("measured", {}))
    return out


def build_corpus(records, nucleus="13C", min_peaks=3, limit=None):
    """One spectrum per distinct structure, from measured shifts.

    The per-atom assignments are collapsed onto the symmetry classes of the
    molecular graph, as for the predicted corpora, so that equivalent nuclei
    count once however a deposition lists them. A spectrum enters only if
    every symmetry class of the nucleus is assigned: a partial assignment
    has fewer resonances than the molecule, and comparing it with complete
    spectra of the same length would pair unlike things.
    """
    from twins_qm9 import collapse

    from nmrforge.core.conformers import fast_exchange_groups

    element = {"13C": "C", "1H": "H", "15N": "N"}[nucleus]
    seen: dict[str, Spectrum] = {}
    for r in records:
        shifts = r.shifts.get(nucleus)
        if not shifts:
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
        rep = {a: g[0] for g in fast_exchange_groups(mol) for a in g}
        values = {int(k): v for k, v in shifts.items()}
        classes = {rep.get(a.GetIdx(), a.GetIdx()) for a in mol.GetAtoms() if a.GetSymbol() == element}
        if not classes <= {rep.get(i, i) for i in values}:
            continue
        peaks = collapse(mol, values)
        if len(peaks) < min_peaks:
            continue
        # the measured shift of every atom of the nucleus, each symmetry
        # class at the mean of its assigned members, so that peak lists can
        # be built from measurement rather than prediction
        by_class: dict[int, list[float]] = {}
        for i, v in values.items():
            by_class.setdefault(rep.get(i, i), []).append(v)
        measured = {a.GetIdx(): float(np.mean(by_class[rep.get(a.GetIdx(), a.GetIdx())]))
                    for a in mol.GetAtoms() if a.GetSymbol() == element}
        seen[key] = Spectrum(
            identifier=r.entry_id or key, shifts=peaks,
            formula=rdMolDescriptors.CalcMolFormula(Chem.RemoveHs(mol)),
            smiles=r.smiles, extra={"inchikey": key, "measured": measured})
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

    # constitutional twins at the graph network's error, by number of resonances
    def constitutional(a, b):
        return a.extra["inchikey"].split("-")[0] != b.extra["inchikey"].split("-")[0]

    twinned = {i for p in find_twins(corpus, threshold=1.344, require_distinct=constitutional)
               for i in (p.a.identifier, p.b.identifier)}
    bins = ((1, 4), (5, 7), (8, 10), (11, 14), (15, 20), (21, 10 ** 6))
    report["constitutional_by_size_1p344"] = {
        (f"{lo}-{hi}" if hi < 10 ** 6 else f"{lo}+"): {
            "molecules": sum(lo <= s.n <= hi for s in corpus),
            "with_twin": sum(lo <= s.n <= hi and s.identifier in twinned for s in corpus)}
        for lo, hi in bins}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    args.split_out.write_text(json.dumps(split, indent=1))
    print(f"\nwritten {args.out} and {args.split_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
