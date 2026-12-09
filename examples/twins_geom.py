"""The size and chemistry sweep on GEOM-Drug's drug-like molecules.

nmrshiftdb2 left the large-molecule bins thin -- 24 and 23 twin pairs
past fourteen carbons, exactly where separating power collapsed. GEOM's
roughly 300,000 drug-like molecules fill them.

GEOM carries no measured NMR, so twins are found on **predicted** 13C,
as for QM9, where the nmrshiftdb2 sweep found them on measured shifts.
The separation step -- 1H, HSQC, COSY and HMBC, each on its own, at our
own prediction errors -- is identical. Read the two as siblings: same
question, same yardstick, different source of the 13C half.

Only the SMILES index is used (``summary_drugs.json`` from the GEOM
archive); the conformers themselves are not needed, because the forward
map works on the molecular graph.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from nmrforge.twins import Spectrum, find_twins
from nmrforge.twins.dimensions import TOLERANCE, cross_peaks, peaks_separable

RDLogger.DisableLog("rdApp.*")
SIZE_BINS = [(1, 4), (5, 7), (8, 10), (11, 14), (15, 20), (21, 30), (31, 999)]
ALLOWED = {"C", "H", "N", "O", "F", "P", "S", "Cl", "Br", "I", "Si", "B"}


def label_for(n):
    for lo, hi in SIZE_BINS:
        if lo <= n <= hi:
            return f"{lo}-{hi}" if hi < 999 else f"{lo}+"
    return "?"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary", type=Path,
                    default=Path("data/raw/geom/summary_drugs.json"))
    ap.add_argument("--threshold", type=float, default=TOLERANCE["13C"],
                    help="13C twin threshold; defaults to our graph-network error")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-pairs", type=int, default=20000,
                    help="cap on pairs scored for separation, sampled across sizes")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--include-stereo", action="store_true",
                    help="also score same-skeleton pairs, which a stereo-blind "
                         "forward map cannot separate by construction")
    ap.add_argument("--dump-stereo", type=Path, default=None,
                    help="write the same-skeleton pairs as SMILES, for a "
                         "stereo-aware follow-up")
    ap.add_argument("--out", type=Path, default=Path("data/twins_geom.json"))
    args = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).parent))
    from twin_chemistry import chemistry
    from twin_ladder import predict_shifts
    from twins_qm9 import collapse

    t0 = time.time()
    smiles_all = list(json.loads(args.summary.read_text()).keys())
    print(f"{len(smiles_all)} GEOM-Drug SMILES [{time.time() - t0:.0f} s]", flush=True)

    mols, smiles, seen, skipped = [], [], set(), 0
    for smi in smiles_all:
        m = Chem.MolFromSmiles(smi)
        if m is None or Chem.GetFormalCharge(m) != 0 or len(Chem.GetMolFrags(m)) != 1:
            skipped += 1        # salts, ions and mixtures are not one spectrum
            continue
        if any(a.GetSymbol() not in ALLOWED for a in m.GetAtoms()):
            skipped += 1        # the network has no head for this element
            continue
        key = Chem.MolToInchiKey(m)
        if not key or key in seen:
            continue
        seen.add(key)
        mols.append(Chem.AddHs(m))
        smiles.append(smi)
        if args.limit and len(mols) >= args.limit:
            break
    print(f"{len(mols)} neutral single-component molecules kept, {skipped} set "
          f"aside [{time.time() - t0:.0f} s]", flush=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    shifts = predict_shifts(mols, device)
    print(f"shifts predicted [{time.time() - t0:.0f} s]", flush=True)

    corpus = []
    for i, m in enumerate(mols):
        carbons = {a: v for a, v in shifts[i].items() if m.GetAtomWithIdx(a).GetSymbol() == "C"}
        if carbons:
            corpus.append(Spectrum(str(i), collapse(m, carbons), smiles=smiles[i],
                                   formula=rdMolDescriptors.CalcMolFormula(Chem.RemoveHs(m)),
                                   extra={"index": i}))

    # Constitutional twins only, unless asked. The forward map has no
    # stereochemistry in its features, so two stereoisomers get the same
    # predicted spectrum in every experiment and no choice of experiment
    # can separate them. Counting them measured the predictor's
    # stereo-blindness, not the experiments: on nmrshiftdb2 at 2.226 ppm
    # the predicted HMBC separated 1 of 150 same-skeleton pairs, which are
    # more than half the pairs (data/twin_chemistry_stereo_2p226.json).

    skeleton_of = {s.identifier: Chem.MolToInchiKey(Chem.RemoveHs(mols[s.extra["index"]])).split("-")[0]
                   for s in corpus}
    all_pairs = find_twins(corpus, threshold=args.threshold)
    stereo_pairs = [p for p in all_pairs
                    if skeleton_of[p.a.identifier] == skeleton_of[p.b.identifier]]
    pairs = all_pairs if args.include_stereo else [
        p for p in all_pairs if skeleton_of[p.a.identifier] != skeleton_of[p.b.identifier]]
    print(f"  {len(stereo_pairs)} of {len(all_pairs)} pairs share a skeleton "
          f"(stereoisomers); {'kept' if args.include_stereo else 'set aside'}", flush=True)
    if args.dump_stereo:
        args.dump_stereo.write_text(json.dumps(
            [{"a": p.a.smiles, "b": p.b.smiles, "n": p.a.n, "formula": p.a.formula,
              "c13_worst_ppm": round(p.distance, 3)} for p in stereo_pairs], indent=0))
        print(f"  wrote {len(stereo_pairs)} stereo pairs to {args.dump_stereo}", flush=True)
    twinned = {s.identifier for p in pairs for s in (p.a, p.b)}
    print(f"\n13C twins at {args.threshold} ppm: {len(pairs)} pairs, "
          f"{len(twinned)} molecules ({100 * len(twinned) / len(corpus):.2f}%) "
          f"[{time.time() - t0:.0f} s]", flush=True)

    total, twin_count = defaultdict(int), defaultdict(int)
    for s in corpus:
        total[label_for(s.n)] += 1
        twin_count[label_for(s.n)] += s.identifier in twinned

    # score every pair in a bin up to a per-bin cap, so the large bins --
    # the reason for this run -- are not crowded out by the numerous small ones
    by_bin = defaultdict(list)
    for p in pairs:
        by_bin[label_for(p.a.n)].append(p)
    cap = max(1, args.max_pairs // len(SIZE_BINS))
    scored = [p for b in by_bin.values() for p in b[:cap]]

    axes = {"1H": (TOLERANCE["1H"],), "hsqc": (TOLERANCE["1H"], TOLERANCE["13C"]),
            "cosy": (TOLERANCE["1H"], TOLERANCE["1H"]),
            "hmbc": (TOLERANCE["1H"], TOLERANCE["13C"])}
    size_power = defaultdict(lambda: defaultdict(list))
    chem_power = defaultdict(lambda: defaultdict(list))
    skeleton = defaultdict(lambda: [0, 0])
    for k, p in enumerate(scored):
        ia, ib = p.a.extra["index"], p.b.extra["index"]
        b = label_for(p.a.n)
        diff = (Chem.MolToInchiKey(Chem.RemoveHs(mols[ia])).split("-")[0]
                != Chem.MolToInchiKey(Chem.RemoveHs(mols[ib])).split("-")[0])
        skeleton[b][0] += diff
        skeleton[b][1] += 1
        classes = set(chemistry(mols[ia])) & set(chemistry(mols[ib]))
        for e, ax in axes.items():
            sep = peaks_separable(cross_peaks(mols[ia], shifts[ia], e),
                                  cross_peaks(mols[ib], shifts[ib], e), ax)[0]
            size_power[b][e].append(bool(sep))
            for c in classes:
                chem_power[c][e].append(bool(sep))
        if (k + 1) % 2000 == 0:
            print(f"  scored {k + 1}/{len(scored)} [{time.time() - t0:.0f} s]", flush=True)

    order = [label_for(lo) for lo, _ in SIZE_BINS]
    print(f"\n{'13C res.':>8s} {'molecules':>10s} {'twin rate':>10s} {'pairs':>7s} "
          f"{'diff skel':>10s} {'1H':>6s} {'HSQC':>6s} {'COSY':>6s} {'HMBC':>6s}")
    size_rows = {}
    for b in order:
        n = len(size_power[b]["1H"])
        cells = {e: 100 * sum(size_power[b][e]) / n for e in axes} if n else {}
        rate = 100 * twin_count[b] / total[b] if total[b] else 0.0
        sk = 100 * skeleton[b][0] / skeleton[b][1] if skeleton[b][1] else 0.0
        print(f"{b:>8s} {total[b]:10d} {rate:9.2f}% {n:7d} {sk:9.0f}% "
              + " ".join(f"{cells.get(e, float('nan')):5.1f}%" for e in axes))
        size_rows[b] = {"molecules": total[b], "twin_rate_pct": round(rate, 3),
                        "pairs_scored": n, "pairs_total": len(by_bin[b]),
                        "different_skeleton_pct": round(sk, 1),
                        **{e: round(v, 2) for e, v in cells.items()}}

    print(f"\n{'chemistry':>22s} {'pairs':>7s} " + " ".join(f"{e:>6s}" for e in axes))
    chem_rows = {}
    for c in sorted(chem_power, key=lambda c: -len(chem_power[c]["1H"])):
        n = len(chem_power[c]["1H"])
        if n < 20:
            continue
        cells = {e: 100 * sum(chem_power[c][e]) / n for e in axes}
        print(f"{c:>22s} {n:7d} " + " ".join(f"{cells[e]:5.1f}%" for e in axes))
        chem_rows[c] = {"pairs": n, **{e: round(v, 2) for e, v in cells.items()}}

    args.out.write_text(json.dumps({
        "source": "GEOM-Drug summary_drugs.json; 13C and 1H predicted by the graph network",
        "threshold_ppm": args.threshold, "corpus": len(corpus), "pairs": len(pairs),
        "stereo_pairs_set_aside": 0 if args.include_stereo else len(stereo_pairs),
        "twinned_molecules": len(twinned), "by_size": size_rows,
        "by_chemistry": chem_rows}, indent=1))
    print(f"\nwritten {args.out}  [{time.time() - t0:.0f} s]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
