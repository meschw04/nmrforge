"""Where does NMR become confusion-limited, and which mode rescues it?

Two questions an experimentalist would actually ask:

* **At what size do molecules stop being separable** by the spectra we
  can predict? The twin rate as a function of carbon count answers that
  directly, and it is the point past which more resolution does not help
  because the limit is the forward map rather than the spectrometer.
* **Which experiment is worth the magnet time, for which chemistry?**
  Separating power per experiment, split by the kind of molecule, says
  where HMBC earns its hours and where it does not.

Everything is thresholded at this package's own prediction error, so a
"twin" is a pair we cannot currently tell apart, not a pair that is
physically isospectral.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from nmrforge.ml.dataset import load_jsonl, parse_smiles
from nmrforge.twins import find_twins
from nmrforge.twins.dimensions import TOLERANCE, cross_peaks, peaks_separable

RDLogger.DisableLog("rdApp.*")

SIZE_BINS = [(1, 4), (5, 7), (8, 10), (11, 14), (15, 20), (21, 999)]


def chemistry(mol) -> list[str]:
    """Coarse classes a chemist would recognise. A molecule can be several."""
    heavy = Chem.RemoveHs(mol)
    carbons = [a for a in heavy.GetAtoms() if a.GetSymbol() == "C"]
    if not carbons:
        return ["no carbon"]
    out = []
    aromatic = sum(1 for a in carbons if a.GetIsAromatic()) / len(carbons)
    if aromatic > 0.5:
        out.append("aromatic-rich")
    elif aromatic == 0:
        out.append("fully saturated")
    hetero = sum(1 for a in heavy.GetAtoms() if a.GetSymbol() in ("N", "O", "S"))
    if hetero / len(carbons) > 0.5:
        out.append("heteroatom-rich")
    if heavy.HasSubstructMatch(Chem.MolFromSmarts("[CX3](=O)[NX3]")):
        out.append("amide / peptide-like")
    if heavy.HasSubstructMatch(Chem.MolFromSmarts("[CX3]=[OX1]")):
        out.append("carbonyl")
    if rdMolDescriptors.CalcNumRings(heavy) >= 3:
        out.append("polycyclic")
    return out or ["other"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path,
                    default=Path("data/ml/nmrshiftdb_shifts.jsonl"))
    ap.add_argument("--threshold", type=float, default=2.226,
                    help="13C error to treat as indistinguishable; the "
                         "default is our DFT+scaling error on DELTA50")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-pairs", type=int, default=6000)
    ap.add_argument("--include-stereo", action="store_true",
                    help="also score same-skeleton pairs, which a stereo-blind "
                         "forward map cannot separate by construction")
    ap.add_argument("--predicted-carbons", action="store_true",
                    help="build the 2D peak lists from predicted 13C, not the measured "
                         "13C the twins were found on; for testing the forward map itself "
                         "(the stereo-blindness check), not the experiments")
    ap.add_argument("--out", type=Path, default=Path("data/twin_chemistry.json"))
    args = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).parent))
    from find_twins import build_corpus, with_measured
    from twin_ladder import predict_shifts

    corpus = build_corpus(load_jsonl(args.data))
    print(f"corpus: {len(corpus)} measured 13C spectra", flush=True)

    # Constitutional twins only, unless asked. The forward map has no
    # stereochemistry in its features, so two stereoisomers get the same
    # predicted spectrum in every experiment and no choice of experiment
    # can separate them. Counting them measured the predictor's
    # stereo-blindness, not the experiments: on nmrshiftdb2 at 2.226 ppm
    # the predicted HMBC separated 1 of 150 same-skeleton pairs, which are
    # more than half the pairs (data/twin_chemistry_stereo_2p226.json).
    def distinct(a, b):
        if a.extra["inchikey"] == b.extra["inchikey"]:
            return False
        if args.include_stereo:
            return True
        return a.extra["inchikey"].split("-")[0] != b.extra["inchikey"].split("-")[0]

    pairs = find_twins(corpus, threshold=args.threshold, require_distinct=distinct)
    print(f"13C twins at {args.threshold:.3f} ppm: {len(pairs)} pairs\n", flush=True)

    # --- twin rate by size, over the whole corpus ---------------------
    twinned = {s.identifier for p in pairs for s in (p.a, p.b)}
    by_size_total: dict[tuple, int] = defaultdict(int)
    by_size_twin: dict[tuple, int] = defaultdict(int)
    for s in corpus:
        for lo, hi in SIZE_BINS:
            if lo <= s.n <= hi:
                by_size_total[(lo, hi)] += 1
                if s.identifier in twinned:
                    by_size_twin[(lo, hi)] += 1
                break

    print("confusion as a function of size (13C peaks per molecule):")
    print(f"{'carbons':>12s} {'molecules':>10s} {'with a twin':>12s} {'rate':>8s}")
    size_report = {}
    for b in SIZE_BINS:
        tot = by_size_total[b]
        if not tot:
            continue
        rate = 100 * by_size_twin[b] / tot
        label = f"{b[0]}-{b[1]}" if b[1] < 999 else f"{b[0]}+"
        print(f"{label:>12s} {tot:10d} {by_size_twin[b]:12d} {rate:7.2f}%")
        size_report[label] = {"molecules": tot, "twinned": by_size_twin[b],
                              "rate_pct": round(rate, 3)}

    # --- separating power, by size and by chemistry --------------------
    pairs = pairs[:args.max_pairs]
    mols, index, spectra = [], {}, []
    for p in pairs:
        for s in (p.a, p.b):
            if s.identifier not in index:
                m = parse_smiles(s.smiles)
                if m is None:
                    continue
                index[s.identifier] = len(mols)
                mols.append(m)
                spectra.append(s)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"\npredicting shifts for {len(mols)} molecules ...", flush=True)
    # carbons from measurement, protons from the network: the pairs are
    # twins on measured 13C, and predicted 13C would let the network's
    # error separate them
    shifts = predict_shifts(mols, device)
    if not args.predicted_carbons:
        shifts = [with_measured(s, sp) for s, sp in zip(shifts, spectra, strict=True)]

    axes = {"1H": (TOLERANCE["1H"],),
            "hsqc": (TOLERANCE["1H"], TOLERANCE["13C"]),
            "cosy": (TOLERANCE["1H"], TOLERANCE["1H"]),
            "hmbc": (TOLERANCE["1H"], TOLERANCE["13C"])}

    size_power: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: defaultdict(list))
    chem_power: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: defaultdict(list))
    # same vs different skeleton: the stereo-blindness check, only
    # meaningful with --include-stereo
    skel_power: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: defaultdict(list))
    for p in pairs:
        if p.a.identifier not in index or p.b.identifier not in index:
            continue
        ia, ib = index[p.a.identifier], index[p.b.identifier]
        label = next((f"{lo}-{hi}" if hi < 999 else f"{lo}+"
                      for lo, hi in SIZE_BINS if lo <= p.a.n <= hi), "?")
        classes = set(chemistry(mols[ia])) & set(chemistry(mols[ib]))
        for e, ax in axes.items():
            sep = peaks_separable(cross_peaks(mols[ia], shifts[ia], e),
                                  cross_peaks(mols[ib], shifts[ib], e), ax)[0]
            size_power[label][e].append(bool(sep))
            for c in classes:
                chem_power[c][e].append(bool(sep))
            same = p.a.extra["inchikey"].split("-")[0] == p.b.extra["inchikey"].split("-")[0]
            skel_power["same skeleton" if same else "different skeleton"][e].append(bool(sep))

    def table(title, data, key_order=None):
        print(f"\n{title}")
        print(f"{'':>22s} {'pairs':>6s} " + " ".join(f"{e:>7s}" for e in axes))
        rows = {}
        for k in (key_order or sorted(data)):
            if k not in data:
                continue
            n = len(data[k]["1H"])
            if n < 20:
                continue
            cells = {e: 100 * sum(data[k][e]) / n for e in axes}
            print(f"{k:>22s} {n:6d} "
                  + " ".join(f"{cells[e]:6.1f}%" for e in axes))
            rows[k] = {"pairs": n, **{e: round(cells[e], 2) for e in axes}}
        return rows

    order = [f"{lo}-{hi}" if hi < 999 else f"{lo}+" for lo, hi in SIZE_BINS]
    size_rows = table("separating power by molecule size (% of twins broken)",
                      size_power, order)
    chem_rows = table("separating power by chemistry", chem_power)
    skel_rows = table("separating power by skeleton", skel_power)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(
        {"threshold_ppm": args.threshold, "corpus": len(corpus),
         "pairs": len(pairs), "twin_rate_by_size": size_report,
         "separating_power_by_size": size_rows,
         "separating_power_by_chemistry": chem_rows,
         "separating_power_by_skeleton": skel_rows,
         "include_stereo": args.include_stereo,
         "carbons": "predicted" if args.predicted_carbons else "measured"}, indent=1))
    print(f"\nwritten {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
