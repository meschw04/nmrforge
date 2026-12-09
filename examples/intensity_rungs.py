"""What 1D intensities add: 1H integrals and 13C DEPT multiplicity.

The twin study compared peak positions only. A 1H spectrum also measures
how many protons each signal carries, and a DEPT-edited 13C spectrum how
many protons sit on each carbon. This adds both as experiments and asks:

* how many 13C twins stay twins once DEPT multiplicity must also match,
  on nmrshiftdb2 (measured shifts) and GEOM-Drug (predicted);
* how often each experiment, including the two new ones, separates the
  constitutional twins, by size, under the counting and count-free rules;
* how many of the pairs no 2D experiment separates the new rungs catch.

1H signals closer than the 1H tolerance are grouped and their integrals
summed, since a spectrum cannot integrate signals it cannot resolve.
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

from nmrforge.ml.dataset import load_jsonl, parse_smiles
from nmrforge.twins import Spectrum, find_twins
from nmrforge.twins.dimensions import TOLERANCE, axes_for, cross_peaks, peaks_separable

RDLogger.DisableLog("rdApp.*")
EXPERIMENTS = ("13c_dept", "1H", "1h_int", "hsqc", "cosy", "hmbc")
ALLOWED = {"C", "H", "N", "O", "F", "P", "S", "Cl", "Br", "I", "Si", "B"}
SIZE_BINS = [(5, 7), (8, 10), (11, 14), (15, 20), (21, 30)]
AXES = axes_for()


def verdicts(ma, sa, mb, sb, unexplained):
    out = {}
    for e in EXPERIMENTS:
        pa, pb = cross_peaks(ma, sa, e), cross_peaks(mb, sb, e)
        out[e] = {"counted": bool(peaks_separable(pa, pb, AXES[e])[0]),
                  "count_free": bool(unexplained(pa, pb, AXES[e]) or unexplained(pb, pa, AXES[e]))}
    return out


def summarise(rows):
    n = len(rows)
    return {"pairs": n, **{e: {rule: 100 * sum(r["v"][e][rule] for r in rows) / n if n else None
                                for rule in ("counted", "count_free")} for e in EXPERIMENTS}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--results", type=Path, default=Path("data"), help="directory holding near_misses.json")
    ap.add_argument("--out", type=Path, default=Path("data/intensity_rungs.json"))
    args = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).parent))
    from find_twins import build_corpus
    from peak_count_robustness import unexplained
    from twin_ladder import predict_shifts
    from twins_qm9 import collapse

    t0 = time.time()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    report = {"tolerance": TOLERANCE, "experiments": EXPERIMENTS}

    # ---- nmrshiftdb2: twins on measured 13C; does DEPT multiplicity keep them twins?
    records = load_jsonl(Path("data/ml/nmrshiftdb_shifts.jsonl"))
    corpus = build_corpus(records)
    by_entry = {r.entry_id: r for r in records}
    pairs = find_twins(corpus, threshold=TOLERANCE["13C"],
                       require_distinct=lambda a, b: a.extra["inchikey"] != b.extra["inchikey"])
    kept, involved = 0, set()
    for p in pairs:
        ra, rb = by_entry.get(p.a.identifier), by_entry.get(p.b.identifier)
        ma, mb = parse_smiles(ra.smiles), parse_smiles(rb.smiles)
        sa = {int(i): float(v) for i, v in ra.shifts["13C"].items()}
        sb = {int(i): float(v) for i, v in rb.shifts["13C"].items()}
        if not peaks_separable(cross_peaks(ma, sa, "13c_dept"), cross_peaks(mb, sb, "13c_dept"),
                               AXES["13c_dept"])[0]:
            kept += 1
            involved |= {p.a.identifier, p.b.identifier}
    report["nmrshiftdb2"] = {"corpus": len(corpus), "twin_pairs": len(pairs),
                             "twin_pairs_with_dept": kept,
                             "twin_rate_pct_with_dept": 100 * len(involved) / len(corpus)}
    print(f"nmrshiftdb2: {len(pairs)} twin pairs on 13C, {kept} still twins with DEPT "
          f"({report['nmrshiftdb2']['twin_rate_pct_with_dept']:.2f}% of molecules) "
          f"[{time.time() - t0:.0f} s]", flush=True)

    # ---- GEOM-Drug: predicted shifts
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
    gcorpus = []
    for i, m in enumerate(mols):
        carbons = {a: v for a, v in shifts[i].items() if m.GetAtomWithIdx(a).GetSymbol() == "C"}
        if carbons:
            gcorpus.append(Spectrum(str(i), collapse(m, carbons), smiles=smiles[i],
                                    formula=rdMolDescriptors.CalcMolFormula(Chem.RemoveHs(m))))
    all_pairs = find_twins(gcorpus, threshold=TOLERANCE["13C"])
    print(f"GEOM: {len(all_pairs)} twin pairs [{time.time() - t0:.0f} s]", flush=True)

    dept_kept, dept_involved = 0, set()
    rows, by_size = [], defaultdict(list)
    for p in all_pairs:
        a, b = int(p.a.identifier), int(p.b.identifier)
        if not peaks_separable(cross_peaks(mols[a], shifts[a], "13c_dept"),
                               cross_peaks(mols[b], shifts[b], "13c_dept"), AXES["13c_dept"])[0]:
            dept_kept += 1
            dept_involved |= {a, b}
        if skeleton[a] == skeleton[b]:
            continue
        row = {"a": smiles[a], "b": smiles[b], "n": len(p.a.shifts),
               "v": verdicts(mols[a], shifts[a], mols[b], shifts[b], unexplained)}
        rows.append(row)
        for lo, hi in SIZE_BINS:
            if lo <= row["n"] <= hi:
                by_size[f"{lo}-{hi}"].append(row)
    report["GEOM-Drug"] = {
        "corpus": len(gcorpus), "twin_pairs": len(all_pairs),
        "twin_pairs_with_dept": dept_kept,
        "twin_rate_pct_with_dept": 100 * len(dept_involved) / len(gcorpus),
        "constitutional": summarise(rows),
        "by_size": {k: summarise(v) for k, v in by_size.items()},
    }
    nm = json.loads((args.results / "near_misses.json").read_text())["survivors"]
    near = {(r["a"], r["b"]) for r in nm}
    caught = {e: sum(1 for r in rows if (r["a"], r["b"]) in near and r["v"][e]["counted"])
              for e in ("1h_int", "13c_dept")}
    still = sum(1 for r in rows if (r["a"], r["b"]) in near
                and not any(r["v"][e]["counted"] for e in EXPERIMENTS))
    report["near_misses"] = {"pairs": len(near), "separated_by": caught,
                             "survive_everything": still}

    g = report["GEOM-Drug"]
    print(f"GEOM: {dept_kept}/{len(all_pairs)} twin pairs survive DEPT "
          f"({g['twin_rate_pct_with_dept']:.3f}% of molecules)")
    for e in EXPERIMENTS:
        c = g["constitutional"][e]
        print(f"  {e:9s} counted {c['counted']:5.1f}%  count-free {c['count_free']:5.1f}%")
    print(f"near misses: {report['near_misses']}")
    args.out.write_text(json.dumps(report, indent=1))
    print(f"written {args.out} [{time.time() - t0:.0f} s]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
