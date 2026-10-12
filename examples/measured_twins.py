"""Do real spectra separate twins the way the predictions say they do?

Every separation result so far compares *predicted* spectra: the twins
are found on measured 13C, but whether HSQC or HMBC tells them apart is
decided from the graph network's 1H and 13C. This asks the same question
of measured data. nmrshiftdb2 holds assigned 1H as well as 13C for a few
thousand structures, and an HSQC or HMBC peak is nothing more than a
measured proton shift paired with a measured carbon shift on a bonded, or
two-to-three-bond-distant, carbon. So for twin pairs where both molecules
are fully assigned, the whole ladder can be run on experiment alone.

Two verdicts per pair and experiment, at the same tolerance:

  measured   -- do the measured correlations differ by more than the
                prediction error?  This is what the spectrometer would show.
  predicted  -- does the graph network say they do?  This is what the
                paper's sweeps report.

Their agreement is the check. The network was trained on nmrshiftdb2, so
agreement is reported separately for pairs whose molecules were both in
the held-out test split; the split is rebuilt here and verified by the
shipped model's error on it, which is only ~1.9 ppm if it really was held
out.

Completeness matters: ``cross_peaks`` only draws peaks for atoms that have
shifts, so a missing assignment would look like a separation. Only
molecules with every carbon class and every C-bound proton class assigned
are used. Exchangeable protons are dropped, as everywhere else.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from nmrforge.ml.dataset import (
    exclude_structures,
    load_jsonl,
    parse_smiles,
    split_by_molecule,
    structure_key,
)
from nmrforge.twins import Spectrum, find_twins
from nmrforge.twins.dimensions import TOLERANCE, _classes, cross_peaks, peaks_separable

RDLogger.DisableLog("rdApp.*")
EXPERIMENTS = ("1H", "hsqc", "cosy", "hmbc")
# Spread between independent measurements of the same compound in
# nmrshiftdb2 (solvent, referencing, concentration): the tightest
# tolerance at which a measured-vs-measured difference means anything.
EXPERIMENTAL = {"13C": 0.5, "1H": 0.05}


def axes_for(t13c, t1h):
    return {"1H": (t1h,), "hsqc": (t1h, t13c), "cosy": (t1h, t1h), "hmbc": (t1h, t13c)}


def merged_molecules(records):
    """One fully assigned molecule per structure, measured 13C and 1H.

    Carbon and proton shifts often come from different records of the same
    compound, whose SMILES may number the atoms differently, so each
    record is mapped onto the first one's atoms by substructure match.
    Within a nucleus one record is used, the most complete, so values from
    different solvents are never mixed on one spectrum.
    """
    groups = defaultdict(list)
    for r in records:
        m = parse_smiles(r.smiles)
        if m is None:
            continue
        try:
            key = Chem.MolToInchiKey(Chem.RemoveHs(m))
        except Exception:
            continue
        if key:
            groups[key].append((r, m))
    out = []
    for key, items in groups.items():
        ref = items[0][1]
        best = {}
        for r, m in items:
            match = ref.GetSubstructMatch(m) if m is not ref else tuple(range(m.GetNumAtoms()))
            if len(match) != m.GetNumAtoms():
                continue
            for nuc in ("13C", "1H"):
                vals = r.shifts.get(nuc)
                if vals and len(vals) > len(best.get(nuc, {})):
                    best[nuc] = {match[int(i)]: float(v) for i, v in vals.items()}
        if "13C" not in best or "1H" not in best:
            continue
        shifts = fill_classes(ref, {**best["13C"], **best["1H"]})
        if shifts is not None:
            out.append({"key": key, "mol": ref, "shifts": shifts,
                        "smiles": items[0][0].smiles, "entry": items[0][0].entry_id})
    return out


def fill_classes(mol, shifts):
    """Give every member of a symmetry class its class mean; None if a class is unassigned."""
    rep = _classes(mol)
    classes = defaultdict(list)
    for a in mol.GetAtoms():
        i = a.GetIdx()
        if a.GetSymbol() == "C":
            classes[rep.get(i, i)].append(i)
        elif a.GetSymbol() == "H" and a.GetNeighbors()[0].GetSymbol() == "C":
            classes[rep.get(i, i)].append(i)
    out = {}
    for members in classes.values():
        vals = [shifts[i] for i in members if i in shifts]
        if not vals:
            return None
        v = float(np.mean(vals))
        out.update({i: v for i in members})
    return out


def verdicts(ma, sa, mb, sb, axes):
    return {e: bool(peaks_separable(cross_peaks(ma, sa, e), cross_peaks(mb, sb, e), axes[e])[0])
            for e in EXPERIMENTS}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/ml/nmrshiftdb_shifts.jsonl"))
    ap.add_argument("--threshold", type=float, default=TOLERANCE["13C"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, default=Path("data/measured_twins.json"))
    args = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).parent))
    from peak_count_robustness import pair_rng, rescore
    from twin_ladder import predict_shifts
    from twins_qm9 import collapse


    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    records = load_jsonl(args.data)

    # ---- the held-out split, rebuilt the way the shipped weights were trained
    from nmrforge.validate import delta50 as d50
    kept, _ = exclude_structures(records, [m.smiles for m in d50.load_molecules().values()])
    split = split_by_molecule(kept, ignore_stereo=True)
    test_keys = {structure_key(r.smiles, ignore_stereo=True) for r in split.test}

    mols = merged_molecules(records)
    print(f"{len(mols)} structures with complete measured 13C and C-H 1H", flush=True)
    pred = predict_shifts([m["mol"] for m in mols], device)

    # Which molecules were held out.  The network barely memorises -- on
    # all of nmrshiftdb2 its test error is only ~10% above its training
    # error -- so the check that this is the split it was trained on is
    # made on every 13C record, where that gap is measurable, and must
    # show the held-out part harder than the training part.
    probe = [r for r in records if "13C" in r.shifts][:20000]
    pmols = [parse_smiles(r.smiles) for r in probe]
    keep = [i for i, m in enumerate(pmols) if m is not None]
    ppred = predict_shifts([pmols[i] for i in keep], device)
    err = {True: [], False: []}
    for j, i in enumerate(keep):
        held = structure_key(probe[i].smiles, ignore_stereo=True) in test_keys
        err[held] += [abs(ppred[j][int(a)] - v) for a, v in probe[i].shifts["13C"].items()
                      if int(a) in ppred[j]]
    mae = {"held_out": float(np.mean(err[True])), "training": float(np.mean(err[False]))}
    print(f"13C MAE on nmrshiftdb2: held-out {mae['held_out']:.3f}, training "
          f"{mae['training']:.3f} ppm", flush=True)
    if not mae["held_out"] > 1.05 * mae["training"]:
        print("held-out error is not above training error: split mismatch", file=sys.stderr)
        return 1
    for m in mols:
        m["held_out"] = structure_key(m["smiles"], ignore_stereo=True) in test_keys

    corpus = []
    for j, m in enumerate(mols):
        carbons = {i: v for i, v in m["shifts"].items() if m["mol"].GetAtomWithIdx(i).GetSymbol() == "C"}
        corpus.append(Spectrum(str(j), collapse(m["mol"], carbons), smiles=m["smiles"],
                               formula=rdMolDescriptors.CalcMolFormula(Chem.RemoveHs(m["mol"])),
                               extra={"skeleton": m["key"].split("-")[0]}))
    pairs = find_twins(corpus, threshold=args.threshold,
                       require_distinct=lambda a, b: a.extra["skeleton"] != b.extra["skeleton"])
    print(f"{len(pairs)} constitutional twin pairs on measured 13C at {args.threshold} ppm", flush=True)

    tol = axes_for(TOLERANCE["13C"], TOLERANCE["1H"])
    exp_tol = axes_for(EXPERIMENTAL["13C"], EXPERIMENTAL["1H"])
    rows = []
    for p in pairs:
        a, b = int(p.a.identifier), int(p.b.identifier)
        A, B = mols[a], mols[b]
        pa = {i: v for i, v in pred[a].items() if i in A["shifts"]}
        pb = {i: v for i, v in pred[b].items() if i in B["shifts"]}
        rows.append({
            "a": A["smiles"], "b": B["smiles"], "entry_a": A["entry"], "entry_b": B["entry"],
            "n_carbon_classes": len(p.a.shifts),
            "held_out": A["held_out"] and B["held_out"],
            "measured": verdicts(A["mol"], A["shifts"], B["mol"], B["shifts"], tol),
            "measured_tight": verdicts(A["mol"], A["shifts"], B["mol"], B["shifts"], exp_tol),
            "predicted": verdicts(A["mol"], pa, B["mol"], pb, tol),
            # without peak counting (see peak_count_robustness.py)
            "measured_count_free": {
                e: rescore(cross_peaks(A["mol"], A["shifts"], e),
                           cross_peaks(B["mol"], B["shifts"], e), tol[e], (0.3,), 200,
                           pair_rng(A["smiles"], B["smiles"], e))
                for e in EXPERIMENTS},
        })

    def table(sub):
        t = {}
        for e in EXPERIMENTS:
            m = np.array([r["measured"][e] for r in sub], dtype=bool)
            q = np.array([r["predicted"][e] for r in sub], dtype=bool)
            mt = np.array([r["measured_tight"][e] for r in sub], dtype=bool)
            t[e] = {"n": len(sub),
                    "measured_separates": float(100 * m.mean()) if len(sub) else None,
                    "measured_tight_separates": float(100 * mt.mean()) if len(sub) else None,
                    "predicted_separates": float(100 * q.mean()) if len(sub) else None,
                    "agree": float(100 * (m == q).mean()) if len(sub) else None,
                    "both": int((m & q).sum()), "measured_only": int((m & ~q).sum()),
                    "predicted_only": int((~m & q).sum()), "neither": int((~m & ~q).sum())}
        return t

    report = {"threshold": args.threshold, "tolerance": TOLERANCE, "experimental": EXPERIMENTAL,
              "structures": len(mols), "mae_13c": mae, "pairs": len(rows),
              "all": table(rows), "held_out": table([r for r in rows if r["held_out"]]),
              "rows": rows}
    for name in ("all", "held_out"):
        print(f"-- {name} pairs")
        for e, t in report[name].items():
            if t["n"]:
                print(f"  {e:5s} n={t['n']:4d}  measured {t['measured_separates']:5.1f}%  "
                      f"(tight {t['measured_tight_separates']:5.1f}%)  predicted "
                      f"{t['predicted_separates']:5.1f}%  agree {t['agree']:5.1f}%  "
                      f"[both {t['both']}, measured-only {t['measured_only']}, "
                      f"predicted-only {t['predicted_only']}, neither {t['neither']}]")
    for r in rows:
        print("  " + r["a"].replace("([H])", "").replace("[H]", "") + "  vs  "
              + r["b"].replace("([H])", "").replace("[H]", ""))
        print("    " + "  ".join(f"{e}: {v['count-free']:d}/{v['dropout 0.3']:.2f}"
                                 for e, v in r["measured_count_free"].items())
              + "   (count-free / P(separated) at 30% dropout)")
    args.out.write_text(json.dumps(report, indent=1))
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
