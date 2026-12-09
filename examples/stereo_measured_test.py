"""Does stereo-aware DFT pick the right diastereomer for a measured spectrum?

The stereo analysis (stereo_twins.py analyse) asks whether the *predicted*
spectra of two diastereomers differ by more than the prediction error. This
asks the question a chemist cares about: given the measured 13C (and, where
assigned, 1H) spectrum of each molecule of an nmrshiftdb2 diastereomer or
E/Z pair, does the DFT prediction for the right configuration fit it better
than the prediction for the other one?

Measured shifts are the per-atom assignments in the shift table
(examples/extract_shifts.py). Diastereomers share their constitution, so
atoms are mapped between the table's molecule and each DFT geometry by
graph matching without stereo, and every shift is averaged over the
topological symmetry classes of the graph, so that equivalent atoms (and
diastereotopic ones, which graph symmetry cannot tell apart) count once.

For each pair the right assignment is (measured A with predicted A,
measured B with predicted B) and the swapped one is the reverse. A pair is
decided correctly when the right assignment has the lower summed squared
error. The difference between the two sums is -2 * sum(dmeas * dpred) over
the shared carbons, so the rule asks only whether the predicted differences
between the diastereomers point the way the measured ones do, and an
offset common to both predictions (such as the stereo-blind learned
correction) cannot change the verdict. Two further rules are reported as
checks: the lower mean absolute error (MAE), which an offset can change,
and DP4 (Smith and Goodman, J. Am. Chem. Soc. 2010, 132, 12946), with its
published 13C parameters and its per-candidate linear scaling. Each
measured spectrum is also scored on its own by MAE. Pairs whose two
measured lists are identical cannot be decided by any method and are
reported separately, as probable duplicate depositions.

Uses the CREST DFT checkpoint and needs no new quantum chemistry.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem

PAIRS = Path("data/stereo_pairs.json")
CHECKPOINT = Path("data/stereo_dft_crest.jsonl")
TABLE = Path("data/ml/nmrshiftdb_shifts.jsonl")
NUCLEUS = {"C": "13C", "H": "1H"}
# DP4's Student t error model for scaled shifts (Smith and Goodman 2010)
DP4 = {"13C": (2.306, 11.38), "1H": (0.185, 14.18)}
CLEAR = {"13C": 1.0, "1H": 0.1}   # a pair whose measured spectra differ clearly


def charged(smi: str) -> bool:
    return any(a.GetFormalCharge() for a in Chem.MolFromSmiles(smi).GetAtoms())


def ensemble_shifts(rows, factors):
    """Boltzmann-averaged shifts for both DFT maps, as stereo_twins.py analyse computes them."""
    from nmrforge.core.conformers import boltzmann_weights
    from nmrforge.core.molecule import Molecule
    from nmrforge.engines.base import NMRParameters
    from nmrforge.engines.delta import DeltaEngine

    class _Stored:
        def __init__(self, params):
            self.params = params

        def available(self):
            return True

        def compute(self, molecule, **_):
            return self.params

    mol = Chem.MolFromMolBlock(rows[0]["molblock"], removeHs=False)
    w = boltzmann_weights(np.array([r["energy_gfn2"] for r in rows]))
    sym = [a.GetSymbol() for a in mol.GetAtoms()]
    keys = set.intersection(*(set(r["shieldings"]) for r in rows))
    keys -= {str(a.GetIdx()) for a in mol.GetAtoms() if a.GetSymbol() == "H"
             and a.GetNeighbors()[0].GetSymbol() in ("O", "N", "S")}
    sigma = {int(k): float(sum(wi * r["shieldings"][k] for wi, r in zip(w, rows, strict=True)))
             for k in keys}
    scaled = {}
    for i, s in sigma.items():
        f = factors.get(NUCLEUS.get(sym[i], ""))
        if f:
            scaled[i] = (s - f["intercept"]) / f["slope"]
    wrapped = Molecule(symbols=sym, coords=mol.GetConformer().GetPositions(), rdkit_mol=mol, name="m")
    base = NMRParameters(molecule=wrapped, shieldings=sigma, shifts={},
                         j_matrix=np.zeros((len(sym), len(sym))))
    base.level = rows[0]["level"]
    corrected = dict(DeltaEngine(_Stored(base), couplings_from_increments=False).compute(wrapped).shifts)
    for i, v in scaled.items():
        corrected.setdefault(i, v)
    return mol, {"DFT + scaling": scaled, "DFT + learned correction": corrected}


def class_means(mol, values: dict[int, float], element: str) -> dict[int, float]:
    """Average per-atom values over topological symmetry classes (no stereo)."""
    flat = Chem.Mol(mol)
    Chem.RemoveStereochemistry(flat)
    rank = list(Chem.CanonicalRankAtoms(flat, breakTies=False))
    acc = defaultdict(list)
    for i, v in values.items():
        if mol.GetAtomWithIdx(i).GetSymbol() == element:
            acc[rank[i]].append(v)
    return {r: float(np.mean(v)) for r, v in acc.items()}


def to_frame(query, target, values: dict[int, float]) -> dict[int, float]:
    """Carry per-atom values from ``query``'s atom order to ``target``'s."""
    flat_q, flat_t = Chem.Mol(query), Chem.Mol(target)
    Chem.RemoveStereochemistry(flat_q)
    Chem.RemoveStereochemistry(flat_t)
    match = flat_t.GetSubstructMatch(flat_q)
    if len(match) != query.GetNumAtoms():
        raise ValueError("constitutions differ")
    return {match[i]: v for i, v in values.items()}


def mae(meas: dict[int, float], pred: dict[int, float]) -> float | None:
    common = [k for k in meas if k in pred]
    return float(np.mean([abs(meas[k] - pred[k]) for k in common])) if common else None


def dp4_log_likelihood(meas: dict[int, float], pred: dict[int, float], nuc: str) -> float:
    """DP4 log likelihood of one measured spectrum given one candidate's prediction."""
    from scipy.stats import t as student

    keys = [k for k in meas if k in pred]
    x = np.array([pred[k] for k in keys])
    y = np.array([meas[k] for k in keys])
    if len(keys) >= 3 and x.std() > 0:
        slope, intercept = np.polyfit(y, x, 1)   # DP4 scales each candidate against experiment
        x = (x - intercept) / slope
    sigma, nu = DP4[nuc]
    return float(np.sum(student.logsf(np.abs(x - y) / sigma, nu)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("data/stereo_measured_test.json"))
    args = ap.parse_args(argv)

    factors = json.loads(Path("src/nmrforge/data/fitted_scaling.json").read_text())["factors"]
    table = {}
    for line in TABLE.read_text().splitlines():
        d = json.loads(line)
        table.setdefault(d["smiles"], d)
    ens, finished = defaultdict(list), {}
    for line in CHECKPOINT.read_text().splitlines():
        r = json.loads(line)
        if r.get("summary"):
            finished[r["smiles"]] = r.get("ok", False)
        elif r.get("ok"):
            ens[r["smiles"]].append(r)

    params = Chem.SmilesParserParams()
    params.removeHs = False
    pairs = [r for r in json.loads(PAIRS.read_text())["chosen"]
             if r["source"] == "nmrshiftdb2" and r["kind"] in ("diastereomers", "E/Z")
             and not (charged(r["a"]) or charged(r["b"]))]
    rows, skipped = [], []
    for r in pairs:
        a, b = r["a"], r["b"]
        if not all(finished.get(s) and ens.get(s) for s in (a, b)):
            skipped.append({"pair_id": r["pair_id"], "reason": "no CREST DFT"})
            continue
        if a not in table or b not in table:
            skipped.append({"pair_id": r["pair_id"], "reason": "no assigned shifts"})
            continue
        # frame: the DFT geometry of A; everything is mapped onto its atom order
        mol_a, pred_a = ensemble_shifts(ens[a], factors)
        mol_b, pred_b = ensemble_shifts(ens[b], factors)
        tab_a = Chem.MolFromSmiles(table[a]["smiles"], params)
        tab_b = Chem.MolFromSmiles(table[b]["smiles"], params)
        row = {"pair_id": r["pair_id"], "kind": r["kind"], "n_carbon_classes": r["n"],
               "solvent_a": table[a]["solvent"], "solvent_b": table[b]["solvent"], "nuclei": {}}
        for nuc, el in (("13C", "C"), ("1H", "H")):
            ma = table[a]["shifts"].get(nuc)
            mb = table[b]["shifts"].get(nuc)
            if not ma or not mb:
                continue
            meas_a = class_means(mol_a, to_frame(tab_a, mol_a, {int(k): v for k, v in ma.items()}), el)
            meas_b = class_means(mol_a, to_frame(tab_b, mol_a, {int(k): v for k, v in mb.items()}), el)
            common = sorted(set(meas_a) & set(meas_b))
            meas_a = {k: meas_a[k] for k in common}
            meas_b = {k: meas_b[k] for k in common}
            identical = all(abs(meas_a[k] - meas_b[k]) < 1e-6 for k in common)
            entry = {"atoms": len(common), "identical_measured": identical,
                     "measured_max_diff": float(max(abs(meas_a[k] - meas_b[k]) for k in common))}
            for name in pred_a:
                pa = class_means(mol_a, pred_a[name], el)
                pb = class_means(mol_a, to_frame(mol_b, mol_a, pred_b[name]), el)
                right = (mae(meas_a, pa), mae(meas_b, pb))
                swapped = (mae(meas_a, pb), mae(meas_b, pa))
                dm = np.array([meas_a[k] - meas_b[k] for k in common if k in pa and k in pb])
                dp = np.array([pa[k] - pb[k] for k in common if k in pa and k in pb])
                big = np.abs(dm) >= (0.5 if nuc == "13C" else 0.05)
                dot = float(np.sum(dm * dp))
                ll_right = dp4_log_likelihood(meas_a, pa, nuc) + dp4_log_likelihood(meas_b, pb, nuc)
                ll_swap = dp4_log_likelihood(meas_a, pb, nuc) + dp4_log_likelihood(meas_b, pa, nuc)
                # the ceiling: DP4 if each prediction equalled its measurement exactly
                ideal_right = dp4_log_likelihood(meas_a, meas_a, nuc) + dp4_log_likelihood(meas_b, meas_b, nuc)
                ideal_swap = dp4_log_likelihood(meas_a, meas_b, nuc) + dp4_log_likelihood(meas_b, meas_a, nuc)
                entry[name] = {
                    "mae_right": right, "mae_swapped": swapped,
                    "pair_correct": dot > 0,      # lower summed squared error
                    "pair_correct_mae": (right[0] + right[1]) < (swapped[0] + swapped[1]),
                    "dp4_p_right": float(1 / (1 + np.exp(np.clip(ll_swap - ll_right, -700, 700)))),
                    "dp4_ceiling_p_right": float(1 / (1 + np.exp(np.clip(ideal_swap - ideal_right, -700, 700)))),
                    "a_correct": right[0] < swapped[0], "b_correct": right[1] < swapped[1],
                    "predicted_max_diff": float(np.max(np.abs(dp))) if dp.size else None,
                    "diff_correlation": (float(np.corrcoef(dm, dp)[0, 1])
                                         if dp.size > 2 and dm.std() > 0 and dp.std() > 0 else None),
                    "sign_agreement_large": (float(np.mean(np.sign(dm[big]) == np.sign(dp[big])))
                                             if big.any() else None),
                    "n_large": int(big.sum()),
                }
            row["nuclei"][nuc] = entry
        rows.append(row)

    summary = {}
    for nuc in ("13C", "1H"):
        for name in ("DFT + scaling", "DFT + learned correction"):
            for kind in ("diastereomers", "E/Z"):
                es = [(r, r["nuclei"][nuc]) for r in rows if nuc in r["nuclei"] and r["kind"] == kind]
                live = [e for _, e in es if not e["identical_measured"]]
                if not es:
                    continue
                spectra = [x for e in live for x in (e[name]["a_correct"], e[name]["b_correct"])]
                cors = [e[name]["diff_correlation"] for e in live if e[name]["diff_correlation"] is not None]
                signs = [e[name]["sign_agreement_large"] for e in live
                         if e[name]["sign_agreement_large"] is not None]
                gaps = [abs(sum(e[name]["mae_right"]) - sum(e[name]["mae_swapped"])) / 2 for e in live]
                summary[f"{nuc} | {name} | {kind}"] = {
                    "pairs": len(es), "identical_measured": len(es) - len(live),
                    "pairs_decidable": len(live),
                    "pairs_correct": sum(e[name]["pair_correct"] for e in live),
                    "pairs_correct_mae": sum(e[name]["pair_correct_mae"] for e in live),
                    "pairs_clear": sum(e["measured_max_diff"] >= CLEAR[nuc] for e in live),
                    "pairs_clear_correct": sum(e[name]["pair_correct"] for e in live
                                               if e["measured_max_diff"] >= CLEAR[nuc]),
                    "dp4_max_p_right": max((e[name]["dp4_p_right"] for e in live), default=None),
                    "dp4_min_p_right": min((e[name]["dp4_p_right"] for e in live), default=None),
                    "dp4_pairs_favour_right": sum(e[name]["dp4_p_right"] > 0.5 for e in live),
                    "dp4_ceiling_pairs_above_0.95": sum(e[name]["dp4_ceiling_p_right"] > 0.95 for e in live),
                    "dp4_ceiling_median": (float(np.median([e[name]["dp4_ceiling_p_right"] for e in live]))
                                           if live else None),
                    "dp4_pairs_confident": sum(max(e[name]["dp4_p_right"], 1 - e[name]["dp4_p_right"]) > 0.95
                                               for e in live),
                    "spectra_correct": sum(spectra), "spectra": len(spectra),
                    # how strongly the prediction prefers one assignment: the
                    # difference in mean MAE between the right and swapped ones
                    "median_assignment_gap": float(np.median(gaps)) if gaps else None,
                    "pairs_assignment_gap_below_0.05": int(sum(g < 0.05 for g in gaps)),
                    "median_diff_correlation": float(np.median(cors)) if cors else None,
                    "median_sign_agreement_large": float(np.median(signs)) if signs else None,
                    "median_measured_max_diff": float(np.median([e["measured_max_diff"] for e in live]))
                    if live else None,
                    "median_predicted_max_diff": float(np.median(
                        [e[name]["predicted_max_diff"] for e in live])) if live else None,
                }
    for k, v in summary.items():
        print(f"{k:55s} {v['pairs_correct']:2d}/{v['pairs_decidable']:2d} pairs, "
              f"{v['spectra_correct']:2d}/{v['spectra']:2d} spectra  "
              f"(identical {v['identical_measured']})  r(dmeas,dpred) median "
              f"{v['median_diff_correlation']}  max diff meas/pred "
              f"{v['median_measured_max_diff']}/{v['median_predicted_max_diff']}")
    print(f"skipped: {skipped}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "rows": rows, "skipped": skipped}, indent=1))
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
