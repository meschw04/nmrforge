"""Twin rates for every experiment, by tolerance and by size, and how similar twins are.

Extends the 13C twin census in three directions the paper needs:

* twins defined on 1H alone (C-bound protons, the ones assigned in
  practice), against tolerance, beside the 13C rate;
* the share of molecules that still have a constitutional twin after each
  further experiment (DEPT, 1H with integrals, HSQC, COSY, HMBC), at each
  tolerance scale, which is the twin rate "for" that experiment;
* the same at the nominal tolerance by number of 13C resonances;
* Morgan-fingerprint (radius 2, 2048 bits) Tanimoto similarity of twin pairs
  against same-formula pairs that are not twins.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

from nmrforge.twins import Spectrum, find_twins
from nmrforge.twins.dimensions import TOLERANCE, axes_for, cross_peaks, peaks_separable

RDLogger.DisableLog("rdApp.*")
ALLOWED = {"C", "H", "N", "O", "F", "P", "S", "Cl", "Br", "I", "Si", "B"}
MODES = ("13c_dept", "1H", "1h_int", "hsqc", "cosy", "hmbc")
SCALES = (0.5, 0.75, 1.0, 1.5, 2.0)
SIZE_BINS = [(5, 7), (8, 10), (11, 14), (15, 20), (21, 30), (31, 999)]
C13_GRID = (0.25, 0.5, 0.75, 1.0, 1.158, 1.344, 1.5, 2.0, 2.226, 2.5, 3.0)
H1_GRID = (0.02, 0.04, 0.064, 0.081, 0.1, 0.134, 0.17, 0.2, 0.25, 0.3)


def bin_of(n):
    for lo, hi in SIZE_BINS:
        if lo <= n <= hi:
            return f"{lo}-{hi}" if hi < 999 else f"{lo}+"
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, default=Path("data/twin_rates_by_mode.json"))
    args = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).parent))
    from twin_ladder import predict_shifts
    from twins_qm9 import collapse

    t0 = time.time()
    rng = random.Random(0)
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
    formula = [rdMolDescriptors.CalcMolFormula(Chem.RemoveHs(m)) for m in mols]
    print(f"{len(mols)} molecules predicted [{time.time() - t0:.0f} s]", flush=True)

    c13, h1 = [], []
    n_res = {}
    for i, m in enumerate(mols):
        carbons = {a: v for a, v in shifts[i].items() if m.GetAtomWithIdx(a).GetSymbol() == "C"}
        protons = {a: v for a, v in shifts[i].items() if m.GetAtomWithIdx(a).GetSymbol() == "H"
                   and m.GetAtomWithIdx(a).GetNeighbors()[0].GetSymbol() == "C"}
        if carbons:
            c13.append(Spectrum(str(i), collapse(m, carbons), smiles=smiles[i], formula=formula[i]))
            n_res[i] = len(c13[-1].shifts)
        if protons:
            h1.append(Spectrum(str(i), collapse(m, protons), smiles=smiles[i], formula=formula[i]))
    n = len(c13)

    def constitutional(a, b):
        return skeleton[int(a.identifier)] != skeleton[int(b.identifier)]

    report = {"corpus": n, "tolerance": TOLERANCE}
    report["c13_rate"] = {}
    report["h1_rate"] = {}
    for tol in C13_GRID:
        pairs = find_twins(c13, threshold=tol, require_distinct=constitutional)
        mol_set = {s.identifier for p in pairs for s in (p.a, p.b)}
        report["c13_rate"][str(tol)] = {"pairs": len(pairs), "pct": 100 * len(mol_set) / n}
    for tol in H1_GRID:
        pairs = find_twins(h1, threshold=tol, require_distinct=constitutional)
        mol_set = {s.identifier for p in pairs for s in (p.a, p.b)}
        report["h1_rate"][str(tol)] = {"pairs": len(pairs), "pct": 100 * len(mol_set) / len(h1)}
    print(f"rates against tolerance done [{time.time() - t0:.0f} s]", flush=True)

    # survivors of each experiment, at each tolerance scale
    report["mode_rate_by_scale"] = {}
    nominal_pairs = None
    for k in SCALES:
        tol = {key: k * v for key, v in TOLERANCE.items()}
        axes = axes_for(tol)
        pairs = find_twins(c13, threshold=tol["13C"], require_distinct=constitutional)
        if k == 1.0:
            nominal_pairs = pairs
        surviving = {"13C": set()} | {e: set() for e in MODES} | {"all": set()}
        for p in pairs:
            a, b = int(p.a.identifier), int(p.b.identifier)
            surviving["13C"] |= {a, b}
            sep = {}
            for e in MODES:
                sep[e] = peaks_separable(cross_peaks(mols[a], shifts[a], e, cluster_ppm=tol["1H"]),
                                         cross_peaks(mols[b], shifts[b], e, cluster_ppm=tol["1H"]),
                                         axes[e])[0]
                if not sep[e]:
                    surviving[e] |= {a, b}
            if not any(sep.values()):
                surviving["all"] |= {a, b}
        report["mode_rate_by_scale"][str(k)] = {e: 100 * len(v) / n for e, v in surviving.items()}
        print(f"  scale {k}: " + " ".join(f"{e} {100 * len(v) / n:.3f}%" for e, v in surviving.items()),
              flush=True)

    # by size, nominal tolerance
    axes = axes_for()
    by_size = defaultdict(lambda: defaultdict(set))
    totals = defaultdict(int)
    for r in n_res.values():
        b = bin_of(r)
        if b:
            totals[b] += 1
    for p in nominal_pairs:
        a, b = int(p.a.identifier), int(p.b.identifier)
        for idx in (a, b):
            bb = bin_of(n_res[idx])
            if bb:
                by_size[bb]["13C"].add(idx)
        for e in MODES:
            if not peaks_separable(cross_peaks(mols[a], shifts[a], e), cross_peaks(mols[b], shifts[b], e),
                                   axes[e])[0]:
                for idx in (a, b):
                    bb = bin_of(n_res[idx])
                    if bb:
                        by_size[bb][e].add(idx)
    report["mode_rate_by_size"] = {
        b: {"molecules": totals[b], **{e: 100 * len(by_size[b][e]) / totals[b]
                                        for e in ("13C",) + MODES}}
        for b in totals}

    # similarity of twins against same-formula non-twins
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = {}

    def fp(i):
        if i not in fps:
            fps[i] = fpgen.GetFingerprint(Chem.RemoveHs(mols[i]))
        return fps[i]

    twin_sim = [DataStructs.TanimotoSimilarity(fp(int(p.a.identifier)), fp(int(p.b.identifier)))
                for p in nominal_pairs]
    twin_keys = {frozenset((p.a.identifier, p.b.identifier)) for p in nominal_pairs}
    groups = defaultdict(list)
    for s in c13:
        groups[(s.formula, len(s.shifts))].append(int(s.identifier))
    pool = [g for g in groups.values() if len(g) > 1]
    base = []
    while len(base) < 20000 and pool:
        g = rng.choice(pool)
        a, b = rng.sample(g, 2)
        if skeleton[a] != skeleton[b] and frozenset((str(a), str(b))) not in twin_keys:
            base.append(DataStructs.TanimotoSimilarity(fp(a), fp(b)))
    report["tanimoto"] = {
        "fingerprint": "Morgan, radius 2, 2048 bits, heavy atoms",
        "twins": twin_sim, "non_twins_same_formula_and_count": base,
        "twins_median": float(np.median(twin_sim)), "non_twins_median": float(np.median(base)),
    }
    print(f"Tanimoto median: twins {np.median(twin_sim):.2f}, same-formula non-twins "
          f"{np.median(base):.2f}")
    args.out.write_text(json.dumps(report))
    print(f"written {args.out} [{time.time() - t0:.0f} s]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
