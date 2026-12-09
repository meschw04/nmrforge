"""Does an experiment that separates two predictions also identify the molecule?

The twin analyses call a pair *separated* by an experiment when the two
candidates' predicted peak lists differ by more than the prediction error
(Eq. 1 of the paper). A chemist faces a different question: given one
measured spectrum, which candidate's prediction does it match? This
simulates that question.

For each GEOM-Drug constitutional twin pair (the 497 pairs of
near_misses.json), each molecule in turn plays the unknown. Its "measured"
shifts are its own predicted shifts plus Gaussian error, drawn once per
symmetry class and nucleus with a standard deviation chosen so that the
mean absolute error equals the stated error (sigma = MAE * sqrt(pi / 2)).
The measured peak list is then compared with both candidates' predicted
lists, and the candidate at the smaller distance is chosen (a tie counts
one half). Two distances, as in the paper:

  counted     Eq. (1): a different number of peaks rules a candidate out,
              otherwise the bottleneck matching distance in tolerances
  count-free  the larger of the two directed nearest-peak distances
              (Hausdorff), which never looks at counts

Also recorded is how often the right candidate itself lies more than one
tolerance from the measurement, which is how often the separation
criterion, applied to a measurement, would wrongly rule out the truth.

Two error levels: the DELTA50 errors used as tolerances throughout
(1.344 / 0.134 ppm), and the per-atom errors on held-out nmrshiftdb2
molecules (examples/heldout_errors.py).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger

from nmrforge.twins.dimensions import TOLERANCE, _bottleneck, _classes, cross_peaks

RDLogger.DisableLog("rdApp.*")
EXPERIMENTS = ("1H", "hsqc", "cosy", "hmbc")


def axes(tc, th):
    return {"1H": (th,), "hsqc": (th, tc), "cosy": (th, th), "hmbc": (th, tc)}


def scaled(x, y, tol):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return np.max(np.abs(x[:, None, :] - y[None, :, :]) / np.asarray(tol), axis=-1)


def counted_distance(obs, cand, tol) -> float:
    if len(obs) != len(cand):
        return float("inf")
    if not obs:
        return 0.0
    return float(_bottleneck(scaled(obs, cand, tol)))


def free_distance(obs, cand, tol) -> float:
    if not obs or not cand:
        return 0.0 if not obs and not cand else float("inf")
    c = scaled(obs, cand, tol)
    return float(max(c.min(axis=1).max(), c.min(axis=0).max()))


def noisy(mol, shifts, sigma, rng):
    """Per-atom shifts with one error per symmetry class and nucleus."""
    rep = _classes(mol)
    draw: dict[int, float] = {}
    out = {}
    for i, v in shifts.items():
        el = mol.GetAtomWithIdx(i).GetSymbol()
        r = rep.get(i, i)
        if r not in draw:
            draw[r] = rng.normal(0.0, sigma[el])
        out[i] = v + draw[r]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pairs", type=Path, default=Path("data/near_misses.json"))
    ap.add_argument("--heldout", type=Path, default=Path("data/heldout_errors.json"))
    ap.add_argument("--draws", type=int, default=20, help="simulated measurements per molecule")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, default=Path("data/identification_test.json"))
    args = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).parent))
    from twin_ladder import predict_shifts

    t0 = time.time()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    rows = json.loads(args.pairs.read_text())["rows"]
    smiles = sorted({s for r in rows for s in (r["a"], r["b"])})
    mols = [Chem.AddHs(Chem.MolFromSmiles(s)) for s in smiles]
    index = {s: k for k, s in enumerate(smiles)}
    shifts = predict_shifts(mols, device)
    print(f"{len(rows)} pairs, {len(mols)} molecules predicted [{time.time() - t0:.0f} s]", flush=True)

    held = json.loads(args.heldout.read_text())["graph network, its test split"]
    levels = {"DELTA50 error": (TOLERANCE["13C"], TOLERANCE["1H"]),
              "held-out nmrshiftdb2 error": (held["13C"]["mae_ppm"], held["1H"]["mae_ppm"])}
    pred = {}
    for k, m in enumerate(mols):
        for e in EXPERIMENTS:
            pred[k, e] = cross_peaks(m, shifts[k], e)

    report = {"pairs": len(rows), "draws_per_molecule": args.draws, "levels": {}}
    rng = np.random.default_rng(args.seed)
    for name, (ec, eh) in levels.items():
        sigma = {"C": ec * np.sqrt(np.pi / 2), "H": eh * np.sqrt(np.pi / 2)}
        tol = axes(TOLERANCE["13C"], TOLERANCE["1H"])   # the comparison keeps the paper's tolerance
        score = {e: {"counted": 0.0, "count_free": 0.0, "truth_beyond_tolerance": 0} for e in EXPERIMENTS}
        trials = 0
        for r in rows:
            ka, kb = index[r["a"]], index[r["b"]]
            for truth, other in ((ka, kb), (kb, ka)):
                for _ in range(args.draws):
                    meas = noisy(mols[truth], shifts[truth], sigma, rng)
                    trials += 1
                    for e in EXPERIMENTS:
                        obs = cross_peaks(mols[truth], meas, e)
                        for rule, dist in (("counted", counted_distance), ("count_free", free_distance)):
                            d_right = dist(obs, pred[truth, e], tol[e])
                            d_wrong = dist(obs, pred[other, e], tol[e])
                            score[e][rule] += 1.0 if d_right < d_wrong else 0.5 if d_right == d_wrong else 0.0
                            if rule == "counted" and d_right > 1.0:
                                score[e]["truth_beyond_tolerance"] += 1
        report["levels"][name] = {
            "mae_ppm": {"13C": ec, "1H": eh}, "trials": trials,
            "identified_pct": {e: {rule: round(100 * score[e][rule] / trials, 2)
                                   for rule in ("counted", "count_free")} for e in EXPERIMENTS},
            "truth_beyond_tolerance_pct": {e: round(100 * score[e]["truth_beyond_tolerance"] / trials, 2)
                                           for e in EXPERIMENTS}}
        print(f"{name}: " + "  ".join(
            f"{e} {report['levels'][name]['identified_pct'][e]['counted']:5.1f}/"
            f"{report['levels'][name]['identified_pct'][e]['count_free']:5.1f}%" for e in EXPERIMENTS)
            + f"  [{time.time() - t0:.0f} s]", flush=True)

    sep = {e: {rule: round(100 * np.mean([r["experiments"][e][rule] for r in rows]), 2)
               for rule in ("counted", "count_free")} for e in EXPERIMENTS}
    report["separated_pct"] = sep
    args.out.write_text(json.dumps(report, indent=1))
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
