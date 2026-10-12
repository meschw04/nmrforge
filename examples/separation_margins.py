"""How far beyond the tolerance each experiment separates a twin pair.

A separation rate says how often an experiment clears the bar; a margin says
by how much. For every GEOM-Drug constitutional twin pair whose two peak
lists have the same length, the worst-matched peak distance is expressed in
units of the prediction tolerance (above one means separated). An experiment
that separates by many tolerances cannot owe its rate to where the tolerance
was drawn. Also reports how the mirror-image control noise of the
stereo-aware pipeline grows with molecular flexibility.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=Path("data"),
                    help="directory holding near_misses.json and the stereo results")
    ap.add_argument("--out", type=Path, default=Path("data/separation_margins.json"))
    args = ap.parse_args(argv)
    rows = json.loads((args.results / "near_misses.json").read_text())["rows"]
    report = {"margins": {}}
    for e in ("1H", "hsqc", "cosy", "hmbc"):
        w = [r["experiments"][e]["worst_tolerances"] for r in rows]
        eq = np.array([x for x in w if x is not None])
        report["margins"][e] = {
            "equal_count_pairs": int(len(eq)), "count_differs": int(sum(x is None for x in w)),
            "median_tolerances": float(np.median(eq)),
            "share_above_2_pct": float(100 * np.mean(eq > 2)),
            "share_above_5_pct": float(100 * np.mean(eq > 5)),
        }
    report["control_noise_vs_flexibility"] = {}
    for name, f in (("etkdg", "stereo_twins.json"), ("crest", "stereo_twins_crest.json")):
        c = [x for x in json.loads((args.results / f).read_text())["controls"] if x["gap_C"] is not None]
        rho_rot = spearmanr([x["rotatable"] for x in c], [x["gap_C"] for x in c])
        rho_heavy = spearmanr([x["heavy_atoms"] for x in c], [x["gap_C"] for x in c])
        report["control_noise_vs_flexibility"][name] = {
            "n": len(c), "rho_rotatable": float(rho_rot.statistic), "p_rotatable": float(rho_rot.pvalue),
            "rho_heavy_atoms": float(rho_heavy.statistic), "p_heavy_atoms": float(rho_heavy.pvalue)}
    # the same controls under both conformer searches, both nuclei
    runs = {name: {x["pair_id"]: x for x in json.loads((args.results / f).read_text())["controls"]}
            for name, f in (("etkdg", "stereo_twins.json"), ("crest", "stereo_twins_crest.json"))}
    shared = sorted(k for k in set(runs["etkdg"]) & set(runs["crest"])
                    if all(runs[m][k][g] is not None for m in runs for g in ("gap_C", "gap_H")))
    report["shared_controls"] = {
        m: {"n": len(shared),
            "median_13C": float(np.median([runs[m][k]["gap_C"] for k in shared])),
            "median_1H": float(np.median([runs[m][k]["gap_H"] for k in shared])),
            "above_13C_error": int(sum(runs[m][k]["gap_C"] > 1.158 for k in shared)),
            "above_1H_error": int(sum(runs[m][k]["gap_H"] > 0.064 for k in shared))}
        for m in runs}
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
