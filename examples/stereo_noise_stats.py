"""Where the stereo-aware DFT noise comes from, as numbers the paper quotes.

Reads the ETKDG and CREST analyses of the mirror-image controls and the
GFN2 energies behind them, and writes:

  * how the ETKDG control gap tracks the difference between the two
    mirror images' lowest GFN2 energies (Spearman), and the median gap
    when the two searches agreed on the minimum and when they did not;
  * how many of the controls whose ETKDG minima disagreed CREST brought
    into agreement (examples/crest_controls.py);
  * the control gaps before and after CREST, from the DFT runs.

Mirror conformers have identical energies, so a complete search finds the
same minimum for both; a gap between them is a search failure.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HARTREE = 627.5095
AGREE = 0.1          # kcal/mol: minima closer than this count as the same


def minima(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if not r.get("summary") and r.get("ok"):
            out[r["smiles"]] = min(out.get(r["smiles"], 0.0), r["energy_gfn2"])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=Path("data"),
                    help="directory holding stereo_twins.json and stereo_twins_crest.json")
    ap.add_argument("--out", type=Path, default=Path("data/stereo_noise_stats.json"))
    args = ap.parse_args(argv)
    chosen = json.loads(Path("data/stereo_pairs.json").read_text())["chosen"]
    controls = {c["constructed_from"]: c for c in chosen if c.get("constructed_from") is not None}
    etkdg = json.loads((args.results / "stereo_twins.json").read_text())
    crest = json.loads((args.results / "stereo_twins_crest.json").read_text())
    e_min = minima(Path("data/stereo_dft.jsonl"))

    gaps, dE = [], []
    for row in etkdg["controls"]:
        c = controls[row["pair_id"]]
        if c["a"] in e_min and c["b"] in e_min and row["gap_C"] is not None:
            gaps.append(row["gap_C"])
            dE.append(abs(e_min[c["a"]] - e_min[c["b"]]) * HARTREE)
    gaps, dE = np.array(gaps), np.array(dE)
    rho = spearmanr(dE, gaps)

    # crest_controls.json was written before charged molecules were left out
    # of the stereo analysis, so apply the same scope here as stereo_twins.py
    # analyse does: a control built from a molecule with any formally charged
    # atom (zwitterions, nitro groups) is not counted.
    from rdkit import Chem

    def charged(smi: str) -> bool:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"unparsable SMILES {smi!r}")
        return any(at.GetFormalCharge() for at in mol.GetAtoms())

    # rows are matched on the control's structure, since pair numbers change
    # whenever the pair list is rebuilt; controls no longer in the list are
    # out of scope
    in_scope = {(c["a"], c["b"]) for c in controls.values()}
    cc = [r for r in json.loads(Path("data/crest_controls.json").read_text())["controls"]
          if (r["control_a"], r["control_b"]) in in_scope
          and not (charged(r["control_a"]) or charged(r["control_b"]))]
    failing = [r for r in cc if (r["etkdg_dEmin"] or 0) >= AGREE]
    fixed = [r for r in failing if r["crest_dEmin"] < 0.02]

    def summary(rep):
        g = [r["gap_C"] for r in rep["controls"] if r["gap_C"] is not None]
        return {"n": len(g), "median_C": float(np.median(g)), "max_C": float(np.max(g)),
                "within_0p1_ppm": int(sum(x < 0.1 for x in g))}

    report = {
        "agree_kcal": AGREE,
        "etkdg_gap_vs_dEmin_spearman": float(rho.statistic), "spearman_p": float(rho.pvalue),
        "n_controls_with_energies": int(len(gaps)),
        "median_gap_minima_agree": float(np.median(gaps[dE < AGREE])),
        "median_gap_minima_disagree": float(np.median(gaps[dE >= AGREE])),
        "n_minima_agree": int((dE < AGREE).sum()), "n_minima_disagree": int((dE >= AGREE).sum()),
        "crest_failing_controls": len(failing), "crest_fixed": len(fixed),
        "etkdg_controls": summary(etkdg), "crest_controls": summary(crest),
    }
    # the same controls under both samplers, so the comparison is like for like
    eg = {r["pair_id"]: r["gap_C"] for r in etkdg["controls"] if r["gap_C"] is not None}
    cg = {r["pair_id"]: r["gap_C"] for r in crest["controls"] if r["gap_C"] is not None}
    both = sorted(set(eg) & set(cg))
    report["paired"] = {
        "n": len(both),
        "etkdg_median_C": float(np.median([eg[k] for k in both])),
        "crest_median_C": float(np.median([cg[k] for k in both])),
        "etkdg_max_C": float(max(eg[k] for k in both)),
        "crest_max_C": float(max(cg[k] for k in both)),
        "improved": int(sum(cg[k] < eg[k] for k in both)),
    }
    print(json.dumps(report, indent=1))
    args.out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
