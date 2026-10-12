"""How well each experiment tells the twenty amino-acid fragments apart.

A spectroscopy question, not a biological one: each residue type is a
small chemical fragment whose atoms have measured shift distributions,
pooled by BMRB across every deposited entry. Only those distributions
are used -- no sequences, organisms or annotations.

The spread in each distribution is *measured*: Ala C-alpha varies by
about 1.9 ppm because its chemical surroundings vary. So the confusion
here is set by chemistry, not by any prediction, which makes it a floor:
no forward map, however good, can separate two fragments whose measured
shifts overlap this much.

Absences count. Glycine has no C-beta and proline no amide proton, and an
experiment that would show a peak for one fragment and none for another
separates them outright, just as a different cross-peak count separated
small-molecule twins.

Two simplifications, stated because they matter: atoms are treated as
independent (BMRB publishes marginals, not correlations -- C-alpha and
C-beta both track secondary structure, so the true joint is narrower
along some directions and this can misstate separability either way),
and the twenty fragments get equal prior weight, so the answer is about
the spectra rather than about how common each fragment is.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

RESIDUES = ["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
            "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"]

#: what each experiment reports per fragment. Names are NMR experiments;
#: "HA" for glycine is taken from HA2.
EXPERIMENTS = {
    "1H amide":          ["H"],
    "15N":               ["N"],
    "13C-alpha":         ["CA"],
    "15N-HSQC":          ["H", "N"],
    "HNCO":              ["H", "N", "C"],
    "HNCA":              ["H", "N", "CA"],
    "13C-alpha/beta":    ["CA", "CB"],
    "HNCACB":            ["H", "N", "CA", "CB"],
    "all backbone":      ["H", "N", "CA", "CB", "C", "HA"],
}

#: experiments detected through the amide proton. A fragment without an
#: observable amide H (proline) gives no peak in them at all, so none of the
#: other atoms they list can be seen either.
AMIDE_DETECTED = {"1H amide", "15N-HSQC", "HNCO", "HNCA", "HNCACB"}


def load(path: Path, min_fraction: float = 0.05):
    rows = list(csv.DictReader(path.open()))
    table: dict[tuple[str, str], tuple[float, float, int]] = {}
    for r in rows:
        try:
            table[(r["comp_id"], r["atom_id"])] = (
                float(r["avg"]), float(r["std"] or "nan"), int(r["count"]))
        except ValueError:
            continue
    # an atom is observable for a fragment only if it is measured often;
    # proline's nine "amide proton" records are noise, not a peak
    typical = np.median([c for (_r, a), (_m, _s, c) in table.items() if a == "CA"])
    stats = {}
    for res in RESIDUES:
        for atom in {"H", "N", "CA", "CB", "C", "HA"}:
            key = (res, "HA2") if res == "GLY" and atom == "HA" else (res, atom)
            if key in table:
                mean, std, count = table[key]
                if count >= min_fraction * typical and np.isfinite(std):
                    stats[(res, atom)] = (mean, std)
    return stats


def confusion(stats, atoms, *, n=4000, extra_sigma=None, seed=0, amide_detected=False):
    """Monte-Carlo confusion under maximum likelihood with equal priors.

    A fragment the experiment cannot see gives no peak to type, so its row is
    left at zero and it counts as typed incorrectly."""
    rng = np.random.default_rng(seed)
    extra_sigma = extra_sigma or {}
    present = {r: tuple(a for a in atoms if (r, a) in stats) for r in RESIDUES}
    if amide_detected:
        present = {r: (v if (r, "H") in stats else ()) for r, v in present.items()}
    mat = np.zeros((len(RESIDUES), len(RESIDUES)))
    for i, true in enumerate(RESIDUES):
        obs_atoms = present[true]
        if not obs_atoms:
            continue
        def sd(r, a):
            return np.hypot(stats[(r, a)][1], extra_sigma.get(a[0] if a != "HA" else "H", 0.0))
        x = np.stack([rng.normal(stats[(true, a)][0], sd(true, a), n) for a in obs_atoms], 1)
        loglik = np.full((n, len(RESIDUES)), -np.inf)
        for j, cand in enumerate(RESIDUES):
            if present[cand] != obs_atoms:
                continue       # a different peak pattern is separated outright
            mu = np.array([stats[(cand, a)][0] for a in obs_atoms])
            s = np.array([sd(cand, a) for a in obs_atoms])
            loglik[:, j] = -np.sum(np.log(s) + 0.5 * ((x - mu) / s) ** 2, axis=1)
        pick = np.argmax(loglik, axis=1)
        mat[i] = np.bincount(pick, minlength=len(RESIDUES)) / n
    return mat


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stats", type=Path, default=Path("data/raw/bmrb-stats/aa_filt.csv"))
    ap.add_argument("--out", type=Path, default=Path("data/residue_confusion.json"))
    args = ap.parse_args(argv)
    if not args.stats.exists():
        print(f"no BMRB statistics at {args.stats}", file=sys.stderr)
        return 1

    stats = load(args.stats)
    report = {"residues": RESIDUES, "experiments": {}}
    print(f"{'experiment':>16s} {'correct':>8s}  most confused pairs")
    for name, atoms in EXPERIMENTS.items():
        mat = confusion(stats, atoms, amide_detected=name in AMIDE_DETECTED)
        acc = float(np.mean(np.diag(mat)))
        sym = (mat + mat.T) / 2
        np.fill_diagonal(sym, 0)
        worst = sorted(((sym[i, j], RESIDUES[i], RESIDUES[j])
                        for i in range(20) for j in range(i + 1, 20)), reverse=True)[:3]
        print(f"{name:>16s} {100 * acc:7.1f}%  "
              + ", ".join(f"{a}/{b} {100 * v:.0f}%" for v, a, b in worst))
        report["experiments"][name] = {
            "atoms": atoms, "accuracy": acc, "matrix": mat.round(4).tolist(),
            "worst_pairs": [{"a": a, "b": b, "rate": round(v, 4)} for v, a, b in worst]}

    # does the magnet matter? add an instrumental term far larger than a
    # real linewidth and see whether anything moves
    print("\nwith extra broadening added (1H ppm, 13C/15N ppm):")
    for label, extra in (("600 MHz-like", {"H": 0.003, "C": 0.01, "N": 0.02}),
                         ("benchtop-like", {"H": 0.03, "C": 0.1, "N": 0.2}),
                         ("our 1H/13C predictions", {"H": 0.134, "C": 1.344, "N": 4.04})):
        accs = {n: np.mean(np.diag(confusion(stats, a, extra_sigma=extra,
                                             amide_detected=n in AMIDE_DETECTED)))
                for n, a in EXPERIMENTS.items() if n in ("15N-HSQC", "HNCACB", "all backbone")}
        print(f"  {label:>24s}: " + ", ".join(f"{n} {100 * v:.1f}%" for n, v in accs.items()))
        report.setdefault("broadening", {})[label] = {n: float(v) for n, v in accs.items()}

    args.out.write_text(json.dumps(report, indent=1))
    print(f"\nwritten {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
