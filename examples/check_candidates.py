"""Which of my candidate structures could NMR not tell apart, and what would?

Give it the candidate structures for an unknown, as SMILES on the command
line or one per line in a file. It predicts each candidate's spectra with
the graph network, finds the pairs whose 13C spectra agree within the
prediction error (twins), and says which routine experiment first
separates each pair.

    python examples/check_candidates.py "CCOC(=O)c1[nH]c(C)c(C(=O)OCc2ccc(C)cc2)c1C" \\
        "CCOC(=O)c1c(C)[nH]c(C(=O)OCc2ccc(C)cc2)c1C" "CCCCCCO"
    python examples/check_candidates.py --file candidates.smi

Candidates with different formulas are never compared, since a mass
spectrum already tells them apart. Separation here is between predicted
spectra at the network's error, so read it as which experiment to acquire
first, not as a guarantee that it will settle the question.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from nmrforge.twins import check_candidates


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("smiles", nargs="*", help="candidate structures")
    ap.add_argument("--file", type=Path, help="one structure per line; text after a space is ignored")
    args = ap.parse_args(argv)

    candidates = list(args.smiles)
    if args.file:
        candidates += [line.split()[0] for line in args.file.read_text().splitlines()
                       if line.strip() and not line.startswith("#")]
    if len(candidates) < 2:
        ap.error("give at least two candidates")

    twins = check_candidates(candidates)
    print(f"{len(candidates)} candidates, {len(twins)} twin pair(s) at the graph network's error")
    for t in twins:
        print(f"\n  {t.a}\n  {t.b}")
        print(f"    13C spectra agree to {t.worst_13c_ppm:.2f} ppm at the worst resonance")
        for r in t.ladder:
            verdict = "separates" if r.separated else "does not separate"
            detail = f" ({r.reason})" if r.reason else ""
            print(f"    {r.experiment:5s} {verdict}{detail}")
        if t.separated_by is None:
            print("    no routine experiment separates them; consider integrals, "
                  "a long-range HMBC or an authentic sample")
    return 0


if __name__ == "__main__":
    sys.exit(main())
