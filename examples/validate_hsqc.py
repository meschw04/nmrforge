"""Does the HSQC simulation put a cross peak on every assigned C-H pair?

Given measured 1H and 13C assignments from nmrshiftdb2, simulate the
HSQC with real spin dynamics and count the expected cross peaks it
reproduces. This is the check behind using graph-derived cross-peak lists
for HSQC in the twin study; it isolates the simulator from shift error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from nmrforge.validate.hsqc import iter_references, score_hsqc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--out", type=Path, default=Path("data/hsqc_validation.json"))
    args = ap.parse_args(argv)

    scores = [score_hsqc(ref) for ref in iter_references(limit=args.limit)]
    ok = [s for s in scores if not s.error]
    expected = sum(s.n_expected for s in ok)
    matched = sum(s.matched for s in ok)
    report = {
        "molecules": len(scores), "errors": len(scores) - len(ok),
        "expected": expected, "matched": matched,
        "complete_molecules": sum(s.matched == s.n_expected for s in ok),
        # Unassigned cross peaks. They are H-H relay: 3J(HH) evolving in the
        # INEPT delays puts ~1% of a cross peak, antiphase, on the
        # neighbouring carbon's protons. Real, weak, and cancelled by any
        # linewidth near J (see tests/test_twod_validation.py).
        "unassigned_relay_peaks": sum(s.spurious for s in ok),
        "mae_h_ppm": float(np.mean([s.mae_h_ppm for s in ok if s.mae_h_ppm is not None])),
        "mae_c_ppm": float(np.mean([s.mae_c_ppm for s in ok if s.mae_c_ppm is not None])),
    }
    print(json.dumps(report, indent=1))
    args.out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
