"""Build the per-atom shift dataset the delta-learning network trains on.

Reads nmrshiftdb2's assigned spectra and writes one JSON line per
molecule: a SMILES with explicit hydrogens, and the measured shift for
every atom that carries an assignment.  Atoms without one are kept in
the graph and simply left unlabelled -- they are still part of the
molecule, and the loss masks them out.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from nmrforge.ml.dataset import extract, write_jsonl


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/ml/nmrshiftdb_shifts.jsonl"))
    ap.add_argument("--source", default=None,
                    help="SD file to read; defaults to nmrshiftdb2withsignals.sd")
    ap.add_argument("--nuclei", nargs="+", default=["13C", "1H"])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)

    t0 = time.time()
    n = write_jsonl(
        extract(nuclei=tuple(args.nuclei), path=args.source, limit=args.limit),
        args.out)
    print(f"wrote {n} records to {args.out} in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
