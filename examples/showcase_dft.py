"""Corrected-DFT shifts for the showcase molecule, caryophyllene oxide.

DFT with the learned correction (the "delta" level) on a GFN2 conformer
ensemble, stored so the showcase figure can compare it with the graph
network against the measured assignments. Couplings at this level come from
the same increments as the graph network, so only shifts are stored.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import nmrforge as nf
from nmrforge.validate.nmredata import read_records

FIXTURE = Path("tests/fixtures/nmredata/caryophyllene_oxide_full_assignments_hasError__compound1.nmredata.sdf")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--conformers", type=int, default=8)
    ap.add_argument("--nprocs", type=int, default=32)
    ap.add_argument("--out", type=Path, default=Path("data/showcase_delta.json"))
    args = ap.parse_args(argv)
    mol = read_records(FIXTURE)[0].molecule()
    t0 = time.time()
    p = nf.parameters(mol, level="delta", conformers=args.conformers, nprocs=args.nprocs)
    args.out.write_text(json.dumps({
        "level": "delta", "conformers": args.conformers, "seconds": round(time.time() - t0),
        "shifts": {str(a): float(v) for a, v in p.shifts.items()}}, indent=1))
    print(f"written {args.out} [{time.time() - t0:.0f} s]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
