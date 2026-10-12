"""Put our fitted scaling factors next to the published ones.

A slope and intercept mean nothing on their own -- they are only
interpretable against the protocol they were fitted at and against what
other people get.  CHESHIRE publishes both for several hundred
method combinations, including the RMSD each reaches on its own test
set, so this prints ours in that company.

The comparison is honest only in one direction: a published RMSD is on
CHESHIRE's test set and ours is on a held-out split of nmrshiftdb2, so
the two columns are not the same measurement.  What they do establish is
whether our factors are in the range the field considers reasonable, and
a slope far outside it is a bug rather than a discovery.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from nmrforge.validate import cheshire


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit", type=Path,
                    default=Path("src/nmrforge/data/fitted_scaling.json"))
    ap.add_argument("--solvent", default="chloroform")
    ap.add_argument("--top", type=int, default=6)
    args = ap.parse_args(argv)

    if not cheshire.source_path().exists():
        print(f"CHESHIRE page not found at {cheshire.source_path()}", file=sys.stderr)
        return 1

    entries = cheshire.load_entries()
    print(f"CHESHIRE: {len(entries)} published entries from "
          f"{len({e.source for e in entries})} sources\n")

    ours = json.loads(args.fit.read_text())
    fits = ours.get("factors") or ours.get("fits") or ours

    for nucleus in ("1H", "13C"):
        published = cheshire.comparable(nucleus, entries=entries)
        with_rmsd = [e for e in published if e.rmsd is not None]
        if not with_rmsd:
            continue
        slopes = sorted(e.slope for e in published)
        rmsds = sorted(e.rmsd for e in with_rmsd)
        mid = rmsds[len(rmsds) // 2]

        print(f"=== {nucleus} ===")
        mine = fits.get(nucleus)
        if mine:
            print(f"  ours          slope {mine['slope']:8.4f}  "
                  f"intercept {mine['intercept']:9.4f}   ({ours.get('level', '')})")
            held = mine.get("held_out_rmsd_ppm")
            if held is not None:
                print(f"  ours          held-out RMSD {held:.4f} ppm on "
                      f"nmrshiftdb2 (a different test set -- see the docstring)")
        print(f"  published     slope {slopes[0]:8.4f} to {slopes[-1]:.4f} "
              f"over {len(published)} entries")
        print(f"  published     test-set RMSD median {mid:.4f}, "
              f"best {rmsds[0]:.4f}  ({len(with_rmsd)} entries)")
        print(f"  best {args.top} published by RMSD:")
        for e in with_rmsd[:args.top]:
            print(f"    {e.rmsd:7.4f}  slope {e.slope:8.4f}  int {e.intercept:9.4f}  "
                  f"{e.method[:44]:44s} [{e.table}]")
        if mine:
            inside = slopes[0] <= mine["slope"] <= slopes[-1]
            print(f"  our slope falls {'inside' if inside else 'OUTSIDE'} "
                  f"the published range")
        print()

    for nucleus in ("11B", "15N"):
        rows = [e for e in cheshire.comparable(nucleus, entries=entries)
                if e.rmsd is not None]
        if rows:
            print(f"{nucleus}: {len(rows)} published entries, best RMSD "
                  f"{rows[0].rmsd:.2f} ppm ({rows[0].method[:40]}) "
                  f"-- we have no factors for this nucleus yet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
