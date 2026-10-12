"""Do experiments beyond the standard ladder separate the near misses?

The 20 GEOM-Drug constitutional twin pairs that 1H, HSQC, COSY and HMBC all
fail to separate are tested with experiments that trace connectivity more
directly: 1H with integrals, DEPT, H2BC (two-bond H-C only), a long-range
HMBC tuned to reach four bonds, and INADEQUATE (directly bonded 13C-13C
pairs). Each is scored under the counting and count-free rules. Shifts come
from the graph network, as in the rest of the GEOM analysis.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import nmrforge as nf
from nmrforge.twins.dimensions import axes_for, cross_peaks, peaks_separable

EXTRA = ("1h_int", "13c_dept", "h2bc", "hmbc_lr", "inadequate")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=Path("data"), help="directory holding near_misses.json")
    ap.add_argument("--out", type=Path, default=Path("data/near_miss_rungs.json"))
    args = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).parent))
    from peak_count_robustness import unexplained

    survivors = json.loads((args.results / "near_misses.json").read_text())["survivors"]
    axes = axes_for()
    rows = []
    for r in survivors:
        a, b = nf.parameters(r["a"], level="graph"), nf.parameters(r["b"], level="graph")
        v = {}
        for e in EXTRA:
            pa = cross_peaks(a.molecule.rdkit_mol, a.shifts, e)
            pb = cross_peaks(b.molecule.rdkit_mol, b.shifts, e)
            v[e] = {"counted": bool(peaks_separable(pa, pb, axes[e])[0]),
                    "count_free": bool(unexplained(pa, pb, axes[e]) or unexplained(pb, pa, axes[e]))}
        rows.append({"a": r["a"], "b": r["b"], "tanimoto": r["tanimoto"], "formula": r["formula"],
                     "n_carbon_resonances": r["n_carbon_resonances"], "verdicts": v})
    tally = {e: {rule: sum(x["verdicts"][e][rule] for x in rows) for rule in ("counted", "count_free")}
             for e in EXTRA}
    survive = sum(1 for x in rows if not any(x["verdicts"][e]["counted"] for e in EXTRA))
    report = {"pairs": len(rows), "separated": tally, "survive_all_extra_counted": survive,
              "rows": rows}
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps({"separated": tally, "survive": survive}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
