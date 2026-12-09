"""HMBC and COSY against assigned correlations from NMReDATA files.

Reports recall split by how many bonds separate the correlated pair,
because that is the axis the result actually depends on: the coupling
model assigns two- and three-bond couplings from the graph, so a
four-bond correlation -- which a real HMBC does show through a
conjugated system -- has no coupling to transfer through and cannot
appear. Lumping those in with the rest would hide a documented
limitation inside an average.

Recall alone says nothing about the converse, how many of the peaks the
twin survey's graph lists predict a real spectrum shows. So for each
record it also reports precision: of the two- and three-bond correlations
the molecular graph lists among assigned atoms (by symmetry class,
exchangeable protons left out, as in the survey), how many the record
contains. A record lists what its authors assigned, so a listed peak
missing from it may be unobserved or merely unreported, and precision is
a lower bound.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

from nmrforge.validate.nmredata import iter_fixtures, resolve_labels
from nmrforge.validate.twod import score_record


def separations(record, experiment, resolved):
    """Bond separation for each assigned correlation, keyed by label pair."""
    from rdkit.Chem import rdmolops

    rd = record.molecule().rdkit_mol
    d = rdmolops.GetDistanceMatrix(rd)
    out = {}
    for c in record.by_experiment(experiment):
        if c.label_1 in resolved and c.label_2 in resolved:
            a = resolved[c.label_1][0]
            out[f"{c.label_1}/{c.label_2}"] = min(
                int(d[a, h]) for h in resolved[c.label_2])
    return out


def graph_precision(record, experiment, resolved):
    """Graph-listed 2-3-bond correlations among assigned atoms, and how many the record has."""
    from rdkit import Chem
    from rdkit.Chem import rdmolops

    mol = record.molecule().rdkit_mol
    d = rdmolops.GetDistanceMatrix(mol)
    rank = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    assigned = {i for v in resolved.values() for i in v}

    def key(a, b):
        return frozenset((rank[a], rank[b])) if experiment == "cosy" else (rank[a], rank[b])

    ref = {key(a, b) for c in record.by_experiment(experiment)
           for a in resolved.get(c.label_1, []) for b in resolved.get(c.label_2, [])}
    hs = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "H" and a.GetIdx() in assigned
          and a.GetNeighbors()[0].GetSymbol() not in ("O", "N", "S")]
    if experiment == "hmbc":
        cs = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "C" and a.GetIdx() in assigned]
        listed = {key(c, h) for c in cs for h in hs if d[c, h] in (2, 3)}
    else:
        listed = {key(i, j) for i in hs for j in hs
                  if i < j and d[i, j] in (2, 3) and rank[i] != rank[j]}
    return len(listed), len(listed & ref)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--experiments", nargs="+", default=["cosy", "hmbc"])
    ap.add_argument("--skip-known-errors", action="store_true",
                    help="drop the fixture that deliberately contains one")
    ap.add_argument("--out", type=Path, default=Path("data/twod_validation.json"))
    args = ap.parse_args(argv)

    report = {}
    for experiment in args.experiments:
        by_sep = collections.defaultdict(lambda: [0, 0])   # matched, total
        rows, seen = [], set()
        listed_tot = listed_hit = 0
        molecules = set()
        for record in iter_fixtures(experiment):
            if record.name in seen:
                continue
            seen.add(record.name)
            if args.skip_known_errors and record.has_known_error:
                continue
            score = score_record(record, experiment)
            if score.error:
                print(f"  {record.name[:40]:40s} ERROR {score.error}",
                      file=sys.stderr)
                continue
            resolved, _ = resolve_labels(record)
            seps = separations(record, experiment, resolved)
            missed = set(score.missed)
            # precision once per molecule: two encodings of one compound
            # would count its listed peaks twice
            mol_key = record.name.split("_full")[0]
            listed = in_record = None
            if mol_key not in molecules:
                molecules.add(mol_key)
                listed, in_record = graph_precision(record, experiment, resolved)
                listed_tot += listed
                listed_hit += in_record
            for label, n in seps.items():
                by_sep[n][1] += 1
                if label not in missed:
                    by_sep[n][0] += 1
            rows.append({"record": record.name, "matched": score.matched,
                         "reference": score.n_reference,
                         "known_error": record.has_known_error,
                         "graph_listed": listed, "graph_listed_in_record": in_record})
            print(f"  {record.name[:40]:40s} {score.matched:3d}/"
                  f"{score.n_reference:<3d}"
                  + ("  [file has a deliberate error]"
                     if record.has_known_error else ""))

        hit = sum(v[0] for v in by_sep.values())
        tot = sum(v[1] for v in by_sep.values())
        print(f"\n{experiment.upper()}: {hit}/{tot} overall"
              + (f" = {100 * hit / tot:.1f}%" if tot else ""))
        for n in sorted(by_sep):
            m, t = by_sep[n]
            print(f"    {n}-bond: {m:3d}/{t:<3d} = {100 * m / t:5.1f}%")
        short = sum(v[0] for k, v in by_sep.items() if k <= 3)
        short_t = sum(v[1] for k, v in by_sep.items() if k <= 3)
        if short_t:
            print(f"    within the coupling model (<=3 bonds): "
                  f"{short}/{short_t} = {100 * short / short_t:.1f}%")
        print()
        if listed_tot:
            print(f"    graph-listed 2-3-bond peaks in the records: {listed_hit}/{listed_tot}"
                  f" = {100 * listed_hit / listed_tot:.1f}%")
        report[experiment] = {
            "overall": {"matched": hit, "total": tot},
            "precision": {"graph_listed": listed_tot, "in_record": listed_hit},
            "by_separation": {str(k): {"matched": v[0], "total": v[1]}
                              for k, v in sorted(by_sep.items())},
            "records": rows,
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
