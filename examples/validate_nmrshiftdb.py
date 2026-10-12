"""Score shift prediction against nmrshiftdb2's measured, assigned spectra.

Every signal is tied to a specific atom, so predictions are compared atom
by atom with no matching step to get wrong. This tests the *parameter*
side of the pipeline -- the complement to the GISSMO benchmark, which
tests the spin dynamics with the parameters taken as given.

    python examples/validate_nmrshiftdb.py --limit 2000
    python examples/validate_nmrshiftdb.py --limit 5000 --solvent CDCl3
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from nmrforge.engines.empirical import EmpiricalEngine
from nmrforge.validate import nmrshiftdb as db


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--solvent", default=None, help="e.g. CDCl3")
    ap.add_argument("--nucleus", default="13C", choices=["13C", "1H"])
    ap.add_argument("--max-atoms", type=int, default=120)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    engine = EmpiricalEngine()
    element = {"13C": "C", "1H": "H"}[args.nucleus]

    errors: list[float] = []
    per_record: list[tuple[str, float, int]] = []
    by_env: dict[str, list[float]] = defaultdict(list)
    mult_right = mult_total = 0
    skipped = 0
    t0 = time.time()

    stream = db.iter_records(
        nuclei=[args.nucleus], limit=args.limit, solvent=args.solvent
    )
    for k, rec in enumerate(stream, 1):
        mol = rec.molecule
        if mol.n_atoms > args.max_atoms:
            skipped += 1
            continue
        measured = rec.shifts(args.nucleus)
        if not measured:
            continue
        try:
            pred = engine.compute(mol)
        except Exception:
            skipped += 1
            continue

        # multiplicity: does our bond perception agree with theirs?
        if args.nucleus == "13C":
            rd = mol.rdkit_mol
            for atom, n_h in rec.attached_protons().items():
                if atom >= mol.n_atoms:
                    continue
                a = rd.GetAtomWithIdx(atom)
                ours = sum(1 for nb in a.GetNeighbors() if nb.GetSymbol() == "H")
                ours += a.GetTotalNumHs()
                mult_total += 1
                mult_right += int(ours == n_h)

        local: list[float] = []
        for atom, shift in measured.items():
            if atom >= mol.n_atoms or mol.symbols[atom] != element:
                continue
            if atom not in pred.shifts:
                continue
            e = abs(pred.shifts[atom] - shift)
            errors.append(e)
            local.append(e)
            by_env[_environment(mol, atom)].append(e)
        if local:
            per_record.append((rec.entry_id, float(np.mean(local)), len(local)))
        if k % 500 == 0:
            print(f"  {k:5d} records   {len(errors):7d} atoms   "
                  f"MAE {np.mean(errors):6.3f} ppm   [{time.time() - t0:.0f} s]",
                  flush=True)

    if not errors:
        print("no comparable atoms found")
        return 1

    e = np.array(errors)
    print(f"\n=== {args.nucleus} against nmrshiftdb2 "
          f"({args.solvent or 'all solvents'}) ===")
    print(f"  {len(per_record)} molecules, {len(e)} assigned atoms, "
          f"{skipped} skipped, {time.time() - t0:.0f} s")
    print(f"  MAE      {e.mean():7.3f} ppm")
    print(f"  median   {np.median(e):7.3f} ppm")
    print(f"  RMSE     {np.sqrt((e ** 2).mean()):7.3f} ppm")
    for q in (0.5, 0.75, 0.9, 0.95, 0.99):
        print(f"  {int(q * 100):>3d}th pct {np.quantile(e, q):7.3f} ppm")
    print(f"  worst    {e.max():7.3f} ppm")

    if mult_total:
        print(f"\n  attached-proton count agrees with nmrshiftdb2's "
              f"multiplicity letter on {mult_right / mult_total:.2%} of "
              f"{mult_total} carbons")
        print("  (a pure structure-perception check -- no shift model involved)")

    print("\n  by chemical environment:")
    for env, vals in sorted(by_env.items(), key=lambda kv: -len(kv[1]))[:10]:
        v = np.array(vals)
        print(f"    {env:<22} n={len(v):6d}   MAE {v.mean():6.2f}   "
              f"median {np.median(v):6.2f} ppm")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["entry_id", "mae_ppm", "n_atoms"])
            w.writerows(per_record)
        print(f"\n  per-molecule errors written to {args.out}")
    return 0


def _environment(mol, atom: int) -> str:
    """A coarse label for where a carbon sits, to see where error concentrates."""
    rd = mol.rdkit_mol
    a = rd.GetAtomWithIdx(atom)
    if a.GetSymbol() != "C":
        return a.GetSymbol()
    if a.GetIsAromatic():
        return "aromatic C"
    hetero = [nb.GetSymbol() for nb in a.GetNeighbors() if nb.GetSymbol() not in ("C", "H")]
    double_o = any(
        b.GetBondTypeAsDouble() == 2.0 and b.GetOtherAtom(a).GetSymbol() == "O"
        for b in a.GetBonds()
    )
    if double_o:
        return "carbonyl"
    if any(b.GetBondTypeAsDouble() == 3.0 for b in a.GetBonds()):
        return "sp C"
    if any(b.GetBondTypeAsDouble() == 2.0 for b in a.GetBonds()):
        return "sp2 C"
    if hetero:
        return f"sp3 C-{sorted(hetero)[0]}"
    return "sp3 C"


if __name__ == "__main__":
    sys.exit(main())
