"""Check our carbon-carbon couplings against published DFT for strychnine.

One-bond JCC is what INADEQUATE and ADEQUATE key on, and nothing in the
test suite exercised it on a molecule larger than a few atoms. Buevich,
Williamson and Martin tabulate a full calculated JCC matrix for
strychnine (J. Nat. Prod. 2014, doi:10.1021/np500445s), which gives an
independent DFT to compare our Ramsey terms against.

The comparison is deliberately assignment-free. Mapping the paper's atom
numbering onto ours is a problem in its own right, and guessing it is
how a comparison ends up measuring nothing. Instead the one-bond
couplings are compared as a sorted multiset: every C-C bond contributes
one, the skeleton fixes how many there are, and their values are what
the experiment would resolve. It cannot tell us that a particular bond
is right, only that the distribution is.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from nmrforge.core.molecule import from_smiles
from nmrforge.engines.geometry import optimize
from nmrforge.engines.orca import OrcaEngine, OrcaSettings
from nmrforge.validate import adequate

STRYCHNINE = "C1CN2CC3=CCOC4CC(=O)N5C6C4C3CC2C61c1ccccc15"


def bonded_pairs(mol, elements: set[str]):
    """Directly bonded atom pairs whose two elements are the ones wanted."""
    rd = mol.rdkit_mol
    out = []
    for b in rd.GetBonds():
        i, k = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if {rd.GetAtomWithIdx(i).GetSymbol(),
                rd.GetAtomWithIdx(k).GetSymbol()} == elements:
            out.append((i, k))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--basis", default="pcSseg-1",
                    help="pcSseg-2 is better for couplings and far slower")
    ap.add_argument("--functional", default="PBE0")
    ap.add_argument("--nprocs", type=int, default=56)
    ap.add_argument("--geometry", default="gfn2")
    ap.add_argument("--kind", default="JCC", choices=("JCC", "JCH"),
                    help="JCH is what HSQC and HMBC rest on")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    t0 = time.time()
    mol = from_smiles(STRYCHNINE, name="strychnine")
    print(f"strychnine: {mol.n_atoms} atoms, "
          f"{sum(1 for s in mol.symbols if s == 'C')} carbons", flush=True)

    opt = optimize(mol, args.geometry)
    mol = opt.molecule
    print(f"geometry done [{time.time() - t0:.0f} s]", flush=True)

    elements = {"JCC": {"C"}, "JCH": {"C", "H"}}[args.kind]
    pair = ("C", "C") if args.kind == "JCC" else ("C", "H")
    args.out = args.out or Path(f"data/{args.kind.lower()}_strychnine.json")

    engine = OrcaEngine(OrcaSettings(
        functional=args.functional, basis=args.basis, solvent="chloroform",
        couplings=True, coupling_pairs=[pair],
        coupling_r_threshold=3.0, grid="defgrid2", aux="AutoAux",
        maxcore_mb=2500, nprocs=args.nprocs, geometry_protocol=args.geometry,
    ))
    params = engine.compute(mol)
    print(f"couplings done [{time.time() - t0:.0f} s]", flush=True)

    j = params.j_matrix
    ours = sorted(abs(float(j[i, k])) for i, k in bonded_pairs(mol, elements))

    tables = adequate.load_tables()
    published = next((t for t in tables
                      if t.molecule == "Strychnine" and t.kind == args.kind), None)
    if published is None:
        print(f"no published {args.kind} table in data/raw/papers", file=sys.stderr)
        return 1
    # the table prints both triangles, so each bond appears twice
    theirs = sorted({tuple(sorted(k)): abs(v)
                     for k, v in published.one_bond.items()}.values())

    print(f"\none-bond {args.kind}, ours {len(ours)} bonds, "
          f"published {len(theirs)}")
    print(f"  ours      min {min(ours):5.1f}  median {np.median(ours):5.1f}  "
          f"max {max(ours):5.1f} Hz")
    print(f"  published min {min(theirs):5.1f}  median {np.median(theirs):5.1f}  "
          f"max {max(theirs):5.1f} Hz")

    n = min(len(ours), len(theirs))
    a, b = np.array(ours[-n:]), np.array(theirs[-n:])
    print(f"\ncomparing the {n} largest of each, in order:")
    print(f"  mean |difference| {np.abs(a - b).mean():.2f} Hz")
    print(f"  correlation       {np.corrcoef(a, b)[0, 1]:.4f}")

    args.out.write_text(json.dumps(
        {"level": engine.settings.level_string(), "ours_hz": ours,
         "published_hz": theirs,
         "mean_abs_difference_hz": float(np.abs(a - b).mean()),
         "correlation": float(np.corrcoef(a, b)[0, 1])}, indent=1))
    print(f"\nwritten {args.out}   total {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
