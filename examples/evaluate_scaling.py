"""Evaluate our fitted scaling factors on DELTA50's measured shifts.

Our factors were fitted on nmrshiftdb2 and validated on a held-out split
of the same source. That answers "does the fit generalise within
nmrshiftdb2", not "is it good by the standards of the field". DELTA50 is
the independent check: fifty carefully measured molecules that the
literature uses, with published factors of its own to compare against.

The geometry protocol is deliberately ours (GFN2), not DELTA50's, because
a scaling factor is only valid for the protocol it was fitted with --
using their geometries with our factors would measure a mismatch we have
already documented.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from nmrforge.core.conformers import fast_exchange_groups
from nmrforge.core.molecule import from_smiles
from nmrforge.engines.geometry import optimize_many
from nmrforge.engines.orca import OrcaEngine, OrcaSettings
from nmrforge.engines.parallel import compute_many
from nmrforge.validate import delta50 as d50


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--functional", default="PBE0")
    ap.add_argument("--basis", default="pcSseg-2")
    ap.add_argument("--geometry", default="gfn2")
    ap.add_argument("--solvent", default="chloroform")
    # the factors the package actually ships, not a leftover fit artefact.
    # These disagreed: an older file in data/ carried a 1H slope of -1.1406
    # against the shipped -1.0653, and evaluating against it understated DFT
    # on protons by nearly a factor of two.
    ap.add_argument("--fit", type=Path,
                    default=Path("src/nmrforge/data/fitted_scaling.json"))
    ap.add_argument("--out", type=Path, default=Path("data/delta50_evaluation.json"))
    ap.add_argument("--cores", type=int, default=None,
                    help="cores to use; leave unset to take the machine")
    args = ap.parse_args(argv)

    fit = json.loads(args.fit.read_text())
    if "fits" not in fit:            # the shipped file calls them "factors"
        fit = {**fit, "fits": fit.get("factors", {})}
    print(f"evaluating factors fitted at {fit['level']}", flush=True)

    molecules = d50.load_molecules()
    measured = {nuc: d50.experimental_shifts(nuc) for nuc in ("13C", "1H")}
    print(f"  DELTA50: {len(molecules)} molecules, "
          f"{sum(len(v) for v in measured['13C'].values())} 13C and "
          f"{sum(len(v) for v in measured['1H'].values())} 1H measured shifts",
          flush=True)

    # name -> compound_id, so the workbook and the structure list line up
    by_name = {m.name.strip().lower(): cid for cid, m in molecules.items()}

    t0 = time.time()
    wanted = []
    for nucleus in ("13C",):
        for name in measured[nucleus]:
            cid = by_name.get(name.strip().lower())
            if cid and cid not in [w[0] for w in wanted]:
                wanted.append((cid, name))
    print(f"  matched {len(wanted)} compounds by name", flush=True)

    mols = []
    for cid, _name in wanted:
        try:
            mols.append(from_smiles(molecules[cid].smiles, name=cid))
        except Exception:
            mols.append(None)
    pairs = [(c, m) for (c, _n), m in zip(wanted, mols, strict=True) if m is not None]

    geo = optimize_many([m for _c, m in pairs], args.geometry, solvent=args.solvent,
                        workers=args.cores)
    optimised = [(c, g.molecule) for (c, _m), g in zip(pairs, geo, strict=True)]

    engine = OrcaEngine(OrcaSettings(
        functional=args.functional, basis=args.basis, solvent=args.solvent,
        couplings=False, grid="defgrid2", aux="AutoAux", maxcore_mb=1500,
        geometry_protocol=args.geometry,
    ))
    jobs = compute_many(engine, [m for _c, m in optimised], cores=args.cores)
    print(f"  {sum(j.ok for j in jobs)}/{len(jobs)} shielded [{time.time()-t0:.0f} s]",
          flush=True)

    results = {}
    for nucleus, element in (("13C", "C"), ("1H", "H")):
        f = fit["fits"].get(nucleus)
        if not f:
            continue
        errs, names, dropped, per_molecule = [], [], [], []
        for (cid, mol), job in zip(optimised, jobs, strict=True):
            if not job.ok:
                continue
            name = molecules[cid].name
            exp = measured[nucleus].get(name) or measured[nucleus].get(name.strip())
            if not exp:
                continue
            # The workbook lists one shift per resonance, so symmetry-related
            # atoms appear once: benzene is one line, not six.  Collapsing our
            # per-atom shieldings onto the graph's equivalence classes is what
            # makes the two lists the same kind of object.  Scaling is linear,
            # so averaging shieldings and averaging shifts agree.
            representative = {}
            for group in fast_exchange_groups(mol):
                for atom in group:
                    representative[atom] = group[0]
            classes: dict[int, list[float]] = {}
            for i in range(mol.n_atoms):
                if mol.symbols[i] != element or i not in job.parameters.shieldings:
                    continue
                classes.setdefault(representative.get(i, i), []).append(
                    job.parameters.shieldings[i])
            theirs = sorted(exp.values())
            ours = sorted((float(np.mean(v)) - f["intercept"]) / f["slope"]
                          for v in classes.values())
            if len(theirs) != len(ours):
                dropped.append(f"{name} ({len(ours)} computed vs {len(theirs)} measured)")
                continue
            errs.extend(abs(np.array(ours) - np.array(theirs)))
            names.append(name)
            # per-atom shieldings as well as the collapsed comparison, so a
            # delta-learning model -- which needs a baseline for every atom,
            # not one per resonance -- can be scored on this same set without
            # the DFT having to be run again
            per_molecule.append({"name": name, "compound_id": cid,
                                 "smiles": molecules[cid].smiles,
                                 "measured": theirs, "computed": ours,
                                 "shieldings": {str(i): float(v) for i, v
                                                in job.parameters.shieldings.items()},
                                 "symbols": list(mol.symbols)})
        if dropped:
            print(f"  {nucleus}: {len(dropped)} molecules could not be lined up: "
                  + "; ".join(dropped[:6])
                  + (" ..." if len(dropped) > 6 else ""), flush=True)
        if errs:
            e = np.array(errs)
            results[nucleus] = {
                "n_shifts": len(e), "n_molecules": len(names),
                "n_unmatched_molecules": len(dropped),
                "mae_ppm": float(e.mean()), "rmsd_ppm": float(np.sqrt((e**2).mean())),
                "max_ppm": float(e.max()),
                # kept per molecule so another method can be scored on exactly
                # this subset rather than on whatever it happens to match
                "per_molecule": per_molecule,
            }
            print(f"\n  {nucleus} on DELTA50: MAE {e.mean():.3f}  "
                  f"RMSD {np.sqrt((e**2).mean()):.3f}  max {e.max():.2f} ppm "
                  f"({len(e)} shifts, {len(names)} molecules)")

    out = {"fit_level": fit["level"], "evaluated_at": engine.settings.level_string(),
           "results": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(f"\nwritten {args.out}   total {time.time()-t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
