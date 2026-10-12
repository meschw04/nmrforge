"""Fit chemical-shift scaling factors for our own ORCA pipeline.

A scaling factor absorbs systematic error in the functional, the basis,
the solvent model, the geometry protocol *and the program*. Borrowing
one fitted for a different program does not work -- measured here, ORCA
and NWChem differ by a slope of 1.014 on carbon shielding, which over a
200 ppm range is several ppm.

So this fits our own, against experiment, end to end: curated
nmrshiftdb2 molecules, optimised and shielded exactly the way
`predict()` does it, regressed on the measured shifts.

    python examples/fit_scaling.py --pilot 12
    python examples/fit_scaling.py --n 350 --out data/scaling_fit.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

from nmrforge.engines.orca import OrcaEngine, OrcaSettings
from nmrforge.engines.parallel import compute_many
from nmrforge.validate.fitset import CurationStats, curate

ELEMENT = {"13C": "C", "1H": "H"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=350, help="molecules to fit on")
    ap.add_argument("--pilot", type=int, default=0, help="time a few, then stop")
    ap.add_argument("--functional", default="PBE0")
    ap.add_argument("--basis", default="pcSseg-2")
    ap.add_argument("--geometry", default="b3lyp/6-31G*")
    ap.add_argument("--solvent", default="chloroform")
    ap.add_argument("--holdout", type=float, default=0.3)
    ap.add_argument("--max-heavy", type=int, default=18,
                    help="raise for a more diverse delta-learning set")
    ap.add_argument("--max-rotatable", type=int, default=4)
    ap.add_argument("--source", default=None, help="which nmrshiftdb2 SDF")
    ap.add_argument("--seed", type=int, default=20260921)
    ap.add_argument("--out", type=Path, default=Path("data/scaling_fit.json"))
    args = ap.parse_args(argv)

    n_want = args.pilot or args.n
    stats = CurationStats()
    from nmrforge.validate import nmrshiftdb as _db

    pool = list(curate(
        stats=stats,
        max_heavy_atoms=args.max_heavy,
        max_rotatable_bonds=args.max_rotatable,
        path=str(_db.default_path(args.source)) if args.source else None,
    ))
    print(stats.report(), flush=True)
    random.Random(args.seed).shuffle(pool)
    entries = pool[:n_want]
    print(f"\nfitting on {len(entries)} molecules "
          f"({sum(e.n_shifts('13C') for e in entries)} 13C, "
          f"{sum(e.n_shifts('1H') for e in entries)} 1H shifts)", flush=True)

    # --- geometry -------------------------------------------------------
    t0 = time.time()
    from nmrforge.engines.geometry import optimize_many

    geo = optimize_many([e.molecule for e in entries], args.geometry,
                        solvent=args.solvent)
    optimised = [(e, g.molecule) for e, g in zip(entries, geo, strict=True)]
    fell_back = sum(1 for g in geo if g.protocol == "none")
    print(f"  {len(optimised)} geometries, {fell_back} fell back to the input "
          f"[{time.time() - t0:.0f} s]", flush=True)

    # --- shieldings ------------------------------------------------------
    t1 = time.time()
    print(f"\nshieldings at {args.functional}/{args.basis} ...", flush=True)
    nmr_engine = OrcaEngine(OrcaSettings(
        functional=args.functional, basis=args.basis, solvent=args.solvent,
        couplings=False, grid="defgrid2", aux="AutoAux", maxcore_mb=1500,
        geometry_protocol=args.geometry,
    ))
    # checkpoint as results arrive: an eight-hour run should be useful if
    # it is stopped after two, and a crash at hour seven should not cost
    # everything before it
    checkpoint = args.out.with_suffix(".partial.json")
    done_pairs: list[dict] = []

    def record(job):
        if not job.ok:
            return
        entry, mol = optimised[job.index]
        for nucleus, measured in entry.shifts.items():
            if nucleus not in ELEMENT:
                continue
            for atom, shift in measured.items():
                sigma = job.parameters.shieldings.get(atom)
                if sigma is None or atom >= mol.n_atoms:
                    continue
                if mol.symbols[atom] != ELEMENT[nucleus]:
                    continue
                done_pairs.append({"entry": entry.entry_id, "nucleus": nucleus,
                                   "atom": atom, "sigma": sigma, "delta": shift})
        if len(done_pairs) % 500 < 20:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            checkpoint.write_text(json.dumps(
                {"level": nmr_engine.settings.level_string(),
                 "geometry": args.geometry, "pairs": done_pairs}))

    nmr_jobs = compute_many(nmr_engine, [m for _e, m in optimised], on_result=record)
    checkpoint.write_text(json.dumps(
        {"level": nmr_engine.settings.level_string(), "geometry": args.geometry,
         "pairs": done_pairs}))
    print(f"  {sum(j.ok for j in nmr_jobs)}/{len(nmr_jobs)} shielded "
          f"[{time.time() - t1:.0f} s]", flush=True)

    if args.pilot:
        per = (time.time() - t0) / max(1, len(entries))
        print(f"\nPILOT: {per:.1f} s/molecule end to end -> "
              f"{per * args.n / 60:.0f} min for {args.n} molecules")
        return 0

    # --- collect (shielding, measured shift) pairs -----------------------
    from nmrforge.validate.fitset import PLAUSIBLE_SHIELDING

    data: dict[str, list[tuple[float, float]]] = {"13C": [], "1H": []}
    keys: dict[str, list[str]] = {"13C": [], "1H": []}
    discarded = 0
    for row in done_pairs:
        nucleus = row["nucleus"]
        element = ELEMENT[nucleus]
        lo, hi = PLAUSIBLE_SHIELDING.get(element, (-1e4, 1e4))
        if not (lo <= row["sigma"] <= hi):
            # a shielding outside these bounds is a broken calculation, not
            # unusual chemistry; keeping it would bend the regression
            discarded += 1
            continue
        data[nucleus].append((row["sigma"], row["delta"]))
        keys[nucleus].append(row["entry"])
    if discarded:
        print(f"\n  {discarded} points discarded as physically impossible "
              f"shieldings", flush=True)

    level = nmr_engine.settings.level_string()
    out = {"level": level, "geometry": args.geometry, "solvent": args.solvent,
           "n_molecules": len(optimised), "fits": {}}
    rng = random.Random(args.seed)
    for nucleus, pairs in data.items():
        if len(pairs) < 20:
            print(f"\n{nucleus}: only {len(pairs)} points, not fitting")
            continue
        out["fits"][nucleus] = _fit(nucleus, pairs, keys[nucleus], args.holdout, rng)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(f"\nwritten {args.out}")
    print(f"total {time.time() - t0:.0f} s")
    return 0


def _fit(nucleus, pairs, groups, holdout, rng):
    """Least squares of sigma on delta, split by *molecule* not by atom.

    Splitting by atom would leak: two carbons of the same molecule share
    its geometry and its conformational error, so a held-out atom whose
    molecule is in the training set is not really held out.
    """
    sigma = np.array([p[0] for p in pairs])
    delta = np.array([p[1] for p in pairs])
    unique = sorted(set(groups))
    rng.shuffle(unique)
    n_test = max(1, int(len(unique) * holdout))
    test_ids = set(unique[:n_test])
    is_test = np.array([g in test_ids for g in groups])

    slope, intercept = np.polyfit(delta[~is_test], sigma[~is_test], 1)
    pred = (sigma - intercept) / slope
    resid = pred - delta
    r2 = 1.0 - np.var(sigma - (slope * delta + intercept)) / np.var(sigma)

    def summarise(mask, label):
        r = resid[mask]
        return {
            "set": label, "n": int(mask.sum()),
            "mae_ppm": float(np.mean(np.abs(r))),
            "rmsd_ppm": float(np.sqrt(np.mean(r ** 2))),
            "max_ppm": float(np.max(np.abs(r))) if mask.any() else None,
        }

    result = {
        "slope": float(slope), "intercept": float(intercept),
        "r_squared": float(r2), "n_points": len(pairs),
        "n_molecules": len(unique),
        "train": summarise(~is_test, "train"),
        "test": summarise(is_test, "held-out molecules"),
    }
    t = result["test"]
    print(f"\n{nucleus}: slope {slope:+.4f}  intercept {intercept:.3f}  "
          f"r2 {r2:.4f}  ({len(pairs)} shifts, {len(unique)} molecules)")
    print(f"   held out: MAE {t['mae_ppm']:.3f}  RMSD {t['rmsd_ppm']:.3f}  "
          f"max {t['max_ppm']:.2f} ppm  (n={t['n']})")
    return result


if __name__ == "__main__":
    sys.exit(main())
