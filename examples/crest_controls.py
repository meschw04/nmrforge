"""Does CREST find the conformers the ETKDG search missed?

The matched enantiomer controls showed that stereo-aware DFT noise is a
conformer-search failure: when the two mirror-image searches found the
same global minimum the 13C gap was 0.2 ppm (median), when one missed it,
2.8 ppm (Spearman 0.87 between the gap and the difference in minima).
Mirror conformers have identical energies, so with a complete search both
minima would coincide exactly.

This runs CREST on both molecules of every control, at the level the
ETKDG ensembles were optimised at (GFN2, ALPB chloroform), and asks two
things with no DFT at all:

  * do the two mirror-image CREST searches now agree on the minimum?
  * is CREST's minimum below the one ETKDG found, i.e. did ETKDG miss it?

Conformers whose stereochemistry changed are discarded, as in the DFT
pipeline.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")
HARTREE = 627.5095
HERE = Path(__file__).resolve().parents[1]


def search(smiles: str, threads: int, workdir: str) -> dict:
    sys.path.insert(0, str(HERE / "examples"))
    from stereo_twins import stereo_preserved

    from nmrforge.core.conformers import crest_ensemble
    from nmrforge.core.molecule import from_smiles

    t0 = time.time()
    mol = from_smiles(smiles, name="crest")
    try:
        ens = crest_ensemble(mol, method="gfn2", solvent="chloroform", nprocs=threads,
                             keep_dir=workdir, timeout=6 * 3600)
    except Exception as exc:
        return {"smiles": smiles, "ok": False, "error": str(exc)[:200]}
    energies, rejected = [], 0
    for c in ens.conformers:
        if stereo_preserved(c.molecule, smiles):
            energies.append(c.energy)
        else:
            rejected += 1
    return {"smiles": smiles, "ok": bool(energies), "n": len(energies), "rejected": rejected,
            "emin": min(energies) if energies else None, "seconds": time.time() - t0}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--scratch", type=Path, default=Path(os.environ.get("NMRFORGE_SCRATCH", "/tmp"))
                    / "nmrforge_crest_controls")
    ap.add_argument("--out", type=Path, default=Path("data/crest_controls.json"))
    args = ap.parse_args(argv)

    chosen = json.loads(Path("data/stereo_pairs.json").read_text())["chosen"]
    controls = [c for c in chosen if c.get("constructed_from") is not None]
    gaps = {c["pair_id"]: c["gap_C"]
            for c in json.loads(Path("data/stereo_twins.json").read_text())["controls"]}
    etkdg = {}
    for line in Path("data/stereo_dft.jsonl").read_text().splitlines():
        r = json.loads(line)
        if not r.get("summary") and r.get("ok"):
            etkdg[r["smiles"]] = min(etkdg.get(r["smiles"], 0.0), r["energy_gfn2"])

    done = {}
    if args.out.exists():
        done = {r["smiles"]: r for r in json.loads(args.out.read_text())["searches"] if r.get("ok")}
    todo = sorted({s for c in controls for s in (c["a"], c["b"])} - set(done))
    print(f"{len(controls)} controls, {len(todo)} CREST searches to run", flush=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(search, s, args.threads, str(args.scratch / f"s{k:03d}"))
                   for k, s in enumerate(todo)]
        for f in futures:
            r = f.result()
            done[r["smiles"]] = r
            print(f"  {'ok ' if r['ok'] else 'ERR'} {r.get('n', 0):3d} conformers "
                  f"{r.get('seconds', 0):6.0f} s  {r['smiles'][:60]}", flush=True)

    rows = []
    for c in controls:
        ra, rb = done.get(c["a"], {}), done.get(c["b"], {})
        if not (ra.get("ok") and rb.get("ok")):
            continue
        row = {"pair_id": c["constructed_from"], "control_a": c["a"], "control_b": c["b"],
               "etkdg_gap_C": gaps.get(c["constructed_from"]),
               "etkdg_dEmin": abs(etkdg[c["a"]] - etkdg[c["b"]]) * HARTREE
               if c["a"] in etkdg and c["b"] in etkdg else None,
               "crest_dEmin": abs(ra["emin"] - rb["emin"]) * HARTREE,
               "etkdg_above_crest": max(etkdg[s] - done[s]["emin"] for s in (c["a"], c["b"])
                                        if s in etkdg) * HARTREE}
        rows.append(row)
        print(f"  pair {row['pair_id']:3d}  ETKDG dEmin {row['etkdg_dEmin'] or 0:5.2f}  "
              f"CREST dEmin {row['crest_dEmin']:5.2f}  ETKDG worse by up to "
              f"{row['etkdg_above_crest']:5.2f} kcal/mol   (ETKDG 13C gap {row['etkdg_gap_C'] or 0:.2f})")
    args.out.write_text(json.dumps({"searches": list(done.values()), "controls": rows}, indent=1))
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
