"""Validate the spin-dynamics engine against the whole GISSMO library.

GISSMO's spin Hamiltonians are refined against experiment, so simulating
them and comparing with GISSMO's own spectrum tests the engine with the
parameter problem removed. Nothing else in the pipeline is exercised: if
this disagrees, the spin dynamics are wrong.

    python examples/validate_gissmo.py --limit 100
    python examples/validate_gissmo.py --all --jobs 8
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from nmrforge.validate import gissmo


def one(entry_id: str, max_spins: int):
    try:
        entry = gissmo.fetch(entry_id)
    except Exception as exc:
        c = gissmo.Comparison(entry_id, "", 0, 0, 0.0)
        c.error = f"fetch: {type(exc).__name__}: {exc}"
        return c
    if entry.reference is None:
        c = gissmo.Comparison(entry_id, entry.name, entry.n_spins,
                              entry.largest_system, entry.field_mhz)
        c.error = "no reference spectrum"
        return c
    return gissmo.compare(entry, max_spins=max_spins)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--max-spins", type=int, default=11)
    ap.add_argument("--out", type=Path, default=Path("data/gissmo_validation.csv"))
    args = ap.parse_args(argv)

    ids = gissmo.fetch_index()
    if not args.all:
        ids = ids[: args.limit]
    print(f"{len(ids)} GISSMO entries, {args.jobs} workers, "
          f"fragmenting above {args.max_spins} spins", flush=True)

    t0 = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(one, i, args.max_spins) for i in ids]
        for k, f in enumerate(futures, 1):
            r = f.result()
            results.append(r)
            if k % 25 == 0 or k == len(futures):
                ok = [x for x in results if not x.error
                      and x.correlation_reference is not None]
                med = np.median([x.correlation_reference for x in ok]) if ok else float("nan")
                print(f"  {k:4d}/{len(ids)}  scored {len(ok)}  "
                      f"median r = {med:.4f}   [{time.time() - t0:.0f} s]", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["entry_id", "name", "n_spins", "largest_system", "field_mhz",
              "correlation_reference", "correlation_experimental",
              "correlation_alternative", "model_used",
              "rmsd_vs_reference", "rmsd_vs_experimental",
              "peak_position_mae_hz", "n_matched_peaks", "seconds", "error"]
    with args.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow({k: getattr(r, k) for k in fields})
    print(f"\nwritten {args.out}")
    report(results)
    return 0


def report(results) -> None:
    ok = [r for r in results if not r.error and r.correlation_reference is not None]
    bad = [r for r in results if r.error]
    print(f"\n=== {len(ok)} scored, {len(bad)} failed, "
          f"{len(results) - len(ok) - len(bad)} unscored ===")
    if not ok:
        return
    r_sim = np.array([r.correlation_reference for r in ok])
    r_exp = np.array([r.correlation_experimental for r in ok
                      if r.correlation_experimental is not None])
    print("\ncorrelation with GISSMO's own simulation (tests the engine):")
    for q in (0.05, 0.25, 0.5, 0.75, 0.95):
        print(f"   {int(q * 100):>3d}th percentile   r = {np.quantile(r_sim, q):.4f}")
    print(f"   fraction above 0.99   {np.mean(r_sim > 0.99):.1%}")
    print(f"   fraction above 0.95   {np.mean(r_sim > 0.95):.1%}")
    if len(r_exp):
        print("\ncorrelation with experiment (tests GISSMO's parameters too):")
        print(f"   median   r = {np.median(r_exp):.4f}")
        print(f"   fraction above 0.95   {np.mean(r_exp > 0.95):.1%}")

    mae = [r.peak_position_mae_hz for r in ok if r.peak_position_mae_hz is not None]
    if mae:
        print(f"\npeak positions: median error {np.median(mae):.4f} Hz "
              f"over {len(mae)} entries")

    print("\nby spin-system size:")
    sizes = np.array([r.largest_system for r in ok])
    for lo, hi in ((1, 4), (5, 7), (8, 9), (10, 11), (12, 99)):
        m = (sizes >= lo) & (sizes <= hi)
        if m.any():
            print(f"   {lo:>2}-{hi:<2} spins  n={m.sum():4d}   median r = "
                  f"{np.median(r_sim[m]):.4f}   median {np.median([ok[i].seconds for i in np.flatnonzero(m)]):.2f} s")

    worst = sorted(ok, key=lambda r: r.correlation_reference)[:10]
    print("\nworst agreement:")
    for r in worst:
        print(f"   {r.entry_id}  {r.name[:38]:40s} {r.largest_system:2d} spins  "
              f"r = {r.correlation_reference:.4f}")
    if bad:
        print("\nfailures:")
        from collections import Counter

        for msg, n in Counter(r.error.split(":")[0] for r in bad).most_common(8):
            print(f"   {n:4d}  {msg}")


if __name__ == "__main__":
    sys.exit(main())
