"""Turn a GISSMO validation CSV into a figure and a summary.

    python examples/gissmo_report.py data/gissmo_validation.csv
"""

from __future__ import annotations

import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from nmrforge.processing.plot import PALETTE  # noqa: E402


def main(path: str = "data/gissmo_validation.csv",
         out: str = "data/gissmo_validation.png") -> int:
    df = pd.read_csv(path)
    ok = df[df["error"].isna() & df["correlation_reference"].notna()].copy()
    print(f"{len(df)} entries, {len(ok)} scored, {df['error'].notna().sum()} failed")

    r = ok["correlation_reference"].to_numpy()
    print("\nagainst GISSMO's own simulation (isolates the spin dynamics):")
    print(f"   median          r = {np.median(r):.5f}")
    print(f"   above 0.999       {np.mean(r > 0.999):6.1%}")
    print(f"   above 0.99        {np.mean(r > 0.99):6.1%}")
    print(f"   above 0.95        {np.mean(r > 0.95):6.1%}")

    if ok["correlation_experimental"].notna().any():
        e = ok["correlation_experimental"].dropna().to_numpy()
        print("\nagainst experiment (GISSMO's parameters included):")
        print(f"   median          r = {np.median(e):.5f}")
        print(f"   above 0.95        {np.mean(e > 0.95):6.1%}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    ax = axes[0]
    below = int((r < 0.9).sum())
    ax.hist(np.clip(r, 0.9, 1.0), bins=np.linspace(0.9, 1.0, 51),
            color=PALETTE["positive"], edgecolor="white", linewidth=0.4)
    # the left bin is a pile-up of everything clipped into it, so say so
    # rather than letting it read as a real cluster at 0.90
    ax.set_xlabel("correlation with GISSMO's simulation"
                  + (f"   (leftmost bin: {below} entries below 0.90)" if below else ""))
    ax.set_ylabel("entries")
    ax.set_title(f"median r = {np.median(r):.5f}  (n = {len(r)})",
                 fontsize=10, loc="left")
    ax.set_yscale("log")

    ax = axes[1]
    ax.scatter(ok["largest_system"], 1.0 - r + 1e-6, s=14, alpha=0.5,
               color=PALETTE["positive"], edgecolors="none")
    ax.set_yscale("log")
    ax.set_xlabel("spins in the largest coupling matrix")
    ax.set_ylabel("1 - r")
    ax.set_title("disagreement vs. spin-system size", fontsize=10, loc="left")

    ax = axes[2]
    ax.scatter(ok["largest_system"], ok["seconds"], s=14, alpha=0.5,
               color=PALETTE["negative"], edgecolors="none")
    ax.set_yscale("log")
    ax.set_xlabel("spins in the largest coupling matrix")
    ax.set_ylabel("seconds")
    ax.set_title("cost vs. spin-system size", fontsize=10, loc="left")

    for a in axes:
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        a.grid(True, lw=0.4, color=PALETTE["grid"], alpha=0.6)
        a.set_axisbelow(True)

    fig.suptitle("nmrforge against the GISSMO library", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"\nfigure written to {out}")

    print("\nby spin-system size:")
    for lo, hi in ((1, 4), (5, 7), (8, 9), (10, 11), (12, 99)):
        m = ok["largest_system"].between(lo, hi)
        if m.any():
            sub = ok[m]
            print(f"   {lo:>2}-{hi:<2} spins  n={m.sum():4d}   "
                  f"median r = {sub['correlation_reference'].median():.5f}   "
                  f"median {sub['seconds'].median():6.2f} s")

    print("\nworst agreement:")
    for _, row in ok.nsmallest(12, "correlation_reference").iterrows():
        print(f"   {row['entry_id']}  {str(row['name'])[:40]:42s} "
              f"{int(row['largest_system']):2d} spins  r = {row['correlation_reference']:.4f}")

    fails = df[df["error"].notna()]
    if len(fails):
        print("\nfailures:")
        for msg, n in fails["error"].str.split(":").str[0].value_counts().items():
            print(f"   {n:4d}  {msg}")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
