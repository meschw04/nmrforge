"""Render a panel of experiments on one molecule, to eyeball the output.

    python examples/showcase.py                       # ethyl acetate, showcase.png
    python examples/showcase.py "CC(C)=O" --out acetone.png
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import nmrforge as nf

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("molecule", nargs="?", default="CC(=O)OCC", help="SMILES (default: ethyl acetate)")
ap.add_argument("--field", type=float, default=400.0, help="1H frequency in MHz")
ap.add_argument("--out", type=Path, default=Path("showcase.png"))
args = ap.parse_args()
MOLECULE, FIELD = args.molecule, args.field

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
plans = [
    ("1h",        {}, "1D proton"),
    ("dept",      {"dept_angle": 135}, "DEPT-135"),
    ("jres",      {}, "2D J-resolved"),
    ("cosy",      {}, "COSY"),
    ("hsqcedited",{}, "multiplicity-edited HSQC"),
    ("hmbc",      {}, "HMBC"),
]
for ax, (exp, kw, title) in zip(axes.ravel(), plans, strict=True):
    r = nf.predict(MOLECULE, exp, field=FIELD, **kw)
    r.plot(ax=ax, title=f"{title}   ({len(r.peaks)} transitions)")
    print(f"{exp:12s} {len(r.peaks):6d} transitions  {r.timings['simulate']:.2f}s")
fig.suptitle(f"nmrforge: {MOLECULE} at {FIELD:.0f} MHz (level='fast')", fontsize=13)
fig.tight_layout()
args.out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(args.out, dpi=100)
print(f"written {args.out}")
