"""Render a panel of experiments on one molecule, to eyeball the output."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import nmrforge as nf

MOLECULE = "CC(=O)OCC"   # ethyl acetate
FIELD = 400.0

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
fig.savefig("/tmp/nf/showcase.png", dpi=100)
print("written /tmp/nf/showcase.png")
