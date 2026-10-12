"""Generates 02_fidelity_ladder_and_your_own_tools.ipynb; edit this, not the notebook."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip()))


md("""
# The Fidelity Ladder and Your Own Tools

The first tutorial used one way of getting NMR parameters, the shipped graph
network. This one covers the rest.

1. **The fidelity ladder**, the same call at increasing cost and accuracy,
   from increments in milliseconds to DFT with a learned correction.
2. **Your own shifts and couplings**, from another predictor, a calculation
   you already have, or a measured assignment.
3. **Your own engine**, wrapping any code that turns a structure into shifts.
4. **Exporting spectra** to JCAMP-DX and NMReDATA, the two open formats
   that NMR software such as NMRium reads.

Sections 1 and 3 have optional cells that need pySCF or ORCA. Each says what
it needs and skips itself if the program is missing.
""")
code("""
import os
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "4")
# pySCF announces its experimental property modules on import; none are used here
warnings.filterwarnings("ignore", message="Module .* (is under testing|is not fully tested)")

import matplotlib.pyplot as plt
import numpy as np
import nmrforge as nf
""")

md("""
## The Fidelity Ladder

Every level is a named recipe. The table gives what each costs and how
accurate it is where that has been measured, as mean absolute error against
experiment.
""")
code("""
print(f"{'level':12s} {'cost':28s} {'1H MAE':>7s} {'13C MAE':>8s}  what it is")
for name, meta in nf.LEVELS.items():
    h = meta.get("error_1h_ppm")
    c = meta.get("error_13c_ppm")
    print(f"{name:12s} {meta.get('cost', ''):28s} {h if h else '':>7} {c if c else '':>8}  "
          f"{meta['description'][:60]}")
""")
md("""
The errors for `graph` and `delta` are measured on the DELTA50 benchmark with
its molecules held out of training. The others are indicative. To see what a
level does on a molecule you know, compare it with measurement. Here is ethyl
acetate in CDCl₃, from the standard tables of Gottlieb, Kotlyar and Nudelman
(*J. Org. Chem.* **62**, 7512 (1997), doi:10.1021/jo971176v).
""")
code("""
smiles = "CC(=O)OCC"
# atom index -> measured shift. Atom order follows the SMILES, hydrogens last.
measured = {0: 21.04, 1: 171.36, 4: 60.49, 5: 14.19,      # carbons
            6: 2.05, 9: 4.12, 11: 1.26}                     # one proton of each group

def compare(level, **kw):
    p = nf.parameters(smiles, level=level, **kw)
    err = {"C": [], "H": []}
    for i, value in measured.items():
        err[p.molecule.symbols[i]].append(abs(p.shifts[i] - value))
    return p, np.mean(err["H"]), np.mean(err["C"])

for level in ("fast", "graph"):
    _, h, c = compare(level)
    print(f"{level:6s}  1H MAE {h:.3f} ppm   13C MAE {c:.2f} ppm")
""")
md("""
Treat the graph network's number with care. Ethyl acetate is almost certainly
in nmrshiftdb2, the database it was trained on, so this is closer to recall
than prediction. Its error on molecules it has not seen is about 1.3 ppm for
¹³C and 0.13 ppm for ¹H, the DELTA50 figures in the table above.
""")
md("""
### Quantum Chemistry Without a Licence

The `pyscf` level runs density functional theory with
[pySCF](https://pyscf.org), which is open source and installs with pip
(`pip install "nmrforge[pyscf] @ git+https://github.com/meschw04/nmrforge"`, already present on Binder). It optimises the geometry with GFN2-xTB
when `xtb` is installed, computes GIAO shieldings with PBE0/pcSseg-1 in the
gas phase, and references them to TMS computed the same way. The first run
also computes TMS, so it takes a minute or two.
""")
code("""
from nmrforge.engines.pyscf_engine import PySCFEngine

if PySCFEngine().available():
    _, h, c = compare("pyscf")
    print(f"pyscf   1H MAE {h:.3f} ppm   13C MAE {c:.2f} ppm")
else:
    print("pySCF is not installed; skipping")
""")
md("""
Unscaled DFT in the gas phase overshoots carbon shifts by one to four ppm, a
known systematic error that linear scaling or a learned correction removes.
What DFT offers is generality. It does not depend on similar molecules having
been in a training set, and it can compute couplings from first principles.

Couplings are computed in a separate calculation with a basis designed for
them (pcJ-1). Shielding basis sets lack the tight functions at each nucleus
that the Fermi-contact term needs, and overestimate one-bond couplings by
about ten percent. This cell takes about five minutes. The three-bond H–H
couplings come out near 5 Hz rather than the measured 7 Hz because a single
conformer is used. Averaging over rotamers, covered in the third tutorial,
fixes that.
""")
code("""
from nmrforge.engines.pyscf_engine import PySCFEngine, PySCFSettings

if PySCFEngine().available():
    engine = PySCFEngine(PySCFSettings(couplings=True))
    p = nf.parameters("CCO", engine=engine)
    mol = p.molecule
    pairs = [(i, j) for i in range(mol.n_atoms) for j in range(i + 1, mol.n_atoms)
             if abs(p.j_matrix[i, j]) > 1 and {mol.symbols[i], mol.symbols[j]} <= {"C", "H"}]
    for i, j in pairs[:8]:
        print(f"J({mol.symbols[i]}{i},{mol.symbols[j]}{j}) = {p.j_matrix[i, j]:7.1f} Hz")
""")
md("""
### The Production Protocol

The most accurate rung, `delta`, runs PBE0/pcSseg-2 shieldings in implicit
chloroform with [ORCA](https://www.faccts.de/orca/) and adds a correction
learned from the remaining error. It is free for academic use but has to be
downloaded separately. Point nmrforge at it with `NMRFORGE_ORCA`.
""")
code("""
from nmrforge.engines.orca import find_orca

if find_orca():
    _, h, c = compare("delta")
    print(f"delta   1H MAE {h:.3f} ppm   13C MAE {c:.2f} ppm")
else:
    print("ORCA was not found; skipping")
""")
md("""
The learned correction cuts the DFT error by more than half, and unlike the
graph network it gains nothing from having seen the molecule before.
""")

md("""
## Bring Your Own Shifts and Couplings

Every level produces the same object, `NMRParameters`, holding per-atom shifts
and a coupling matrix. You can build or edit one yourself and hand it to
`predict` with `params=`. The simulation then uses your numbers.

A common case is a measured assignment. Here the measured ethyl acetate
shifts replace the predicted ones, and the couplings stay as predicted.
""")
code("""
params = nf.parameters(smiles, level="graph")
mol = params.molecule

groups = {6: (6, 7, 8), 9: (9, 10), 11: (11, 12, 13)}   # protons of each group
for i, value in measured.items():
    for j in groups.get(i, (i,)):
        params.shifts[j] = value

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
nf.predict(smiles, "hsqc", level="graph").plot(ax=axes[0], title="Predicted Shifts")
nf.predict(smiles, "hsqc", params=params).plot(ax=axes[1], title="Measured Shifts")
plt.tight_layout()
plt.show()
""")
md("""
Couplings are edited the same way. The coupling matrix is in hertz and
indexed by atom. Here the ethyl CH₂–CH₃ coupling is set to 7.1 Hz, and the
¹H spectrum shows the quartet and triplet it produces.
""")
code("""
for a in (9, 10):
    for b in (11, 12, 13):
        params.j_matrix[a, b] = params.j_matrix[b, a] = 7.1

nf.predict(smiles, "1h", params=params, field=600).plot(title="Ethyl Acetate at 600 MHz")
plt.show()
""")

md("""
## Bring Your Own Engine

To plug in a predictor or a quantum chemistry program permanently, wrap it
as an engine. An engine has a name and a `compute` method that takes a
molecule and returns `NMRParameters`. Here the "external predictor" is a
plain function, standing in for a web service, a commercial package or your
own model.
""")
code("""
from nmrforge.engines.base import Engine, NMRParameters
from nmrforge.engines.empirical import EmpiricalEngine


def my_predictor(smiles):
    \"\"\"Stands in for any tool that returns {atom index: shift}.\"\"\"
    base = nf.parameters(smiles, level="graph")
    return {i: v + 0.05 for i, v in base.shifts.items()}   # a deliberately offset copy


class MyEngine(Engine):
    name = "mine"

    def compute(self, molecule, **_):
        shifts = my_predictor(molecule.smiles)
        # couplings from the increments, as the graph level does
        j = EmpiricalEngine().compute(molecule).j_matrix
        p = NMRParameters(molecule=molecule, shifts=shifts, j_matrix=j)
        p.level = "my-predictor"
        return p


r = nf.predict(smiles, "cosy", engine=MyEngine())
print(r.summary())
""")
md("""
An engine that returns shieldings instead of shifts is referenced
automatically, by computing TMS with the same engine. The pySCF engine in
`nmrforge/engines/pyscf_engine.py` is a complete example of about 150 lines
and a good template for wrapping another quantum chemistry code.

## Exporting Spectra

`export` writes a result in the format named by the file extension.

* `.jdx` writes **JCAMP-DX**, the IUPAC exchange format. 1D spectra are
  written as `XYDATA` and 2D spectra as `NTUPLES`. NMRium, MestReNova and
  TopSpin open these files.
* `.nmredata.sdf` writes **NMReDATA**, the structure together with its
  assigned signals. It records which atoms produce each signal and which
  proton is bonded to which carbon in the HSQC. Measured spectra rarely come
  with an assignment. Predicted ones always do, and this format keeps it.
""")
code("""
from pathlib import Path

out = Path("exported")
out.mkdir(exist_ok=True)
nf.predict(smiles, "1h", level="graph").export(out / "ethyl_acetate_1h.jdx")
nf.predict(smiles, "hsqc", level="graph").export(out / "ethyl_acetate_hsqc.jdx")
nf.predict(smiles, "1h", level="graph").export(out / "ethyl_acetate.nmredata.sdf")
for f in sorted(out.iterdir()):
    print(f"{f.name:34s} {f.stat().st_size / 1024:7.1f} KB")
""")
md("""
To view a file in [NMRium](https://www.nmrium.org), open the web app and drag
the file onto it. The NMReDATA file shows the structure with each signal
linked to its atoms.
""")
code("""
print((out / "ethyl_acetate.nmredata.sdf").read_text().split("> <NMREDATA_ASSIGNMENT>")[1][:420])
""")
code("""
import shutil

shutil.rmtree(out)
""")
md("""
## Where Next

The third tutorial covers conformer ensembles, telling similar molecules
apart, and checking predictions against measured spectra.
""")
nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, Path(__file__).with_name("02_fidelity_ladder_and_your_own_tools.ipynb"))
print("written")
