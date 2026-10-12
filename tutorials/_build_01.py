"""Generates 01_spectra_from_any_molecule.ipynb; edit this, not the notebook."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
def md(s): C.append(nbf.v4.new_markdown_cell(s.strip()))
def code(s): C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Spectra From Any Molecule

This tutorial takes you from a molecule to its NMR spectra in a few lines. It
covers the three things you need every day.

1. **Your first spectrum**, from a SMILES string to a plotted ¹H spectrum.
2. **Molecules in any format**, including SMILES, InChI, XYZ, PDB, MOL files and RDKit objects.
3. **The experiment catalogue**, from 1D through 2D, 3D and 4D, with the parameters a spectroscopist would set.

Everything here runs on a laptop in a few minutes, with no quantum chemistry
installed. Shifts come from the graph network shipped with nmrforge, and the
spectra come from a real spin-dynamics simulation of each pulse sequence, not
from dots drawn where cross peaks are expected.
""")
md("""
## Setup

If you opened this notebook on Binder, everything is already installed. To
run it on your own machine, install the package from GitHub with its
machine-learning extra, which brings in the shipped shift predictor.

```bash
pip install "nmrforge[ml] @ git+https://github.com/meschw04/nmrforge"
```

The cell below caps the number of CPU threads. That keeps the notebook polite on
a shared machine and changes no result.
""")
code("""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")

import matplotlib.pyplot as plt
import nmrforge as nf

print("nmrforge", nf.__version__)
""")
md("""
`nmrforge doctor` reports which optional programs it can find. None of them are
needed for this tutorial. The second tutorial shows what each one adds.
""")
code("""
!nmrforge doctor
""")

md("""
## Your First Spectrum

`nf.predict` takes a structure and the name of an experiment. Here is ethyl
acetate, with shifts from the graph network (`level="graph"`).
""")
code("""
result = nf.predict("CC(=O)OCC", "1h", level="graph")
result.plot(title="Ethyl Acetate Proton Spectrum")
plt.show()
""")
md("""
The result knows what it is. `summary()` reports the level of theory, the
field, the spin systems that were simulated and how long each step took.
""")
code("""
print(result.summary())
""")
md("""
The individual transitions are available too. Each line of a multiplet is a
separate transition, with its intensity and phase, which is what makes the
simulated spectrum honest about fine structure.
""")
code("""
print(result.peak_table(top=10))
""")
md("""
For comparison, measured values for ethyl acetate in CDCl₃ are about 4.12
(OCH₂), 2.05 (CH₃CO) and 1.26 ppm (CH₃). The parameters behind the spectrum
are a plain dictionary of per-atom shifts, so you can check them directly.
""")
code("""
params = nf.parameters("CC(=O)OCC", level="graph")
mol = params.molecule
for i, shift in sorted(params.shifts.items()):
    if mol.symbols[i] in ("C", "H"):
        print(f"{mol.symbols[i]}{i:<3d} {shift:7.2f} ppm")
""")

md("""
## Molecules in Any Format

`nf.load` accepts a SMILES or InChI string, the text or path of an XYZ, PDB,
SDF or MOL file, or an RDKit molecule. `nf.predict` calls it for you, so
anything `load` accepts can be passed straight to `predict`.
""")
code("""
from rdkit import Chem
from rdkit.Chem import AllChem

rdkit_mol = Chem.AddHs(Chem.MolFromSmiles("CC(=O)OCC"))
AllChem.EmbedMolecule(rdkit_mol, randomSeed=7)

inputs = {
    "SMILES": "CC(=O)OCC",
    "InChI": Chem.MolToInchi(rdkit_mol),
    "XYZ text": nf.load("CC(=O)OCC").to_xyz(),
    "PDB text": Chem.MolToPDBBlock(rdkit_mol),
    "MOL block": Chem.MolToMolBlock(rdkit_mol),
    "RDKit Mol": rdkit_mol,
}
fmt = {"XYZ text": "xyz", "PDB text": "pdb", "MOL block": "mol"}
for label, spec in inputs.items():
    m = nf.load(spec, fmt=fmt.get(label))
    print(f"{label:10s} -> {m.formula:8s} {m.n_atoms} atoms")
""")
md("""
Files work the same way. Write one out and read it back by path.
""")
code("""
from pathlib import Path

path = Path("ethyl_acetate.xyz")
nf.load("CC(=O)OCC").write_xyz(path)
print(nf.load(path).formula)
path.unlink()
""")
md("""
An XYZ file has coordinates but no bonds, so nmrforge perceives them. A bond
graph matters because it decides which nuclei are equivalent. The three
protons of a methyl group give one resonance, and nmrforge averages them for
you whatever geometry you supply.
""")
code("""
p = nf.parameters(nf.load("CC(=O)OCC").to_xyz(), level="graph")
methyl = [round(p.shifts[i], 3) for i in (6, 7, 8)]
print("acetyl methyl protons:", methyl)
""")

md("""
## The Experiment Catalogue

Every registered experiment, with its dimensionality and the nuclei it uses.
""")
code("""
print(nf.describe_experiments())
""")
md("""
Vendor pulse-program names resolve to the same experiments, so a Bruker
pulse-program name such as `hsqcedetgpsisp`, the multiplicity-edited HSQC,
can be used directly. `hsqc_me` is nmrforge's name for it.
""")
code("""
print(nf.experiment("hsqcedetgpsisp").name)
""")
md("""
### One-Dimensional Experiments

A ¹³C spectrum and a DEPT-135, side by side. In the DEPT, CH₂ carbons point
down, CH₃ carbons point up and the carbonyl almost vanishes. A trace of it
survives through its small two- and three-bond couplings to protons, as it
does on a spectrometer. That sign pattern comes out of the simulated
coherence transfer, not a lookup table.
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
nf.predict("CC(=O)OCC", "13c", level="graph").plot(ax=axes[0], title="Carbon-13")
nf.predict("CC(=O)OCC", "dept", level="graph", dept_angle=135).plot(ax=axes[1], title="DEPT-135")
plt.tight_layout()
plt.show()
""")
md("""
### Two-Dimensional Experiments

The four workhorses. The multiplicity-edited HSQC shows CH₂ with the opposite
sign, and the COSY cross peaks are antiphase, as in a real spectrum.
""")
code("""
fig, axes = plt.subplots(2, 2, figsize=(11, 9))
titles = {"cosy": "COSY", "hsqcedited": "Edited HSQC", "hmbc": "HMBC", "noesy": "NOESY"}
for ax, name in zip(axes.ravel(), titles):
    nf.predict("CC(=O)OCC", name, level="graph").plot(ax=ax, title=titles[name])
plt.tight_layout()
plt.show()
""")
md("""
### Setting Experimental Parameters

The field strength, linewidths and delays are arguments to `predict`. Here the
NOESY mixing time `tau_m` is varied. The cross peaks grow relative to the
diagonal as magnetisation has longer to transfer between neighbouring protons.
""")
code("""
import numpy as np

for tau_m in (0.1, 0.5, 1.0):
    r = nf.predict("CC(=O)OCC", "noesy", level="graph", tau_m=tau_m)
    f2, f1 = r.peaks.ppm_all().T
    inten = np.abs(r.peaks.intensities)
    diagonal = np.abs(f1 - f2) < 0.05
    ratio = inten[~diagonal].sum() / inten[diagonal].sum()
    print(f"tau_m = {tau_m:.1f} s   cross peaks / diagonal = {ratio:.3f}")
""")
md("""
Field strength works the same way. At a benchtop field the multiplets spread
over more of the spectrum, because J couplings are fixed in hertz.
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
for ax, field in zip(axes, (60, 600)):
    nf.predict("CC(=O)OCC", "1h", level="graph", field=field).plot(ax=ax, title=f"{field} MHz Proton")
plt.tight_layout()
plt.show()
""")
md("""
### Nitrogen and Higher Dimensions

¹⁵N experiments need a molecule with nitrogen. N-methylacetamide is the
smallest model of a peptide bond. Its ¹⁵N HSQC has one cross peak, from the
amide N–H. The fast predictor reports ¹⁵N on the nitromethane scale, where
amides sit near −260 ppm. Add about 380 ppm to compare with the liquid-ammonia
scale used for proteins.
""")
code("""
nma = "CNC(C)=O"
nf.predict(nma, "hsqc15n", level="graph").plot(title="Nitrogen-15 HSQC")
plt.show()
""")
md("""
Three- and four-dimensional experiments use the same call. A 3D result is a
peak list in three frequencies. There is no grid to contour above two
dimensions, so `plot` draws a peak map of two chosen dimensions, with
intensity as area and sign as colour. N-methylformamide, one carbon smaller,
keeps the 3D calculation within the memory of a free Binder server.
""")
code("""
from nmrforge.processing.plot import plot_peaks

nmf = "CNC=O"
r3 = nf.predict(nmf, "noesyhsqc", level="graph")
print(f"{r3.ndim}D NOESY-HSQC, {len(r3.peaks)} transitions")
plot_peaks(r3.peaks, dims=(2, 0), title="NOESY-HSQC, Indirect Against Direct Proton")
plt.show()
""")
md("""
Triple-resonance experiments such as HNCO need ¹³C and ¹⁵N in the same
molecule, which at natural abundance happens in about four molecules in a
hundred thousand. Asking for one at natural abundance gives a clear message
rather than an empty spectrum. Pass `isotopomers="labeled"` to simulate an
isotopically enriched sample. Formamide keeps the example small.
""")
code("""
formamide = "NC=O"
try:
    nf.predict(formamide, "hnco", level="graph")
except ValueError as err:
    print(err)

r = nf.predict(formamide, "hnco", level="graph", isotopomers="labeled")
print(f"\\nlabelled sample: {r.ndim}D HNCO with {len(r.peaks)} transitions")
""")

md("""
## Working With the Result

A result can be turned into a regular grid with `spectrum()`, which gives you
arrays to analyse or plot however you like.
""")
code("""
spec = nf.predict("CC(=O)OCC", "1h", level="graph").spectrum()
ppm, intensity = spec.axes[0].ppm, spec.data
print(f"{intensity.size} points from {ppm.min():.2f} to {ppm.max():.2f} ppm")
och2, ch3 = spec.integrate(3.9, 4.4), spec.integrate(1.0, 1.5)
print(f"OCH2 / CH3 integral ratio = {och2 / ch3:.3f}  (2 protons to 3 is {2/3:.3f})")
""")
md("""
The integrals stand in the ratio of 2 to 3 that the two protons of the CH₂ and
three of the CH₃ require.

## Where Next

The second tutorial climbs the fidelity ladder, from these instant predictions
to DFT, and shows how to plug in your own shift predictor or quantum
chemistry code. The third covers conformer ensembles, telling similar
molecules apart, and checking predictions against measured spectra.
""")
nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}

nbf.write(nb, Path(__file__).with_name("01_spectra_from_any_molecule.ipynb"))
print("written")
