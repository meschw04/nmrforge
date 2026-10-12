"""Generates 03_conformers_twins_and_validation.ipynb; edit this, not the notebook."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip()))


md("""
# Conformers, Twins and Validation

The first two tutorials produced spectra. This one asks how far to trust them.

1. **Conformers.** A flexible molecule is an average over shapes, and a
   calculation on one shape can be badly wrong.
2. **Twins.** Some different molecules have spectra closer together than
   the prediction error. Find them in your own set, and find the experiment
   that tells them apart.
3. **Validation.** Score predictions against measured shifts, on molecules
   the model has never seen.

The conformer section needs pySCF (`pip install "nmrforge[pyscf] @ git+https://github.com/meschw04/nmrforge"`, already present on Binder) and skips
itself if it is missing. The rest runs on the graph network alone.
""")
code("""
import os
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "4")
warnings.filterwarnings("ignore", message="Module .* (is under testing|is not fully tested)")

import matplotlib.pyplot as plt
import numpy as np
import nmrforge as nf
from nmrforge.core.conformers import fast_exchange_groups
""")

md("""
## Conformers

Butan-2-ol comes as two mirror images, and in an achiral solvent their NMR
spectra are identical. Any difference between computed spectra of the two
is therefore error in the method. Below, each is computed with DFT on a
single conformer, and then as a Boltzmann average over eight.
""")
code("""
from nmrforge.engines.pyscf_engine import PySCFEngine, PySCFSettings


def carbon_shifts(smiles, n_conformers, engine):
    p = nf.parameters(smiles, engine=engine, conformers=n_conformers)
    return np.array(sorted(v for i, v in p.shifts.items() if p.molecule.symbols[i] == "C"))


if PySCFEngine().available():
    engine = PySCFEngine(PySCFSettings(basis="pcSseg-0"))   # a small basis keeps this quick
    for n in (1, 8):
        r = carbon_shifts("C[C@@H](O)CC", n, engine)
        s = carbon_shifts("C[C@H](O)CC", n, engine)
        print(f"{n} conformer(s): (R) {np.round(r, 1)}  (S) {np.round(s, 1)}  "
              f"worst difference {np.abs(r - s).max():.2f} ppm")
else:
    print("pySCF is not installed; skipping")
""")
md("""
With one conformer each, the two mirror images can differ by several ppm,
because each calculation landed in a different rotamer and a carbon's shift
depends on what sits near it. That is larger than the difference between
many real diastereomers, so single-conformer DFT can "distinguish"
molecules that are identical. Averaging over an ensemble shrinks the gap.
What remains comes from the conformer search missing low-energy shapes, and
a more thorough search such as CREST removes most of it.

In the twin results below, notice that COSY separates one pair by the
number of its correlations rather than their positions. A real spectrum can
miss a weak correlation, so a separation by position is the more robust
kind.

The conformer ensemble itself is available directly.
""")
code("""
from nmrforge.core.conformers import generate_conformers

ens = generate_conformers(nf.load("C[C@@H](O)CC"), n=30)
HARTREE_TO_KCAL = 627.5095                     # energies are stored in hartree
energies = (ens.energies - np.nanmin(ens.energies)) * HARTREE_TO_KCAL
for e, w in sorted(zip(energies, ens.weights))[:6]:
    print(f"relative energy {e:5.2f} kcal/mol   Boltzmann weight {w:.2f}")
""")
md("""
Two cautions follow. First, the shipped graph network has no notion of
stereochemistry, so it gives two diastereomers identical shifts.
""")
code("""
a = nf.parameters("C[C@H](O)[C@@H](C)O", level="graph")
b = nf.parameters("C[C@H](O)[C@H](C)O", level="graph")
print("identical predictions:", np.allclose(sorted(a.shifts.values()), sorted(b.shifts.values())))
""")
md("""
Second, couplings at the `fast` and `graph` levels come from topology, so
they do not change with conformation. Conformer averaging matters for
anything computed from three-dimensional structure, which means DFT shifts
and couplings and NOE distances.

## Twins

Two molecules are *twins* when every resonance of one lies within the
prediction error of the other's. At that point a ¹³C spectrum cannot be
trusted to tell them apart. Here are the six dichlorobenzyl alcohols, all
C₇H₆Cl₂O, with shifts from the graph network.
""")
code("""
isomers = {
    "2,3": "OCc1cccc(Cl)c1Cl", "2,4": "OCc1ccc(Cl)cc1Cl", "2,5": "OCc1cc(Cl)ccc1Cl",
    "2,6": "OCc1c(Cl)cccc1Cl", "3,4": "OCc1ccc(Cl)c(Cl)c1", "3,5": "OCc1cc(Cl)cc(Cl)c1",
}
params = {name: nf.parameters(smi, level="graph") for name, smi in isomers.items()}


def carbon_resonances(p):
    \"\"\"One shift per set of symmetry-equivalent carbons.\"\"\"
    rep = {a: g[0] for g in fast_exchange_groups(p.molecule) for a in g}
    groups = {}
    for i, v in p.shifts.items():
        if p.molecule.symbols[i] == "C":
            groups.setdefault(rep.get(i, i), []).append(v)
    return tuple(np.mean(v) for v in groups.values())


for name, p in params.items():
    print(f"{name}-dichloro  " + "  ".join(f"{v:6.1f}" for v in sorted(carbon_resonances(p))))
""")
md("""
`find_twins` compares every pair with the same formula and number of
resonances, using the worst-matching peak. The threshold is the graph
network's ¹³C error, 1.344 ppm.
""")
code("""
from nmrforge.twins import Spectrum, find_twins
from nmrforge.twins.dimensions import TOLERANCE, first_separating

spectra = [Spectrum(name, carbon_resonances(p), formula=p.molecule.formula)
           for name, p in params.items()]
pairs = find_twins(spectra, threshold=TOLERANCE["13C"])
for pair in pairs:
    print(f"{pair.a.identifier} and {pair.b.identifier}: worst peak differs by "
          f"{pair.max_shift_gap:.2f} ppm")
""")
md("""
For each twin pair, `first_separating` walks a ladder of experiments, from
¹H through HSQC, COSY and HMBC, and reports the first that separates the
pair by more than the prediction error.
""")
code("""
for pair in pairs:
    a, b = params[pair.a.identifier], params[pair.b.identifier]
    steps = first_separating(a.molecule.rdkit_mol, a.shifts, b.molecule.rdkit_mol, b.shifts)
    last = steps[-1]
    tried = ", ".join(s.experiment for s in steps[:-1]) or "nothing"
    print(f"{pair.a.identifier} vs {pair.b.identifier}: tried {tried}; "
          f"{last.experiment} separates ({last.reason})")
""")
md("""
Across hundreds of thousands of drug-like molecules, HMBC alone separates
most twins that differ in constitution, because its two- and three-bond
correlations trace how the skeleton is connected. Stereoisomers are a
different matter, as the conformer section showed.

## Validation

To know how far to trust a predictor, compare it with measurement on
molecules it has not seen. The file `data/delta50_subset.csv` holds measured
¹³C and ¹H shifts for 35 molecules from the DELTA50 benchmark (Cohen *et
al.*, *Molecules* **28**, 2449 (2023), doi:10.3390/molecules28062449,
CC BY 4.0), measured in CDCl₃ for exactly this purpose. They were excluded
from the graph network's training.
""")
code("""
import csv

with open("data/delta50_subset.csv") as fh:
    rows = list(csv.DictReader(fh))
print(len(rows), "molecules, e.g.", ", ".join(r["name"] for r in rows[:6]))
""")
md("""
The measured lists are not assigned to atoms, which is the usual situation
with your own data. The simplest fair comparison is to sort both lists and
pair them in order, which is the optimal matching in one dimension. It can
only flatter the predictor, never penalise it, so treat the result as a
lower bound on the true error.
""")
code("""
def resonances(p, element):
    rep = {a: g[0] for g in fast_exchange_groups(p.molecule) for a in g}
    mol, groups = p.molecule, {}
    for i, v in p.shifts.items():
        if mol.symbols[i] != element:
            continue
        if element == "H" and mol.rdkit_mol.GetAtomWithIdx(i).GetNeighbors()[0].GetSymbol() != "C":
            continue                                   # exchangeable protons are not assigned
        groups.setdefault(rep.get(i, i), []).append(v)
    return np.sort([np.mean(v) for v in groups.values()])


errors = {"C": [], "H": []}
per_molecule = []
for r in rows:
    p = nf.parameters(r["smiles"], level="graph")
    for element, column in (("C", "c13_ppm"), ("H", "h1_ppm")):
        measured = np.sort([float(x) for x in r[column].split()])
        diff = np.abs(resonances(p, element) - measured)
        errors[element].extend(diff)
        if element == "C":
            per_molecule.append((diff.max(), r["name"]))

print(f"13C MAE {np.mean(errors['C']):.2f} ppm over {len(errors['C'])} resonances")
print(f"1H  MAE {np.mean(errors['H']):.3f} ppm over {len(errors['H'])} resonances")
""")
md("""
These agree with the errors the model card reports for DELTA50. The worst
molecules show where the model is weakest.
""")
code("""
for worst, name in sorted(per_molecule, reverse=True)[:5]:
    print(f"{name:22s} worst 13C error {worst:5.2f} ppm")

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.hist(errors["C"], bins=30, color="#2a78d6")
ax.set_xlabel("absolute 13C error (ppm)")
ax.set_ylabel("resonances")
ax.set_title("Graph Network Error on DELTA50")
plt.tight_layout()
plt.show()
""")
md("""
The largest errors fall on small molecules unlike most of the training data,
such as the five-membered heteroaromatic isoxazole, alkenes and alkynes next to
quaternary carbons, and strained rings like cyclopropane, which the model card
flags. For molecules like these, use DFT.

To validate on your own data, replace the CSV with your molecules and
measured peak lists. If your peaks are assigned to atoms, compare atom by
atom instead of sorting, which removes the optimistic bias.

## Where Next

That completes the tutorials. The `examples/` folder holds the scripts behind
the twin study, including the stereo-aware DFT pipeline, and
`docs/limitations.md` lists what nmrforge does not do well.
""")
nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, Path(__file__).with_name("03_conformers_twins_and_validation.ipynb"))
print("written")
