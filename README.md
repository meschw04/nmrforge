<p align="center">
  <img src="docs/branding/logo/nmrforge_logo_filled_1024.png" alt="nmrforge logo" width="150">
</p>

<h1 align="center">nmrforge</h1>

<p align="center">
  <b>NMR spectra from molecular structure, in one call, from 1D to 4D.</b>
</p>

<p align="center">
  <a href="https://github.com/meschw04/nmrforge/actions/workflows/tests.yml"><img src="https://github.com/meschw04/nmrforge/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="https://mybinder.org/v2/gh/meschw04/nmrforge/HEAD?labpath=tutorials%2F01_spectra_from_any_molecule.ipynb"><img src="https://mybinder.org/badge_logo.svg" alt="Launch the tutorials on Binder"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/code-MIT-blue.svg" alt="Code licence: MIT"></a>
  <a href="LICENSE-MODELS"><img src="https://img.shields.io/badge/weights-CC%20BY--SA%204.0-orange.svg" alt="Model weights licence: CC BY-SA 4.0"></a>
</p>

```python
import nmrforge as nf

nf.predict("CCO", "hsqc").plot()
```

Give nmrforge a molecule in any common format and name an experiment. It
predicts the chemical shifts and couplings at the level of theory you choose,
runs a spin-dynamics simulation of that pulse sequence, and returns the
spectrum as an exact list of peaks that you can plot, tabulate or export.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/00_pipeline_dark.png">
  <img src="docs/figures/00_pipeline_light.png" alt="The nmrforge pipeline, from structure to an exported spectrum">
</picture>

## Why It Exists

Turnkey NMR predictors, commercial and free, usually draw a multidimensional
spectrum by predicting shifts and placing a peak wherever connectivity rules
say a cross peak belongs. Nothing is transferred between spins, so there is no
multiplet fine structure, no antiphase COSY pattern, no sign in an edited HSQC
and no dependence on a mixing time or a mistuned delay. The codes that do
simulate spin dynamics, such as Spinach, SIMPSON and SpinDynamica, start from
a spin system, the shifts and couplings, that you supply.

nmrforge joins the two halves. The structure goes in, the spin dynamics are
simulated rather than drawn, and the spectrum comes out, in Python, at any
dimensionality.

```python
nf.predict("CC(C)CO", "hsqcedited")       # CH2 negative, CH and CH3 positive, from the physics
nf.predict("CCO", "cosy")                 # antiphase cross peaks, because the simulation makes them so
nf.predict("CCO", "hsqctocsy3d")          # three dimensions cost recursion, not nested loops
nf.predict("CCO", "hmbc", level="graph").export("ethanol_hmbc.jdx")
```

It was built for, and is described in, a study of **NMR twins**: pairs of
different molecules whose spectra agree within the error of today's
predictions, so that no comparison of measurement with prediction can tell
them apart. Everything needed to regenerate that study is in this repository
(see [Reproducing the Twin Study](#reproducing-the-twin-study)).

## Install

nmrforge needs Python 3.11 or newer. Install it from GitHub with the
machine-learning extra, which brings in the shipped shift predictor.

```bash
pip install "nmrforge[ml] @ git+https://github.com/meschw04/nmrforge"
```

For development, clone the repository and install it in editable mode.

```bash
git clone https://github.com/meschw04/nmrforge && cd nmrforge
pip install -e ".[ml,pyscf,data,dev]"
pytest
```

| Extra | Adds |
|---|---|
| `ml` | PyTorch, for the `graph` and `delta` levels (the shipped networks) |
| `pyscf` | pySCF, for open-source DFT at the `pyscf` level |
| `data` | readers and downloaders for the validation datasets |
| `dev` | pytest, ruff, mypy and Jupyter |

No external program is required, because `level="fast"` and `level="graph"`
run on RDKit, NumPy and PyTorch alone. Three optional programs unlock the
higher levels.

| Program | Used for | How nmrforge finds it |
|---|---|---|
| [ORCA](https://www.faccts.de/orca/) 6 | the `dft-*`, `dft` and `delta` levels | `$NMRFORGE_ORCA`, `./vendor/`, or `PATH` |
| [xtb](https://github.com/grimme-lab/xtb) | GFN2 geometries and conformer ranking | `PATH` (`conda install -c conda-forge xtb`) |
| [CREST](https://github.com/crest-lab/crest) | thorough conformer searches | `$NMRFORGE_CREST` or `PATH` |

```bash
nmrforge doctor        # reports which of these it can find
```

Parallel ORCA runs need the OpenMPI that ORCA was built against. If yours is
not first on `PATH`, set `NMRFORGE_MPI_HOME` to its prefix.

## Tutorials

Three notebooks, meant to be read in order. Each runs top to bottom on a
laptop in a few minutes. You can also run them in your browser on Binder,
with nothing installed.

| Notebook | What It Covers | |
|---|---|---|
| [01 Spectra From Any Molecule](tutorials/01_spectra_from_any_molecule.ipynb) | Your first spectrum, molecules in any format, and the experiment catalogue from 1D to 4D | [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/meschw04/nmrforge/HEAD?labpath=tutorials%2F01_spectra_from_any_molecule.ipynb) |
| [02 The Fidelity Ladder and Your Own Tools](tutorials/02_fidelity_ladder_and_your_own_tools.ipynb) | From instant predictions to DFT, plugging in your own predictor or quantum chemistry code, and exporting spectra | [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/meschw04/nmrforge/HEAD?labpath=tutorials%2F02_fidelity_ladder_and_your_own_tools.ipynb) |
| [03 Conformers, Twins and Validation](tutorials/03_conformers_twins_and_validation.ipynb) | Conformer ensembles, telling similar molecules apart, and checking predictions against measured spectra | [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/meschw04/nmrforge/HEAD?labpath=tutorials%2F03_conformers_twins_and_validation.ipynb) |

[tutorials/README.md](tutorials/README.md) explains how the notebooks are
built, tested and run on Binder.

## The Fidelity Ladder

The interface does not change as you climb it. Only the runtime and the error
do. Errors are mean absolute errors against experiment. Where a row names a
benchmark, the number was measured in this repository. Otherwise it is a
literature estimate for that protocol.

| `level=` | Shifts From | Cost | ¹H (ppm) | ¹³C (ppm) | J (Hz) | Measured On |
|---|---|---|---|---|---|---|
| `fast` (default) | substituent increments | ms | 0.70 | 7.9 | 1.5 | nmrshiftdb2, 1,500 molecules |
| `graph` | graph network shipped with the package | ms | 0.13 | 1.34 | 1.5 | DELTA50, held out of training |
| `xtb` | increments on a GFN2 geometry | s | 0.70 | 7.9 | 1.2 | |
| `pyscf` | PBE0/pcSseg-1 GIAO in pySCF, gas phase | min | | | | |
| `dft-fast` | B3LYP/6-31G\* in ORCA | min | 0.25 | 3.5 | 1.0 | |
| `dft-delta50` | B3LYP/6-311+G(2d,p), DELTA50's scaling | min | 0.12 | 1.95 | 1.0 | DELTA50 fit |
| `dft` | PBE0/pcSseg-2, all four Ramsey terms for J | tens of min | 0.12 | 2.0 | 0.6 | |
| `delta` | PBE0/pcSseg-2/CPCM plus a learned correction | tens of min | 0.064 | 1.16 | 1.5 | DELTA50, held out of training |
| `dft-high` | revDSD-PBEP86-D4/pcSseg-3 | hours | 0.08 | 1.2 | 0.5 | |

`nmrforge levels` prints the same table from the code. For anything with a
rotatable bond, averaging over a conformer ensemble (`conformers=10`, say)
often buys more than a rung. Ethanol at
B3LYP/6-31G\* gives ³J(HH) of 11.5, 4.2 and 4.3 Hz for one frozen rotamer,
while the rotational average is what the experiment measures, near 7 Hz. No
functional repairs that.

The shipped networks are described in their
[model card](src/nmrforge/data/models/MODEL_CARD.md), including where they
fail. Their weights are CC BY-SA 4.0 because they were trained on
nmrshiftdb2, while the code is MIT (see [Licence](#licence)).

## Experiments

There are 33, addressable by name or by Bruker pulse-program name
(`hsqcedetgpsisp` resolves to `hsqc`). `nmrforge experiments` lists them.

- **1D.** `zg`, `zgdc`, `inept`, `dept`, `apt`, `selnoesy`, `seltocsy`, `inadequate1d`
- **2D homonuclear.** `cosy`, `cosy45`, `dqfcosy`, `tocsy`, `noesy`, `roesy`,
  `exsy`, `jres`, `inadequate`
- **2D heteronuclear.** `hsqc`, `hsqcedited`, `hmqc`, `hmbc`, `h2bc`, `hetcor`,
  `hsqctocsy`, `hsqcnoesy`, `adequate`, `hsqc15n`
- **3D.** `noesyhsqc`, `tocsyhsqc`, `hsqctocsy3d`, `hnco`, `hnca`
- **4D.** `noesyhsqchsqc`

A pulse sequence is data, not code, so writing your own needs no change to
the simulator.

```python
from nmrforge import Sequence, Pulse, Delay, Evolve, Acquire, Dimension, Select

my_hsqc = Sequence(
    name="my-hsqc", channels=["1H", "13C"],
    dimensions=[Dimension("1H", 0), Dimension("13C", 1)],
    events=[
        Pulse("1H", 90, "x"),
        Delay("1/(4*J_CH)"), Pulse("1H", 180), Pulse("13C", 180), Delay("1/(4*J_CH)"),
        Pulse("1H", 90, "y"), Pulse("13C", 90),
        Select({"13C": [1, -1]}),
        Evolve(dim=1, refocus=["1H"]),
        Pulse("13C", 90), Pulse("1H", 90),
        Delay("1/(4*J_CH)"), Pulse("1H", 180), Pulse("13C", 180), Delay("1/(4*J_CH)"),
        Acquire("1H", dim=0, decouple=["13C"]),
    ],
    parameters={"J_CH": 145.0},
)
nf.predict("CCO", my_hsqc).plot()
```

Spectra export to JCAMP-DX (`.jdx`) and NMReDATA (`.nmredata.sdf`), the two
open formats that NMR processing software such as NMRium reads.

## How It Works

1. **Structure.** RDKit parses SMILES, InChI, XYZ, SDF, MOL or PDB, embeds 3D
   coordinates and perceives bonds when the input has none.
2. **Parameters.** An engine returns shieldings or shifts and a full J
   matrix, optionally averaged over a Boltzmann-weighted conformer ensemble.
   Shieldings become shifts through linear scaling factors fitted against
   experiment, or by computing the reference compound at the same level.
3. **Spin system.** Parameters become spins and a coupling matrix, which is
   split into independently simulable fragments (nine coupled spins by
   default, `max_spins=` to change it) and, at natural abundance, into
   singly labelled isotopomers.
4. **Spin dynamics.** The sequence runs as a coherence tree. Each incremented
   period splits the state into eigen-coherences that carry one frequency in
   that dimension.
5. **Output.** The result is an exact list of nD transitions, rendered onto a
   grid only when you want to look at it.

The simulator works in the eigenbasis of each evolution period rather than
stepping a time-domain FID. Dimensionality then costs recursion rather than
nested acquisition loops. There is no t₁ grid to choose and no truncation to
apodise away, the result does not depend on resolution, and every transition
knows which eigenstates produced it. States are carried as rank-one
operators, so each step is O(d²) rather than O(d³).

## Validation

The tests and validation scripts compare against results known independently
of this code, never against its own earlier output.

- **Spin dynamics against GISSMO.** Starting from the 658 spin Hamiltonians
  that GISSMO refined against experiment isolates the simulator from the
  parameter problem. Over the 657 entries that parse, the median correlation
  with GISSMO's own simulation is 0.99994 and the median peak-position error
  is 0.011 Hz. Agreement stays at r ≈ 0.99995 up to nine coupled spins and
  steps down to 0.998 above ten, where fragmentation starts to discard
  couplings (`examples/validate_gissmo.py`).
- **Shifts against DELTA50**, with its molecules held out of all training
  (`examples/benchmark_three_way.py`), and against nmrshiftdb2
  (`examples/validate_nmrshiftdb.py`).
- **2D correlations against measured assignments.** Simulated HSQC is scored
  against assigned C-H pairs from nmrshiftdb2 (`examples/validate_hsqc.py`),
  and HMBC and COSY against assigned correlations in NMReDATA records
  (`examples/validate_2d.py`).
- **Physics in the unit tests.** These include a 1:3:3:1 quartet, roofing
  that vanishes linearly in J/Δν, COSY components that cancel with a residual
  of 4(J/Δν)², DEPT-90 giving exactly zero for CH₂ and CH₃, HSQC intensities
  of 3:2:1 for CH₃:CH₂:CH, integrals that do not depend on the size of the
  spin system, and an NOE that changes sign between fast and slow tumbling
  while the ROE does not.

## Reproducing the Twin Study

Every number the paper states is recorded as a claim in
`examples/reproduce.py`, together with the results file it is read from and
the tolerance it must hold to. The results files are committed in `data/`.

```bash
python examples/reproduce.py check    # every claim against data/, about a second
python examples/reproduce.py list     # the steps that regenerate data/, with run times
python examples/reproduce.py rerun    # rerun every step into a fresh directory, then check
```

`check` runs in the test suite, so a change that moves a published number
fails a test. `rerun` needs the raw corpora (nmrshiftdb2, GEOM, QM9 and BMRB
statistics), which may not be redistributed. The README in each
`data/raw/` directory says where to get each one, and their SHA-256 hashes are
frozen in `data/frozen/inputs.json`. [docs/reproducing.md](docs/reproducing.md)
maps each figure and table to the script that makes it.

## Repository Layout

| Path | Contents |
|---|---|
| `src/nmrforge/` | the package: structure input, parameter engines, spin dynamics, experiments, export, twins, validation |
| `tests/` | the test suite, with NMReDATA and GISSMO fixtures |
| `tutorials/` | the three notebooks and the scripts that generate them |
| `examples/` | validation, benchmarking and twin-study scripts, and `reproduce.py` |
| `data/` | the derived results the study's numbers are read from, and a README for each raw corpus |
| `docs/` | [limitations](docs/limitations.md), [datasets and licensing](docs/datasets.md), [reproducing the study](docs/reproducing.md), [roadmap](docs/roadmap.md), figures and the logo |
| `binder/` | the environment Binder builds for the tutorials |

## Testing

```bash
pytest                    # the default suite, a few minutes on a laptop
pytest -m slow            # adds the 3D and 4D cases and executes every tutorial
pytest -m "orca or xtb"   # tests that need those programs installed
```

Tests that need ORCA, xtb, pySCF or files that may not be redistributed skip
themselves, and say why, when those are missing.

## Limitations

Read [docs/limitations.md](docs/limitations.md) before trusting a number. In
short, spin systems above about eleven coupled spins are split approximately,
strongly coupled pairs lose their second-order artefacts inside spin echoes,
relaxation is modelled only where it creates signal (NOE, ROE and exchange),
and pulses are ideal unless you give them a finite nutation rate.

## Citing

If you use nmrforge, please cite the paper that introduces it (the citation
will be added here on publication) and the data behind the level you used,
such as nmrshiftdb2 for the shipped networks and DELTA50 for its scaling
factors. [CITATION.cff](CITATION.cff) has the details.

The release used in the paper is archived on Zenodo at
[10.5281/zenodo.25018349](https://doi.org/10.5281/zenodo.25018349), and the
nmrshiftdb2 shift table it was trained on at
[10.5281/zenodo.25025991](https://doi.org/10.5281/zenodo.25025991).

## Licence

The code is MIT ([LICENSE](LICENSE)). The trained weights in
`src/nmrforge/data/models/` are CC BY-SA 4.0 ([LICENSE-MODELS](LICENSE-MODELS)),
because they were fitted to nmrshiftdb2, whose data license (an extension of
the ODbL) has share-alike terms. Using the
models to make predictions puts no licence on the predictions or on your work.
