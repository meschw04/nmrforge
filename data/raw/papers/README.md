# Spectra from individual papers

The experiment library can express far more than any database validates.
For the modes below the current count of validation spectra is **zero**, so
a single well-documented example changes what can be claimed. `docs/datasets.md`
has the reasoning; this is the practical version.

## What to collect, in priority order

| | mode | why it is the gap |
|---|---|---|
| 1 | **2D INADEQUATE**, **1,1-** and **1,n-ADEQUATE** | implemented, never checked; they run through double-quantum coherence, the hardest pathway to get right, and they are what settles a carbon skeleton |
| 2 | **¹⁹F 2D** — ¹⁹F-¹⁹F COSY/TOCSY/NOESY, ¹⁹F-¹³C correlations | ¹⁹F is the one heteronucleus always present at 100 %, and through-space F–F coupling breaks the through-bond assumption everything else relies on |
| 3 | **¹¹B**, or any quadrupolar nucleus (¹⁴N, ²H, ¹⁷O, ²⁷Al) | the I > ½ operators are implemented and entirely unvalidated; ¹¹B is the cleanest single test because nothing else in the suite touches a non-two-level system |
| 4 | **Quantitative NOE build-up curves** | cross-peak volume against mixing time, with distances from a crystal structure. The only thing that tests the Solomon matrix and spin diffusion rather than just the sign of the NOE. Molecules near the ω·τc ≈ 1.12 null are the most diagnostic |
| 5 | **³¹P 2D** — ³¹P-¹H HMBC, ³¹P-³¹P COSY | nucleotides or phosphine catalysis |
| 6 | **Heavy spin-½** — ²⁹Si, ¹¹⁹Sn, ⁷⁷Se, ¹²⁵Te, ¹⁹⁵Pt, ²⁰⁷Pb | one clean ¹J-resolved spectrum each checks the isotope table and the sign conventions for negative γ |
| 7 | **Benchtop, 40–100 MHz** | second-order effects dominate, which is exactly where full spin dynamics should beat a dot-drawing predictor |
| 8 | **Pure shift** (PSYCHE, Zangger–Sterk) | not implemented; two or three real spectra first, because the experiment is about what the artefacts look like |
| 9 | **RDC / CLIP-HSQC** in an alignment medium | the dipolar terms exist and are unexercised |
| 10 | **Hyperpolarised** (DNP, PHIP/SABRE) | starts from a non-equilibrium state the code does not currently allow |

## Layout

One directory per spectrum:

```
papers/
  martin2007_adequate_strychnine/
    meta.yaml
    structure.mol          (or just the SMILES in meta.yaml)
    peaks.csv              and/or  fid/   (raw Bruker/Varian directory)
    source.pdf             optional
```

## `meta.yaml` template

Everything here matters for reproducing the simulation. Anything you cannot
find, leave out rather than guess — a missing field is recoverable, a wrong
one is not.

```yaml
name: strychnine
smiles: "C1CC2C3CC4..."        # or point at structure.mol
doi: 10.1002/mrc.2354
figure: "Figure 3b"             # where in the paper
experiment: adequate            # a name from `nmrforge experiments`
nuclei: [1H, 13C]
field_mhz: 600.0                # 1H frequency
solvent: CDCl3
temperature_k: 298

# the tuning parameters that change the answer
parameters:
  J_CC: 55.0                    # what the sequence was tuned for
  J_CH: 145.0
  tau_m: null                   # mixing time, for NOESY/ROESY
labelling: natural              # or "13C-enriched", "uniformly 15N,13C"

# how the data is stored
data: peaks.csv                 # or fid/
intensity: volume               # volume | height | relative | none
license: "CC BY 4.0"            # or "from SI, not redistributable"
notes: >
  Anything unusual: non-standard referencing, a shaped pulse, a
  suppressed region, a known impurity.
```

`peaks.csv` wants one row per peak with a column per dimension in ppm, plus
an intensity — direct dimension first:

```csv
F0_1H_ppm,F1_13C_ppm,intensity
3.92,52.7,1.00
4.28,64.6,0.83
```

## Licensing

Most SI is not redistributable. Record the licence in `meta.yaml`; anything
without a clear one stays local and out of any release. Nothing under
`data/raw/` is tracked by git.
