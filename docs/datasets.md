# Datasets and Licensing

nmrforge is validated, trained and studied against public data, and most of
that data may not be redistributed. This page lists every source, what it is
used for, and the terms it comes under. The same information lives in code,
in `nmrforge.validate.datasets`, so the package can tell you what it has.

```bash
nmrforge data            # what is present, and where each missing file goes
nmrforge data --init     # create data/raw/ with a README in each directory
nmrforge data --fetch    # download every source that a script may fetch
```

Raw files live under `data/raw/<key>/`, which git ignores apart from the
README in each directory. Set `$NMRFORGE_DATA` to keep them elsewhere, for
instance on a shared filesystem.

## What Is Used, and Under What Terms

| Key | Source | Used For | Licence | Redistributable | Obtained |
|---|---|---|---|---|---|
| `gissmo` | GISSMO, 658 refined spin Hamiltonians | validating the spin dynamics | BMRB open archive | yes | per entry, on demand |
| `nmrshiftdb2` | nmrshiftdb2, about 70,000 assigned spectra | training the shipped networks, the 1D benchmark, the twin census on measured spectra | nmrshiftdb2 licence (ODbL-derived) | no | by hand |
| `delta50` | DELTA50, 50 molecules | fitting scaling factors, the held-out benchmark | CC BY 4.0 | yes | by hand |
| `geom` | GEOM-Drug | the size and chemistry sweeps of the twin study | CC0 1.0 | yes | by hand |
| `qm9` | QM9, 133,885 molecules | the twin census on small molecules | CC0 | yes | by hand |
| `bmrb-stats` | BMRB per-atom shift statistics | residue typing by triple-resonance experiments | BMRB open archive | yes | `--fetch` |
| `nmredata-fixtures` | cheminfo NMReDATA test files | unit-test fixtures, 2D validation | MIT | yes | in `tests/fixtures/` |
| `bmrb-metabolomics` | BMRB metabolomics raw data | future 2D validation on real acquisitions | BMRB open archive | yes | `--fetch` |
| `nmrxiv` | nmrXiv public spectra | future 2D validation | CC BY 4.0 | yes | REST API |
| `hmdb` | HMDB spectra | 1D validation with solvent and pH | HMDB terms, academic use | no | by hand |
| `2dnmrgym` | 2DNMRGym, 22,348 HSQC spectra | evaluation only | CC BY-NC 4.0 | no | by hand, access-gated |
| `multimodal-spectroscopic` | Alberts et al., simulated spectra | not used yet | CDLA-Sharing-1.0 | no | by hand |
| `papers` | spectra from individual papers | the modes no database covers | per paper | usually no | by hand |

Three rules follow from the licences.

- **NonCommercial data stays out of the weights and out of CI.** 2DNMRGym is
  CC BY-NC and may be used to score a model, never to train a shipped one.
  The same holds for NP-MRD if it is ever added.
- **The shipped weights inherit nmrshiftdb2's share-alike terms.** They were
  trained on it, so they are CC BY-SA 4.0 (see `LICENSE-MODELS`) while the
  code is MIT. nmrshiftdb2's clause 4.5 names NMR prediction software and
  requires an OSI licence, which MIT satisfies.
- **Nothing raw is committed.** The repository holds only derived results
  in `data/`, and the SHA-256 of every raw input the twin study read is
  frozen in `data/frozen/inputs.json`. `examples/reproduce.py` refuses to
  rerun on inputs that differ.

The DELTA50 measurements redistributed in `tutorials/data/delta50_subset.csv`
are CC BY 4.0, from Cohen *et al.*, *Molecules* **28**, 2449 (2023),
doi:10.3390/molecules28062449.

## Where a Paper Beats a Database

The experiment library can express far more than any database validates.
For 2D INADEQUATE and ADEQUATE, ¹⁹F 2D, quadrupolar nuclei, quantitative
NOE build-ups, ³¹P 2D, heavy spin-½ nuclei and benchtop fields, the number
of experimental spectra the simulator has been checked against is zero. A
single well-documented spectrum from a paper's supporting information
changes what can be claimed for that experiment.

`data/raw/papers/README.md` ranks these by value and gives the record
format: the structure, the field, the solvent, the tuning parameters that
change the answer (such as the J an INADEQUATE was set for, or a NOESY
mixing time), and either a peak list with intensities or the raw FID.
Contributions of this kind are the most useful ones the project can
receive.
