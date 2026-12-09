# Examples

Scripts that validate nmrforge, train its models, and run the twin study.
Run them from the repository root. Each one's docstring says what it asks
and what it needs, and `--help` lists its options. For a first look at the
package, start with the tutorials instead.

```bash
python examples/showcase.py                 # a panel of experiments on one molecule
python examples/check_candidates.py A B C   # which candidates are twins, and what separates them
python examples/reproduce.py check          # every number in the twin study, in a second
```

## Using nmrforge

| Script | Does |
|---|---|
| `showcase.py` | simulates six experiments for one molecule (any SMILES) and saves the panel as a PNG |
| `check_candidates.py` | takes candidate structures for an unknown, finds the pairs whose predicted spectra agree within the error, and says which routine experiment first separates each; the same as `nmrforge.twins.check_candidates` |

## Validation

| Script | Asks |
|---|---|
| `validate_gissmo.py`, `gissmo_report.py` | Does the spin dynamics reproduce GISSMO's refined spectra? |
| `validate_ethanol.py` | Does the whole pipeline, from SMILES through ORCA to a spectrum, work end to end? |
| `validate_hsqc.py` | Does the HSQC put a cross peak on every assigned C-H pair? |
| `validate_2d.py` | Do HMBC and COSY reproduce assigned NMReDATA correlations? |
| `validate_jcc.py` | Do our one-bond carbon couplings agree with published DFT for strychnine? |
| `validate_nmrshiftdb.py` | How accurate are the shifts on nmrshiftdb2's measured spectra? |
| `heldout_errors.py` | What is each forward map's per-atom error on nmrshiftdb2 molecules it never saw in training? |

## Forward Maps

| Script | Does |
|---|---|
| `extract_shifts.py` | builds the per-atom shift table from nmrshiftdb2 that the networks train on |
| `train_gnn.py`, `train_delta.py` | train the graph network and the learned DFT correction |
| `fit_scaling.py`, `evaluate_scaling.py`, `compare_cheshire.py` | fit scaling factors for the ORCA pipeline, score them, and compare them with published ones |
| `benchmark_delta50.py`, `benchmark_three_way.py` | compare DFT, the network and corrected DFT on DELTA50 |
| `showcase_data.py`, `showcase_dft.py` | the caryophyllene oxide spectra of Figures 1 and 2 |

## The Twin Study

| Script | Asks |
|---|---|
| `find_twins.py`, `twins_geom.py`, `twins_qm9.py` | How many molecules share a ¹³C spectrum, in nmrshiftdb2, GEOM-Drug and QM9? |
| `twin_rates_by_mode.py`, `twin_ladder.py` | Which experiment separates them, by size and tolerance? |
| `twin_chemistry.py`, `twin_nitrogen.py` | Which chemistries are confusion-limited, and does ¹⁵N help? |
| `twin_dissimilar.py`, `measured_twins.py` | Do unlike structures share spectra, and do measured spectra agree with the predictions? |
| `near_misses.py`, `near_miss_rungs.py`, `intensity_rungs.py` | What separates the pairs no routine 2D experiment does? |
| `identification_test.py` | Does an experiment that separates two predictions also pick the right molecule from a simulated measurement? |
| `peak_count_robustness.py`, `separation_margins.py`, `tolerance_sensitivity.py` | Is HMBC's power robust to peak counting and to a mis-stated tolerance? |
| `field_sweep.py` | Does a stronger magnet help? |
| `stereo_twins.py`, `crest_controls.py`, `stereo_noise_stats.py` | Can stereo-aware DFT separate stereoisomers, and what limits it? |
| `stereo_measured_test.py` | Does stereo-aware DFT pick the right diastereomer for a measured ¹³C spectrum? |
| `residue_confusion.py` | How well does each triple-resonance experiment type an amino acid? |
| `reproduce.py` | regenerates and checks every number above (see `docs/reproducing.md`) |
| `make_figures.py`, `make_si_figures.py` | draw the paper's and the Supplementary Information's figures from `data/` |

Most of the twin-study scripts read raw corpora that may not be
redistributed. `docs/datasets.md` says where to get each one.
