# Data

The derived results behind every number in the twin study, and nothing
raw. Each file was written by a script in `examples/`, and
`examples/reproduce.py check` reads the paper's claims from these files and
checks them, which the test suite does on every run. The raw corpora that
produced them go in `raw/`, one directory each, with a README saying where
to get the files and under what licence (see `docs/datasets.md`).

## Twin Census

| File | Written By | What It Holds |
|---|---|---|
| `twins_nmrshiftdb.json`, `twin_skeleton_split.json` | `find_twins.py` | ¹³C twins among measured nmrshiftdb2 spectra, by tolerance, and how many share a skeleton |
| `twins_geom_1p344.json`, `twins_geom_2p226.json` | `twins_geom.py` | the GEOM-Drug sweep at the graph network's and DFT's ¹³C error |
| `twins_qm9.json` | `twins_qm9.py` | twins among QM9's small molecules |
| `twin_rates_by_mode.json` | `twin_rates_by_mode.py` | twin rates for every experiment, by tolerance and by size |
| `twin_chemistry.json`, `twin_chemistry_1p344.json`, `twin_chemistry_stereo_2p226.json` | `twin_chemistry.py` | which experiment separates twins in each chemistry class |
| `twin_ladder.json` | `twin_ladder.py` | where on the experiment ladder each twin pair breaks |
| `twin_nitrogen_*.json` | `twin_nitrogen.py` | whether ¹⁵N rescues the classes ¹H and ¹³C cannot separate |
| `twin_dissimilar.json` | `twin_dissimilar.py` | structurally unlike molecules with near-identical measured ¹³C |
| `measured_twins.json` | `measured_twins.py` | whether measured spectra separate twins as the predictions say |
| `near_misses.json`, `near_miss_rungs.json`, `intensity_rungs.json` | `near_misses.py`, `near_miss_rungs.py`, `intensity_rungs.py` | pairs no routine 2D experiment separates, and what does |
| `peak_count_robustness.json`, `separation_margins.json`, `tolerance_sensitivity.json` | the scripts of the same names | whether HMBC's separating power survives peak counting, margins and a mis-stated tolerance |
| `field_sweep.json`, `field_sigma_sweep.json` | `field_sweep.py` | distinguishing power against magnet strength and ¹H prediction error |
| `residue_confusion.json` | `residue_confusion.py` | how well each triple-resonance experiment types an amino acid |

## Stereoisomers

| File | Written By | What It Holds |
|---|---|---|
| `stereo_pairs.json`, `geom_stereo_pairs.json` | `stereo_twins.py pairs` | the diastereomer pairs and mirror-image controls |
| `stereo_dft.jsonl`, `stereo_dft_crest.jsonl` | `stereo_twins.py dft` | Boltzmann-averaged DFT shifts per conformer ensemble (about 20 h and 30 h of compute) |
| `crest_controls.json` | `crest_controls.py` | whether CREST finds conformers the ETKDG search missed |
| `stereo_twins*.json`, `stereo_twins_log.txt` | `stereo_twins.py analyse` | separation of stereoisomer twins, at several tolerance scales |
| `stereo_noise_stats.json` | `stereo_noise_stats.py` | where the stereo-aware DFT noise comes from |
| `stereo_measured_test.json` | `stereo_measured_test.py` | whether stereo-aware DFT picks the right diastereomer for a measured ¹³C spectrum |
| `heldout_errors.json` | `heldout_errors.py` | per-atom error of each forward map on held-out nmrshiftdb2 molecules |
| `identification_test.json` | `identification_test.py` | how often a simulated measurement picks the right molecule of a twin pair |

## Forward Maps and Validation

| File | Written By | What It Holds |
|---|---|---|
| `delta50_evaluation.json`, `delta50_three_way.json`, `delta50_benchmark*.json` | `evaluate_scaling.py`, `benchmark_three_way.py`, `benchmark_delta50.py` | DFT, the graph network and the corrected DFT on DELTA50, held out of training |
| `scaling_fit_*.json`, `ab_*.json` | `fit_scaling.py` | linear scaling factors fitted for each protocol (the shipped ones are in `src/nmrforge/data/fitted_scaling.json`) |
| `delta_learning_set.json` | `train_delta.py` | the DFT shieldings the learned correction was trained on |
| `gissmo_validation.csv`, `gissmo_validation.png` | `validate_gissmo.py`, `gissmo_report.py` | the spin dynamics against all of GISSMO |
| `hsqc_validation.json` | `validate_hsqc.py` | simulated HSQC against assigned C-H pairs from nmrshiftdb2 |
| `twod_validation.json`, `twod_validation_clean.json` | `validate_2d.py` | simulated HMBC and COSY against assigned NMReDATA correlations |
| `jcc_strychnine.json`, `jch_strychnine.json` | `validate_jcc.py` | one-bond couplings against published DFT for strychnine |
| `showcase.json`, `showcase_delta.json` | `showcase_data.py`, `showcase_dft.py` | the caryophyllene oxide spectra of Figures 1 and 2 |

## Frozen Inputs

`frozen/inputs.json` holds the SHA-256 of every input the study read,
including the raw corpora that are not in the repository. `frozen/nitrogen_orca.tar.xz`
holds the ORCA outputs for the ¹⁵N analysis, so it can be rescored without
four and a half hours of DFT.
