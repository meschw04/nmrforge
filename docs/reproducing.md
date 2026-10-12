# Reproducing the Twin Study

nmrforge was built for a study of NMR twins: different molecules whose
spectra agree within the error of present-day prediction, so that no
comparison of measurement with prediction can tell them apart. This page
explains how the study's numbers, figures and tables are regenerated from
this repository.

## Three Levels of Checking

**Check the stated numbers (about a second).** Every number the paper
states is a *claim* in `examples/reproduce.py`, recorded with the results
file and field it is read from and the tolerance it must hold to.

```bash
python examples/reproduce.py check
```

This needs only the repository. The test suite runs it
(`tests/test_reproduce.py`), so a change that moves a published number
fails a test. It also confirms that the committed inputs, such as the
shipped weights and the DFT checkpoints, still match their frozen hashes.
Raw corpora absent from a fresh clone are listed as missing, which is
expected and is not a failure.

**Rerun the analyses (a few hours on a workstation).** Each *step* is a
committed script with the exact arguments that write one or more results
files.

```bash
python examples/reproduce.py list                     # every step with its run time
python examples/reproduce.py rerun                    # all steps, then check every claim
python examples/reproduce.py rerun --only stereo field
```

`rerun` never writes into `data/`. Outputs go to a fresh directory (by
default `.logs/repro/<timestamp>`) and the claims are read from there, so a
rerun that disagrees with the committed files shows up as a failed claim
rather than as a silently changed file. It needs the raw corpora, and it
refuses to start if any differ from the hashes frozen in
`data/frozen/inputs.json`. `docs/datasets.md` and the README in each
`data/raw/` directory say where to get them.

**Recompute the quantum chemistry (days).** The DFT and CREST stages are
checkpointed in `data/` (`stereo_dft.jsonl`, `stereo_dft_crest.jsonl`,
`crest_controls.json`, `frozen/nitrogen_orca.tar.xz`), so `rerun` rescores
them rather than recomputing them. To recompute from scratch, run the
`dft` phase of `examples/stereo_twins.py`, `examples/crest_controls.py` and
`examples/twin_nitrogen.py` without `--reuse-scratch`. This needs ORCA 6,
xtb and CREST, and more than 60 hours of compute in all.

## Before the Twin Analyses

Two artefacts the twin analyses rely on are rebuilt by their own scripts,
since they need raw data and, in one case, a GPU.

| Artefact | Script | Needs |
|---|---|---|
| `data/ml/nmrshiftdb_shifts.jsonl`, the per-atom shift table | `examples/extract_shifts.py` | nmrshiftdb2 |
| `src/nmrforge/data/models/shift_gnn_*.pt`, the graph network | `examples/train_gnn.py --hold-out-delta50` | the shift table, a GPU helps |
| `src/nmrforge/data/models/delta_gnn.pt`, the learned correction | `examples/train_delta.py` | the shift table and DFT shieldings |
| `src/nmrforge/data/fitted_scaling.json`, the scaling factors | `examples/fit_scaling.py` | nmrshiftdb2 and ORCA |

The shift table's hash is frozen with the other inputs, so a rebuilt table
that differs is caught before any analysis runs.

## Figures

`examples/make_figures.py` draws every figure from the files in `data/`,
for light and dark backgrounds, into `docs/figures/`. Setting
`NMRFORGE_PAPER_FIGURES=1` writes the print versions as PDFs instead.

| Paper | File | Drawn From |
|---|---|---|
| Fig. 1, the pipeline | `00_pipeline` | `showcase.json` |
| Fig. 2, caryophyllene oxide | `00_showcase` | `showcase.json` (`examples/showcase_data.py`, using `showcase_delta.json` from `examples/showcase_dft.py`) |
| Fig. 3, twin rates and skeletons | `15_rate_and_skeleton` | `twins_nmrshiftdb.json`, `twins_qm9.json`, `twin_rates_by_mode.json` |
| Fig. 4, separation by size | `03_power_by_size` | `twin_rates_by_mode.json`, `twins_geom_1p344.json` |
| Fig. 5, unlike structures | `10_dissimilar_pairs` | `twin_dissimilar.json` and the shift table |
| Fig. 6, near misses | `16_near_misses` | `near_misses.json` |
| Fig. 7, robustness | `13_robustness` | `peak_count_robustness.json`, `tolerance_sensitivity.json` |
| Fig. 8, field strength | `07_sigma_sweep` | `field_sigma_sweep.json` |

`examples/make_si_figures.py` draws the Supplementary Information's
figures. Figure 5 and two SI figures plot measured spectra from the shift
table, so on a fresh clone they are skipped with a message until
`examples/extract_shifts.py` has been run.

## Validation Behind the Methods

| Result | Script | Data File |
|---|---|---|
| Spin dynamics against GISSMO | `validate_gissmo.py`, `gissmo_report.py` | `gissmo_validation.csv` |
| Shift accuracy on DELTA50 (Table 1) | `benchmark_three_way.py` | `delta50_three_way.json` |
| Simulated HSQC against assigned C-H pairs | `validate_hsqc.py` | `hsqc_validation.json` |
| Simulated HMBC and COSY against NMReDATA | `validate_2d.py` | `twod_validation.json` |
| One-bond couplings against published DFT | `validate_jcc.py` | `jcc_strychnine.json` |

`data/README.md` lists every results file and the script that writes it.
