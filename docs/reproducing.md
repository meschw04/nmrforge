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
| `src/nmrforge/data/models/shift_gnn_13c.pt` and `_1h.pt`, the graph network | `examples/train_gnn.py --hold-out-delta50 --ignore-stereo --select-on C` (and `--select-on H` for the ¹H weights) | the shift table, a GPU helps |
| `src/nmrforge/data/models/delta_gnn.pt`, the learned correction | `examples/train_delta.py --hold-out-delta50` | the shift table and `data/delta_learning_set.json` |
| `src/nmrforge/data/fitted_scaling.json`, the scaling factors | `examples/fit_scaling.py` | nmrshiftdb2 and ORCA |

The shift table's hash is frozen with the other inputs, so a rebuilt table
that differs is caught before any analysis runs. The shipped weights were
trained before the training scripts took a `--seed`, so retraining gives
weights of the same accuracy rather than the same bytes; the analyses use
the shipped weights, whose hashes are frozen.

The ¹⁵N scaling in `fitted_scaling.json` (slope, intercept and its
leave-one-out error of 4.04 ppm, used as the ¹⁵N tolerance) was fitted on
nine reference compounds whose inputs are not in the repository, so it
is checked against its frozen value rather than regenerated.

The DFT checkpoints were computed with xtb 6.3.3 (GFN2 geometries and
energies) and ORCA 6. `environment-repro.yml` pins the versions with which
the analyses were rerun; recomputing the checkpoints with a newer xtb may
change conformer energies slightly.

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

## Recovery Record

In November 2026 the machine that ran the original study became
unavailable, and the study was regenerated from this repository alone.
This section records what was done, so that a reader can tell which
results files were recomputed and why some numbers moved.

**Environment.** `environment-repro.yml` pins the versions used. RDKit is
held at the study's 2026.3.6. PyTorch is 2.11 (cu128) instead of 2.6,
because 2.6 cannot drive the Blackwell GPU used for the rerun.

**Inputs.** Every frozen input hash matched except the BMRB statistics
file (`data/raw/bmrb-stats/aa_filt.csv`), which BMRB updates in place, so
the file the study used can no longer be downloaded. The current file is
now committed and its hash frozen. Rerunning the fragment-typing analysis
on it moved no reported value by more than 0.03 percentage points. The
DELTA50 and QM9 archives were added to the frozen inputs.

**What was rerun.** Every step of `reproduce.py rerun`, on GPU, with the
DFT and CREST checkpoints reused (their hashes matched). Every figure in
the paper was redrawn from `data/`.

**Matching fix.** The rerun showed that `peaks_separable` in
`src/nmrforge/twins/dimensions.py` had computed the separation distance by
choosing the matching with the smallest *summed* distance (the Hungarian
algorithm) and then reporting that matching's worst peak. Eq. (1) of the
paper instead takes the matching whose worst peak is smallest, a
bottleneck assignment. The old value is never smaller than Eq. (1)'s and
was larger in about a fifth of random tests, so it overstated how often
experiments separate twins. Because min-sum matchings are often tied, it
also let float32 differences of ~5e-5 ppm between GPU and CPU flip
verdicts, which is why the original numbers could not be reproduced
exactly on new hardware. `peaks_separable` now solves the bottleneck
assignment exactly (`_bottleneck`, tested against brute force in
`tests/test_twins.py`), GPU and CPU give identical verdicts on all 3,244
GEOM-Drug pairs, and every results file that depends on the matching was
regenerated. The numbers that moved are shown below (old → new).

| Result | Before | After |
|---|---|---|
| HMBC, GEOM-Drug constitutional twins, counting rule | 93.6% | 93.4% |
| ¹H / HSQC / COSY, same | 57.3 / 57.9 / 66.2% | 55.7 / 57.3 / 66.0% |
| DEPT, same | 25.2% | 21.3% |
| ¹H at twice the tolerance | 38.5% | 35.0% |
| HMBC range over tolerance ×0.5 to ×2 | 88–95% | 88–94% |
| Median margin, HMBC / ¹H / HSQC (tolerances) | 2.59 / 1.30 / 1.37 | 2.51 / 1.18 / 1.31 |
| HMBC separations beyond two tolerances | 62% (others 32–44%) | 60% (others 28–43%) |
| ¹H and HSQC across chemistry classes | 54–73% | 52–73% |
| nmrshiftdb2 twin pairs left once DEPT must match | 99 (0.58%) | 101 (0.59%) |
| GEOM-Drug twin pairs left once DEPT must match | 3,119 | 3,138 |
| CREST diastereomers, worst-control floor, any experiment | 88% | 84% |
| HMBC, 11–14 resonances / worst chemistry class (SI only) | 93.3 / 92.9% | 92.7 / 92.6% |

The count-free results, including the abstract's 88% for HMBC, the
near-miss counts and the headline stereoisomer results, are unchanged,
because the count-free rule does not use a matching. Supplementary Tables
S4, S5, S7 to S10, S15 and S17 (as now numbered) and Figs. 3, 4 and 7 were updated
accordingly, and the Methods now describe the bottleneck assignment. The
pre-fix results files are in the initial commit's history.

**Other changes made during the recovery.**

- `stereo_noise_stats.py` now applies the same scope as the stereo
  analysis: a control built from a molecule with any formally charged atom
  (zwitterions, nitro groups) is left out. The CREST control counts move
  from 6 of 8 to 5 of 7, which is what the paper already stated. This rule
  is stricter than the twin corpora's, which exclude only molecules with a
  net charge, and the paper now says so.
- `tolerance_sensitivity.py` scored a random 3,000 of the 3,294 pairs at
  twice the tolerance. Which pairs were drawn depended on how near-tied
  float distances sort, and that differs between GPU and CPU. It now
  scores every pair, which moves the ×2 row of SI Table S7 by up to
  0.4 points.
- `data/showcase_delta.json` (the DFT behind Fig. 2) is now hash-frozen,
  and `rerun` regenerates `showcase.json` (about 20 minutes).
- Several rates for stereoisomers under ETKDG ensembles moved with the
  matching fix (for example, noise-floored HMBC 63.5% to 58.1%). The paper
  quotes none of them.

**A test added after the rerun.** The paper had reported that stereo-aware
DFT on CREST ensembles separates the *predicted* spectra of small
diastereomer twins, without testing whether a measured spectrum picks out
the right configuration. `stereo_measured_test.py` (step `stereomeasured`,
`stereo_measured_test.json`) does this with the existing shieldings and
the assigned nmrshiftdb2 shifts. On the 23 diastereomer pairs whose
measured ¹³C lists differ, both DFT maps assign 14 correctly under a
squared-error rule, no better than chance, and DP4 is confident about
none of them, because the measured differences (median largest 0.9 ppm)
are below the DFT error. The stereo section,
abstract, conclusion and Table 2 were revised accordingly, and
Supplementary Section S11 gives every pair.

Five results files are not regenerated by `rerun` and still reflect the
old matching: `twin_ladder.json`, `twins_geom_2p226.json`,
`twin_chemistry.json` and `twin_nitrogen_tol4.json`/`_tol9.json`. They feed
only exploratory figures (`04`, `05`, `11`, `12`) that the paper does not
use.

## December 2026 Code Audit

An independent review of the code and paper found three problems that
changed results, and all three were fixed before submission. Every
results file was regenerated and every claim re-stated, so the values in
the table above are superseded by those in `reproduce.py`.

- **COSY peaks depended on atom numbering.** `cross_peaks` stored each
  COSY peak as (shift of atom *i*, shift of atom *k*) in atom-index order
  rather than shift order, so renumbering one molecule could flip the
  verdict. COSY peaks are now stored in shift order, as INADEQUATE and
  NOESY already were, and a test checks that renumbering changes nothing.
- **Exchangeable protons were in every ¹H, COSY and HMBC peak list.** The
  network does not predict OH, NH and SH protons reliably, and the
  measured-pair and stereo analyses already left them out. They are now
  excluded everywhere except the ¹H–¹⁵N HSQC, which observes them.
- **The nmrshiftdb2 census compared raw per-atom lists.** It now collapses
  measured shifts onto symmetry classes, as the paper describes, and uses
  only spectra that assign every carbon class: 28,075 structures instead
  of 32,526. The stereo pair list was regenerated from it (a strict
  subset of the old one, so no new DFT was needed), and the saved ORCA
  outputs for ¹⁵N are now matched to molecules by graph rather than by a
  position in the pair list.

The largest effects: HMBC separates 85.7% of GEOM-Drug constitutional
twins under the counting rule and 80.3% without counts (was 93.4% and
88.3%), COSY falls from 66% to 43%, and 70 pairs survive every routine
experiment (was 20). Two analyses were added at the same time:
`heldout_errors.py` (per-atom error of each map on held-out nmrshiftdb2
molecules) and `identification_test.py` (whether a simulated measurement
picks the right molecule of a twin pair). `intensity_rungs.py` now reads
the near-miss list from the rerun directory rather than from `data/`, and
`near_miss_rungs.py` uses the same predictor as the rest of the survey.

## Measured carbons for the nmrshiftdb2 separations (December 2026)

A second review found that the nmrshiftdb2 twins, which are twins on their
measured 13C, had their 2D peak lists built from predicted 13C, so the
network's error could separate pairs whose measured carbons agree.
`find_twins.build_corpus` now keeps each molecule's measured per-atom 13C
and `find_twins.with_measured` puts it into the peak lists in
`tolerance_sensitivity.py`, `twin_chemistry.py` and `twin_nitrogen.py`; only
the protons are predicted. The `pooled` step keeps predicted carbons
(`--predicted-carbons`), because it tests the stereo-blind forward map
itself. HMBC on the 28 constitutional pairs is unchanged (26 counted, 23
count-free); over the tolerance sweep its lowest value moves from 88.2% to
90.0%, and HSQC on the nitrogen pairs from 80% to 60%. `validate_2d.py` now
also reports precision, the share of graph-listed 2-3-bond correlations
present in the assigned records (HMBC 46 of 59). 227 values are checked, including the GEOM-Drug constitutional rates at 1.5 and 2.0 ppm that bracket the held-out error.
