"""Regenerate every headline number of the twin study and check it.

Each *claim* is a number the paper states, the output file and field it is
read from, and the tolerance it must hold to. Each *step* is the committed
script, with the exact arguments, that writes one or more of those files.

    python examples/reproduce.py check          # claims against data/, seconds
    python examples/reproduce.py rerun          # every step into a fresh dir, then check
    python examples/reproduce.py rerun --only stereo field
    python examples/reproduce.py freeze         # record input hashes

``rerun`` never writes into data/: outputs go to ``--out`` (default
.logs/repro/<timestamp>) and the claims are read from there, so a rerun
that disagrees with the committed files shows up as a failed claim rather
than as a silently changed file.

Inputs are frozen by hash in data/frozen/inputs.json. Raw corpora are not
redistributable and are not committed, so their hashes pin the exact
version used; the README in each data/raw/ directory says where to get it.
A mismatch is reported before anything runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
FROZEN = ROOT / "data/frozen/inputs.json"

# Inputs every step may read. Derived files (the shift table) are listed
# with the step that builds them, so they can be rebuilt and compared.
INPUTS = [
    "data/raw/nmrshiftdb2/nmrshiftdb2withsignals.sd",
    "data/raw/nmrshiftdb2/nmrshiftdb2withsignals_3d.sd",
    "data/raw/geom/summary_drugs.json",
    "data/raw/bmrb-stats/aa_filt.csv",          # committed: BMRB updates it in place
    "data/raw/delta50/DELTA50-dataset-v1.0.0.zip",
    "data/raw/qm9/dsgdb9nsd.xyz.tar.bz2",
    "data/ml/nmrshiftdb_shifts.jsonl",          # examples/extract_shifts.py
    "data/delta50_evaluation.json",             # examples/evaluate_scaling.py (DFT)
    "data/scaling_fit_both.json",               # examples/fit_scaling.py (DFT)
    "data/delta_learning_set.json",             # the DFT shieldings train_delta.py learns from
    "data/stereo_pairs.json",                   # examples/stereo_twins.py pairs/controls
    "data/stereo_dft.jsonl",                    # examples/stereo_twins.py dft (~20 h DFT)
    "data/stereo_dft_crest.jsonl",              # ... --sampler crest (~30 h CREST + DFT)
    "data/crest_controls.json",                 # examples/crest_controls.py (~12 h CREST)
    "data/frozen/nitrogen_orca.tar.xz",         # examples/twin_nitrogen.py (~4.5 h DFT)
    "data/showcase_delta.json",                 # examples/showcase_dft.py (DFT, Fig. 2)
    "src/nmrforge/data/models/shift_gnn_13c.pt",
    "src/nmrforge/data/models/shift_gnn_1h.pt",
    "src/nmrforge/data/models/delta_gnn.pt",
    "src/nmrforge/data/fitted_scaling.json",
]


@dataclass
class Step:
    name: str
    argv: list[str]          # {o} is replaced by the output directory
    outputs: list[str]
    minutes: float
    prepare: str = ""


STEPS = [
    Step("twins", ["find_twins.py", "--thresholds", "0.1", "0.25", "0.5", "1.0", "1.344", "2.0",
                   "2.226", "3.0", "--out", "{o}/twins_nmrshiftdb.json",
                   "--split-out", "{o}/twin_skeleton_split.json"],
         ["twins_nmrshiftdb.json", "twin_skeleton_split.json"], 3),
    Step("geom", ["twins_geom.py", "--threshold", "1.344", "--out", "{o}/twins_geom_1p344.json"],
         ["twins_geom_1p344.json"], 20),
    Step("chemistry", ["twin_chemistry.py", "--threshold", "1.344",
                       "--out", "{o}/twin_chemistry_1p344.json"],
         ["twin_chemistry_1p344.json"], 5),
    Step("pooled", ["twin_chemistry.py", "--include-stereo", "--predicted-carbons", "--threshold", "2.226",
                    "--out", "{o}/twin_chemistry_stereo_2p226.json"],
         ["twin_chemistry_stereo_2p226.json"], 3),
    Step("nitrogen", ["twin_nitrogen.py", "--reuse-scratch", "--scratch", "{o}/n15",
                      "--score-within", "1.344", "--out", "{o}/twin_nitrogen_1p344_tol4.json"],
         ["twin_nitrogen_1p344_tol4.json"], 5, prepare="unpack_nitrogen"),
    # Spin-dynamics simulation of caryophyllene oxide (Fig. 2); the DFT input,
    # showcase_delta.json, is a committed checkpoint.
    Step("showcase", ["showcase_data.py", "--out", "{o}/showcase.json"],
         ["showcase.json"], 20),
    Step("heldout", ["heldout_errors.py", "--out", "{o}/heldout_errors.json"],
         ["heldout_errors.json"], 2),
    Step("delta50", ["benchmark_three_way.py", "--out", "{o}/delta50_three_way.json"],
         ["delta50_three_way.json"], 2),
    Step("twod", ["validate_2d.py", "--out", "{o}/twod_validation.json"],
         ["twod_validation.json"], 5),
    Step("hsqc", ["validate_hsqc.py", "--out", "{o}/hsqc_validation.json"],
         ["hsqc_validation.json"], 20),
    Step("field", ["field_sweep.py", "--sigmas", "0", "0.005", "0.01", "0.02", "0.05", "0.134",
                   "--out", "{o}/field_sigma_sweep.json"],
         ["field_sigma_sweep.json"], 30),
    Step("residue", ["residue_confusion.py", "--out", "{o}/residue_confusion.json"],
         ["residue_confusion.json"], 2),
    Step("tolerance", ["tolerance_sensitivity.py", "--out", "{o}/tolerance_sensitivity.json"],
         ["tolerance_sensitivity.json"], 15),
    Step("peakcount", ["peak_count_robustness.py", "--out", "{o}/peak_count_robustness.json"],
         ["peak_count_robustness.json"], 18),
    Step("measured", ["measured_twins.py", "--out", "{o}/measured_twins.json"],
         ["measured_twins.json"], 5),
    Step("stereo", ["stereo_twins.py", "analyse", "--result-dir", "{o}"],
         ["stereo_twins.json"], 3),
    Step("stereocrest", ["stereo_twins.py", "analyse", "--checkpoint", "data/stereo_dft_crest.jsonl",
                         "--result-dir", "{o}"], ["stereo_twins_crest.json"], 3),
    Step("stereostats", ["stereo_noise_stats.py", "--results", "{o}",
                         "--out", "{o}/stereo_noise_stats.json"], ["stereo_noise_stats.json"], 1),
    Step("stereomeasured", ["stereo_measured_test.py", "--out", "{o}/stereo_measured_test.json"],
         ["stereo_measured_test.json"], 2),
    Step("dissimilar", ["twin_dissimilar.py", "--out", "{o}/twin_dissimilar.json"],
         ["twin_dissimilar.json"], 3),
    Step("nearmiss", ["near_misses.py", "--out", "{o}/near_misses.json"], ["near_misses.json"], 15),
    Step("identify", ["identification_test.py", "--pairs", "{o}/near_misses.json",
                      "--heldout", "{o}/heldout_errors.json", "--out", "{o}/identification_test.json"],
         ["identification_test.json"], 4),
    Step("intensity", ["intensity_rungs.py", "--results", "{o}", "--out", "{o}/intensity_rungs.json"],
         ["intensity_rungs.json"], 15),
    Step("qm9", ["twins_qm9.py", "--out", "{o}/twins_qm9.json"], ["twins_qm9.json"], 10),
    Step("rungs", ["near_miss_rungs.py", "--results", "{o}", "--out", "{o}/near_miss_rungs.json"],
         ["near_miss_rungs.json"], 2),
    Step("margins", ["separation_margins.py", "--results", "{o}", "--out", "{o}/separation_margins.json"],
         ["separation_margins.json"], 1),
    Step("rates", ["twin_rates_by_mode.py", "--out", "{o}/twin_rates_by_mode.json"],
         ["twin_rates_by_mode.json"], 60),
] + [
    Step(f"stereo{k}", ["stereo_twins.py", "analyse", "--tolerance-scale", k, "--result-dir", "{o}"],
         [f"stereo_twins_scale{k}.json"], 3)
    for k in ("0.5", "0.75", "1.5", "2")
]


@dataclass
class Claim:
    id: str
    text: str
    file: str
    get: object              # callable(data) -> float
    expected: float
    tol: float = 0.0


def _has_xh(smiles: str) -> bool:
    """Whether a molecule has a proton on N, O or S."""
    from rdkit import Chem

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    return any(a.GetSymbol() == "H" and a.GetNeighbors()[0].GetSymbol() in ("N", "O", "S")
               for a in mol.GetAtoms())


def pct(a, b):
    return 100.0 * a / b


LC = "DFT + learned correction"
CLAIMS = [
    # -- the yardstick
    Claim("mae-c-gnn", "13C graph network, DELTA50 MAE (ppm)", "delta50_three_way.json",
          lambda d: d["13C"]["gnn"]["mae_ppm"], 1.344, 0.0005),
    Claim("mae-h-gnn", "1H graph network, DELTA50 MAE (ppm)", "delta50_three_way.json",
          lambda d: d["1H"]["gnn"]["mae_ppm"], 0.134, 0.0005),
    Claim("mae-c-dft", "13C DFT + scaling, DELTA50 MAE (ppm)", "delta50_three_way.json",
          lambda d: d["13C"]["dft"]["mae_ppm"], 2.226, 0.0005),
    Claim("mae-h-dft", "1H DFT + scaling, DELTA50 MAE (ppm)", "delta50_three_way.json",
          lambda d: d["1H"]["dft"]["mae_ppm"], 0.081, 0.0005),
    Claim("mae-c-delta", "13C DFT + learned correction, DELTA50 MAE (ppm)", "delta50_three_way.json",
          lambda d: d["13C"]["delta"]["mae_ppm"], 1.158, 0.0005),
    Claim("mae-h-delta", "1H DFT + learned correction, DELTA50 MAE (ppm)", "delta50_three_way.json",
          lambda d: d["1H"]["delta"]["mae_ppm"], 0.064, 0.0005),
    # -- the forward map's 2D simulation against assigned experiment
    Claim("cosy-recall", "COSY correlations reproduced, of 34", "twod_validation.json",
          lambda d: d["cosy"]["overall"]["matched"], 34),
    Claim("hmbc-recall", "HMBC correlations up to 3 bonds reproduced, of 89", "twod_validation.json",
          lambda d: sum(v["matched"] for k, v in d["hmbc"]["by_separation"].items() if int(k) <= 3), 86),
    Claim("hmbc-recall-n", "HMBC correlations up to 3 bonds, total", "twod_validation.json",
          lambda d: sum(v["total"] for k, v in d["hmbc"]["by_separation"].items() if int(k) <= 3), 89),
    Claim("cosy-recall-3bond", "COSY correlations of 2-3 bonds reproduced, of 28", "twod_validation.json",
          lambda d: sum(v["matched"] for k, v in d["cosy"]["by_separation"].items() if int(k) <= 3), 28),
    Claim("hmbc-precision", "graph-listed 2-3-bond HMBC peaks present in assigned records", "twod_validation.json",
          lambda d: d["hmbc"]["precision"]["in_record"], 46),
    Claim("hmbc-precision-n", "graph-listed 2-3-bond HMBC peaks among assigned atoms", "twod_validation.json",
          lambda d: d["hmbc"]["precision"]["graph_listed"], 59),
    Claim("hsqc-recall", "HSQC cross peaks reproduced, % of expected (400 molecules)",
          "hsqc_validation.json", lambda d: pct(d["matched"], d["expected"]), 100.0),
    # -- how often twins occur
    Claim("rate-1p344", "nmrshiftdb2 molecules with a twin at 1.344 ppm (%)", "twins_nmrshiftdb.json",
          lambda d: pct(d["levels"]["1.344"]["molecules"], d["corpus"]), 0.73, 0.005),
    Claim("rate-2p226", "nmrshiftdb2 molecules with a twin at 2.226 ppm (%)", "twins_nmrshiftdb.json",
          lambda d: pct(d["levels"]["2.226"]["molecules"], d["corpus"]), 1.82, 0.005),
    Claim("corpus-nmrshiftdb", "nmrshiftdb2 distinct structures with 13C", "twins_nmrshiftdb.json",
          lambda d: d["corpus"], 28075),
    Claim("stereo-share-nmrshiftdb", "nmrshiftdb2 twin pairs sharing a skeleton at 1.344 ppm (%)",
          "twin_skeleton_split.json", lambda d: pct(d["1.344"]["same_connectivity"], d["1.344"]["pairs"]),
          73.83, 0.01),
    Claim("constitutional-nmrshiftdb", "nmrshiftdb2 constitutional twin pairs at 1.344 ppm",
          "twin_skeleton_split.json", lambda d: d["1.344"]["different_skeleton"], 28),
    Claim("corpus-geom", "GEOM-Drug molecules", "twins_geom_1p344.json", lambda d: d["corpus"], 290663),
    Claim("constitutional-geom", "GEOM-Drug constitutional twin pairs at 1.344 ppm",
          "twins_geom_1p344.json", lambda d: d["pairs"], 497),
    Claim("stereo-share-geom", "GEOM-Drug twin pairs that are stereoisomers (%)", "twins_geom_1p344.json",
          lambda d: pct(d["stereo_pairs_set_aside"], d["stereo_pairs_set_aside"] + d["pairs"]), 84.68, 0.01),
    # -- which experiment breaks constitutional twins (GEOM, counted rule)
    *[Claim(f"hmbc-size-{b}", f"HMBC separates, GEOM {b} resonances (%)", "twins_geom_1p344.json",
            lambda d, b=b: d["by_size"][b]["hmbc"], v, 0.01)
      for b, v in (("8-10", 95.0), ("11-14", 84.76), ("15-20", 86.92), ("21-30", 80.28))],
    Claim("hmbc-chem-min", "HMBC separates, worst chemistry class (%)", "twins_geom_1p344.json",
          lambda d: min(c["hmbc"] for c in d["by_chemistry"].values()), 83.23, 0.01),
    Claim("hmbc-chem-max", "HMBC separates, best chemistry class (%)", "twins_geom_1p344.json",
          lambda d: max(c["hmbc"] for c in d["by_chemistry"].values()), 85.50, 0.01),
    Claim("cosy-chem-min", "COSY, worst chemistry class (%)", "twins_geom_1p344.json",
          lambda d: min(c["cosy"] for c in d["by_chemistry"].values()), 40.99, 0.01),
    Claim("cosy-chem-max", "COSY, best chemistry class (%)", "twins_geom_1p344.json",
          lambda d: max(c["cosy"] for c in d["by_chemistry"].values()), 54.69, 0.01),
    # -- robustness of that answer
    Claim("tol-hmbc-min", "HMBC, GEOM, lowest over tolerance x0.5-x2 (%)", "tolerance_sensitivity.json",
          lambda d: min(r["hmbc"] for r in d["corpora"]["GEOM-Drug"].values()), 70.87, 0.01),
    Claim("tol-hmbc-max", "HMBC, GEOM, highest over tolerance x0.5-x2 (%)", "tolerance_sensitivity.json",
          lambda d: max(r["hmbc"] for r in d["corpora"]["GEOM-Drug"].values()), 91.26, 0.01),
    *[Claim(f"hmbc-{r.replace(' ', '-')}", f"HMBC separates GEOM twins, rule: {r} (%)",
            "peak_count_robustness.json",
            lambda d, r=r: d["GEOM-Drug"]["separated_pct"]["hmbc"][r], v, 0.05)
      for r, v in (("counted", 85.71), ("count-free", 80.28), ("dropout 0.3", 77.72),
                   ("dropout 0.5", 73.23))],
    Claim("next-best-count-free", "best non-HMBC experiment, count-free (%)", "peak_count_robustness.json",
          lambda d: max(v["count-free"] for e, v in d["GEOM-Drug"]["separated_pct"].items() if e != "hmbc"),
          56.54, 0.05),
    Claim("measured-pairs", "fully assigned constitutional twin pairs, measured 1H and 13C",
          "measured_twins.json", lambda d: d["pairs"], 5),
    Claim("measured-hmbc", "HMBC separates them on measured data, counted", "measured_twins.json",
          lambda d: d["all"]["hmbc"]["both"] + d["all"]["hmbc"]["measured_only"], 5),
    Claim("measured-hmbc-count-free", "HMBC separates them on measured data, count-free",
          "measured_twins.json",
          lambda d: sum(r["measured_count_free"]["hmbc"]["count-free"] for r in d["rows"]), 3),
    Claim("pooled-hmbc-different", "HMBC, stereo-blind map, different-skeleton twins at 2.226 ppm (%)",
          "twin_chemistry_stereo_2p226.json",
          lambda d: d["separating_power_by_skeleton"]["different skeleton"]["hmbc"], 95.83, 0.01),
    Claim("pooled-hmbc-same", "HMBC, stereo-blind map, same-skeleton twins at 2.226 ppm (%)",
          "twin_chemistry_stereo_2p226.json",
          lambda d: d["separating_power_by_skeleton"]["same skeleton"]["hmbc"], 0.67, 0.01),
    Claim("n15-pairs", "N-containing constitutional twin pairs with 15N DFT", "twin_nitrogen_1p344_tol4.json",
          lambda d: d["pairs_scored"], 10),
    Claim("n15-pairs-no-dft", "N-containing constitutional twin pairs lacking 15N DFT", "twin_nitrogen_1p344_tol4.json",
          lambda d: d["pairs_without_15n_dft"], 1),
    # -- field strength
    Claim("field-gain-ours", "JS gain, 1.2 GHz over 43 MHz, at 0.134 ppm 1H error (ratio)",
          "field_sigma_sweep.json",
          lambda d: d["sets"]["twins"]["0.134"]["1200"] / d["sets"]["twins"]["0.134"]["43"], 1.257, 0.005),
    Claim("field-gain-perfect", "JS gain, 1.2 GHz over 43 MHz, perfect prediction (ratio)",
          "field_sigma_sweep.json",
          lambda d: d["sets"]["twins"]["0.0"]["1200"] / d["sets"]["twins"]["0.0"]["43"], 3.49, 0.01),
    # -- stereoisomers with the stereo-aware map
    Claim("control-median-c", "nmrshiftdb2 mirror controls, median 13C gap (ppm)", "stereo_twins.json",
          lambda d: d["enantiomer_control_by_source"]["nmrshiftdb2 C"]["median"], 0.734, 0.001),
    Claim("control-worst-c", "nmrshiftdb2 mirror controls, worst 13C gap (ppm)", "stereo_twins.json",
          lambda d: d["enantiomer_control_by_source"]["nmrshiftdb2 C"]["max"], 8.061, 0.001),
    Claim("control-n", "nmrshiftdb2 mirror controls", "stereo_twins.json",
          lambda d: d["enantiomer_control_by_source"]["nmrshiftdb2 C"]["n"], 22),
    Claim("stereo-own-hmbc", "nmrshiftdb2 diastereomers, HMBC, own-control floor (%)", "stereo_twins.json",
          lambda d: d["by_map"][f"{LC}, own control"]["all"]["hmbc"], 89.47, 0.01),
    Claim("stereo-own-any", "nmrshiftdb2 diastereomers, any experiment, own-control floor (%)",
          "stereo_twins.json", lambda d: d["by_map"][f"{LC}, own control"]["all"]["any"], 94.74, 0.01),
    Claim("stereo-floor-any", "all stereo pairs, any experiment, worst-control floor (%)",
          "stereo_twins.json", lambda d: d["by_map"][f"{LC}, noise-floored"]["all"]["any"], 89.39, 0.01),
    Claim("stereo-unfloored-fp", "mirror controls wrongly separated without a floor, any (%)",
          "stereo_twins.json",
          lambda d: d["by_map"][LC]["nmrshiftdb2 enantiomers, CONTROL"]["any"], 63.64, 0.01),
    *[Claim(f"stereo-own-any-x{k}", f"own-control floor, any experiment, tolerance x{k} (%)",
            f"stereo_twins_scale{k}.json",
            lambda d: d["by_map"][f"{LC}, own control"]["all"]["any"], v, 0.01)
      for k, v in (("0.5", 94.74), ("0.75", 94.74), ("1.5", 78.95), ("2", 78.95))],
    # -- what collides
    Claim("qm9-rate-2ppm", "QM9 molecules with a twin at 2.0 ppm (%)", "twins_qm9.json",
          lambda d: pct(d["levels"]["2.0"]["molecules"], d["corpus"]), 3.33, 0.005),
    Claim("dissimilar-pairs", "measured twin pairs at 1.344 ppm with >=5 resonances", "twin_dissimilar.json",
          lambda d: d["1.344"]["pairs"], 25),
    Claim("dissimilar-tanimoto", "their median Tanimoto similarity", "twin_dissimilar.json",
          lambda d: d["1.344"]["median_tanimoto"], 0.56, 0.005),
    *[Claim(f"geom-stereo-{k}", f"GEOM-Drug stereo twin pairs that are {k} (%)", "stereo_pairs.json",
            lambda d, ks=ks: pct(sum(v for kk, v in d["counts"].items() if kk.startswith("GEOM-Drug|")
                                   and kk.split("|")[1] in ks),
                               sum(v for kk, v in d["counts"].items() if kk.startswith("GEOM-Drug|"))),
            v, 0.5)
      for k, ks, v in (("unspecified", ("unspecified",), 54.0), ("enantiomers", ("enantiomers",), 12.7),
                       ("diastereomers or E-Z", ("diastereomers", "E/Z"), 33.1))],
    # -- stereo noise and CREST
    Claim("etkdg-noise-rho", "ETKDG control gap vs difference in minima, Spearman", "stereo_noise_stats.json",
          lambda d: d["etkdg_gap_vs_dEmin_spearman"], 0.904, 0.001),
    Claim("etkdg-noise-agree", "median 13C control gap, minima agree (ppm)", "stereo_noise_stats.json",
          lambda d: d["median_gap_minima_agree"], 0.254, 0.001),
    Claim("etkdg-noise-disagree", "median 13C control gap, minima disagree (ppm)", "stereo_noise_stats.json",
          lambda d: d["median_gap_minima_disagree"], 2.711, 0.001),
    Claim("crest-fixed", "failing controls whose minima CREST brought into agreement", "stereo_noise_stats.json",
          lambda d: d["crest_fixed"], 3),
    Claim("crest-failing", "failing controls CREST could complete", "stereo_noise_stats.json",
          lambda d: d["crest_failing_controls"], 5),
    Claim("paired-n", "controls under both samplers", "stereo_noise_stats.json",
          lambda d: d["paired"]["n"], 17),
    Claim("paired-etkdg-median", "median 13C control gap, ETKDG, same controls (ppm)", "stereo_noise_stats.json",
          lambda d: d["paired"]["etkdg_median_C"], 0.607, 0.001),
    Claim("paired-crest-median", "median 13C control gap, CREST, same controls (ppm)", "stereo_noise_stats.json",
          lambda d: d["paired"]["crest_median_C"], 0.015, 0.001),
    Claim("paired-improved", "controls whose gap CREST reduced", "stereo_noise_stats.json",
          lambda d: d["paired"]["improved"], 15),
    Claim("crest-worst", "worst 13C control gap with CREST (ppm)", "stereo_twins_crest.json",
          lambda d: d["enantiomer_control_by_source"]["nmrshiftdb2 C"]["max"], 2.950, 0.001),
    Claim("crest-control-fp", "mirror controls wrongly separated, CREST, no floor (%)", "stereo_twins_crest.json",
          lambda d: d["by_map"][LC]["nmrshiftdb2 enantiomers, CONTROL"]["any"], 10.53, 0.01),
    Claim("crest-diast-any", "diastereomers separated by some experiment, CREST, no floor (%)",
          "stereo_twins_crest.json", lambda d: d["by_map"][LC]["nmrshiftdb2 diastereomers"]["any"], 100.0, 0.01),
    Claim("crest-diast-hmbc", "diastereomers separated by HMBC, CREST, no floor (%)",
          "stereo_twins_crest.json", lambda d: d["by_map"][LC]["nmrshiftdb2 diastereomers"]["hmbc"], 94.12, 0.01),
    Claim("crest-diast-n", "diastereomer pairs with CREST ensembles", "stereo_twins_crest.json",
          lambda d: d["by_map"][LC]["nmrshiftdb2 diastereomers"]["pairs"], 17),
    Claim("crest-own-any", "own-control floor, any experiment, CREST (%)", "stereo_twins_crest.json",
          lambda d: d["by_map"][f"{LC}, own control"]["all"]["any"], 93.75, 0.01),
    Claim("crest-own-hmbc", "own-control floor, HMBC, CREST (%)", "stereo_twins_crest.json",
          lambda d: d["by_map"][f"{LC}, own control"]["all"]["hmbc"], 87.5, 0.01),
    Claim("crest-floor-diast-any", "worst-control floor, diastereomers, any, CREST (%)", "stereo_twins_crest.json",
          lambda d: d["by_map"][f"{LC}, noise-floored"]["nmrshiftdb2 diastereomers"]["any"], 76.47, 0.01),
    # -- does a measured spectrum pick the right diastereomer? (stereo_measured_test.py)
    Claim("meas-stereo-identical", "CREST diastereomer pairs with identical measured 13C lists",
          "stereo_measured_test.json",
          lambda d: d["summary"][f"13C | {LC} | diastereomers"]["identical_measured"], 2),
    Claim("meas-stereo-decidable", "CREST diastereomer pairs a measured spectrum could decide",
          "stereo_measured_test.json",
          lambda d: d["summary"][f"13C | {LC} | diastereomers"]["pairs_decidable"], 15),
    *[Claim(f"meas-stereo-{k.replace('_', '-')}-{'lc' if m == LC else 'scaling'}", f"{text}, {m}", "stereo_measured_test.json",
            lambda d, k=k, m=m: d["summary"][f"13C | {m} | diastereomers"][k], v)
      for m, k, text, v in (
          (LC, "pairs_correct", "diastereomer pairs assigned correctly, squared-error rule", 8),
          ("DFT + scaling", "pairs_correct", "diastereomer pairs assigned correctly, squared-error rule", 8),
          (LC, "pairs_correct_mae", "diastereomer pairs assigned correctly, MAE rule", 9),
          ("DFT + scaling", "pairs_correct_mae", "diastereomer pairs assigned correctly, MAE rule", 6),
          (LC, "spectra_correct", "measured 13C spectra (of 30) assigned correctly, MAE", 16),
          ("DFT + scaling", "spectra_correct", "measured 13C spectra (of 30) assigned correctly, MAE", 18),
          (LC, "pairs_clear", "pairs whose measured 13C differ by >= 1 ppm somewhere", 9),
          (LC, "pairs_clear_correct", "of those, assigned correctly, squared-error rule", 6),
          ("DFT + scaling", "dp4_pairs_confident", "pairs DP4 assigns either way with P > 0.95", 0),
          ("DFT + scaling", "dp4_pairs_favour_right", "pairs where DP4 favours the right assignment", 9))],
    *[Claim(f"meas-stereo-dp4-{k[4:7]}", f"DP4 probability of the right assignment, {k[4:7]} over pairs",
            "stereo_measured_test.json",
            lambda d, k=k: d["summary"]["13C | DFT + scaling | diastereomers"][k], v, 0.005)
      for k, v in (("dp4_min_p_right", 0.22), ("dp4_max_p_right", 0.71))],
    Claim("meas-stereo-sign", "median share of clearly differing carbons with the right sign of difference",
          "stereo_measured_test.json",
          lambda d: d["summary"][f"13C | {LC} | diastereomers"]["median_sign_agreement_large"], 0.5, 0.005),
    Claim("meas-stereo-maxdiff-meas", "median largest measured 13C difference within a pair (ppm)",
          "stereo_measured_test.json",
          lambda d: d["summary"][f"13C | {LC} | diastereomers"]["median_measured_max_diff"], 1.05, 0.005),
    Claim("meas-stereo-maxdiff-pred", "median largest predicted 13C difference within a pair (ppm)",
          "stereo_measured_test.json",
          lambda d: d["summary"][f"13C | {LC} | diastereomers"]["median_predicted_max_diff"], 2.89, 0.005),
    # -- added with the longer manuscript
    *[Claim(f"geom-twin-rate-{b}", f"GEOM-Drug molecules with a constitutional twin, {b} resonances (%)",
            "twins_geom_1p344.json", lambda d, b=b: d["by_size"][b]["twin_rate_pct"], v, 0.001)
      for b, v in (("8-10", 0.172), ("11-14", 0.364), ("21-30", 0.373))],
    Claim("hmbc-same-count", "GEOM twin pairs with equal HMBC peak counts (%)", "peak_count_robustness.json",
          lambda d: d["GEOM-Drug"]["same_peak_count_pct"]["hmbc"], 66.20, 0.01),
    Claim("hsqc-same-count", "GEOM twin pairs with equal HSQC peak counts (%)", "peak_count_robustness.json",
          lambda d: d["GEOM-Drug"]["same_peak_count_pct"]["hsqc"], 100.0, 0.01),
    *[Claim(f"n15-{k.replace(' ', '').replace('+', '-')}", f"N-containing pairs separated by {k} (%)",
            "twin_nitrogen_1p344_tol4.json", lambda d, k=k: d["rows"][k]["n_containing_pct"], v, 0.01)
      for k, v in (("hmbc", 90.00), ("hmbc + 15N", 100.00), ("15N", 50.0), ("hsqc15n", 10.00),
                   ("hsqc", 60.00))],
    Claim("tol-1h-x1", "1H separates GEOM twins at the measured tolerance (%)", "tolerance_sensitivity.json",
          lambda d: d["corpora"]["GEOM-Drug"]["1.0"]["1H"], 43.46, 0.05),
    Claim("tol-1h-x2", "1H separates GEOM twins at twice the tolerance (%)", "tolerance_sensitivity.json",
          lambda d: d["corpora"]["GEOM-Drug"]["2.0"]["1H"], 31.27, 0.05),
    Claim("tol-nmrshiftdb-hmbc-min", "HMBC, nmrshiftdb2, lowest over x0.5-x2 (%)", "tolerance_sensitivity.json",
          lambda d: min(r["hmbc"] for r in d["corpora"]["nmrshiftdb2"].values()), 90.00, 0.01),
    Claim("tol-nmrshiftdb-hmbc-max", "HMBC, nmrshiftdb2, highest over x0.5-x2 (%)", "tolerance_sensitivity.json",
          lambda d: max(r["hmbc"] for r in d["corpora"]["nmrshiftdb2"].values()), 100.0, 0.01),
    Claim("field-nontwin-43", "JS divergence, non-twins, 43 MHz, 0.134 ppm (bits)", "field_sigma_sweep.json",
          lambda d: d["sets"]["non-twins"]["0.134"]["43"], 0.276, 0.001),
    Claim("field-nontwin-1200", "JS divergence, non-twins, 1.2 GHz, 0.134 ppm (bits)", "field_sigma_sweep.json",
          lambda d: d["sets"]["non-twins"]["0.134"]["1200"], 0.333, 0.001),
    Claim("field-twin-43", "JS divergence, twins, 43 MHz, 0.134 ppm (bits)", "field_sigma_sweep.json",
          lambda d: d["sets"]["twins"]["0.134"]["43"], 0.023, 0.001),
    *[Claim(f"crest-diast-{e}", f"diastereomers separated by {e}, CREST, no floor (%)",
            "stereo_twins_crest.json",
            lambda d, e=e: d["by_map"][LC]["nmrshiftdb2 diastereomers"][e], v, 0.01)
      for e, v in (("13C", 88.24), ("1H", 94.12), ("hsqc", 94.12))],
    Claim("crest-ez-any", "E/Z pairs separated by any experiment, CREST (%)", "stereo_twins_crest.json",
          lambda d: d["by_map"][LC]["nmrshiftdb2 E/Z"]["any"], 66.67, 0.01),
    Claim("near-miss-counted", "GEOM twin pairs no experiment separates, counting rule", "near_misses.json",
          lambda d: d["survive_all_2d_counted"], 70),
    Claim("near-miss-count-free", "GEOM twin pairs no experiment separates, count-free", "near_misses.json",
          lambda d: d["survive_all_2d_count_free"], 76),
    Claim("near-miss-min-tanimoto", "lowest Tanimoto similarity among those 70 pairs", "near_misses.json",
          lambda d: min(r["tanimoto"] for r in d["survivors"]), 0.667, 0.001),
    Claim("dept-twin-pairs", "nmrshiftdb2 twin pairs still twins with DEPT, at 1.344 ppm",
          "intensity_rungs.json", lambda d: d["nmrshiftdb2"]["twin_pairs_with_dept"], 100),
    Claim("dept-twin-rate", "nmrshiftdb2 molecules with a twin once DEPT must match (%)",
          "intensity_rungs.json", lambda d: d["nmrshiftdb2"]["twin_rate_pct_with_dept"], 0.68, 0.005),
    *[Claim(f"int-{e}-{rule}", f"GEOM constitutional twins separated by {e}, {rule} (%)",
            "intensity_rungs.json",
            lambda d, e=e, rule=rule: d["GEOM-Drug"]["constitutional"][e][rule], v, 0.05)
      for e, rule, v in (("13c_dept", "counted", 21.33), ("1h_int", "counted", 56.5),
                         ("1h_int", "count_free", 54.73), ("1H", "counted", 43.46))],
    Claim("near-miss-int", "near misses separated by 1H integrals", "intensity_rungs.json",
          lambda d: d["near_misses"]["separated_by"]["1h_int"], 9),
    Claim("near-miss-dept", "near misses separated by DEPT", "intensity_rungs.json",
          lambda d: d["near_misses"]["separated_by"]["13c_dept"], 0),
    Claim("near-miss-survive-all", "near misses no experiment separates, intensities included",
          "intensity_rungs.json", lambda d: d["near_misses"]["survive_everything"], 61),
    Claim("dft-heldout-c", "13C DFT with fitted scaling, nmrshiftdb2 held-out MAE (ppm)", "scaling_fit_both.json",
          lambda d: d["fits"]["13C"]["test"]["mae_ppm"], 2.479, 0.0005),
    Claim("dft-heldout-h", "1H DFT with fitted scaling, nmrshiftdb2 held-out MAE (ppm)", "scaling_fit_both.json",
          lambda d: d["fits"]["1H"]["test"]["mae_ppm"], 0.211, 0.0005),
    *[Claim(f"rung-{e}-{rule}", f"near misses separated by {e}, {rule}", "near_miss_rungs.json",
            lambda d, e=e, rule=rule: d["separated"][e][rule], v)
      for e, rule, v in (("hmbc_lr", "counted", 47), ("hmbc_lr", "count_free", 44),
                         ("inadequate", "counted", 2), ("h2bc", "counted", 0))],
    Claim("rung-survive", "near misses no tested experiment separates", "near_miss_rungs.json",
          lambda d: d["survive_all_extra_counted"], 21),
    *[Claim(f"margin-{e}", f"median separation margin of {e}, equal-count pairs (tolerances)",
            "separation_margins.json", lambda d, e=e: d["margins"][e]["median_tolerances"], v, 0.005)
      for e, v in (("hmbc", 1.91), ("1H", 0.88), ("hsqc", 1.31), ("cosy", 0.33))],
    Claim("margin-hmbc-2", "HMBC separations beyond two tolerances (%)", "separation_margins.json",
          lambda d: d["margins"]["hmbc"]["share_above_2_pct"], 48, 0.5),
    Claim("margin-others-2-min", "lowest share beyond two tolerances, other experiments (%)",
          "separation_margins.json",
          lambda d: min(d["margins"][e]["share_above_2_pct"] for e in ("1H", "hsqc", "cosy")), 10, 0.5),
    Claim("margin-others-2-max", "highest share beyond two tolerances, other experiments (%)",
          "separation_margins.json",
          lambda d: max(d["margins"][e]["share_above_2_pct"] for e in ("1H", "hsqc", "cosy")), 33, 0.5),
    *[Claim(f"rho-rot-{m}", f"control noise against rotatable bonds, {m} (Spearman)", "separation_margins.json",
            lambda d, m=m: d["control_noise_vs_flexibility"][m]["rho_rotatable"], v, 0.005)
      for m, v in (("etkdg", 0.74), ("crest", 0.52))],
    *[Claim(f"control-{nuc}-{m}", f"median {nuc} mirror-image gap on the shared controls, {m} (ppm)",
            "separation_margins.json", lambda d, nuc=nuc, m=m: d["shared_controls"][m][f"median_{nuc}"], v, 0.0005)
      for nuc, m, v in (("13C", "etkdg", 0.607), ("13C", "crest", 0.015), ("1H", "etkdg", 0.141),
                        ("1H", "crest", 0.107))],
    Claim("control-1h-crest-above", "shared controls whose CREST 1H gap exceeds 0.064 ppm",
          "separation_margins.json", lambda d: d["shared_controls"]["crest"]["above_1H_error"], 10),
    *[Claim(f"rate-{k}", text, "twin_rates_by_mode.json", get, v, tol)
      for k, text, get, v, tol in (
          ("c13", "GEOM molecules with a constitutional 13C twin at 1.344 ppm (%)",
           lambda d: d["c13_rate"]["1.344"]["pct"], 0.33, 0.005),
          ("c13-1p5", "GEOM molecules with a constitutional 13C twin at 1.5 ppm (%)",
           lambda d: d["c13_rate"]["1.5"]["pct"], 0.47, 0.005),
          ("c13-2p0", "GEOM molecules with a constitutional 13C twin at 2.0 ppm (%)",
           lambda d: d["c13_rate"]["2.0"]["pct"], 1.09, 0.005),
          ("h1","GEOM molecules with a constitutional 1H twin at 0.134 ppm (%)",
           lambda d: d["h1_rate"]["0.134"]["pct"], 2.54, 0.005),
          ("h1-corrected", "GEOM molecules with a constitutional 1H twin at 0.064 ppm (%)",
           lambda d: d["h1_rate"]["0.064"]["pct"], 0.61, 0.005),
          ("after-hmbc", "GEOM molecules still twinned once HMBC must match (%)",
           lambda d: d["mode_rate_by_scale"]["1.0"]["hmbc"], 0.047, 0.0005),
          ("after-all", "GEOM molecules still twinned once every routine experiment must match (%)",
           lambda d: d["mode_rate_by_scale"]["1.0"]["all"], 0.041, 0.0005),
          ("size-hmbc-max", "highest twin rate by size once HMBC must match (%)",
           lambda d: max(r["hmbc"] for r in d["mode_rate_by_size"].values()), 0.068, 0.0005),
          ("size-8-10", "13C twin rate, 8-10 resonances (%)",
           lambda d: d["mode_rate_by_size"]["8-10"]["13C"], 0.17, 0.005),
          ("size-11-14", "13C twin rate, 11-14 resonances (%)",
           lambda d: d["mode_rate_by_size"]["11-14"]["13C"], 0.36, 0.005),
          ("size-21-30", "13C twin rate, 21-30 resonances (%)",
           lambda d: d["mode_rate_by_size"]["21-30"]["13C"], 0.37, 0.005),
          ("tanimoto-twins", "median Tanimoto of GEOM constitutional twins",
           lambda d: d["tanimoto"]["twins_median"], 0.82, 0.005),
          ("tanimoto-random", "median Tanimoto of random same-formula, same-count isomers",
           lambda d: d["tanimoto"]["non_twins_median"], 0.20, 0.005))],
    # -- amino-acid fragments (pooled BMRB per-atom statistics only)
    Claim("hncacb-accuracy", "fragment typed correctly by HNCACB (%)", "residue_confusion.json",
          lambda d: 100 * d["experiments"]["HNCACB"]["accuracy"], 49.38, 0.01),
    # -- added during the 2026-11 recovery audit: numbers the paper states that
    #    no claim backed before
    Claim("delta50-n-c", "DELTA50 molecules scored for 13C", "delta50_three_way.json",
          lambda d: d["13C"]["n_molecules"], 40),
    Claim("delta50-n-h", "DELTA50 molecules scored for 1H", "delta50_three_way.json",
          lambda d: d["1H"]["n_molecules"], 35),
    Claim("delta50-shifts-c", "DELTA50 13C resonances scored", "delta50_three_way.json",
          lambda d: d["13C"]["n_shifts"], 110),
    Claim("delta50-shifts-h", "DELTA50 1H resonances scored", "delta50_three_way.json",
          lambda d: d["1H"]["n_shifts"], 73),
    Claim("twin-pairs-1p344", "nmrshiftdb2 twin pairs at 1.344 ppm", "twins_nmrshiftdb.json",
          lambda d: d["levels"]["1.344"]["pairs"], 107),
    Claim("twin-pairs-0p1", "nmrshiftdb2 twin pairs at 0.1 ppm", "twins_nmrshiftdb.json",
          lambda d: d["levels"]["0.1"]["pairs"], 40),
    Claim("twin-molecules-1p344", "nmrshiftdb2 molecules with a twin at 1.344 ppm", "twins_nmrshiftdb.json",
          lambda d: d["levels"]["1.344"]["molecules"], 205),
    Claim("geom-twin-pairs-all", "GEOM-Drug twin pairs of any kind at 1.344 ppm", "intensity_rungs.json",
          lambda d: d["GEOM-Drug"]["twin_pairs"], 3244),
    Claim("geom-dept-pairs", "GEOM-Drug twin pairs still twins with DEPT", "intensity_rungs.json",
          lambda d: d["GEOM-Drug"]["twin_pairs_with_dept"], 3138),
    Claim("hsqc-relay", "unassigned HSQC relay peaks, 400 molecules", "hsqc_validation.json",
          lambda d: d["unassigned_relay_peaks"], 392),
    Claim("hsqc-mae-h", "HSQC 1H position error against assignments (ppm)", "hsqc_validation.json",
          lambda d: d["mae_h_ppm"], 0.0035, 0.00005),
    Claim("hsqc-n", "HSQC assigned correlations reproduced", "hsqc_validation.json",
          lambda d: d["matched"], 1854),
    Claim("qm9-corpus", "QM9 molecules compared", "twins_qm9.json", lambda d: d["corpus"], 129437),
    Claim("tanimoto-identical", "GEOM constitutional twin pairs with Tanimoto 1.00", "twin_rates_by_mode.json",
          lambda d: sum(x >= 0.9999 for x in d["tanimoto"]["twins"]), 75),
    Claim("dissimilar-min-tanimoto", "least similar measured twin pair, Tanimoto", "twin_dissimilar.json",
          lambda d: min(r["tanimoto"] for r in d["1.344"]["examples"]), 0.26, 0.005),
    Claim("hmbc-cary-recall", "caryophyllene oxide HMBC correlations reproduced by the scorer, of 58",
          "twod_validation.json",
          lambda d: next(r for r in d["hmbc"]["records"]
                         if r["record"].startswith("caryophyllene_oxide"))["matched"], 55),
    Claim("tol-geom-x2-scored", "GEOM pairs scored at twice the tolerance (all of them)",
          "tolerance_sensitivity.json", lambda d: d["corpora"]["GEOM-Drug"]["2.0"]["scored"], 3294),
    Claim("tol-geom-x2-pairs", "GEOM twin pairs at twice the tolerance", "tolerance_sensitivity.json",
          lambda d: d["corpora"]["GEOM-Drug"]["2.0"]["twin_pairs"], 3294),
    Claim("hncacb-worst", "most frequent HNCACB confusion, lysine typed as methionine (%)",
          "residue_confusion.json",
          lambda d: 100 * d["experiments"]["HNCACB"]["worst_pairs"][0]["rate"], 24.71, 0.01),
    *[Claim(f"showcase-mae-{k}", f"caryophyllene oxide, {lab} (ppm)", "showcase.json", get, v, 0.005)
      for k, lab, get, v in (
          ("c", "graph network 13C MAE", lambda d: d["showcase"]["mae"]["13C"], 2.79),
          ("h", "graph network 1H MAE", lambda d: d["showcase"]["mae"]["1H"], 0.25),
          ("delta-c", "corrected DFT 13C MAE", lambda d: d["showcase"]["delta"]["mae"]["13C"], 4.09),
          ("delta-h", "corrected DFT 1H MAE", lambda d: d["showcase"]["delta"]["mae"]["1H"], 0.27))],
    # -- added after the 2026-12 code audit (COSY ordering, exchangeable protons,
    #    complete-assignment census), with the identification and held-out tests
    *[Claim(f"heldout-{k}", f"per-atom held-out nmrshiftdb2 MAE, {text} (ppm)", "heldout_errors.json", get, v, tol)
      for k, text, get, v, tol in (
          ("gnn-c", "graph network 13C", lambda d: d["graph network, its test split"]["13C"]["mae_ppm"], 1.905, 0.0005),
          ("gnn-h", "graph network 1H", lambda d: d["graph network, its test split"]["1H"]["mae_ppm"], 0.204, 0.0005),
          ("dft-c", "DFT + scaling 13C", lambda d: d["DFT test split"]["DFT + scaling"]["13C"]["mae_ppm"], 2.633, 0.0005),
          ("dft-h", "DFT + scaling 1H", lambda d: d["DFT test split"]["DFT + scaling"]["1H"]["mae_ppm"], 0.218, 0.0005),
          ("lc-c", "DFT + learned correction 13C", lambda d: d["DFT test split"][LC]["13C"]["mae_ppm"], 1.870, 0.0005),
          ("lc-h", "DFT + learned correction 1H", lambda d: d["DFT test split"][LC]["1H"]["mae_ppm"], 0.203, 0.0005),
          ("both-gnn-c", "held out from both, graph network 13C",
           lambda d: d["DFT test split, also held out from the graph network"]["graph network"]["13C"]["mae_ppm"], 1.63, 0.005),
          ("both-lc-c", "held out from both, learned correction 13C",
           lambda d: d["DFT test split, also held out from the graph network"][LC]["13C"]["mae_ppm"], 1.88, 0.005),
          ("both-gnn-h", "held out from both, graph network 1H",
           lambda d: d["DFT test split, also held out from the graph network"]["graph network"]["1H"]["mae_ppm"], 0.114, 0.0005),
          ("both-lc-h", "held out from both, learned correction 1H",
           lambda d: d["DFT test split, also held out from the graph network"][LC]["1H"]["mae_ppm"], 0.148, 0.0005),
          ("gnn-n", "graph network test molecules (count)", lambda d: d["graph network, its test split"]["molecules"], 4349, 0),
          ("dft-n", "DFT test molecules (count)", lambda d: d["DFT test split"]["molecules"], 176, 0),
          ("both-n", "molecules held out from both (count)",
           lambda d: d["DFT test split, also held out from the graph network"]["molecules"], 21, 0))],
    *[Claim(f"identify-{lvl[:4]}-{e}-{rule}", f"right molecule picked by {e}, {rule}, {lvl} (%)",
            "identification_test.json", lambda d, lvl=lvl, e=e, rule=rule: d["levels"][lvl]["identified_pct"][e][rule],
            v, 0.5)
      for lvl, e, rule, v in (("DELTA50 error", "hmbc", "counted", 82), ("DELTA50 error", "hmbc", "count_free", 75),
                              ("held-out nmrshiftdb2 error", "hmbc", "counted", 77),
                              ("held-out nmrshiftdb2 error", "hmbc", "count_free", 67))],
    *[Claim(f"identify-{lvl[:4]}-others-{which}", f"other routine experiments, {which} share identified, {lvl} (%)",
            "identification_test.json",
            lambda d, lvl=lvl, f=f: f(d["levels"][lvl]["identified_pct"][e][r] for e in ("1H", "hsqc", "cosy")
                                      for r in ("counted", "count_free")), v, 0.5)
      for lvl, which, f, v in (("DELTA50 error", "lowest", min, 60), ("DELTA50 error", "highest", max, 68),
                               ("held-out nmrshiftdb2 error", "lowest", min, 57),
                               ("held-out nmrshiftdb2 error", "highest", max, 66))],
    Claim("identify-hmbc-truth-beyond", "trials whose HMBC lies beyond one tolerance of its own prediction (%)",
          "identification_test.json", lambda d: d["levels"]["DELTA50 error"]["truth_beyond_tolerance_pct"]["hmbc"],
          100, 0.5),
    Claim("meas-stereo-dp4-ceiling", "pairs DP4 would assign with P > 0.95 if predictions were exact",
          "stereo_measured_test.json",
          lambda d: d["summary"]["13C | DFT + scaling | diastereomers"]["dp4_ceiling_pairs_above_0.95"], 1),
    Claim("meas-stereo-dp4-ceiling-median", "median DP4 probability if predictions were exact",
          "stereo_measured_test.json",
          lambda d: d["summary"]["13C | DFT + scaling | diastereomers"]["dp4_ceiling_median"], 0.88, 0.005),
    Claim("nmrshiftdb-hmbc-1p344", "HMBC separates nmrshiftdb2 constitutional twins at 1.344 ppm (%)",
          "tolerance_sensitivity.json", lambda d: d["corpora"]["nmrshiftdb2"]["1.0"]["hmbc"], 92.86, 0.01),
    Claim("nmrshiftdb-hmbc-free-1p344", "HMBC count-free, nmrshiftdb2 constitutional twins, measured 13C (%)",
          "tolerance_sensitivity.json", lambda d: d["corpora"]["nmrshiftdb2"]["1.0"]["hmbc count-free"], 82.14, 0.01),
    *[Claim(f"tol-hmbc-free-{which}", f"HMBC count-free, GEOM, {which} over tolerance x0.5-x2 (%)",
            "tolerance_sensitivity.json",
            lambda d, f=f: f(r["hmbc count-free"] for r in d["corpora"]["GEOM-Drug"].values()), v, 0.05)
      for which, f, v in (("lowest", min, 70.7), ("highest", max, 80.28))],
    *[Claim(f"chem-{e}-{which}", f"{e}, GEOM chemistry classes, {which} (%)", "twins_geom_1p344.json",
            lambda d, e=e, f=f: f(c[e] for c in d["by_chemistry"].values()), v, 0.05)
      for e, which, f, v in (("hsqc", "lowest", min, 53.8), ("hsqc", "highest", max, 68.8),
                             ("1H", "lowest", min, 41.0), ("1H", "highest", max, 57.8))],
    *[Claim(f"nmrshiftdb-stereo-{k}", f"nmrshiftdb2 stereoisomeric twin pairs that are {k}", "stereo_pairs.json",
            lambda d, k=k: sum(v for key, v in d["counts"].items()
                               if key.startswith("nmrshiftdb2|") and key.split("|")[1] in k.split("+")), v)
      for k, v in (("unspecified", 45), ("enantiomers", 9), ("diastereomers+E/Z", 25))],
    *[Claim(f"pooled-{k}-pairs", f"stereo-blind map at 2.226 ppm, {k}-skeleton pairs", "twin_chemistry_stereo_2p226.json",
            lambda d, k=k: d["separating_power_by_skeleton"][f"{k} skeleton"]["pairs"], v)
      for k, v in (("different", 120), ("same", 150))],
    Claim("margin-hmbc-equal-count", "GEOM twin pairs with equal HMBC counts", "peak_count_robustness.json",
          lambda d: round(d["GEOM-Drug"]["pairs"] * d["GEOM-Drug"]["same_peak_count_pct"]["hmbc"] / 100), 329),
    Claim("n15-pairs-total", "N-containing constitutional twin pairs at 1.344 ppm", "twin_nitrogen_1p344_tol4.json",
          lambda d: d["pairs_scored"] + d["pairs_without_15n_dft"], 11),
    Claim("near-miss-xh", "near misses where both molecules carry NH or OH", "near_misses.json",
          lambda d: sum(_has_xh(r["a"]) and _has_xh(r["b"]) for r in d["survivors"]), 57),
]

# Stated in the report but not yet backed by a committed output.
UNBACKED: list[str] = []


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_inputs() -> tuple[bool, bool]:
    """Compare inputs with their frozen hashes; return (all present, none changed).

    A fresh clone has none of the raw corpora, which may not be
    redistributed, so a missing input is expected there. A *changed* one
    never is.
    """
    if not FROZEN.exists():
        print("no frozen input hashes; run `reproduce.py freeze` first")
        return False, False
    want = json.loads(FROZEN.read_text())
    present = unchanged = True
    for rel, digest in want.items():
        p = ROOT / rel
        if not p.exists():
            print(f"  MISSING  {rel}")
            present = False
        elif sha256(p) != digest:
            print(f"  CHANGED  {rel}")
            unchanged = False
    if not unchanged:
        print("inputs: DO NOT match the frozen hashes")
    elif not present:
        print("inputs: those present match the frozen hashes; the missing ones are only "
              "needed by `rerun` (see the README in each data/raw/ directory)")
    else:
        print("inputs: all match the frozen hashes")
    return present, unchanged


def evaluate(directory: Path) -> int:
    failed = missing = 0
    for c in CLAIMS:
        f = directory / c.file
        if not f.exists():
            print(f"  ----  {c.id:28s} {c.file} not found")
            missing += 1
            continue
        try:
            got = float(c.get(json.loads(f.read_text())))
        except Exception as exc:
            print(f"  ERR   {c.id:28s} {type(exc).__name__}: {exc}")
            failed += 1
            continue
        good = abs(got - c.expected) <= c.tol + 1e-9
        failed += not good
        print(f"  {'ok  ' if good else 'FAIL'}  {c.id:28s} {got:12.4f}  (stated {c.expected:g}"
              f"{f' +/- {c.tol:g}' if c.tol else ''})  {c.text}")
    for u in UNBACKED:
        print(f"  ??    unbacked: {u}")
    print(f"\n{len(CLAIMS) - failed - missing}/{len(CLAIMS)} claims hold"
          + (f", {failed} FAIL" if failed else "") + (f", {missing} not computed" if missing else ""))
    return 1 if failed else 0


def unpack_nitrogen(out: Path) -> None:
    dest = out / "n15"
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(ROOT / "data/frozen/nitrogen_orca.tar.xz") as tar:
        tar.extractall(dest, filter="data")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["check", "rerun", "freeze", "list"])
    ap.add_argument("--only", nargs="+", default=None, help="steps to rerun")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.mode == "list":
        for s in STEPS:
            print(f"  {s.name:10s} ~{s.minutes:3.0f} min  {' '.join(s.argv)}")
        return 0
    if args.mode == "freeze":
        FROZEN.parent.mkdir(parents=True, exist_ok=True)
        FROZEN.write_text(json.dumps({rel: sha256(ROOT / rel) for rel in INPUTS}, indent=1))
        print(f"written {FROZEN}")
        return 0
    present, unchanged = check_inputs()
    if args.mode == "check":
        return evaluate(ROOT / "data") or (0 if unchanged else 1)

    if not (present and unchanged):
        print("refusing to rerun on inputs that differ from the frozen ones")
        return 1
    out = (args.out or ROOT / ".logs/repro" / time.strftime("%Y%m%d-%H%M%S")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    # frozen inputs that claims are read from directly
    for frozen in ("stereo_pairs.json", "scaling_fit_both.json"):
        shutil.copy(ROOT / "data" / frozen, out / frozen)
    steps = [s for s in STEPS if args.only is None or s.name in args.only]
    print(f"rerunning {len(steps)} steps into {out} (~{sum(s.minutes for s in steps):.0f} min)")
    for s in steps:
        if s.prepare == "unpack_nitrogen":
            unpack_nitrogen(out)
        cmd = [PY, "-u", str(ROOT / "examples" / s.argv[0])] + [a.replace("{o}", str(out))
                                                               for a in s.argv[1:]]
        t0 = time.time()
        with (out / f"{s.name}.log").open("w") as log:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"  {'ok ' if rc == 0 else 'ERR'} {s.name:10s} {time.time() - t0:6.0f} s", flush=True)
    return evaluate(out)


if __name__ == "__main__":
    sys.exit(main())
