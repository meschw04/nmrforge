"""Can a stereo-aware forward map separate stereoisomer twins?

The twin sweeps set stereoisomers aside because the graph network cannot
see stereochemistry: every such pair got the same predicted spectrum. They
are most of the twins -- 85% in GEOM-Drug at 1.344 ppm -- so this asks the
remaining question directly. DFT on a 3D structure does see stereochemistry,
so each molecule is optimised at GFN2 and its shieldings computed at the
production protocol, and the pair is scored with two stereo-aware forward
maps: DFT with fitted scaling factors, and DFT plus the learned correction
(the correction is stereo-blind, but it rides on a baseline that is not).

The ladder gains NOESY, the experiment that reports relative
configuration, from proton-proton distances in the optimised geometry.

Pairs are classified first, because they are not all the same problem:

* **enantiomers** have identical NMR in an achiral solvent; they are
  genuinely isospectral and kept only as a control. DFT on two mirror
  images should agree to within conformer noise, which measures that noise.
* **unspecified** pairs, where either record leaves a stereocentre or
  double bond unassigned, are database ambiguity, not isomer pairs.
* **tautomer/other** pairs share a skeleton but not a graph.
* **E/Z** and **diastereomers** are what this run is for.

Phases, run in order and each resumable:

    stereo_twins.py pairs     # choose and classify pairs
    stereo_twins.py dft       # optimise, verify stereo, compute shieldings
    stereo_twins.py analyse   # score separation
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import random
import sys
import tempfile
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Geometry import Point3D

RDLogger.DisableLog("rdApp.*")

PAIRS = Path("data/stereo_pairs.json")
CHECKPOINT = Path("data/stereo_dft.jsonl")
RESULT = Path("data/stereo_twins.json")

#: tolerances per forward map, DELTA50 MAE with DELTA50 held out
MAPS = {
    "DFT + scaling": {"C": 2.226, "H": 0.081, "N": 4.04},
    "DFT + learned correction": {"C": 1.158, "H": 0.064, "N": 4.04},
}
NOE_CUTOFF = 4.0          # angstrom, r^-6-averaged over equivalent protons


# ---------------------------------------------------------------- classify
def canon(mol) -> str:
    return Chem.MolToSmiles(Chem.RemoveHs(mol))


def flat(mol) -> str:
    m = Chem.Mol(Chem.RemoveHs(mol))
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def mirror(mol) -> str:
    m = Chem.Mol(Chem.RemoveHs(mol))
    for atom in m.GetAtoms():
        tag = atom.GetChiralTag()
        if tag == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
            atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
        elif tag == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
            atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
    return Chem.MolToSmiles(m)


def no_tetrahedral(mol) -> str:
    m = Chem.Mol(Chem.RemoveHs(mol))
    for atom in m.GetAtoms():
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    return Chem.MolToSmiles(m)


def no_bond_stereo(mol) -> str:
    m = Chem.Mol(Chem.RemoveHs(mol))
    for bond in m.GetBonds():
        bond.SetStereo(Chem.BondStereo.STEREONONE)
        bond.SetBondDir(Chem.BondDir.NONE)
    return Chem.MolToSmiles(m)


def has_unassigned(mol) -> bool:
    return any(info.specified == Chem.StereoSpecified.Unspecified
               for info in Chem.FindPotentialStereo(Chem.RemoveHs(mol)))


def stereo_kind(smi_a: str, smi_b: str) -> str:
    a, b = Chem.MolFromSmiles(smi_a), Chem.MolFromSmiles(smi_b)
    if a is None or b is None:
        return "unreadable"
    if flat(a) != flat(b):
        return "tautomer/other"
    if has_unassigned(a) or has_unassigned(b):
        return "unspecified"
    if mirror(a) == canon(b):
        return "enantiomers"
    # equal once tetrahedral centres are erased: they differ only at those
    # centres. Equal once double-bond geometry is erased: only at the bonds.
    if no_tetrahedral(a) == no_tetrahedral(b):
        return "diastereomers"
    if no_bond_stereo(a) == no_bond_stereo(b):
        return "E/Z"
    return "diastereomers"


def phase_pairs(args) -> int:
    sys.path.insert(0, str(Path(__file__).parent))
    from find_twins import build_corpus

    from nmrforge.ml.dataset import load_jsonl
    from nmrforge.twins import find_twins

    rows = []
    corpus = build_corpus(load_jsonl(Path("data/ml/nmrshiftdb_shifts.jsonl")))
    for p in find_twins(corpus, threshold=args.threshold,
                        require_distinct=lambda a, b: a.extra["inchikey"] != b.extra["inchikey"]):
        if p.a.extra["inchikey"].split("-")[0] == p.b.extra["inchikey"].split("-")[0]:
            rows.append({"source": "nmrshiftdb2", "a": p.a.smiles, "b": p.b.smiles,
                         "n": p.a.n, "c13_worst_ppm": round(p.distance, 3),
                         "measured_c13_a": list(p.a.shifts), "measured_c13_b": list(p.b.shifts)})
    geom_path = Path("data/geom_stereo_pairs.json")
    if geom_path.exists():
        for r in json.loads(geom_path.read_text()):
            rows.append({"source": "GEOM-Drug", **r})
    for r in rows:
        r["kind"] = stereo_kind(r["a"], r["b"])
    counts = Counter((r["source"], r["kind"]) for r in rows)
    print("pairs sharing a skeleton, by kind:")
    for (src, kind), n in sorted(counts.items()):
        print(f"  {src:12s} {kind:16s} {n:6d}")

    # what gets computed: every nmrshiftdb2 diastereomer and E/Z pair, a
    # size-stratified GEOM sample of the same, and a few enantiomer controls
    rng = random.Random(args.seed)
    chosen = [r for r in rows if r["source"] == "nmrshiftdb2"
              and r["kind"] in ("diastereomers", "E/Z")]
    geom = [r for r in rows if r["source"] == "GEOM-Drug"
            and r["kind"] in ("diastereomers", "E/Z")]
    for lo, hi in ((8, 14), (15, 20), (21, 30)):
        band = [r for r in geom if lo <= r["n"] <= hi]
        chosen += rng.sample(band, min(args.per_bin, len(band)))
    controls = [r for r in rows if r["kind"] == "enantiomers"]
    chosen += rng.sample(controls, min(args.controls, len(controls)))
    for k, r in enumerate(chosen):
        r["pair_id"] = k
    PAIRS.write_text(json.dumps({"counts": {f"{s}|{k}": n for (s, k), n in counts.items()},
                                 "chosen": chosen}, indent=1))
    kinds = Counter((r["source"], r["kind"]) for r in chosen)
    print(f"\nchosen for DFT: {len(chosen)} pairs, "
          f"{len({m for r in chosen for m in (r['a'], r['b'])})} distinct molecules")
    for (src, kind), n in sorted(kinds.items()):
        print(f"  {src:12s} {kind:16s} {n:6d}")
    return 0


# ---------------------------------------------------------------- dft
def stereo_preserved(mol, smiles: str) -> bool:
    """Does the optimised 3D structure still have the stereochemistry asked for?

    The embedder's last-resort fallback drops chirality enforcement, and a
    geometry optimisation can in principle cross a barrier, so a structure
    that quietly became the other isomer would score as a perfect twin.
    """
    rd = Chem.Mol(mol.rdkit_mol)
    if rd.GetNumAtoms() != len(mol.coords):
        return False
    conf = Chem.Conformer(rd.GetNumAtoms())
    for i, (x, y, z) in enumerate(np.asarray(mol.coords, dtype=float)):
        conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
    rd.RemoveAllConformers()
    rd.AddConformer(conf, assignId=True)
    Chem.AssignStereochemistryFrom3D(rd)
    return canon(rd) == canon(Chem.MolFromSmiles(smiles))


def _molblock(mol) -> str:
    rd = Chem.Mol(mol.rdkit_mol)
    conf = Chem.Conformer(rd.GetNumAtoms())
    for i, (x, y, z) in enumerate(np.asarray(mol.coords, dtype=float)):
        conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
    rd.RemoveAllConformers()
    rd.AddConformer(conf, assignId=True)
    return Chem.MolToMolBlock(rd)


def _rmsd(a, b) -> float:
    """Heavy-atom RMSD between two conformers, allowing for symmetry."""
    from rdkit.Chem import rdMolAlign

    ma, mb = Chem.MolFromMolBlock(_molblock(a)), Chem.MolFromMolBlock(_molblock(b))
    try:
        return float(rdMolAlign.GetBestRMS(ma, mb))
    except Exception:
        return float("inf")


def _crest_search(smi: str, name: str, workdir: str, threads: int, timeout: float):
    """One CREST search at the level ETKDG ensembles were optimised at."""
    from nmrforge.core.conformers import crest_ensemble
    from nmrforge.core.molecule import from_smiles

    try:
        base = from_smiles(smi, name=name)
        ens = crest_ensemble(base, method="gfn2", solvent="chloroform", nprocs=threads,
                             keep_dir=workdir, timeout=timeout)
    except Exception as exc:
        return smi, None, f"{type(exc).__name__}: {exc}"[:200]
    return smi, [(c.energy, c.molecule) for c in ens.conformers if c.energy is not None], ""


def crest_ensembles(todo, args):
    """CREST conformer-rotamer ensembles, in parallel, stereo-checked.

    ETKDG plus GFN2 re-optimisation missed the global minimum often enough
    that two mirror images -- identical in reality -- came out up to 8 ppm
    apart in 13C; the gap tracked the difference in their minima
    (Spearman 0.88), and CREST brought the minima of 5 of 7 failing
    controls into agreement (uncharged scope) (examples/crest_controls.py).
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed

    root = Path(args.crest_scratch)
    root.mkdir(parents=True, exist_ok=True)
    ensembles, rejected, failed = defaultdict(list), 0, []
    t0 = time.time()
    with ProcessPoolExecutor(args.crest_jobs) as pool:
        futures = {pool.submit(_crest_search, smi, f"stereo{zlib.crc32(smi.encode()):08x}",
                               str(root / f"{zlib.crc32(smi.encode()):08x}"),
                               args.crest_threads, args.crest_timeout): smi for smi in todo}
        for n, f in enumerate(as_completed(futures), 1):
            smi, confs, err = f.result()
            if confs is None:
                failed.append(smi)
                print(f"  CREST failed ({err[:80]}) for {smi[:50]}", flush=True)
                continue
            for energy, m in confs:
                if stereo_preserved(m, smi):
                    ensembles[smi].append((energy, m))
                else:
                    rejected += 1
            print(f"  CREST {n}/{len(todo)}: {len(confs)} conformers "
                  f"[{time.time() - t0:.0f} s] {smi[:50]}", flush=True)
    return ensembles, rejected, failed


def phase_dft(args) -> int:
    """A conformer ensemble per molecule, then DFT on each member.

    One conformer is not enough. The first smoke test gave two mirror
    images of butan-2-ol -- identical NMR in reality -- 13C shifts 6.4 ppm
    apart, because each landed in a different rotamer and a gamma-gauche
    contact moves a carbon by about 5 ppm. That noise is larger than most
    diastereomer differences, so single-conformer DFT would "separate"
    identical molecules. Conformers are therefore generated with ETKDG,
    re-optimised at GFN2 in chloroform, checked for stereochemistry one by
    one, pruned to those within 3 kcal/mol (at most ``--max-conformers``),
    and Boltzmann-weighted on their GFN2 energies.
    """
    global CHECKPOINT
    from concurrent.futures import ThreadPoolExecutor

    if args.checkpoint:
        CHECKPOINT = Path(args.checkpoint)
    from nmrforge.core.conformers import generate_conformers, xtb_optimize
    from nmrforge.core.molecule import from_smiles
    from nmrforge.engines.orca import OrcaEngine, OrcaSettings
    from nmrforge.engines.parallel import available_cores, compute_many

    chosen = json.loads(PAIRS.read_text())["chosen"]
    if args.only_source:
        chosen = [r for r in chosen if r["source"] == args.only_source]
    wanted = sorted({m for r in chosen for m in (r["a"], r["b"])})
    done = set()
    if CHECKPOINT.exists():
        for line in CHECKPOINT.read_text().splitlines():
            row = json.loads(line)
            if row.get("summary"):
                done.add(row["smiles"])
    todo = [smi for smi in wanted if smi not in done]
    print(f"{len(wanted)} molecules, {len(done)} already computed, {len(todo)} to go",
          flush=True)
    if not todo:
        return 0

    def log(row):
        with CHECKPOINT.open("a") as fh:
            fh.write(json.dumps(row) + "\n")

    t0 = time.time()
    if args.sampler == "crest":
        ensembles, rejected, failed = crest_ensembles(todo, args)
        # a search that did not finish is not logged: the next run retries it
        todo = [smi for smi in todo if smi not in failed]
    else:
        t0 = time.time()
        starts = []                                   # (smiles, conformer molecules)
        for k, smi in enumerate(todo):
            try:
                base = from_smiles(smi, name=f"stereo{k:04d}")
                # sample widely and prune late: pruning by RMSD before GFN2 left
                # about three conformers per molecule, and two mirror images
                # sampled that thinly miss different rotamers
                # A seed of the molecule's own, so two mirror images are sampled
                # independently -- as the two members of a diastereomer pair are.
                # A shared seed can make mirror-image ensembles near-mirror copies
                # and the noise they measure optimistically small.
                seed = zlib.crc32(smi.encode()) & 0x7FFFFFFF if args.independent_seeds else 0xF00D
                ens = generate_conformers(base, n=args.n_conformers, rmsd_threshold=0.1,
                                          prune_kcal=15.0, random_seed=seed)
                starts.append((smi, [c.molecule for c in ens]))
            except Exception as exc:
                log({"smiles": smi, "summary": True, "ok": False,
                     "error": f"conformers: {exc}"[:200]})
        flat = [(smi, m) for smi, ms in starts for m in ms]
        print(f"{len(flat)} starting conformers for {len(starts)} molecules; "
              f"optimising at GFN2 [{time.time() - t0:.0f} s]", flush=True)

        def opt(item):
            smi, m = item
            try:
                out, energy = xtb_optimize(m, method="gfn2", solvent="chloroform", threads=1)
                return smi, out, energy
            except Exception:
                return smi, None, None

        with ThreadPoolExecutor(max_workers=max(1, available_cores(physical=True) - 2)) as pool:
            optimised = list(pool.map(opt, flat))
        ensembles: dict[str, list] = defaultdict(list)
        rejected = 0
        for smi, m, energy in optimised:
            if m is None or energy is None:
                continue
            if not stereo_preserved(m, smi):
                rejected += 1
                continue
            ensembles[smi].append((energy, m))
    kept = []
    for smi in todo:
        members = sorted(ensembles.get(smi, []), key=lambda em: em[0])
        if not members:
            log({"smiles": smi, "summary": True, "ok": False,
                 "error": "no conformer kept its stereochemistry"})
            continue
        e0 = members[0][0]
        members = [em for em in members if (em[0] - e0) * 627.509 <= 3.0]
        # drop structural duplicates after optimisation, where they collapse
        unique = []
        for em in members:
            if all(_rmsd(em[1], u[1]) > 0.25 for u in unique):
                unique.append(em)
        chosen_members = unique[:args.max_conformers]
        if args.sampler == "crest":
            # CREST finds every rotamer -- 130+ for a small triol -- and the
            # lowest eight held only 71% of the population there, so keep
            # members until they cover --weight-cover of it instead
            e = np.array([em[0] for em in unique])
            w = np.exp(-(e - e.min()) * 627.509 / 0.5925)
            cover = np.cumsum(w) / w.sum()
            n_keep = int(np.searchsorted(cover, args.weight_cover) + 1)
            chosen_members = unique[:min(n_keep, args.max_conformers)]
        for c, (energy, m) in enumerate(chosen_members):
            m.name = f"{m.name}_x{c}"
            kept.append((smi, c, energy, m))
    print(f"GFN2 done: {len(kept)} conformers to compute for {len({k[0] for k in kept})} "
          f"molecules; {rejected} conformers rejected for changed stereochemistry "
          f"[{time.time() - t0:.0f} s]", flush=True)

    engine = OrcaEngine(OrcaSettings(
        functional="PBE0", basis="pcSseg-2", solvent="chloroform", couplings=False,
        grid="defgrid2", aux="AutoAux", maxcore_mb=1500, geometry_protocol="gfn2"))
    remaining, succeeded = defaultdict(int), defaultdict(int)
    for smi, *_ in kept:
        remaining[smi] += 1

    def record(result):
        smi, c, energy, m = kept[result.index]
        row = {"smiles": smi, "conf": c, "energy_gfn2": energy, "ok": result.ok,
               "level": engine.settings.level_string()}
        if result.ok:
            row["molblock"] = _molblock(m)
            row["shieldings"] = {str(i): float(v)
                                 for i, v in result.parameters.shieldings.items()}
        else:
            row["error"] = result.error[:200]
        log(row)
        remaining[smi] -= 1
        succeeded[smi] += result.ok
        if remaining[smi] == 0:
            # A molecule none of whose conformers finished is not done:
            # marking it so would keep it out of every later run.
            if succeeded[smi]:
                log({"smiles": smi, "summary": True, "ok": True})
            else:
                print(f"  no conformer finished for {smi}; will retry next run", flush=True)

    jobs = compute_many(engine, [k[3] for k in kept], on_result=record,
                        workers=args.workers, nprocs_each=4 if args.workers else None)
    print(f"DFT: {sum(j.ok for j in jobs)}/{len(jobs)} conformers succeeded "
          f"[{time.time() - t0:.0f} s]", flush=True)
    return 0


# ---------------------------------------------------------------- analyse
def noesy_peaks(mol, shifts):
    """NOE contacts from the optimised geometry, collapsed onto equivalent protons."""
    from nmrforge.core.conformers import fast_exchange_groups

    rep: dict[int, int] = {}
    for group in fast_exchange_groups(mol):
        for atom in group:
            rep[atom] = group[0]
    if mol.HasProp("_ensemble"):
        ens = json.loads(mol.GetProp("_ensemble"))
        weights = np.array(ens["w"])
        frames = [np.array(p) for p in ens["pos"]]
    else:
        weights, frames = np.array([1.0]), [mol.GetConformer().GetPositions()]
    protons = [i for i in shifts if mol.GetAtomWithIdx(i).GetSymbol() == "H"]
    classes: dict[int, list[int]] = defaultdict(list)
    for h in protons:
        classes[rep.get(h, h)].append(h)
    keys = sorted(classes)
    peaks = []
    for x, ka in enumerate(keys):
        for kb in keys[x + 1:]:
            # r^-6 averaged over equivalent protons and over the ensemble,
            # which is how a NOE actually averages
            inv6 = sum(wk * np.mean([np.linalg.norm(fr[i] - fr[j]) ** -6.0
                                     for i in classes[ka] for j in classes[kb]])
                       for wk, fr in zip(weights, frames, strict=True))
            r_eff = float(inv6 ** (-1.0 / 6.0))
            if r_eff <= NOE_CUTOFF:
                peaks.append((float(np.mean([shifts[i] for i in classes[ka]])),
                              float(np.mean([shifts[i] for i in classes[kb]]))))
    return sorted(tuple(sorted(p)) for p in peaks)


def phase_analyse(args) -> int:
    global MAPS, RESULT, CHECKPOINT
    if getattr(args, "checkpoint", None):
        CHECKPOINT = Path(args.checkpoint)
        tag = CHECKPOINT.stem.replace("stereo_dft", "")
        RESULT = RESULT.with_name(f"{RESULT.stem}{tag}{RESULT.suffix}")
    if getattr(args, "result_dir", None):
        RESULT = Path(args.result_dir) / RESULT.name
    scale = getattr(args, "tolerance_scale", 1.0) or 1.0
    if scale != 1.0:
        # scale the accuracy part only; the noise floor is a measurement
        MAPS = {m: {el: v * scale for el, v in tol.items()} for m, tol in MAPS.items()}
        RESULT = RESULT.with_name(f"{RESULT.stem}_scale{scale:g}{RESULT.suffix}")
    from nmrforge.engines.base import NMRParameters
    from nmrforge.engines.delta import DeltaEngine
    from nmrforge.twins.dimensions import cross_peaks, peaks_separable

    factors = json.loads(Path("src/nmrforge/data/fitted_scaling.json").read_text())["factors"]
    nucleus = {"C": "13C", "H": "1H", "N": "15N"}
    ensembles: dict[str, list] = defaultdict(list)
    finished = {}
    for line in CHECKPOINT.read_text().splitlines():
        row = json.loads(line)
        if row.get("summary"):
            finished[row["smiles"]] = row.get("ok", False)
        elif row.get("ok"):
            ensembles[row["smiles"]].append(row)
    records = {smi: rows for smi, rows in ensembles.items() if finished.get(smi)}
    chosen = json.loads(PAIRS.read_text())["chosen"]
    if not getattr(args, "include_charged", False):
        # Any formally charged atom excludes a pair, zwitterions and nitro
        # groups included. This is stricter than the twin corpora, which
        # exclude only molecules with a net charge; DFT on formal charges in
        # implicit solvent is the less reliable case either way.
        def charged(smi):
            return any(at.GetFormalCharge() for at in Chem.MolFromSmiles(smi).GetAtoms())
        dropped = [r["pair_id"] for r in chosen if charged(r["a"]) or charged(r["b"])]
        chosen = [r for r in chosen if r["pair_id"] not in dropped]
        print(f"left out {len(dropped)} pairs with charged molecules: {dropped}")

    class _Stored:
        def __init__(self, params):
            self.params = params

        def available(self):
            return True

        def compute(self, molecule, **_):
            return self.params

    from nmrforge.core.molecule import Molecule

    def shifts_for(rows):
        """Boltzmann-averaged shifts, and the ensemble for NOE distances."""
        from nmrforge.core.conformers import boltzmann_weights

        mols = [Chem.MolFromMolBlock(r["molblock"], removeHs=False) for r in rows]
        w = boltzmann_weights(np.array([r["energy_gfn2"] for r in rows]))
        mol = mols[0]
        sym = [a.GetSymbol() for a in mol.GetAtoms()]
        keys = set.intersection(*(set(r["shieldings"]) for r in rows))
        # protons on O, N and S swing with orientation, concentration and
        # water; spectroscopists do not assign on them and neither do we
        exchangeable = {str(a.GetIdx()) for a in mol.GetAtoms() if a.GetSymbol() == "H"
                        and a.GetNeighbors()[0].GetSymbol() in ("O", "N", "S")}
        keys -= exchangeable
        sigma = {int(k): float(sum(wi * r["shieldings"][k] for wi, r in zip(w, rows, strict=True)))
                 for k in keys}
        mol.SetProp("_ensemble", json.dumps({"w": [float(x) for x in w],
                                             "pos": [m.GetConformer().GetPositions().tolist()
                                                     for m in mols]}))
        scaled = {}
        for i, s in sigma.items():
            f = factors.get(nucleus.get(sym[i], ""))
            if f:
                scaled[i] = (s - f["intercept"]) / f["slope"]
        wrapped = Molecule(symbols=sym, coords=mol.GetConformer().GetPositions(),
                           rdkit_mol=mol, name="m")
        base = NMRParameters(molecule=wrapped, shieldings=sigma, shifts={},
                             j_matrix=np.zeros((len(sym), len(sym))))
        base.level = rows[0]["level"]
        corrected = dict(DeltaEngine(_Stored(base), couplings_from_increments=False)
                         .compute(wrapped).shifts)
        for i, v in scaled.items():          # the correction covers C and H only
            corrected.setdefault(i, v)
        return mol, {"DFT + scaling": scaled, "DFT + learned correction": corrected}

    ladder = ["13C", "1H", "15N", "hsqc", "cosy", "hmbc", "noesy"]

    # First pass: the enantiomer controls. Two mirror images have the same
    # spectrum, so whatever separates their computed spectra is noise in
    # the method -- conformer sampling, mostly -- and no stereoisomer pair
    # should be called separated by a margin smaller than that.
    cache = {}
    control_gaps = defaultdict(list)
    source_gaps = defaultdict(list)
    # Each constructed control is the mirror image of one real pair's
    # molecule, so it measures that pair's own conformer noise.
    own_gap = defaultdict(dict)
    control_rows = []
    for r in chosen:
        if r["kind"] != "enantiomers" or r["a"] not in records or r["b"] not in records:
            continue
        mol_a, sh_a = cache.setdefault(r["a"], shifts_for(records[r["a"]]))
        mol_b, sh_b = cache.setdefault(r["b"], shifts_for(records[r["b"]]))
        for el in ("C", "H", "N"):
            va = sorted(v for i, v in sh_a["DFT + scaling"].items()
                        if mol_a.GetAtomWithIdx(i).GetSymbol() == el)
            vb = sorted(v for i, v in sh_b["DFT + scaling"].items()
                        if mol_b.GetAtomWithIdx(i).GetSymbol() == el)
            if len(va) == len(vb) and va:
                gap = float(np.max(np.abs(np.array(va) - np.array(vb))))
                control_gaps[el].append(gap)
                source_gaps[(r["source"], el)].append(gap)
                if r.get("constructed_from") is not None:
                    own_gap[r["constructed_from"]][el] = gap
        if r.get("constructed_from") is not None:
            m0 = Chem.MolFromSmiles(r["a"])
            control_rows.append({
                "pair_id": r["constructed_from"], "heavy_atoms": m0.GetNumHeavyAtoms(),
                "rotatable": rdMolDescriptors.CalcNumRotatableBonds(m0),
                "conformers_a": len(records[r["a"]]), "conformers_b": len(records[r["b"]]),
                **{f"gap_{el}": own_gap[r["constructed_from"]].get(el) for el in ("C", "H")}})
    # Each source is floored by its own controls. Conformer noise grows with
    # size and flexibility -- mirror images of drug-sized GEOM molecules
    # differ by up to 4.9 ppm in 13C, small nmrshiftdb2 ones by 0.8 -- so a
    # single floor would judge small molecules by large-molecule noise.
    floor = {el: max(v) for el, v in control_gaps.items() if v}
    floor_by_source = defaultdict(dict)
    for (src, el), v in source_gaps.items():
        floor_by_source[src][el] = max(v)

    def floored(base, src):
        return {el: max(MAPS[base][el], floor_by_source[src].get(el, floor.get(el, 0.0)))
                for el in MAPS[base]}

    def matched(base, pair_id):
        own = own_gap.get(pair_id)
        return None if own is None else {el: max(MAPS[base][el], own.get(el, 0.0))
                                         for el in MAPS[base]}

    variants = {}
    for m, tol in MAPS.items():
        variants[m] = tol
        variants[f"{m}, noise-floored"] = "per source"
        variants[f"{m}, own control"] = "matched"
    tally = {m: defaultdict(lambda: defaultdict(list)) for m in variants}
    union = {m: defaultdict(list) for m in variants}
    skipped = Counter()
    for r in chosen:
        ra, rb = records.get(r["a"]), records.get(r["b"])
        if not (ra and rb):
            skipped["DFT missing or stereo check failed"] += 1
            continue
        # Enantiomers run the same ladder as a false-positive test: they have
        # identical spectra, so any experiment that "separates" them is
        # reading sampling noise, and its score on real pairs means nothing.
        control = r["kind"] == "enantiomers"
        mol_a, sh_a = cache.setdefault(r["a"], shifts_for(ra))
        mol_b, sh_b = cache.setdefault(r["b"], shifts_for(rb))
        group = (f"{r['source']} enantiomers, CONTROL" if control
                 else f"{r['source']} {r['kind']}")
        for m, tol in variants.items():
            base_map = m.split(",")[0]
            if tol == "per source":
                tol = floored(base_map, r["source"])
            elif tol == "matched":
                # only pairs that have a control of their own; controls
                # themselves would pass by construction
                tol = None if control else matched(base_map, r.get("pair_id"))
                if tol is None:
                    continue
            axes = {"13C": (tol["C"],), "1H": (tol["H"],), "15N": (tol["N"],),
                    "hsqc": (tol["H"], tol["C"]), "hmbc": (tol["H"], tol["C"]),
                    "cosy": (tol["H"], tol["H"]), "noesy": (tol["H"], tol["H"])}
            broke = []
            for e in ladder:
                sa, sb = sh_a[base_map], sh_b[base_map]
                if e == "noesy":
                    pa, pb = noesy_peaks(mol_a, sa), noesy_peaks(mol_b, sb)
                else:
                    pa, pb = cross_peaks(mol_a, sa, e), cross_peaks(mol_b, sb, e)
                sep = peaks_separable(pa, pb, axes[e])[0] if (pa or pb) else False
                tally[m][group][e].append(bool(sep))
                if not control:
                    tally[m]["all"][e].append(bool(sep))
                broke.append(bool(sep))
            union[m][group].append(any(broke))
            if not control:
                union[m]["all"].append(any(broke))

    report = {"maps": {k: (v if v != "per source" else {src: floored(k.split(",")[0], src)
                                                     for src in floor_by_source})
                       for k, v in variants.items()},
              "noise_floor_ppm": floor,
              "noise_floor_by_source_ppm": {k: dict(v) for k, v in floor_by_source.items()},
              "enantiomer_control_by_source": {f"{src} {el}": {"median": float(np.median(v)),
                                                              "max": float(np.max(v)), "n": len(v)}
                                               for (src, el), v in source_gaps.items()},
              "noe_cutoff_angstrom": NOE_CUTOFF, "skipped": dict(skipped),
              "enantiomer_control_max_gap_ppm": {k: {"median": float(np.median(v)),
                                                      "max": float(np.max(v)), "n": len(v)}
                                                  for k, v in control_gaps.items() if v},
              "controls": control_rows,
              "by_map": {}}
    if control_rows:
        print("matched controls, largest 13C gap first:")
        print(f"  {'pair':>5s} {'heavy':>5s} {'rot':>4s} {'confs':>7s} {'C gap':>7s} {'H gap':>7s}")
        for c in sorted(control_rows, key=lambda c: -(c["gap_C"] or 0)):
            print(f"  {c['pair_id']:5d} {c['heavy_atoms']:5d} {c['rotatable']:4d} "
                  f"{c['conformers_a']:3d}/{c['conformers_b']:<3d} {c['gap_C'] or 0:7.3f} "
                  f"{c['gap_H'] or 0:7.3f}")
    if source_gaps:
        print("enantiomer control (should be conformer noise only), max per-pair gap:")
        for (src, el), v in sorted(source_gaps.items()):
            print(f"  {src:12s} {el}: median {np.median(v):.3f} ppm, worst {np.max(v):.3f} ppm, "
                  f"n = {len(v)}")
    for m in variants:
        print(f"\n{m} {variants[m]}: % of stereoisomer twin pairs each experiment separates")
        print(f"{'':30s} {'pairs':>6s} " + " ".join(f"{e:>6s}" for e in ladder)
              + f" {'any':>6s}")
        report["by_map"][m] = {}
        for group, cols in sorted(tally[m].items(), key=lambda kv: kv[0] != "all"):
            n = len(cols["13C"])
            row = {e: 100 * sum(cols[e]) / n for e in ladder}
            row["any"] = 100 * sum(union[m][group]) / n
            print(f"{group:30s} {n:6d} " + " ".join(f"{row[e]:5.1f}%" for e in ladder)
                  + f" {row['any']:5.1f}%")
            report["by_map"][m][group] = {"pairs": n, **{k: round(v, 2) for k, v in row.items()}}
    if skipped:
        print(f"\nskipped: {dict(skipped)}")
    RESULT.write_text(json.dumps(report, indent=1))
    print(f"\nwritten {RESULT}")
    return 0


def phase_controls(args) -> int:
    """Add a mirror-image control for each small-molecule isomer pair.

    Controls taken from whatever enantiomer pairs a database happens to
    hold need not resemble the molecules they calibrate. Mirroring one
    member of each real pair gives a control of exactly that size and
    flexibility, and only the mirror needs computing.
    """
    blob = json.loads(PAIRS.read_text())
    chosen = blob["chosen"]
    have = {(r["a"], r["b"]) for r in chosen}
    next_id = max(r["pair_id"] for r in chosen) + 1
    added = 0
    for r in list(chosen):
        if r["source"] != args.control_source or r["kind"] not in ("diastereomers", "E/Z"):
            continue
        mol = Chem.MolFromSmiles(r["a"])
        mirrored = mirror(mol)
        if mirrored == canon(mol):
            continue                       # achiral: its mirror is itself
        pair = (r["a"], Chem.MolToSmiles(Chem.AddHs(Chem.MolFromSmiles(mirrored))))
        if pair in have:
            continue
        chosen.append({"source": r["source"], "kind": "enantiomers", "a": pair[0],
                       "b": pair[1], "n": r["n"], "pair_id": next_id,
                       "constructed_from": r["pair_id"]})
        have.add(pair)
        next_id += 1
        added += 1
    PAIRS.write_text(json.dumps(blob, indent=1))
    print(f"added {added} constructed mirror-image controls for {args.control_source}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("pairs", "controls", "dft", "analyse"))
    ap.add_argument("--threshold", type=float, default=1.344)
    ap.add_argument("--per-bin", type=int, default=15,
                    help="GEOM diastereomer pairs sampled per size band")
    ap.add_argument("--controls", type=int, default=6)
    ap.add_argument("--n-conformers", type=int, default=60)
    ap.add_argument("--max-conformers", type=int, default=8)
    ap.add_argument("--control-source", default="nmrshiftdb2")
    ap.add_argument("--include-charged", action="store_true",
                    help="keep pairs with formally charged molecules (left out by default, "
                         "as in the twin corpora)")
    ap.add_argument("--sampler", choices=["etkdg", "crest"], default="etkdg")
    ap.add_argument("--checkpoint", default=None,
                    help="DFT checkpoint (default data/stereo_dft.jsonl)")
    ap.add_argument("--crest-jobs", type=int, default=16)
    ap.add_argument("--weight-cover", type=float, default=0.90,
                    help="CREST: keep conformers until they hold this Boltzmann weight")
    ap.add_argument("--crest-threads", type=int, default=4)
    ap.add_argument("--crest-timeout", type=float, default=6 * 3600)
    ap.add_argument("--crest-scratch",
                    default=str(Path(os.environ.get("NMRFORGE_SCRATCH", tempfile.gettempdir()))
                                / f"nmrforge_crest_stereo_{getpass.getuser()}"))
    ap.add_argument("--workers", type=int, default=None, help="concurrent ORCA jobs")
    ap.add_argument("--result-dir", type=Path, default=None,
                    help="write the analysis here instead of data/")
    ap.add_argument("--tolerance-scale", type=float, default=1.0,
                    help="multiply the accuracy tolerances; the noise floor is kept")
    ap.add_argument("--independent-seeds", action="store_true",
                    help="seed each molecule's conformer search from its own SMILES")
    ap.add_argument("--only-source", default=None,
                    help="compute one source's pairs first; the checkpoint lets "
                         "the analysis run on whatever has finished")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    return {"pairs": phase_pairs, "controls": phase_controls, "dft": phase_dft,
            "analyse": phase_analyse}[args.phase](args)


if __name__ == "__main__":
    sys.exit(main())
