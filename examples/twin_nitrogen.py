"""Does 15N rescue the chemistries 1H and 13C cannot separate?

Amide-rich molecules were the worst class in the chemistry sweep -- no
1H or 13C mode broke more than 30% of their twins -- and that is the
chemistry protein work lives in. The obvious missing mode is 15N, which
is where protein NMR gets its resolution.

15N costs a DFT calculation per molecule: no network here predicts it,
and no database has enough to train one. So this runs only on the twin
pairs where both molecules carry nitrogen, and reports what 15N and
15N-HSQC add over the modes already measured.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from rdkit import Chem, RDLogger

from nmrforge.engines.orca import OrcaEngine, OrcaSettings
from nmrforge.engines.parallel import compute_many
from nmrforge.ml.dataset import load_jsonl, parse_smiles
from nmrforge.twins import find_twins
from nmrforge.twins.dimensions import TOLERANCE, cross_peaks, peaks_separable

RDLogger.DisableLog("rdApp.*")


def atom_map(src, dst) -> dict[int, int] | None:
    """Map atom indices of ``src`` onto ``dst``, two numberings of one molecule.

    ``from_smiles`` puts heavy atoms first and appends hydrogens;
    ``parse_smiles`` keeps the order the atoms appear in the string. Same
    molecule, different numbering -- and requiring the two to agree
    rejected 224 of 226 finished DFT jobs. A substructure match is the
    honest way to line them up: where symmetry allows several matches the
    atoms they disagree on are equivalent, so any one of them will do.
    """
    if src.GetNumAtoms() != dst.GetNumAtoms():
        return None
    match = src.GetSubstructMatch(dst)
    if len(match) != dst.GetNumAtoms():
        return None
    return {src_idx: dst_idx for dst_idx, src_idx in enumerate(match)}


def _graph_key(mol):
    """Elements and connectivity, ignoring bond orders, charges and geometry."""
    from rdkit.Chem.rdMolHash import HashFunction, MolHash

    return MolHash(Chem.Mol(mol), HashFunction.ElementGraph)


def _input_graph(inp: Path):
    """The molecule an ORCA input describes, with connectivity from its geometry."""
    from rdkit.Chem import rdDetermineBonds

    block = inp.read_text(errors="replace").split("* xyz", 1)[-1].split("*", 1)[0].splitlines()[1:]
    lines = [ln for ln in block if ln.split()]
    mol = Chem.MolFromXYZBlock(f"{len(lines)}\n\n" + "\n".join(lines))
    if mol is None:
        return None
    rdDetermineBonds.DetermineConnectivity(mol)
    return mol


def reuse_scratch(names, molecules, scratch=Path("/tmp/nmrforge")):
    """Parameters from ORCA outputs already on disk.

    The outputs behind the published numbers are frozen in
    data/frozen/nitrogen_orca.tar.xz; unpack it and pass ``--scratch``.
    An output is matched to a molecule by its graph (elements and
    connectivity read from the input geometry), not by the name of its
    directory, since the names are positions in a pair list that changes
    whenever the corpus does. ``names`` is kept for the call signature.
    """
    from nmrforge.engines.orca import parse_orca_output

    by_graph: dict[str, Path] = {}
    for d in sorted(scratch.glob("*_*"), key=lambda q: q.stat().st_mtime):
        f = d / "nmr.out"
        if not (f.exists() and (d / "nmr.inp").exists()):
            continue
        if "ORCA TERMINATED NORMALLY" not in f.read_text(errors="replace"):
            continue
        g = _input_graph(d / "nmr.inp")
        if g is not None:
            by_graph[_graph_key(g)] = f          # latest finished run wins
    out = []
    for _name, mol in zip(names, molecules, strict=True):
        best = by_graph.get(_graph_key(mol.rdkit_mol)) if mol.rdkit_mol is not None else None
        # shieldings are read by atom position, so the atom order must agree too
        if best is not None:
            g = _input_graph(best.parent / "nmr.inp")
            if [a.GetSymbol() for a in g.GetAtoms()] != list(mol.symbols):
                best = None
        out.append(parse_orca_output(best.read_text(errors="replace"), mol) if best else None)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--threshold", type=float, default=2.226)
    ap.add_argument("--max-pairs", type=int, default=120)
    ap.add_argument("--nprocs", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n15-tolerance", type=float, default=None,
                    help="override the 15N tolerance; the fit's amide "
                         "residuals were ~9 ppm, twice its 4.04 average")
    ap.add_argument("--score-within", type=float, default=None,
                    help="score only pairs whose worst 13C peak is within this "
                         "many ppm; lets a stricter twin definition reuse the "
                         "same saved DFT outputs")
    ap.add_argument("--scratch", type=Path, default=Path("/tmp/nmrforge"),
                    help="where --reuse-scratch looks for ORCA outputs")
    ap.add_argument("--reuse-scratch", action="store_true",
                    help="parse ORCA outputs left in /tmp/nmrforge instead of "
                         "recomputing; the DFT here is hours")
    ap.add_argument("--include-stereo", action="store_true",
                    help="also score same-skeleton pairs, which a stereo-blind "
                         "forward map cannot separate by construction")
    ap.add_argument("--out", type=Path, default=Path("data/twin_nitrogen.json"))
    args = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).parent))
    from find_twins import build_corpus, with_measured
    from twin_chemistry import chemistry
    from twin_ladder import predict_shifts

    corpus = build_corpus(load_jsonl("data/ml/nmrshiftdb_shifts.jsonl"))

    # Constitutional twins only, unless asked. The forward map has no
    # stereochemistry in its features, so two stereoisomers get the same
    # predicted spectrum in every experiment and no choice of experiment
    # can separate them. Counting them measured the predictor's
    # stereo-blindness, not the experiments: on nmrshiftdb2 at 2.226 ppm
    # HMBC broke 97% of different-skeleton pairs and 10% of same-skeleton
    # ones, and half the pairs were the latter.
    # Pairs are found exactly as the DFT run found them, so the molecule
    # indices -- which name the saved ORCA outputs -- stay the same; the
    # stereo filter is applied only when scoring.
    def distinct(a, b):
        return a.extra["inchikey"] != b.extra["inchikey"]

    def constitutional(a, b):
        return args.include_stereo or (
            a.extra["inchikey"].split("-")[0] != b.extra["inchikey"].split("-")[0])

    pairs = find_twins(corpus, threshold=args.threshold, require_distinct=distinct)

    def has_n(smiles):
        m = Chem.MolFromSmiles(smiles)
        return m is not None and any(a.GetSymbol() == "N" for a in m.GetAtoms())

    pairs = [p for p in pairs if has_n(p.a.smiles) and has_n(p.b.smiles)]
    pairs = pairs[:args.max_pairs]
    print(f"{len(pairs)} 13C twin pairs where both molecules carry nitrogen",
          flush=True)
    if not pairs:
        return 0

    mols, index, smiles_of, spectra = [], {}, [], []
    for p in pairs:
        for s in (p.a, p.b):
            if s.identifier not in index:
                m = parse_smiles(s.smiles)
                if m is None:
                    continue
                index[s.identifier] = len(mols)
                mols.append(m)
                smiles_of.append(s.smiles)
                spectra.append(s)
    print(f"{len(mols)} distinct molecules", flush=True)

    # 1H from the shipped network and 13C from measurement: the pairs are
    # twins on measured 13C, so predicted 13C would let the network's error
    # separate them (find_twins.with_measured)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    shifts = [with_measured(s, sp) for s, sp in zip(predict_shifts(mols, device), spectra, strict=True)]

    # 15N from DFT, at the protocol its factors were fitted for
    t0 = time.time()
    from nmrforge.core.molecule import from_smiles
    from nmrforge.engines.geometry import optimize_many

    # Build through the loader so the molecule arrives with a real
    # conformer. Handing xtb a structure whose coordinates are all zero
    # makes every optimisation "fall back" without failing, and the run
    # then produces no shieldings and no error.
    wrapped, keep = [], []
    for i, s_ in enumerate(smiles_of):
        try:
            wrapped.append(from_smiles(s_, name=f"m{i}"))
            keep.append(i)
        except Exception:
            continue
    print(f"optimising {len(wrapped)} geometries ...", flush=True)
    geo = optimize_many(wrapped, "gfn2", solvent="chloroform")
    optimised = [g.molecule for g in geo]

    engine = OrcaEngine(OrcaSettings(
        functional="PBE0", basis="pcSseg-2", solvent="chloroform",
        couplings=False, grid="defgrid2", aux="AutoAux", maxcore_mb=1500,
        geometry_protocol="gfn2"))
    if args.reuse_scratch:
        params = reuse_scratch([m.name for m in optimised], optimised, args.scratch)
        print(f"  parsed {sum(p is not None for p in params)}/{len(params)} "
              f"saved outputs", flush=True)
    else:
        print(f"computing 15N shieldings for {len(optimised)} molecules ...",
              flush=True)
        jobs = compute_many(engine, optimised, nprocs_each=args.nprocs)
        params = [j.parameters if j.ok else None for j in jobs]
        print(f"  {sum(p is not None for p in params)}/{len(params)} "
              f"succeeded [{time.time() - t0:.0f} s]", flush=True)

    f = json.loads(Path("src/nmrforge/data/fitted_scaling.json").read_text())
    fn = f["factors"]["15N"]
    # Shieldings are numbered against the molecule ORCA ran on, which came
    # from from_smiles; the graph the peak lists use came from
    # parse_smiles. Both parse the same stored SMILES with explicit
    # hydrogens, so the orderings agree -- but that is checked here rather
    # than assumed, because this project has had three atom-mapping bugs.
    usable, mismatched = set(), 0
    for slot, i in enumerate(keep):
        prm = params[slot]
        if prm is None:
            continue
        mapping = atom_map(optimised[slot].rdkit_mol, mols[i])
        if mapping is None:
            mismatched += 1
            continue
        got = False
        for orca_idx, sigma in prm.shieldings.items():
            j = mapping.get(orca_idx)
            if j is not None and mols[i].GetAtomWithIdx(j).GetSymbol() == "N":
                shifts[i][j] = (sigma - fn["intercept"]) / fn["slope"]
                got = True
        if got:
            usable.add(i)
    if mismatched:
        print(f"  {mismatched} molecules skipped: no atom mapping found",
              flush=True)

    n15 = args.n15_tolerance or TOLERANCE["15N"]
    axes = {"1H": (TOLERANCE["1H"],),
            "hsqc": (TOLERANCE["1H"], TOLERANCE["13C"]),
            "cosy": (TOLERANCE["1H"], TOLERANCE["1H"]),
            "hmbc": (TOLERANCE["1H"], TOLERANCE["13C"]),
            "15N": (n15,),
            "hsqc15n": (TOLERANCE["1H"], n15)}

    overall = defaultdict(list)
    amide = defaultdict(list)
    set_aside = 0
    no_dft = 0
    for p in pairs:
        if not constitutional(p.a, p.b):
            set_aside += 1
            continue
        if args.score_within is not None and p.distance > args.score_within:
            continue
        ia = index.get(p.a.identifier)
        ib = index.get(p.b.identifier)
        if ia is None or ib is None or ia not in usable or ib not in usable:
            no_dft += 1
            continue
        is_amide = ("amide / peptide-like" in chemistry(mols[ia])
                    and "amide / peptide-like" in chemistry(mols[ib]))
        for e, ax in axes.items():
            sep = peaks_separable(cross_peaks(mols[ia], shifts[ia], e),
                                  cross_peaks(mols[ib], shifts[ib], e), ax)[0]
            overall[e].append(bool(sep))
            if is_amide:
                amide[e].append(bool(sep))

    report = {"threshold_ppm": args.threshold, "score_within_ppm": args.score_within, "n15_tolerance_ppm": n15,
              "rows": {}}
    print(f"\n{'experiment':>12s} {'N-containing':>14s} {'amide only':>14s}")
    for e in ("1H", "hsqc", "cosy", "hmbc", "15N", "hsqc15n"):
        n_all, n_am = len(overall[e]), len(amide[e])
        a = 100 * sum(overall[e]) / n_all if n_all else 0.0
        b = 100 * sum(amide[e]) / n_am if n_am else float("nan")
        print(f"{e:>12s} {a:13.1f}% {b:13.1f}%")
        report["rows"][e] = {"n_containing_pct": round(a, 2),
                             "amide_pct": None if n_am == 0 else round(b, 2)}
    # What 15N adds on top of the best carbon/proton mode, which is the
    # decision an experimentalist actually faces: is the extra experiment
    # worth running once HMBC is already in hand?
    print(f"\n{'combination':>22s} {'N-containing':>14s} {'amide only':>14s}")
    for combo in (("hmbc",), ("hmbc", "15N"), ("hmbc", "hsqc15n"),
                  ("1H", "hsqc", "cosy", "hmbc"),
                  ("1H", "hsqc", "cosy", "hmbc", "15N", "hsqc15n")):
        def union(rows, combo=combo):
            return [any(rows[e][k] for e in combo) for k in range(len(rows[combo[0]]))]
        a, b = union(overall), union(amide) if amide else []
        pa = 100 * sum(a) / len(a) if a else 0.0
        pb = 100 * sum(b) / len(b) if b else float("nan")
        print(f"{' + '.join(combo):>22s} {pa:13.1f}% {pb:13.1f}%")
        report["rows"][" + ".join(combo)] = {"n_containing_pct": round(pa, 2),
                                             "amide_pct": round(pb, 2) if b else None}
    report["stereo_pairs_set_aside"] = set_aside
    print(f"{set_aside} same-skeleton pairs set aside")
    report["pairs_scored"] = len(overall.get("1H", []))
    report["pairs_without_15n_dft"] = no_dft
    report["amide_pairs"] = len(amide.get("1H", []))
    print(f"\n{report['pairs_scored']} pairs scored, "
          f"{report['amide_pairs']} of them amide")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
