"""Data for the two opening figures: the pipeline and the showcase.

The pipeline figure follows ethyl acetate through every step (structure,
predicted parameters, spin systems, simulated peaks, processed spectrum).
The showcase figure runs caryophyllene oxide, a standard natural-product
test molecule whose 1H, 13C, HSQC, HMBC and COSY are assigned in the
NMReDATA test set, through the graph network and overlays the measured
assignments. The simulations are slow (the HSQC alone takes minutes), so
the results are stored here and the figures only draw them.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from rdkit import Chem

import nmrforge as nf
from nmrforge.validate.nmredata import read_records, resolve_labels

FIXTURE = Path("tests/fixtures/nmredata/caryophyllene_oxide_full_assignments_hasError__compound1.nmredata.sdf")
FIELD = 500.0


def peaks2d(result, tol_hz, rel_cut):
    pk = result.peaks.merge([tol_hz, tol_hz]).prune(rel_cut)
    # dimension 0 is the detected 1H, dimension 1 the 13C
    return {"x": pk.ppm(0).round(4).tolist(), "y": pk.ppm(1).round(3).tolist(),
            "i": pk.intensities.round(5).tolist(), "nuclei": list(pk.nuclei)}


def trace(result, **kw):
    sp = result.spectrum(**kw)
    y = np.real(sp.data)
    return {"ppm": sp.axes[0].ppm.round(4).tolist(), "y": (y / np.abs(y).max()).round(5).tolist()}


def pipeline() -> dict:
    smi = "CCOC(C)=O"
    p = nf.parameters(smi, level="graph")
    rd = p.molecule.rdkit_mol
    shifts = {int(a): round(float(v), 2) for a, v in p.shifts.items()}
    j = np.asarray(p.j_matrix) if p.j_matrix is not None else None
    couplings = []
    if j is not None:
        for a in range(len(j)):
            for b in range(a + 1, len(j)):
                if abs(j[a, b]) >= 1.0:
                    couplings.append([a, b, round(float(j[a, b]), 1)])
    r1 = nf.predict(smi, "1h", params=p, field=400.0)
    rh = nf.predict(smi, "hsqc", params=p, field=400.0)
    sticks = r1.peaks.merge(0.2).prune(1e-3)
    return {
        "smiles": smi,
        "molblock": Chem.MolToMolBlock(rd),
        "elements": [a.GetSymbol() for a in rd.GetAtoms()],
        "shifts": shifts,
        "couplings": couplings,
        "spin_systems": [[int(s.atom_index) if s.atom_index is not None else -1
                          for s in ss.spins] for ss in r1.spin_systems],
        "sticks_1h": {"ppm": sticks.ppm(0).round(4).tolist(), "i": sticks.intensities.round(5).tolist()},
        "trace_1h": trace(r1),
        "hsqc": peaks2d(rh, 20.0, 0.02),
    }


def displacements(rec, resolved, shifts, rd):
    """For every assigned HSQC and HMBC correlation, the predicted position and
    the measured one, so the error of each cross peak can be drawn and counted."""
    out = {}
    for exp in ("hsqc", "hmbc"):
        rows = []
        for c in rec.by_experiment(exp):
            if c.label_1 not in resolved or c.label_2 not in resolved:
                continue
            carbon = resolved[c.label_1][0]
            hs = resolved[c.label_2]
            if rd.GetAtomWithIdx(carbon).GetSymbol() != "C":
                continue
            ph = float(np.mean([shifts[h] for h in hs]))
            rows.append([round(ph, 4), round(float(shifts[carbon]), 3),
                         float(c.shift_2), float(c.shift_1)])
        out[exp] = rows
    return out


def measured_shifts(rec, resolved) -> dict:
    """Measured shift of every assigned atom, from the assignment labels."""
    meas = {}
    for lab, atoms in resolved.items():
        for a in atoms:
            meas[a] = rec.assignments[lab].shift
    return meas


def simulate_2d3d(mol, p, max_spins_2d: int = 9) -> dict:
    t0 = time.time()
    kw = {"max_spins": max_spins_2d}
    out = {"hsqc": peaks2d(nf.predict(mol, "hsqc", params=p, field=FIELD, **kw), 20.0, 0.02)}
    print(f"HSQC done [{time.time() - t0:.0f} s]", flush=True)
    # long-range peaks are antiphase doublets, so merge finely
    out["hmbc"] = peaks2d(nf.predict(mol, "hmbc", params=p, field=FIELD, **kw), 2.0, 0.01)
    print(f"HMBC done [{time.time() - t0:.0f} s]", flush=True)
    r3 = nf.predict(mol, "hsqctocsy3d", params=p, field=FIELD)
    pk = r3.peaks.merge([20.0, 20.0, 20.0]).prune(0.02)
    out["hsqctocsy3d"] = {"nuclei": list(pk.nuclei),
                          "ppm": [pk.ppm(d).round(4).tolist() for d in range(pk.ndim)],
                          "i": pk.intensities.round(5).tolist()}
    print(f"3D done [{time.time() - t0:.0f} s]", flush=True)
    return out


def from_measured_shifts() -> dict:
    """The 2D and 3D spectra simulated from the measured shifts, which isolates
    the simulation from the error of shift prediction. Atoms without a measured
    shift keep the graph network's."""
    rec = read_records(FIXTURE)[0]
    mol = rec.molecule()
    resolved, _ = resolve_labels(rec)
    p = nf.parameters(mol, level="graph")
    meas = measured_shifts(rec, resolved)
    for a, v in meas.items():
        p.shifts[a] = v
    # eleven spins keep the weak two-bond C-H couplings that the default
    # nine cut, which HMBC needs; the 3D stays at nine to stay tractable
    out = simulate_2d3d(mol, p, max_spins_2d=11)
    out["max_spins_2d"] = 11
    out["measured_atoms"] = len(meas)
    out["atoms"] = mol.rdkit_mol.GetNumAtoms()
    return out


def showcase(level: str = "graph", shifts_file: Path | None = None) -> dict:
    rec = read_records(FIXTURE)[0]
    mol = rec.molecule()
    rd = mol.rdkit_mol
    resolved, refused = resolve_labels(rec)
    p = nf.parameters(mol, level="graph")
    if shifts_file is not None:
        # corrected-DFT shifts; couplings stay the increments, as at that level
        for a, v in json.loads(shifts_file.read_text())["shifts"].items():
            p.shifts[int(a)] = v
    out = {"name": "caryophyllene oxide", "level": level,
           "smiles": Chem.MolToSmiles(Chem.RemoveHs(rd)), "refused_labels": refused}
    # measured shifts per atom, from the assignment labels
    meas = measured_shifts(rec, resolved)
    out["measured"] = {
        "13C": sorted({round(v, 3) for a, v in meas.items() if rd.GetAtomWithIdx(a).GetSymbol() == "C"}),
        "1H": sorted({round(v, 3) for a, v in meas.items() if rd.GetAtomWithIdx(a).GetSymbol() == "H"}),
        "hsqc": [[c.shift_2, c.shift_1] for c in rec.by_experiment("hsqc")],
        "hmbc": [[c.shift_2, c.shift_1] for c in rec.by_experiment("hmbc")],
        "cosy": [[c.shift_2, c.shift_1] for c in rec.by_experiment("cosy")],
        # correlations naming a label that cannot be placed on the structure
        "unplaced": {e: [[c.shift_2, c.shift_1] for c in rec.by_experiment(e)
                         if c.label_1 not in resolved or c.label_2 not in resolved]
                     for e in ("hsqc", "hmbc", "cosy")},
    }
    out["displacements"] = displacements(rec, resolved, p.shifts, rd)
    errs = {"13C": [], "1H": []}
    for lab, atoms in resolved.items():
        for a in atoms:
            el = "13C" if rd.GetAtomWithIdx(a).GetSymbol() == "C" else "1H"
            errs[el].append(abs(p.shifts[a] - rec.assignments[lab].shift))
    out["mae"] = {k: float(np.mean(v)) for k, v in errs.items()}
    out["predicted_shifts"] = {
        "13C": sorted(round(float(v), 3) for a, v in p.shifts.items() if rd.GetAtomWithIdx(a).GetSymbol() == "C"),
        "1H": sorted(round(float(v), 3) for a, v in p.shifts.items() if rd.GetAtomWithIdx(a).GetSymbol() == "H"),
    }
    t0 = time.time()
    out["trace_1h"] = trace(nf.predict(mol, "1h", params=p, field=FIELD))
    out["trace_13c"] = trace(nf.predict(mol, "zgdc", params=p, field=FIELD))
    print(f"1D done [{time.time() - t0:.0f} s]", flush=True)
    out.update(simulate_2d3d(mol, p))
    return out


def showcase_positions_only(shifts_file: Path) -> dict:
    """Cross-peak positions and errors from stored shifts, without simulating spectra."""
    rec = read_records(FIXTURE)[0]
    mol = rec.molecule()
    rd = mol.rdkit_mol
    resolved, _ = resolve_labels(rec)
    p = nf.parameters(mol, level="graph")
    for a, v in json.loads(shifts_file.read_text())["shifts"].items():
        p.shifts[int(a)] = v
    errs = {"13C": [], "1H": []}
    for lab, atoms in resolved.items():
        for a in atoms:
            el = "13C" if rd.GetAtomWithIdx(a).GetSymbol() == "C" else "1H"
            errs[el].append(abs(p.shifts[a] - rec.assignments[lab].shift))
    return {"displacements": displacements(rec, resolved, p.shifts, rd),
            "mae": {k: float(np.mean(v)) for k, v in errs.items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/showcase.json"))
    ap.add_argument("--measured-only", action="store_true",
                    help="only add the from-measured-shifts spectra to an existing --out")
    ap.add_argument("--delta", type=Path, default=Path("data/showcase_delta.json"),
                    help="corrected-DFT shifts from showcase_dft.py, compared when present")
    args = ap.parse_args(argv)
    if args.measured_only:
        report = json.loads(args.out.read_text())
        report["showcase"]["from_measured"] = from_measured_shifts()
        args.out.write_text(json.dumps(report))
        print(f"written {args.out}")
        return 0
    report = {"pipeline": pipeline()}
    print("pipeline done", flush=True)
    report["showcase"] = showcase()
    if args.delta.exists():
        # corrected-DFT positions too, to compare the two levels
        report["showcase"]["delta"] = showcase_positions_only(args.delta)
    report["showcase"]["from_measured"] = from_measured_shifts()
    args.out.write_text(json.dumps(report))
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
