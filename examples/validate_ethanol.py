"""End-to-end validation: SMILES -> ORCA -> referencing -> spectrum -> experiment.

Reproduces the numbers quoted in the README. Needs ORCA; takes about a
minute on 16 cores at the `dft-fast` rung.

    python examples/validate_ethanol.py
"""

import time

import nmrforge as nf
from nmrforge.engines.orca import OrcaEngine, OrcaSettings
from nmrforge.engines.referencing import compute_reference, reference_shifts

# experiment, ethanol in CDCl3 (Gottlieb et al., J. Org. Chem. 62, 7512 (1997))
EXPERIMENT = {
    "13C": {"CH3": 18.4, "CH2": 58.3},
    "1H": {"CH3": 1.19, "CH2": 3.69},
    "3J(HH)": 7.0,
}


def main(level: str = "B3LYP", basis: str = "6-31G*", nprocs: int = 16) -> None:
    t0 = time.time()
    settings = OrcaSettings(
        functional=level, basis=basis, solvent="chloroform", nprocs=nprocs,
        coupling_pairs=[("H", "H"), ("C", "H")],
    )
    engine = OrcaEngine(settings)
    if not engine.available():
        raise SystemExit("ORCA not found; set $NMRFORGE_ORCA")

    print(f"reference compound (TMS) at {settings.level_string()} ...")
    refs = compute_reference(engine, ["1H", "13C"])
    print(f"  sigma(TMS): {', '.join(f'{k} {v:.2f}' for k, v in refs.items())}"
          f"   [{time.time() - t0:.0f} s]")

    mol = nf.load("CCO", name="ethanol")
    params = reference_shifts(engine.compute(mol), refs)
    # a single geometry freezes one rotamer; average over the groups that
    # exchange fast, which is what the experiment sees
    from nmrforge.api import _symmetrize

    params = _symmetrize(params)
    print(f"  ethanol done [{time.time() - t0:.0f} s]\n")

    carbons = sorted(params.shifts[a] for a in params.shifts if mol.symbols[a] == "C")
    protons = sorted({round(params.shifts[a], 2)
                      for a in params.shifts if mol.symbols[a] == "H"})
    print(f"  13C computed {[round(c, 1) for c in carbons]}"
          f"   experimental {list(EXPERIMENT['13C'].values())}")
    print(f"  1H  computed {protons}"
          f"   experimental {list(EXPERIMENT['1H'].values())} (+ OH, variable)")

    hs = [a for a in range(mol.n_atoms) if mol.symbols[a] == "H"]
    vicinal = sorted({round(params.j_matrix[a, b], 2)
                      for i, a in enumerate(hs) for b in hs[i + 1:]
                      if 2.0 < params.j_matrix[a, b] < 12.0})
    print(f"  3J(HH)      computed {vicinal}   experimental {EXPERIMENT['3J(HH)']}")

    print("\n  simulated spectra:")
    for exp in ("1h", "cosy", "hsqc", "hmbc"):
        r = nf.predict(mol, exp, params=params, field=400)
        print(f"    {exp:6s} {len(r.peaks):7d} transitions "
              f"in {r.timings['simulate']:.2f} s")

    r = nf.predict(mol, "1h", params=params, field=400)
    print("\n  1H peak list:")
    print(r.peak_table(tol_hz=1.0, top=12))
    print(f"\ntotal {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
