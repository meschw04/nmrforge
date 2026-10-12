"""Conformer generation and Boltzmann averaging.

For anything with a rotatable bond, conformational averaging is usually
the *largest* single error in a predicted spectrum -- larger than the
choice of functional, often larger than the choice of basis.  NMR is slow
on the timescale of conformational exchange, so what is measured is a
population-weighted average of every accessible conformer, and a
prediction from one geometry is answering a different question.

Vicinal couplings make the point most sharply.  The Karplus curve spans
roughly 2 to 12 Hz, so a single anti conformer predicts about 11 Hz where
the freely rotating average is about 7.  No amount of electronic-structure
accuracy repairs that.

This module generates an ensemble (RDKit ETKDG, optionally refined or
replaced by CREST), weights it by Boltzmann populations, and averages NMR
parameters over it.  Averaging respects the fact that nuclei exchange
between conformers: a methyl's three protons are one resonance however
they are numbered in any particular geometry.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from .molecule import Molecule

__all__ = [
    "Conformer",
    "Ensemble",
    "generate_conformers",
    "boltzmann_weights",
    "average_parameters",
    "crest_ensemble",
    "xtb_optimize",
]

HARTREE_TO_KCAL = 627.5094740631
GAS_CONSTANT_KCAL = 1.987204259e-3  # kcal/(mol K)


@dataclass
class Conformer:
    """One geometry with an energy."""

    molecule: Molecule
    energy: float | None = None  # hartree
    weight: float = 1.0
    source: str = ""


@dataclass
class Ensemble:
    """A weighted set of conformers of one molecule."""

    conformers: list[Conformer] = field(default_factory=list)
    temperature: float = 298.15
    method: str = ""

    def __len__(self) -> int:
        return len(self.conformers)

    def __iter__(self):
        return iter(self.conformers)

    @property
    def weights(self) -> np.ndarray:
        return np.array([c.weight for c in self.conformers])

    @property
    def energies(self) -> np.ndarray:
        return np.array([np.nan if c.energy is None else c.energy for c in self.conformers])

    def reweight(self, temperature: float | None = None) -> Ensemble:
        """Recompute Boltzmann weights from the stored energies."""
        t = temperature or self.temperature
        w = boltzmann_weights(self.energies, t)
        for c, wi in zip(self.conformers, w, strict=True):
            c.weight = float(wi)
        self.temperature = t
        return self

    def prune(self, max_kcal: float = 6.0, max_conformers: int | None = None) -> Ensemble:
        """Drop conformers too high in energy to matter, then renormalise.

        A conformer 6 kcal/mol up has a population near 4e-5 at room
        temperature; carrying it costs a full calculation and changes
        nothing.
        """
        e = self.energies
        if np.all(np.isnan(e)):
            keep = list(self.conformers)
        else:
            rel = (e - np.nanmin(e)) * HARTREE_TO_KCAL
            keep = [c for c, r in zip(self.conformers, rel, strict=True)
                    if not np.isfinite(r) or r <= max_kcal]
        keep.sort(key=lambda c: np.inf if c.energy is None else c.energy)
        if max_conformers:
            keep = keep[:max_conformers]
        return Ensemble(keep, self.temperature, self.method).reweight()

    def summary(self) -> str:
        e = self.energies
        rel = (e - np.nanmin(e)) * HARTREE_TO_KCAL if np.any(np.isfinite(e)) else e * 0
        lines = [f"Ensemble of {len(self)} conformers ({self.method}, {self.temperature} K)"]
        for i, (c, r) in enumerate(zip(self.conformers, rel, strict=True)):
            lines.append(f"  {i:>3}  dE = {r:7.3f} kcal/mol   weight = {c.weight:.4f}")
        return "\n".join(lines)


def boltzmann_weights(energies, temperature: float = 298.15) -> np.ndarray:
    """Normalised Boltzmann populations from energies in hartree."""
    e = np.asarray(energies, float)
    if np.all(np.isnan(e)):
        return np.full(len(e), 1.0 / max(len(e), 1))
    e = np.where(np.isnan(e), np.nanmax(e), e)
    rel = (e - e.min()) * HARTREE_TO_KCAL
    w = np.exp(-rel / (GAS_CONSTANT_KCAL * temperature))
    return w / w.sum()


def generate_conformers(
    molecule: Molecule,
    n: int = 20,
    *,
    rmsd_threshold: float = 0.5,
    optimize: bool = True,
    random_seed: int = 0xF00D,
    prune_kcal: float = 6.0,
) -> Ensemble:
    """Generate a conformer ensemble with RDKit ETKDGv3 and MMFF94s.

    Fast and license-free, and good enough to decide *which* conformers
    exist.  Their relative energies are only as good as MMFF, so for
    anything quantitative refine them with :func:`xtb_optimize` or replace
    the whole ensemble with :func:`crest_ensemble`.
    """
    mol = molecule.rdkit_mol
    if mol is None:
        raise ValueError("conformer generation needs a bond graph; load from SMILES/SDF")
    mol = Chem.AddHs(Chem.Mol(mol), addCoords=True)
    params = AllChem.ETKDGv3()
    params.randomSeed = random_seed
    params.pruneRmsThresh = rmsd_threshold
    params.useSmallRingTorsions = True
    params.numThreads = 0
    ids = AllChem.EmbedMultipleConfs(mol, numConfs=n, params=params)
    if not ids:
        return Ensemble([Conformer(molecule, None, 1.0, "input")], method="input-only")

    energies: list[float | None] = [None] * len(ids)
    if optimize:
        try:
            res = AllChem.MMFFOptimizeMoleculeConfs(
                mol, mmffVariant="MMFF94s", maxIters=2000, numThreads=0
            )
            energies = [e / HARTREE_TO_KCAL for _conv, e in res]
        except Exception:
            try:
                res = AllChem.UFFOptimizeMoleculeConfs(mol, maxIters=2000, numThreads=0)
                energies = [e / HARTREE_TO_KCAL for _conv, e in res]
            except Exception:
                pass

    confs = [
        Conformer(
            molecule=Molecule(
                symbols=[a.GetSymbol() for a in mol.GetAtoms()],
                coords=np.array(mol.GetConformer(cid).GetPositions()),
                charge=molecule.charge, multiplicity=molecule.multiplicity,
                rdkit_mol=mol, name=f"{molecule.name}_c{k}",
                source=molecule.source,
            ),
            energy=energies[k], source="etkdg/mmff94s",
        )
        for k, cid in enumerate(ids)
    ]
    return Ensemble(confs, method="ETKDGv3/MMFF94s").reweight().prune(prune_kcal)


# ---------------------------------------------------------------------------
# xtb and CREST
# ---------------------------------------------------------------------------


def _find(name: str, env_var: str) -> str | None:
    hinted = os.environ.get(env_var)
    if hinted and Path(hinted).is_file():
        return hinted
    found = shutil.which(name)
    if found:
        return found
    for p in sorted(Path(__file__).resolve().parents[3].glob(f"vendor/**/{name}"),
                    reverse=True):
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return None


def xtb_optimize(
    molecule: Molecule,
    *,
    method: str = "gfn2",
    solvent: str | None = None,
    executable: str | None = None,
    timeout: float = 600.0,
    threads: int = 1,
) -> tuple[Molecule, float | None]:
    """Optimise a geometry with xtb and return it with its energy.

    ``threads`` is passed to xtb *and* pinned in the environment. The
    default of one is deliberate: these are run as a pool, and a pool of
    jobs that each think they own the machine is the worst of both
    worlds.

    xtb computes no NMR parameters of its own -- its contribution to this
    package is geometries, conformer ensembles and relative energies, which
    is worth a great deal because NMR parameters are sensitive to geometry
    and xtb geometries are far better than force-field ones for a few
    seconds of cost.
    """
    exe = executable or _find("xtb", "NMRFORGE_XTB")
    if exe is None:
        from ..engines.base import MissingSoftwareError

        raise MissingSoftwareError("xtb was not found; set $NMRFORGE_XTB")
    with tempfile.TemporaryDirectory(prefix="nmrforge_xtb_") as tmp:
        d = Path(tmp)
        (d / "in.xyz").write_text(molecule.to_xyz())
        cmd = [exe, "in.xyz", "--opt", f"--{method}", "--chrg", str(molecule.charge),
               "--uhf", str(molecule.multiplicity - 1), "-P", str(threads)]
        if solvent:
            cmd += ["--alpb", solvent]
        # xtb parallelises with OpenMP and, left alone, grabs every core.
        # That is right for one job and catastrophic for a pool: thirty-two
        # concurrent jobs each spawning sixty-four threads put two thousand
        # runnable threads on sixty-four cores, which shows up as a load
        # average in the thousands and runs far slower than one thread each.
        env = dict(os.environ)
        env.update({"OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads),
                    "OPENBLAS_NUM_THREADS": str(threads),
                    "OMP_STACKSIZE": "1G", "OMP_MAX_ACTIVE_LEVELS": "1"})
        proc = subprocess.run(cmd, cwd=d, capture_output=True, text=True,
                              timeout=timeout, check=False, env=env)
        opt = d / "xtbopt.xyz"
        if not opt.exists():
            from ..engines.base import EngineError

            raise EngineError(
                "xtb optimisation produced no geometry:\n"
                + "\n".join(proc.stdout.splitlines()[-15:])
            )
        from .molecule import from_xyz

        new = from_xyz(opt.read_text(), charge=molecule.charge,
                       multiplicity=molecule.multiplicity, perceive=False)
        new.rdkit_mol = molecule.rdkit_mol
        new.name = molecule.name
        energy = None
        for line in proc.stdout.splitlines():
            if "TOTAL ENERGY" in line:
                try:
                    energy = float(line.split()[3])
                except (IndexError, ValueError):
                    pass
        return new, energy


def crest_ensemble(
    molecule: Molecule,
    *,
    method: str = "gfn2",
    solvent: str | None = None,
    energy_window: float = 6.0,
    executable: str | None = None,
    timeout: float = 7200.0,
    nprocs: int = 8,
    keep_dir: str | os.PathLike | None = None,
) -> Ensemble:
    """Run CREST to sample the conformer-rotamer ensemble.

    This is the right tool for the job and much better than ETKDG at
    finding what actually exists in solution, at the cost of minutes rather
    than milliseconds.  CREST's own GFN2 energies carry roughly 2 kcal/mol
    of uncertainty, which is several times kT, so for quantitative
    populations the ensemble should be re-ranked at a higher level (this is
    what CENSO exists to do).
    """
    exe = executable or _find("crest", "NMRFORGE_CREST")
    if exe is None:
        from ..engines.base import MissingSoftwareError

        raise MissingSoftwareError("CREST was not found; set $NMRFORGE_CREST")
    workdir = Path(keep_dir) if keep_dir else Path(tempfile.mkdtemp(prefix="nmrforge_crest_"))
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "in.xyz").write_text(molecule.to_xyz())
    cmd = [exe, "in.xyz", f"--{method}", "-T", str(nprocs),
           "--ewin", str(energy_window), "--chrg", str(molecule.charge),
           "--uhf", str(molecule.multiplicity - 1)]
    if solvent:
        cmd += ["--alpb", solvent]
    subprocess.run(cmd, cwd=workdir, capture_output=True, text=True,
                   timeout=timeout, check=False)
    out = workdir / "crest_conformers.xyz"
    if not out.exists():
        from ..engines.base import EngineError

        raise EngineError(f"CREST produced no conformer file in {workdir}")
    return _read_multi_xyz(out.read_text(), molecule, method=f"CREST/{method}")


def _read_multi_xyz(text: str, template: Molecule, method: str = "") -> Ensemble:
    """Parse a concatenated XYZ trajectory; CREST puts the energy on line 2."""
    lines = text.splitlines()
    confs, i, k = [], 0, 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        n = int(lines[i].split()[0])
        comment = lines[i + 1].strip() if i + 1 < len(lines) else ""
        try:
            energy = float(comment.split()[0])
        except (ValueError, IndexError):
            energy = None
        coords = [[float(x) for x in ln.split()[1:4]] for ln in lines[i + 2 : i + 2 + n]]
        symbols = [ln.split()[0] for ln in lines[i + 2 : i + 2 + n]]
        confs.append(
            Conformer(
                molecule=Molecule(
                    symbols=symbols, coords=np.array(coords),
                    charge=template.charge, multiplicity=template.multiplicity,
                    rdkit_mol=template.rdkit_mol, name=f"{template.name}_c{k}",
                    source=template.source,
                ),
                energy=energy, source=method,
            )
        )
        i += 2 + n
        k += 1
    return Ensemble(confs, method=method).reweight()


# ---------------------------------------------------------------------------
# averaging
# ---------------------------------------------------------------------------


def average_parameters(results, weights=None, *, equivalence: list[list[int]] | None = None):
    """Boltzmann-average NMR parameters over a conformer ensemble.

    ``results`` is a list of :class:`~nmrforge.engines.base.NMRParameters`,
    one per conformer, all for the same atom ordering.

    ``equivalence`` optionally lists groups of atoms that exchange fast on
    the NMR timescale -- the three protons of a methyl, the two faces of a
    freely rotating phenyl.  Their parameters are averaged within the group
    as well as over conformers, because that is what the experiment sees.
    """
    from ..engines.base import NMRParameters

    if not results:
        raise ValueError("nothing to average")
    w = np.asarray(weights if weights is not None else [1.0] * len(results), float)
    w = w / w.sum()

    n = results[0].molecule.n_atoms
    shifts = {}
    shieldings = {}
    for atom in results[0].shifts:
        shifts[atom] = float(sum(wi * r.shifts.get(atom, np.nan)
                                 for wi, r in zip(w, results, strict=True)))
    for atom in results[0].shieldings:
        shieldings[atom] = float(sum(wi * r.shieldings.get(atom, np.nan)
                                     for wi, r in zip(w, results, strict=True)))
    j = sum(wi * r.j_matrix for wi, r in zip(w, results, strict=True))

    # spread across conformers is a real, reportable uncertainty
    unc = {}
    for atom in shifts:
        vals = np.array([r.shifts.get(atom, np.nan) for r in results])
        unc[atom] = float(np.sqrt(np.sum(w * (vals - shifts[atom]) ** 2)))

    if equivalence:
        valid = [[a for a in g if a in shifts] for g in equivalence]
        valid = [g for g in valid if len(g) > 1]
        for g in valid:
            m = float(np.mean([shifts[a] for a in g]))
            for a in g:
                shifts[a] = m
            if shieldings:
                sig = [shieldings[a] for a in g if a in shieldings]
                if sig:
                    for a in g:
                        if a in shieldings:
                            shieldings[a] = float(np.mean(sig))
        # Couplings average over the whole block joining two exchanging
        # groups, not just row by row.  For a methyl next to a methylene
        # that is the difference between recovering the rotational average
        # and keeping a lopsided pair of half-averaged values.
        members = {a: gi for gi, g in enumerate(valid) for a in g}
        blocks: dict[tuple, list[tuple[int, int]]] = {}
        for a in range(n):
            for b in range(a + 1, n):
                ka = ("g", members[a]) if a in members else ("a", a)
                kb = ("g", members[b]) if b in members else ("a", b)
                if ka == kb:
                    continue  # within one group: not observable anyway
                blocks.setdefault(tuple(sorted((ka, kb))), []).append((a, b))
        for pairs in blocks.values():
            if len(pairs) < 2:
                continue
            v = float(np.mean([j[a, b] for a, b in pairs]))
            for a, b in pairs:
                j[a, b] = j[b, a] = v

    out = NMRParameters(
        molecule=results[0].molecule, shifts=shifts, shieldings=shieldings,
        j_matrix=j, uncertainties=unc, level=results[0].level,
        metadata={
            **results[0].metadata,
            "n_conformers": len(results),
            "weights": w.tolist(),
            "averaging": "boltzmann",
        },
    )
    return out


def fast_exchange_groups(molecule: Molecule) -> list[list[int]]:
    """Atom groups that exchange fast on the NMR timescale.

    Detected from the molecular graph's own symmetry: RDKit's canonical
    ranking without tie-breaking assigns the same rank to topologically
    equivalent atoms, which is exactly the set that a freely rotating group
    averages over.
    """
    # accepts either our Molecule or a bare RDKit one, because callers that
    # only need graph symmetry should not have to build a 3D structure to
    # ask for it
    mol = getattr(molecule, "rdkit_mol", molecule)
    if mol is None:
        return []
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    groups: dict[int, list[int]] = {}
    for idx, r in enumerate(ranks):
        groups.setdefault(r, []).append(idx)
    return [g for g in groups.values() if len(g) > 1]
