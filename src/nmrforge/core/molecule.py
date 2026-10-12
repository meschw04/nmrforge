"""Molecular structure container and multi-format input.

The whole point of this module is that a user should never have to think
about file formats.  :func:`load` sniffs whatever you hand it -- a SMILES
string, a path to an ``.xyz``/``.sdf``/``.mol``/``.pdb``/``.cif`` file, an
InChI, or raw file *contents* -- and returns a :class:`Molecule` with 3D
coordinates and, where available, a bond graph.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors

from .nuclei import DEFAULT_ISOTOPE

RDLogger.DisableLog("rdApp.*")

__all__ = ["Molecule", "load", "from_smiles", "from_xyz", "from_pdb", "from_molblock"]

BOHR_PER_ANGSTROM = 1.8897261246257702


@dataclass
class Molecule:
    """A molecule with 3D coordinates, and optionally a bond graph.

    Attributes
    ----------
    symbols:
        Element symbols, length ``n_atoms``.
    coords:
        Cartesian coordinates in angstrom, shape ``(n_atoms, 3)``.
    charge, multiplicity:
        Total charge and spin multiplicity (2S+1).
    rdkit_mol:
        The RDKit molecule when the input carried enough chemistry to build
        one.  ``None`` for a bare XYZ that we could not perceive bonds for.
    name:
        Free-form label, used for scratch directory names.
    source:
        How this molecule was created, for provenance in results.
    """

    symbols: list[str]
    coords: np.ndarray
    charge: int = 0
    multiplicity: int = 1
    rdkit_mol: Chem.Mol | None = None
    name: str = "molecule"
    source: str = "unknown"
    properties: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.coords = np.asarray(self.coords, dtype=float).reshape(-1, 3)
        if len(self.symbols) != len(self.coords):
            raise ValueError(
                f"{len(self.symbols)} symbols but {len(self.coords)} coordinate rows"
            )
        self.symbols = [s.capitalize() for s in self.symbols]

    # -- basic properties -------------------------------------------------

    @property
    def n_atoms(self) -> int:
        return len(self.symbols)

    @property
    def atomic_numbers(self) -> np.ndarray:
        pt = Chem.GetPeriodicTable()
        return np.array([pt.GetAtomicNumber(s) for s in self.symbols], dtype=int)

    @property
    def formula(self) -> str:
        if self.rdkit_mol is not None:
            return rdMolDescriptors.CalcMolFormula(self.rdkit_mol)
        from collections import Counter

        counts = Counter(self.symbols)
        order = ["C", "H"] + sorted(k for k in counts if k not in ("C", "H"))
        return "".join(f"{e}{counts[e] if counts[e] > 1 else ''}" for e in order if e in counts)

    @property
    def smiles(self) -> str | None:
        if self.rdkit_mol is None:
            return None
        return Chem.MolToSmiles(Chem.RemoveHs(self.rdkit_mol))

    @property
    def coords_bohr(self) -> np.ndarray:
        return self.coords * BOHR_PER_ANGSTROM

    def indices_of(self, element: str) -> list[int]:
        """Atom indices matching an element symbol."""
        el = element.capitalize()
        return [i for i, s in enumerate(self.symbols) if s == el]

    def nmr_active_elements(self) -> list[str]:
        """Distinct elements present that have a default NMR-active isotope."""
        seen: list[str] = []
        for s in self.symbols:
            if s not in seen and s in DEFAULT_ISOTOPE:
                seen.append(s)
        return seen

    # -- geometry ---------------------------------------------------------

    def distance_matrix(self) -> np.ndarray:
        d = self.coords[:, None, :] - self.coords[None, :, :]
        return np.sqrt((d * d).sum(-1))

    def bonds(self) -> list[tuple[int, int]]:
        """Bond list, from the RDKit graph if present, else from covalent radii."""
        if self.rdkit_mol is not None:
            return [
                (b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in self.rdkit_mol.GetBonds()
            ]
        return _perceive_bonds(self.symbols, self.coords)

    def bond_path_lengths(self) -> np.ndarray:
        """Matrix of shortest bond-path lengths (number of bonds) between atoms.

        Unreachable pairs get a large sentinel value.  This is what decides
        whether a J coupling is 2-bond, 3-bond, etc., and drives both the
        coupling cutoff and HMBC/COSY cross-peak logic.
        """
        n = self.n_atoms
        big = n + 10
        d = np.full((n, n), big, dtype=int)
        np.fill_diagonal(d, 0)
        for i, j in self.bonds():
            d[i, j] = d[j, i] = 1
        # Floyd-Warshall; n is small (hundreds at most) so this is fine.
        for k in range(n):
            np.minimum(d, d[:, k, None] + d[None, k, :], out=d)
        return d

    def center_of_mass(self) -> np.ndarray:
        pt = Chem.GetPeriodicTable()
        m = np.array([pt.GetAtomicWeight(s) for s in self.symbols])
        return (m[:, None] * self.coords).sum(0) / m.sum()

    def with_coords(self, coords: np.ndarray) -> Molecule:
        """A copy carrying new coordinates (same topology)."""
        return replace(self, coords=np.asarray(coords, float).reshape(-1, 3))

    # -- output -----------------------------------------------------------

    def to_xyz(self, comment: str = "") -> str:
        lines = [str(self.n_atoms), comment or self.name]
        lines += [
            f"{s:<3s} {x:>18.10f} {y:>18.10f} {z:>18.10f}"
            for s, (x, y, z) in zip(self.symbols, self.coords, strict=True)
        ]
        return "\n".join(lines) + "\n"

    def write_xyz(self, path: str | os.PathLike, comment: str = "") -> Path:
        p = Path(path)
        p.write_text(self.to_xyz(comment))
        return p

    def __repr__(self) -> str:  # pragma: no cover - display only
        return (
            f"Molecule({self.formula}, n_atoms={self.n_atoms}, "
            f"charge={self.charge}, mult={self.multiplicity}, source={self.source!r})"
        )


# ---------------------------------------------------------------------------
# bond perception for coordinate-only input
# ---------------------------------------------------------------------------

_COVALENT_RADII = {  # angstrom, Cordero et al. 2008 (DOI 10.1039/b801115j)
    "H": 0.31, "He": 0.28, "Li": 1.28, "Be": 0.96, "B": 0.84, "C": 0.76,
    "N": 0.71, "O": 0.66, "F": 0.57, "Ne": 0.58, "Na": 1.66, "Mg": 1.41,
    "Al": 1.21, "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Ar": 1.06,
    "K": 2.03, "Ca": 1.76, "Sc": 1.70, "Ti": 1.60, "V": 1.53, "Cr": 1.39,
    "Mn": 1.39, "Fe": 1.32, "Co": 1.26, "Ni": 1.24, "Cu": 1.32, "Zn": 1.22,
    "Ga": 1.22, "Ge": 1.20, "As": 1.19, "Se": 1.20, "Br": 1.20, "Kr": 1.16,
    "Rb": 2.20, "Sr": 1.95, "Y": 1.90, "Zr": 1.75, "Nb": 1.64, "Mo": 1.54,
    "Tc": 1.47, "Ru": 1.46, "Rh": 1.42, "Pd": 1.39, "Ag": 1.45, "Cd": 1.44,
    "In": 1.42, "Sn": 1.39, "Sb": 1.39, "Te": 1.38, "I": 1.39, "Xe": 1.40,
    "Cs": 2.44, "Ba": 2.15, "La": 2.07, "W": 1.62, "Re": 1.51, "Os": 1.44,
    "Ir": 1.41, "Pt": 1.36, "Au": 1.36, "Hg": 1.32, "Tl": 1.45, "Pb": 1.46,
    "Bi": 1.48,
}


def _perceive_bonds(
    symbols: list[str], coords: np.ndarray, tolerance: float = 0.45
) -> list[tuple[int, int]]:
    """Distance-based bond perception: bonded if d < r_i + r_j + tolerance."""
    r = np.array([_COVALENT_RADII.get(s, 1.5) for s in symbols])
    d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    cutoff = r[:, None] + r[None, :] + tolerance
    ii, jj = np.where(np.triu(d < cutoff, k=1))
    return list(zip(ii.tolist(), jj.tolist(), strict=True))


# ---------------------------------------------------------------------------
# constructors
# ---------------------------------------------------------------------------


def from_smiles(
    smiles: str,
    *,
    name: str | None = None,
    embed: bool = True,
    random_seed: int = 0xF00D,
    optimize: bool = True,
) -> Molecule:
    """Build a 3D molecule from SMILES via RDKit ETKDGv3 + MMFF94s.

    The resulting geometry is a *starting point* only; for NMR you almost
    always want to re-optimise it with the chosen QC engine and average over
    conformers (see :mod:`nmrforge.core.conformers`).
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES {smiles!r}")
    mol = Chem.AddHs(mol)
    if embed:
        _embed(mol, smiles, random_seed)
        if optimize:
            _optimize(mol)
    conf = mol.GetConformer()
    coords = np.array(conf.GetPositions())
    charge = Chem.GetFormalCharge(mol)
    n_radical = sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
    return Molecule(
        symbols=[a.GetSymbol() for a in mol.GetAtoms()],
        coords=coords,
        charge=charge,
        multiplicity=n_radical + 1,
        rdkit_mol=mol,
        name=name or _slug(smiles),
        source=f"smiles:{smiles}",
    )


def _embed(mol: Chem.Mol, label: str, random_seed: int) -> None:
    """Get 3D coordinates, working through progressively cruder fallbacks.

    RDKit's embedding can fail two different ways -- a nonzero return, or
    a raised ``RuntimeError`` from the distance-geometry optimiser, which
    happens on strained or unusual systems.  Both have to be caught, and
    the recovery is the same: retry with random starting coordinates, then
    without the ETKDG torsion terms.  A molecule that genuinely cannot be
    embedded is worth an error; one that merely defeated the first attempt
    is not.
    """
    attempts = []

    first = AllChem.ETKDGv3()
    first.randomSeed = random_seed
    first.useSmallRingTorsions = True
    attempts.append(first)

    second = AllChem.ETKDGv3()
    second.randomSeed = random_seed
    second.useRandomCoords = True
    attempts.append(second)

    third = AllChem.ETKDG()
    third.randomSeed = random_seed + 1
    third.useRandomCoords = True
    third.enforceChirality = False
    attempts.append(third)

    problems = []
    for params in attempts:
        try:
            if AllChem.EmbedMolecule(mol, params) == 0:
                return
            problems.append("no conformer produced")
        except RuntimeError as exc:
            problems.append(str(exc).splitlines()[0])
    raise RuntimeError(
        f"3D embedding failed for {label!r} after {len(attempts)} attempts: "
        + "; ".join(dict.fromkeys(problems))
    )


def _optimize(mol: Chem.Mol) -> None:
    """Relax a geometry with MMFF94s, falling back to UFF then to nothing.

    MMFF has no parameters for much of the periodic table and UFF's
    optimiser can itself fail; an unrelaxed embedding is still a usable
    starting point for a quantum-chemical optimisation, so neither is
    worth raising over.
    """
    for attempt in (
        lambda: AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94s", maxIters=2000),
        lambda: AllChem.UFFOptimizeMolecule(mol, maxIters=2000),
    ):
        try:
            attempt()
            return
        except (RuntimeError, ValueError):
            continue


def from_xyz(text_or_path: str | os.PathLike, *, charge: int = 0, multiplicity: int = 1,
             perceive: bool = True) -> Molecule:
    """Read an XYZ file (or its contents).

    If ``perceive`` is true we try to build an RDKit molecule from the
    coordinates so that downstream code has a bond graph.  This uses RDKit's
    ``DetermineBonds`` where available and falls back to a covalent-radius
    graph with no bond orders.
    """
    text = _read_text(text_or_path)
    lines = [ln for ln in text.splitlines()]
    try:
        n = int(lines[0].split()[0])
    except (ValueError, IndexError) as exc:
        raise ValueError("not a valid XYZ: first line must be an atom count") from exc
    comment = lines[1] if len(lines) > 1 else ""
    symbols, coords = [], []
    for ln in lines[2 : 2 + n]:
        parts = ln.split()
        if len(parts) < 4:
            raise ValueError(f"malformed XYZ atom line: {ln!r}")
        symbols.append(parts[0])
        coords.append([float(x) for x in parts[1:4]])
    if len(symbols) != n:
        raise ValueError(f"XYZ header says {n} atoms but found {len(symbols)}")
    # xtb/ORCA write "charge=  0 mult= 1" style comments; honour them.
    m = re.search(r"charge\s*[= ]\s*(-?\d+)", comment, re.I)
    if m:
        charge = int(m.group(1))
    m = re.search(r"mult(?:iplicity)?\s*[= ]\s*(\d+)", comment, re.I)
    if m:
        multiplicity = int(m.group(1))

    mol = Molecule(
        symbols=symbols,
        coords=np.array(coords),
        charge=charge,
        multiplicity=multiplicity,
        name=_name_of(text_or_path, comment.strip() or "xyz"),
        source=_source_of(text_or_path, "xyz"),
    )
    if perceive:
        mol.rdkit_mol = _rdkit_from_coords(mol)
    return mol


def from_molblock(text_or_path: str | os.PathLike, *, embed_if_flat: bool = True) -> Molecule:
    """Read a MOL/SDF block.  2D input is embedded to 3D if needed."""
    text = _read_text(text_or_path)
    mol = Chem.MolFromMolBlock(text, removeHs=False, sanitize=True)
    if mol is None:
        mol = Chem.MolFromMolBlock(text, removeHs=False, sanitize=False)
        if mol is None:
            raise ValueError("RDKit could not parse the MOL/SDF block")
        Chem.SanitizeMol(mol, Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
    mol = Chem.AddHs(mol, addCoords=True)
    conf = mol.GetConformer() if mol.GetNumConformers() else None
    flat = conf is None or np.allclose(np.array(conf.GetPositions())[:, 2], 0.0)
    if flat and embed_if_flat:
        params = AllChem.ETKDGv3()
        params.randomSeed = 0xF00D
        AllChem.EmbedMolecule(mol, params)
        AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94s", maxIters=2000)
        conf = mol.GetConformer()
    name = mol.GetProp("_Name") if mol.HasProp("_Name") else ""
    return Molecule(
        symbols=[a.GetSymbol() for a in mol.GetAtoms()],
        coords=np.array(conf.GetPositions()),
        charge=Chem.GetFormalCharge(mol),
        rdkit_mol=mol,
        name=name or _name_of(text_or_path, "molecule"),
        source=_source_of(text_or_path, "molblock"),
    )


def from_pdb(
    text_or_path: str | os.PathLike,
    *,
    add_hydrogens: bool = True,
    keep_waters: bool = False,
    model: int = 1,
) -> Molecule:
    """Read a PDB file.

    PDB files routinely omit hydrogens, which is fatal for NMR, so by default
    we add them with RDKit using the existing heavy-atom geometry.  Waters are
    dropped unless asked for.
    """
    text = _read_text(text_or_path)
    if not keep_waters:
        text = "\n".join(
            ln for ln in text.splitlines()
            if not (ln.startswith(("ATOM", "HETATM")) and ln[17:20].strip() in ("HOH", "WAT", "DOD"))
        )
    mol = Chem.MolFromPDBBlock(text, removeHs=False, sanitize=True, flavor=0)
    if mol is None:
        mol = Chem.MolFromPDBBlock(text, removeHs=False, sanitize=False, flavor=0)
        if mol is None:
            raise ValueError("RDKit could not parse the PDB block")
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            pass
    if model != 1 and mol.GetNumConformers() >= model:
        conf_id = model - 1
    else:
        conf_id = 0
    if add_hydrogens:
        has_h = any(a.GetSymbol() == "H" for a in mol.GetAtoms())
        if not has_h:
            mol = Chem.AddHs(mol, addCoords=True)
    conf = mol.GetConformer(conf_id) if mol.GetNumConformers() else None
    if conf is None:
        raise ValueError("PDB block contained no coordinates")
    return Molecule(
        symbols=[a.GetSymbol() for a in mol.GetAtoms()],
        coords=np.array(conf.GetPositions()),
        charge=Chem.GetFormalCharge(mol),
        rdkit_mol=mol,
        name=_name_of(text_or_path, "pdb_structure"),
        source=_source_of(text_or_path, "pdb"),
    )


def from_inchi(inchi: str, **kwargs) -> Molecule:
    """Build a 3D molecule from an InChI string."""
    mol = Chem.MolFromInchi(inchi)
    if mol is None:
        raise ValueError(f"RDKit could not parse InChI {inchi[:60]!r}")
    return from_smiles(Chem.MolToSmiles(mol), **kwargs)


# ---------------------------------------------------------------------------
# the universal entry point
# ---------------------------------------------------------------------------

_SUFFIX_READERS = {
    ".xyz": from_xyz,
    ".mol": from_molblock,
    ".sdf": from_molblock,
    ".mol2": None,  # handled below
    ".pdb": from_pdb,
    ".ent": from_pdb,
    ".smi": None,
    ".cif": None,
}


def load(spec, *, fmt: str | None = None, **kwargs) -> Molecule:
    """Load a molecule from just about anything.

    Parameters
    ----------
    spec:
        One of: a :class:`Molecule` (returned unchanged), an RDKit ``Mol``,
        a path to a structure file, the *contents* of a structure file, a
        SMILES string, or an InChI string.
    fmt:
        Force a format (``"smiles"``, ``"xyz"``, ``"pdb"``, ``"sdf"``,
        ``"mol"``, ``"inchi"``) instead of sniffing.

    Examples
    --------
    >>> load("CCO").formula
    'C2H6O'
    """
    if isinstance(spec, Molecule):
        return spec
    if isinstance(spec, Chem.Mol):
        return _from_rdkit(spec, **kwargs)

    if fmt:
        fmt = fmt.lower().lstrip(".")
        readers = {
            "smiles": from_smiles, "smi": from_smiles, "inchi": from_inchi,
            "xyz": from_xyz, "pdb": from_pdb, "ent": from_pdb,
            "mol": from_molblock, "sdf": from_molblock, "molblock": from_molblock,
        }
        if fmt not in readers:
            raise ValueError(f"unsupported format {fmt!r}")
        return readers[fmt](spec, **kwargs)

    text = str(spec)
    path = Path(text) if len(text) < 4096 and "\n" not in text else None
    if path is not None and path.exists() and path.is_file():
        suffix = path.suffix.lower()
        if suffix in (".xyz",):
            return from_xyz(path, **kwargs)
        if suffix in (".pdb", ".ent"):
            return from_pdb(path, **kwargs)
        if suffix in (".mol", ".sdf"):
            return from_molblock(path, **kwargs)
        if suffix in (".smi", ".smiles"):
            first = path.read_text().strip().splitlines()[0].split()[0]
            return from_smiles(first, name=path.stem, **kwargs)
        # unknown suffix: fall through and sniff the contents
        text = path.read_text()

    return _sniff(text, **kwargs)


def _sniff(text: str, **kwargs) -> Molecule:
    stripped = text.strip()
    if not stripped:
        raise ValueError("empty input")
    if stripped.startswith("InChI="):
        return from_inchi(stripped.splitlines()[0], **kwargs)
    lines = stripped.splitlines()
    head = "\n".join(lines[:80])
    if re.search(r"^(ATOM|HETATM|HEADER|COMPND|CRYST1)", head, re.M):
        return from_pdb(text, **kwargs)
    if "$$$$" in text or re.search(r"^\s*V2000|^\s*V3000|M  END", head, re.M):
        return from_molblock(text, **kwargs)
    # XYZ: integer on line 1, then atom lines
    if len(lines) >= 3 and re.fullmatch(r"\s*\d+\s*", lines[0]):
        return from_xyz(text, **kwargs)
    if "\n" not in stripped:
        return from_smiles(stripped, **kwargs)
    raise ValueError(
        "could not determine input format; pass fmt= explicitly "
        f"(input began with: {stripped[:60]!r})"
    )


def _from_rdkit(mol: Chem.Mol, *, name: str | None = None) -> Molecule:
    if not mol.GetNumConformers():
        return from_smiles(Chem.MolToSmiles(mol), name=name)
    mol = Chem.AddHs(mol, addCoords=True)
    conf = mol.GetConformer()
    return Molecule(
        symbols=[a.GetSymbol() for a in mol.GetAtoms()],
        coords=np.array(conf.GetPositions()),
        charge=Chem.GetFormalCharge(mol),
        rdkit_mol=mol,
        name=name or "rdkit_mol",
        source="rdkit",
    )


def _rdkit_from_coords(mol: Molecule) -> Chem.Mol | None:
    """Best-effort bond perception from coordinates, returning an RDKit Mol."""
    raw = Chem.MolFromXYZBlock(mol.to_xyz())
    if raw is None:
        return None
    try:
        from rdkit.Chem import rdDetermineBonds

        rw = Chem.RWMol(raw)
        rdDetermineBonds.DetermineBonds(rw, charge=mol.charge)
        out = rw.GetMol()
        Chem.SanitizeMol(out)
        return out
    except Exception:
        # Fall back to a connectivity-only graph: good enough for path
        # lengths and equivalence, useless for aromaticity.
        rw = Chem.RWMol(raw)
        for i, j in _perceive_bonds(mol.symbols, mol.coords):
            if rw.GetBondBetweenAtoms(i, j) is None:
                rw.AddBond(i, j, Chem.BondType.SINGLE)
        try:
            out = rw.GetMol()
            Chem.SanitizeMol(out, Chem.SanitizeFlags.SANITIZE_SYMMRINGS)
            return out
        except Exception:
            return None


# -- small helpers ----------------------------------------------------------


def _read_text(spec: str | os.PathLike) -> str:
    if isinstance(spec, os.PathLike):
        return Path(spec).read_text()
    if "\n" not in spec and len(spec) < 4096:
        p = Path(spec)
        if p.exists() and p.is_file():
            return p.read_text()
    return spec


def _name_of(spec, fallback: str) -> str:
    if isinstance(spec, os.PathLike) or (isinstance(spec, str) and "\n" not in spec and Path(spec).exists()):
        return Path(spec).stem
    return fallback


def _source_of(spec, fmt: str) -> str:
    if isinstance(spec, os.PathLike) or (isinstance(spec, str) and "\n" not in spec and Path(spec).exists()):
        return f"{fmt}:{Path(spec)}"
    return f"{fmt}:<inline>"


def _slug(s: str, maxlen: int = 40) -> str:
    out = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")
    return (out[:maxlen] or "molecule").lower()
