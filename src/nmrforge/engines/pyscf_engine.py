"""NMR parameters from pySCF: free, pip-installable quantum chemistry.

ORCA is the production engine here, but it is closed source and needs a
separate download and licence. pySCF is open source and installs with pip,
so this is the rung to use when ORCA is not available, and the engine to
copy when wrapping another quantum chemistry code.

Shieldings are GIAO, from ``pyscf.prop.nmr``. Couplings, when asked for,
are the Fermi-contact, spin-dipole, paramagnetic and diamagnetic spin-orbit
terms from ``pyscf.prop.ssc``, for nuclei at most three bonds apart.
Otherwise they come from the empirical increments, which is far cheaper and
adequate for most spectra.

Basis sets that pySCF does not ship, among them the NMR-optimised pcSseg
family, are fetched from the Basis Set Exchange.

The calculation is in the gas phase. ``pyscf.prop.nmr`` has no implicit
solvent response, so a solvent-model SCF would give an inconsistent
shielding; the level string says ``gas`` so the result is not mistaken for
the chloroform protocol the ORCA levels use.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from ..core.molecule import Molecule
from .base import Engine, EngineError, NMRParameters

__all__ = ["PySCFEngine", "PySCFSettings"]

_NMR_ELEMENTS = {"H", "C", "N", "O", "F", "P", "Si", "B"}


@dataclass
class PySCFSettings:
    functional: str = "PBE0"
    basis: str = "pcSseg-1"
    #: compute DFT couplings (slow); otherwise use the increments
    couplings: bool = False
    #: couplings need tight s functions at the nucleus, which shielding
    #: bases lack; they get a separate SCF in this basis (as ORCA's j_basis)
    j_basis: str = "pcJ-1"
    #: geometry protocol before the NMR step: "gfn2" (xtb), or "none"
    geometry_protocol: str = "gfn2"
    threads: int = 4
    # pySCF's working-memory budget. A small server (Binder has 2 GB) sets
    # $NMRFORGE_PYSCF_MEMORY_MB lower; pySCF then works in smaller blocks.
    max_memory_mb: int = field(
        default_factory=lambda: int(os.environ.get("NMRFORGE_PYSCF_MEMORY_MB", "4000")))

    def level_string(self) -> str:
        return f"pyscf/{self.functional}/{self.basis}/gas//{self.geometry_protocol}"


class PySCFEngine(Engine):
    """GIAO shieldings and, optionally, couplings from pySCF."""

    name = "pyscf"
    typical_error = (0.15, 2.5, 1.0)
    #: Shared by every instance: nf.predict builds a new engine per call, and
    #: the TMS reference (17 atoms, the slowest part of a small-molecule
    #: run) would otherwise be recomputed for every molecule.
    _cache: dict[tuple, NMRParameters] = {}

    def __init__(self, settings: PySCFSettings | None = None):
        self.settings = settings or PySCFSettings()

    def available(self) -> bool:
        try:
            import pyscf  # noqa: F401
            from pyscf.prop import nmr  # noqa: F401
        except ImportError:
            return False
        return True

    # -- basis ------------------------------------------------------------

    def _basis(self, symbols: list[str], name: str | None = None):
        """A pySCF basis, from its own library or the Basis Set Exchange."""
        from pyscf import gto

        name = name or self.settings.basis
        try:
            gto.basis.load(name, symbols[0])
            return name
        except Exception:
            pass
        try:
            import basis_set_exchange as bse
        except ImportError as exc:
            raise EngineError(
                f"pySCF has no built-in {name!r}; install basis_set_exchange "
                "(pip install basis_set_exchange) or choose e.g. basis='pcseg-1'"
            ) from exc
        text = bse.get_basis(name, elements=sorted(set(symbols)), fmt="nwchem")
        return {el: gto.load(text, el) for el in sorted(set(symbols))}

    # -- compute ----------------------------------------------------------

    def compute(self, molecule: Molecule, **_) -> NMRParameters:
        self.check()
        from pyscf import dft, gto, lib
        from pyscf.prop import nmr

        s = self.settings
        mol = molecule
        if s.geometry_protocol and s.geometry_protocol != "none":
            from .geometry import optimize

            mol = optimize(molecule, s.geometry_protocol, nprocs=s.threads).molecule

        key = (tuple(mol.symbols), tuple(np.round(np.asarray(mol.coords), 4).ravel()),
               s.level_string(), s.couplings, s.j_basis)
        if key in self._cache:
            return self._cache[key]

        lib.num_threads(s.threads)
        pmol = gto.M(
            atom=[(sym, tuple(xyz)) for sym, xyz in zip(mol.symbols, mol.coords, strict=True)],
            basis=self._basis(list(mol.symbols)), charge=mol.charge,
            spin=mol.multiplicity - 1, unit="Angstrom", verbose=0,
            max_memory=s.max_memory_mb,
        )
        closed = pmol.spin == 0
        mf = dft.RKS(pmol) if closed else dft.UKS(pmol)
        mf.xc = s.functional
        mf.kernel()
        if not mf.converged:
            raise EngineError(f"pySCF SCF did not converge for {molecule.name!r}")

        tensors = (nmr.RKS(mf) if closed else nmr.UKS(mf)).kernel()
        shieldings = {i: float(np.trace(t) / 3.0) for i, t in enumerate(tensors)
                      if mol.symbols[i] in _NMR_ELEMENTS}

        # a reference compound only needs its shieldings
        if s.couplings and not molecule.name.startswith("ref_"):
            if s.j_basis and s.j_basis != s.basis:
                pj = pmol.copy()
                pj.basis = self._basis(list(mol.symbols), s.j_basis)
                pj.build()
                mfj = dft.RKS(pj) if closed else dft.UKS(pj)
                mfj.xc = s.functional
                mfj.kernel()
            else:
                mfj = mf
            j = self._couplings(mfj, mol, closed)
            coupling_source = f"pyscf {s.functional}/{s.j_basis or s.basis}, all four terms"
        else:
            from .empirical import EmpiricalEngine

            j = EmpiricalEngine().compute(mol).j_matrix
            coupling_source = "empirical increments"

        params = NMRParameters(
            molecule=mol, shieldings=shieldings, shifts={}, j_matrix=j,
            shielding_tensors={i: np.asarray(tensors[i], float) for i in shieldings},
        )
        params.level = s.level_string()
        params.metadata["coupling_source"] = coupling_source
        params.metadata["solvent"] = "gas"
        self._cache[key] = params
        return params

    def _couplings(self, mf, mol: Molecule, closed: bool) -> np.ndarray:
        """J in Hz between magnetic nuclei at most three bonds apart.

        ``pyscf.prop.ssc`` returns the coupling tensor in atomic units and
        converts it to hertz only for its printed table; the same
        conversion is done here.
        """
        from pyscf.data import nist
        from pyscf.prop import ssc
        from pyscf.prop.ssc.rhf import _atom_gyro_list

        n = mol.n_atoms
        dist = mol.bond_path_lengths
        dist = dist() if callable(dist) else dist
        magnetic = [i for i, el in enumerate(mol.symbols) if el in ("H", "C", "N", "F", "P")]
        pairs = [(a, b) for k, a in enumerate(magnetic) for b in magnetic[k + 1:]
                 if 0 < dist[a][b] <= 3]
        j = np.zeros((n, n))
        if not pairs:
            return j
        solver = ssc.RKS(mf) if closed else ssc.UKS(mf)
        solver.with_fcsd = True
        # pySCF (2.14) solves the response for every atom in any pair but
        # reshapes the paramagnetic term by the atoms in first position
        # only, and crashes when the two sets differ. Listing each pair both
        # ways makes them equal; each coupling is then read once.
        both = pairs + [(b, a) for a, b in pairs]
        solver.nuc_pair = both
        solver.verbose = 0
        e11 = solver.kernel()
        unit = (nist.HARTREE2J / nist.PLANCK) * (0.5 * nist.E_MASS / nist.PROTON_MASS) ** 2
        gyro = _atom_gyro_list(mf.mol)
        for k, (a, b) in enumerate(pairs):
            j[a, b] = j[b, a] = unit * np.trace(e11[k]) / 3.0 * gyro[a] * gyro[b]
        return j
