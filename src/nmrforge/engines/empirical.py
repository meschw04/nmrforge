"""Instant, rule-based NMR parameters.

This is rung zero of the fidelity ladder.  It uses substituent increments
for shifts and a mixture of Karplus relations and standard values for
couplings, and it runs in milliseconds with no external program.

It exists for three reasons.  It makes the package usable the moment it is
installed, with no quantum chemistry set up.  It gives the spin-dynamics
layer something to chew on while a DFT job is still running.  And it is the
baseline that any more expensive rung has to beat, which keeps the fidelity
ladder honest.

Its accuracy is what you would expect from increment tables: roughly
0.3 ppm for 1H and 3-5 ppm for 13C on ordinary organic molecules, worse on
anything strained, conjugated in an unusual way, or containing a metal.
Those numbers are reported in ``uncertainties`` so downstream code can tell
how much to trust them.  Use it for topology and multiplet structure, not
for deciding between two candidate structures.
"""

from __future__ import annotations

import numpy as np
from rdkit import Chem

from ..core.molecule import Molecule
from .base import Engine, NMRParameters

__all__ = ["EmpiricalEngine"]

# -- 13C base shifts by carbon environment ----------------------------------
_C_BASE = {
    "sp3": -2.3, "sp2": 123.0, "sp": 72.0, "aromatic": 128.5,
    "carbonyl_ketone": 205.0, "carbonyl_aldehyde": 192.0, "carboxyl": 177.0,
    "ester": 170.5, "amide": 172.0, "nitrile": 118.0, "imine": 160.0,
}
# Grant-Paul style additive increments on an sp3 carbon, anchored on
# methane at -2.3 ppm.  A carbon attached to a carbonyl or an aromatic ring
# is deshielded far more than the plain alpha-carbon value, so those get
# their own entries rather than being folded into "C".
_C_ALPHA_KETONE = 33.0   # ketone / aldehyde carbonyl
_C_ALPHA_ACYL = 22.0     # ester / acid / amide carbonyl
_C_ALPHA_AROMATIC = 23.0
_C_ALPHA_SP2 = 15.0
_C_ALPHA = {"C": 9.1, "N": 28.3, "O": 49.0, "S": 10.6, "F": 68.0,
            "Cl": 31.0, "Br": 20.0, "I": -6.0, "P": 10.0, "Si": -2.0, "B": 0.0}
_C_BETA = {"C": 9.4, "N": 11.3, "O": 10.1, "S": 11.4, "F": 9.0,
           "Cl": 11.0, "Br": 11.0, "I": 11.0, "P": 4.0, "Si": 6.0, "B": 0.0}
_C_GAMMA = {"C": -2.5, "N": -5.1, "O": -6.2, "S": -3.6, "F": -4.0,
            "Cl": -4.0, "Br": -3.0, "I": -1.0, "P": 0.0, "Si": 0.0, "B": 0.0}

# -- 1H base shifts ---------------------------------------------------------
_H_BASE_SP3 = {1: 1.55, 2: 1.35, 3: 0.90}  # CH, CH2, CH3
_H_ALPHA = {"N": 1.6, "O": 2.5, "S": 1.2, "F": 3.5, "Cl": 2.2, "Br": 2.1,
            "I": 1.6, "P": 0.6, "Si": -0.5, "B": -0.3}
_H_BETA = {"N": 0.25, "O": 0.35, "S": 0.25, "F": 0.4, "Cl": 0.45,
           "Br": 0.5, "I": 0.5, "P": 0.1, "Si": 0.0, "B": 0.0}

_AROMATIC_SUBST = {  # ortho, meta, para increments on 7.26
    "C": (-0.14, -0.06, -0.17), "N": (-0.75, -0.25, -0.65),
    "O": (-0.48, -0.09, -0.44), "F": (-0.26, 0.00, -0.20),
    "Cl": (0.02, -0.06, -0.04), "Br": (0.22, -0.13, -0.03),
    "I": (0.40, -0.26, -0.03), "S": (-0.08, -0.04, -0.04),
}


#: Heteronuclear couplings by element pair and number of intervening bonds,
#: in Hz, for the isotope normally observed for each element (15N, 19F,
#: 31P, 29Si).  15N has a negative gyromagnetic ratio, which is why its
#: one-bond couplings are negative.  These are representative values, not
#: a substitute for calculating them; they exist so that an experiment
#: involving these nuclei has something to transfer through.
_HETERO_J: dict[tuple[str, str], dict[int, float]] = {
    ("H", "N"): {1: -64.0, 2: -1.5, 3: 2.0, 4: 0.0},
    ("C", "N"): {1: -11.0, 2: -3.0, 3: 1.5, 4: 0.0},
    ("N", "N"): {1: -8.0, 2: 1.0},
    ("F", "H"): {1: 500.0, 2: 47.0, 3: 22.0, 4: 2.0},
    ("C", "F"): {1: -165.0, 2: 20.0, 3: 5.0, 4: 1.0},
    ("F", "F"): {2: -250.0, 3: 20.0, 4: 10.0},
    ("F", "N"): {1: -50.0, 2: 5.0},
    ("H", "P"): {1: 200.0, 2: 12.0, 3: 10.0, 4: 1.0},
    ("C", "P"): {1: 60.0, 2: 12.0, 3: 6.0, 4: 1.0},
    ("H", "Si"): {1: -200.0, 2: -6.5, 3: 2.0},
    ("C", "Si"): {1: -50.0, 2: -2.0},
    ("H", "Se"): {1: 45.0, 2: 12.0, 3: 5.0},
    ("C", "Se"): {1: 60.0, 2: 10.0},
    ("B", "H"): {1: 130.0, 2: 15.0},
    ("H", "Sn"): {1: -1800.0, 2: 55.0, 3: 60.0},
}


class EmpiricalEngine(Engine):
    """Substituent-increment shifts and geometry-derived couplings."""

    name = "empirical"
    typical_error = (0.3, 4.0, 1.5)

    def __init__(self, karplus: bool = True, average_rotors: bool = True):
        self.karplus = karplus
        self.average_rotors = average_rotors

    def compute(self, molecule: Molecule, **_) -> NMRParameters:
        mol = molecule.rdkit_mol
        if mol is None:
            raise ValueError(
                "the empirical engine needs a bond graph; load the molecule from "
                "SMILES/SDF/PDB, or let XYZ bond perception succeed"
            )
        Chem.SanitizeMol(mol, catchErrors=True)
        shifts: dict[int, float] = {}
        unc: dict[int, float] = {}
        for atom in mol.GetAtoms():
            i = atom.GetIdx()
            if atom.GetSymbol() == "C":
                shifts[i] = self._carbon_shift(mol, atom)
                unc[i] = 4.0
            elif atom.GetSymbol() == "H":
                shifts[i] = self._proton_shift(mol, atom)
                unc[i] = 0.3
            elif atom.GetSymbol() in ("N", "F", "P", "Si", "Se", "B"):
                shifts[i] = self._hetero_shift(mol, atom)
                unc[i] = 20.0
        j = self._couplings(molecule, mol)
        return NMRParameters(
            molecule=molecule, shifts=shifts, j_matrix=j, uncertainties=unc,
            level="empirical/increments",
            metadata={"engine": "empirical", "note": "increment tables; see docstring"},
        )

    # -- shifts -----------------------------------------------------------

    def _carbon_shift(self, mol, atom) -> float:
        if atom.GetIsAromatic():
            return self._aromatic_carbon(mol, atom)
        kind = self._carbon_kind(mol, atom)
        if kind != "sp3":
            return _C_BASE[kind] + self._sp2_increment(mol, atom, kind)
        d = _C_BASE["sp3"]
        for nb in atom.GetNeighbors():
            if nb.GetSymbol() == "H":
                continue
            special = self._alpha_special(mol, nb)
            d += special if special is not None else _C_ALPHA.get(nb.GetSymbol(), 8.0)
            if special is not None:
                # the alpha value for a carbonyl or aryl neighbour already
                # accounts for that group's own substituents; adding beta
                # terms through it would double count them
                continue
            for nb2 in nb.GetNeighbors():
                if nb2.GetIdx() == atom.GetIdx() or nb2.GetSymbol() == "H":
                    continue
                d += _C_BETA.get(nb2.GetSymbol(), 9.0)
                for nb3 in nb2.GetNeighbors():
                    if nb3.GetIdx() in (nb.GetIdx(), atom.GetIdx()) or nb3.GetSymbol() == "H":
                        continue
                    d += _C_GAMMA.get(nb3.GetSymbol(), -2.5)
        # branching correction: crowded carbons fall short of strict additivity
        heavy = sum(1 for nb in atom.GetNeighbors() if nb.GetSymbol() != "H")
        d -= 2.5 * max(0, heavy - 2)
        return d

    def _alpha_special(self, mol, neighbour) -> float | None:
        """Alpha increment for neighbours that additivity handles badly."""
        if neighbour.GetSymbol() != "C":
            return None
        if neighbour.GetIsAromatic():
            return _C_ALPHA_AROMATIC
        kind = self._carbon_kind(mol, neighbour)
        if kind in ("carbonyl_ketone", "carbonyl_aldehyde"):
            return _C_ALPHA_KETONE
        if kind in ("carboxyl", "ester", "amide"):
            return _C_ALPHA_ACYL
        if kind in ("sp2", "imine"):
            return _C_ALPHA_SP2
        return None

    def _carbon_kind(self, mol, atom) -> str:
        nbrs = atom.GetNeighbors()
        has_o_double = any(
            b.GetBondType() == Chem.BondType.DOUBLE
            and b.GetOtherAtom(atom).GetSymbol() == "O"
            for b in atom.GetBonds()
        )
        if has_o_double:
            o_single = [
                nb for nb in nbrs if nb.GetSymbol() == "O"
                and mol.GetBondBetweenAtoms(atom.GetIdx(), nb.GetIdx()).GetBondType()
                == Chem.BondType.SINGLE
            ]
            n_single = [nb for nb in nbrs if nb.GetSymbol() == "N"]
            if o_single:
                has_oh = any(
                    any(x.GetSymbol() == "H" for x in o.GetNeighbors()) for o in o_single
                )
                return "carboxyl" if has_oh else "ester"
            if n_single:
                return "amide"
            if any(nb.GetSymbol() == "H" for nb in nbrs):
                return "carbonyl_aldehyde"
            return "carbonyl_ketone"
        for b in atom.GetBonds():
            other = b.GetOtherAtom(atom)
            if b.GetBondType() == Chem.BondType.TRIPLE:
                return "nitrile" if other.GetSymbol() == "N" else "sp"
            if b.GetBondType() == Chem.BondType.DOUBLE:
                return "imine" if other.GetSymbol() == "N" else "sp2"
        return "sp3"

    def _sp2_increment(self, mol, atom, kind) -> float:
        d = 0.0
        for nb in atom.GetNeighbors():
            s = nb.GetSymbol()
            if s == "H":
                continue
            if kind == "sp2":
                d += {"O": 25.0, "N": 15.0, "C": 5.0, "Cl": 3.0, "Br": -5.0}.get(s, 2.0)
            else:
                d += {"O": 2.0, "N": 2.0, "C": 3.0}.get(s, 0.0)
        return d

    def _aromatic_carbon(self, mol, atom) -> float:
        d = _C_BASE["aromatic"]
        for nb in atom.GetNeighbors():
            s = nb.GetSymbol()
            if s == "H" or nb.GetIsAromatic():
                continue
            d += {"O": 26.9, "N": 18.0, "C": 9.3, "F": 34.8, "Cl": 6.2,
                  "Br": -5.5, "I": -34.1, "S": 7.0}.get(s, 2.0)
        return d

    def _proton_shift(self, mol, atom) -> float:
        nb = atom.GetNeighbors()[0] if atom.GetDegree() else None
        if nb is None:
            return 0.0
        s = nb.GetSymbol()
        if s == "O":
            return 2.6 if not nb.GetIsAromatic() else 5.0
        if s == "N":
            return 6.5 if _is_amide_n(mol, nb) else 1.6
        if s == "S":
            return 1.6
        if s != "C":
            return 4.0
        if nb.GetIsAromatic():
            return self._aromatic_proton(mol, nb)
        kind = self._carbon_kind(mol, nb)
        if kind == "carbonyl_aldehyde":
            return 9.75
        if kind == "sp2":
            return 5.35 + self._vinyl_increment(mol, nb)
        if kind == "sp":
            return 2.5
        n_h = sum(1 for x in nb.GetNeighbors() if x.GetSymbol() == "H")
        d = _H_BASE_SP3.get(n_h, 1.55)
        for a in nb.GetNeighbors():
            sym = a.GetSymbol()
            if sym in ("H", "C") and not a.GetIsAromatic():
                if sym == "C" and self._carbon_kind(mol, a) in (
                    "carbonyl_ketone", "carbonyl_aldehyde", "carboxyl", "ester", "amide"
                ):
                    d += 1.05
                elif sym == "C" and self._carbon_kind(mol, a) == "sp2":
                    d += 0.75
                continue
            if a.GetIsAromatic():
                d += 1.4
                continue
            d += _H_ALPHA.get(sym, 0.5)
        for a in nb.GetNeighbors():
            if a.GetSymbol() == "H" or a.GetIsAromatic():
                continue
            # a beta heteroatom sitting on a carbonyl or an aromatic ring is
            # already covered by the alpha term for that group
            if a.GetSymbol() == "C" and self._carbon_kind(mol, a) != "sp3":
                continue
            for a2 in a.GetNeighbors():
                if a2.GetIdx() == nb.GetIdx() or a2.GetSymbol() == "H":
                    continue
                d += _H_BETA.get(a2.GetSymbol(), 0.0)
        return d

    def _vinyl_increment(self, mol, carbon) -> float:
        d = 0.0
        for nb in carbon.GetNeighbors():
            if nb.GetSymbol() in ("O", "N"):
                d -= 1.0
            elif nb.GetIsAromatic():
                d += 0.4
        return d

    def _aromatic_proton(self, mol, carbon) -> float:
        d = 7.26
        ring_atoms = [a for a in mol.GetAtoms() if a.GetIsAromatic()]
        paths = Chem.GetDistanceMatrix(mol)
        for sub in ring_atoms:
            for nb in sub.GetNeighbors():
                if nb.GetIsAromatic() or nb.GetSymbol() == "H":
                    continue
                dist = int(paths[carbon.GetIdx()][sub.GetIdx()])
                inc = _AROMATIC_SUBST.get(nb.GetSymbol())
                if inc and 1 <= dist <= 3:
                    d += inc[dist - 1]
        return d

    def _hetero_shift(self, mol, atom) -> float:
        """A very rough shift for the less common nuclei.

        Increment schemes for these barely exist and their shift ranges are
        enormous, so these are placeholders that put the resonance in
        roughly the right part of the spectrum.  The reported uncertainty
        of 20 ppm is not modesty.
        """
        sym = atom.GetSymbol()
        if sym == "N":
            # referenced to nitromethane, the IUPAC secondary standard
            if atom.GetIsAromatic():
                return -130.0
            if _is_amide_n(mol, atom):
                return -260.0
            return -370.0
        return {"F": -120.0, "P": 20.0, "Si": 0.0, "Se": 400.0, "B": 10.0}.get(sym, 0.0)

    # -- couplings --------------------------------------------------------

    def _couplings(self, molecule: Molecule, mol) -> np.ndarray:
        n = molecule.n_atoms
        j = np.zeros((n, n))
        paths = Chem.GetDistanceMatrix(mol)
        sym = molecule.symbols
        for a in range(n):
            for b in range(a + 1, n):
                nb = int(paths[a][b])
                if nb > 4 or nb < 1:
                    continue
                pair = tuple(sorted((sym[a], sym[b])))
                v = 0.0
                if pair == ("H", "H"):
                    v = self._j_hh(molecule, mol, a, b, nb)
                elif pair == ("C", "H"):
                    v = self._j_ch(mol, a, b, nb)
                elif pair == ("C", "C"):
                    v = {1: 40.0, 2: 1.5, 3: 4.0}.get(nb, 0.0)
                else:
                    v = _HETERO_J.get(pair, {}).get(nb, 0.0)
                    if v and pair == ("H", "N"):
                        v = self._j_nh(mol, a, b, nb)
                if v:
                    j[a, b] = j[b, a] = v
        return j

    def _j_nh(self, mol, a, b, nbonds) -> float:
        """N-H coupling, for the observed 15N isotope.

        Reported for 15N, whose gyromagnetic ratio is negative, so the
        one-bond coupling is negative.  An amide nitrogen couples far more
        strongly than an amine, and the difference is what makes the
        15N-HSQC of a peptide work at all.
        """
        if nbonds != 1:
            return _HETERO_J[("H", "N")].get(nbonds, 0.0)
        n_atom = mol.GetAtomWithIdx(a if mol.GetAtomWithIdx(a).GetSymbol() == "N" else b)
        if n_atom.GetIsAromatic():
            return -96.0
        return -92.0 if _is_amide_n(mol, n_atom) else -64.0

    def _j_hh(self, molecule, mol, a, b, nbonds) -> float:
        if nbonds == 2:
            c = _common_neighbour(mol, a, b)
            if c is None:
                return 0.0
            ca = mol.GetAtomWithIdx(c)
            if ca.GetSymbol() != "C":
                return 0.0
            return 2.5 if self._carbon_kind(mol, ca) == "sp2" else -12.5
        if nbonds == 3:
            ai, bi = mol.GetAtomWithIdx(a), mol.GetAtomWithIdx(b)
            ca = ai.GetNeighbors()[0]
            cb = bi.GetNeighbors()[0]
            if ca.GetIsAromatic() and cb.GetIsAromatic():
                return 7.6
            if _is_freely_rotating(mol, ca, cb) or not self.karplus:
                return 7.0
            phi = _dihedral(molecule.coords, a, ca.GetIdx(), cb.GetIdx(), b)
            return _karplus(phi)
        if nbonds == 4:
            ai, bi = mol.GetAtomWithIdx(a), mol.GetAtomWithIdx(b)
            if ai.GetNeighbors()[0].GetIsAromatic() and bi.GetNeighbors()[0].GetIsAromatic():
                return 1.4  # meta
            return 0.0
        return 0.0

    def _j_ch(self, mol, a, b, nbonds) -> float:
        c_idx = a if mol.GetAtomWithIdx(a).GetSymbol() == "C" else b
        carbon = mol.GetAtomWithIdx(c_idx)
        if nbonds == 1:
            kind = self._carbon_kind(mol, carbon)
            if carbon.GetIsAromatic():
                return 158.0
            base = {"sp3": 125.0, "sp2": 158.0, "sp": 250.0,
                    "carbonyl_aldehyde": 172.0}.get(kind, 125.0)
            en = sum(
                {"O": 18.0, "N": 8.0, "F": 24.0, "Cl": 25.0, "Br": 26.0}.get(
                    nb.GetSymbol(), 0.0
                )
                for nb in carbon.GetNeighbors()
            )
            return base + en
        return {2: -2.0, 3: 5.0, 4: 0.5}.get(nbonds, 0.0)


# -- helpers ----------------------------------------------------------------


def _karplus(phi_deg: float) -> float:
    """Karplus relation for 3J(HH): 7.76 cos^2 phi - 1.10 cos phi + 1.40."""
    c = np.cos(np.radians(phi_deg))
    return float(7.76 * c * c - 1.10 * c + 1.40)


def _dihedral(coords, a, b, c, d) -> float:
    """Signed dihedral angle a-b-c-d in degrees."""
    p = np.asarray([coords[a], coords[b], coords[c], coords[d]], float)
    b0, b1, b2 = p[0] - p[1], p[2] - p[1], p[3] - p[2]
    n1 = np.cross(b0, b1)
    n2 = np.cross(b1, b2)
    m1 = np.cross(n1, b1 / (np.linalg.norm(b1) or 1.0))
    x = float(np.dot(n1, n2))
    y = float(np.dot(m1, n2))
    return float(np.degrees(np.arctan2(y, x)))


def _common_neighbour(mol, a, b):
    na = {x.GetIdx() for x in mol.GetAtomWithIdx(a).GetNeighbors()}
    nb = {x.GetIdx() for x in mol.GetAtomWithIdx(b).GetNeighbors()}
    both = na & nb
    return next(iter(both)) if both else None


def _is_freely_rotating(mol, ca, cb) -> bool:
    """A methyl (or other free rotor) averages the Karplus curve to ~7 Hz."""
    bond = mol.GetBondBetweenAtoms(ca.GetIdx(), cb.GetIdx())
    if bond is None or bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
        return False
    for a in (ca, cb):
        n_h = sum(1 for x in a.GetNeighbors() if x.GetSymbol() == "H")
        if n_h >= 3:
            return True
    return False


def _is_amide_n(mol, n_atom) -> bool:
    for nb in n_atom.GetNeighbors():
        if nb.GetSymbol() != "C":
            continue
        for b in nb.GetBonds():
            if b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(nb).GetSymbol() == "O":
                return True
    return False
