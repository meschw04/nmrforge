"""The spin system: what the spin-dynamics engine actually simulates.

A :class:`SpinSystem` is a list of nuclear spins with isotopes, chemical
shifts and a symmetric matrix of scalar couplings, plus optional
anisotropic terms for the solid state.  Everything upstream (quantum
chemistry, ML, database lookup) produces one of these; everything
downstream (pulse sequences, nD spectra) consumes one.

Two reductions make large molecules tractable and are implemented here:

``fragment()``
    Split into subsystems that are not connected by any coupling above a
    threshold.  A 40-spin molecule is almost never one 40-spin problem;
    it is usually several independent 3-8 spin problems, and the Hilbert
    space cost is additive rather than multiplicative.

``group_equivalent()``
    Detect chemically and magnetically equivalent spins.  A methyl group
    is three spins but one resonance, and if the three are *magnetically*
    equivalent they can be treated as a composite spin of higher multiplicity
    without changing the spectrum.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field, replace

import numpy as np

from .molecule import Molecule
from .nuclei import Isotope, get_isotope

__all__ = ["Spin", "SpinSystem", "EquivalenceGroup"]


@dataclass(frozen=True)
class Spin:
    """One nuclear spin in a spin system."""

    isotope: Isotope
    shift: float  # chemical shift, ppm
    label: str = ""  # human-readable, e.g. "H3" or "C(=O)"
    atom_index: int | None = None  # index into the parent Molecule
    relaxation_t1: float | None = None  # s
    relaxation_t2: float | None = None  # s
    population: float = 1.0  # isotopomer weight (natural abundance / labelling)

    @property
    def element(self) -> str:
        return self.isotope.element

    def __repr__(self) -> str:  # pragma: no cover
        lab = f" {self.label}" if self.label else ""
        return f"<{self.isotope.name}{lab} {self.shift:.3f} ppm>"


@dataclass(frozen=True)
class EquivalenceGroup:
    """A set of spins that behave as one resonance."""

    indices: tuple[int, ...]
    isotope: Isotope
    shift: float
    magnetically_equivalent: bool
    label: str = ""

    @property
    def size(self) -> int:
        return len(self.indices)


@dataclass
class SpinSystem:
    """A set of coupled nuclear spins.

    Attributes
    ----------
    spins:
        The spins, in a fixed order that indexes ``j_matrix``.
    j_matrix:
        Symmetric ``(n, n)`` matrix of isotropic scalar couplings in Hz.
        The diagonal is ignored.
    dipolar:
        Optional ``(n, n)`` matrix of dipolar coupling constants in Hz, for
        solid-state or residual-dipolar-coupling work.  ``None`` in isotropic
        solution, where they average to zero.
    csa:
        Optional ``(n, 3, 3)`` chemical shift anisotropy tensors in ppm.
    name, metadata:
        Provenance: which molecule, which level of theory, which conformers.
    """

    spins: list[Spin]
    j_matrix: np.ndarray
    dipolar: np.ndarray | None = None
    csa: np.ndarray | None = None
    coordinates: np.ndarray | None = None  # (n, 3) angstrom, for NOE/dipolar
    name: str = ""
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.spins)
        self.j_matrix = np.asarray(self.j_matrix, dtype=float).reshape(n, n)
        if not np.allclose(self.j_matrix, self.j_matrix.T, atol=1e-8):
            raise ValueError("j_matrix must be symmetric")
        self.j_matrix = 0.5 * (self.j_matrix + self.j_matrix.T)
        np.fill_diagonal(self.j_matrix, 0.0)

    # -- basics -----------------------------------------------------------

    def __len__(self) -> int:
        return len(self.spins)

    @property
    def n_spins(self) -> int:
        return len(self.spins)

    @property
    def isotopes(self) -> list[Isotope]:
        return [s.isotope for s in self.spins]

    @property
    def shifts(self) -> np.ndarray:
        return np.array([s.shift for s in self.spins])

    @property
    def labels(self) -> list[str]:
        return [s.label or f"{s.isotope.name}#{i}" for i, s in enumerate(self.spins)]

    @property
    def hilbert_dim(self) -> int:
        """Dimension of the full Hilbert space, prod(2I+1)."""
        d = 1
        for s in self.spins:
            d *= s.isotope.multiplicity
        return d

    @property
    def liouville_dim(self) -> int:
        return self.hilbert_dim**2

    def indices_of(self, isotope: str | Isotope) -> list[int]:
        iso = get_isotope(isotope)
        return [i for i, s in enumerate(self.spins) if s.isotope.name == iso.name]

    def distinct_isotopes(self) -> list[Isotope]:
        out: list[Isotope] = []
        for s in self.spins:
            if all(s.isotope.name != o.name for o in out):
                out.append(s.isotope)
        return out

    def subsystem(self, indices) -> SpinSystem:
        """Extract a sub-spin-system by index."""
        idx = list(indices)
        return SpinSystem(
            spins=[self.spins[i] for i in idx],
            j_matrix=self.j_matrix[np.ix_(idx, idx)],
            dipolar=None if self.dipolar is None else self.dipolar[np.ix_(idx, idx)],
            csa=None if self.csa is None else self.csa[idx],
            coordinates=None if self.coordinates is None else self.coordinates[idx],
            name=self.name,
            metadata={**self.metadata, "parent_indices": idx},
        )

    def with_shifts(self, shifts) -> SpinSystem:
        shifts = np.asarray(shifts, float)
        return replace(self, spins=[replace(s, shift=float(v)) for s, v in zip(self.spins, shifts, strict=True)])

    # -- reductions -------------------------------------------------------

    def coupling_graph(self, threshold: float = 0.05) -> list[set[int]]:
        """Connected components of the graph of |J| > threshold (Hz)."""
        n = self.n_spins
        adj = np.abs(self.j_matrix) > threshold
        seen = np.zeros(n, bool)
        comps: list[set[int]] = []
        for start in range(n):
            if seen[start]:
                continue
            stack, comp = [start], set()
            seen[start] = True
            while stack:
                i = stack.pop()
                comp.add(i)
                for j in np.flatnonzero(adj[i]):
                    if not seen[j]:
                        seen[j] = True
                        stack.append(int(j))
            comps.append(comp)
        return comps

    def fragment(
        self, threshold: float = 0.05, max_spins: int | None = None
    ) -> list[SpinSystem]:
        """Split into independent subsystems joined by no coupling > ``threshold``.

        Spectra of the fragments simply add, so this is exact -- it is not an
        approximation as long as the discarded couplings really are
        negligible compared with the linewidth.

        If ``max_spins`` is given, fragments larger than that are further
        split by cutting the weakest couplings, which *is* an approximation;
        the discarded couplings are recorded in the fragment metadata.
        """
        frags = [self.subsystem(sorted(c)) for c in self.coupling_graph(threshold)]
        if max_spins is None:
            return frags
        out: list[SpinSystem] = []
        for f in frags:
            out.extend(f._split_to_size(max_spins) if f.n_spins > max_spins else [f])
        return out

    def _split_to_size(self, max_spins: int) -> list[SpinSystem]:
        """Recursively raise the coupling threshold until fragments are small."""
        mags = np.abs(self.j_matrix[np.triu_indices(self.n_spins, 1)])
        mags = np.unique(mags[mags > 0])
        discarded = []
        parent = self.metadata.get("parent_indices", list(range(self.n_spins)))
        for thr in mags:
            comps = self.coupling_graph(float(thr))
            if max(len(c) for c in comps) <= max_spins:
                discarded.append(float(thr))
                return [
                    replace(
                        self.subsystem(sorted(c)),
                        metadata={
                            **self.metadata,
                            "truncated_at_hz": float(thr),
                            # indices into the original system, not into
                            # this fragment, when this fragment is itself one
                            "parent_indices": [parent[i] for i in sorted(c)],
                        },
                    )
                    for c in comps
                ]
        # Every spin coupled to every other above every threshold: give up and
        # return the system unchanged rather than silently mangling it.
        return [self]

    def group_equivalent(
        self, shift_tol: float = 1e-4, j_tol: float = 1e-3
    ) -> list[EquivalenceGroup]:
        """Find chemically and magnetically equivalent spins.

        Chemical equivalence here means same isotope and same chemical shift
        to within ``shift_tol``.  Magnetic equivalence additionally requires
        that every member has the same coupling to every spin outside the
        group -- that is what lets a methyl behave as a single spin-3/2-like
        composite and produce a clean binomial multiplet instead of a
        second-order mess.
        """
        n = self.n_spins
        unassigned = set(range(n))
        groups: list[EquivalenceGroup] = []
        while unassigned:
            i = min(unassigned)
            iso = self.spins[i].isotope
            same = {
                j for j in unassigned
                if self.spins[j].isotope.name == iso.name
                and abs(self.spins[j].shift - self.spins[i].shift) <= shift_tol
            }
            # magnetic equivalence test over the chemically equivalent set
            members = sorted(same)
            outside = [k for k in range(n) if k not in same]
            mag = True
            for a, b in itertools.combinations(members, 2):
                if any(abs(self.j_matrix[a, k] - self.j_matrix[b, k]) > j_tol for k in outside):
                    mag = False
                    break
            groups.append(
                EquivalenceGroup(
                    indices=tuple(members),
                    isotope=iso,
                    shift=float(np.mean([self.spins[k].shift for k in members])),
                    magnetically_equivalent=mag,
                    label=self.spins[i].label,
                )
            )
            unassigned -= same
        return groups

    # -- display ----------------------------------------------------------

    def summary(self, max_rows: int = 40) -> str:
        lines = [f"SpinSystem {self.name!r}: {self.n_spins} spins, Hilbert dim {self.hilbert_dim}"]
        counts: dict[str, int] = {}
        for s in self.spins:
            counts[s.isotope.name] = counts.get(s.isotope.name, 0) + 1
        lines.append("  composition: " + ", ".join(f"{v}x{k}" for k, v in counts.items()))
        lines.append(f"  {'idx':>4} {'nucleus':>8} {'label':>10} {'shift/ppm':>11}")
        for i, s in enumerate(self.spins[:max_rows]):
            lines.append(f"  {i:>4} {s.isotope.name:>8} {s.label[:10]:>10} {s.shift:>11.4f}")
        if self.n_spins > max_rows:
            lines.append(f"  ... {self.n_spins - max_rows} more")
        jj = self.j_matrix
        big = [
            (i, j, jj[i, j])
            for i, j in zip(*np.triu_indices(self.n_spins, 1), strict=True)
            if abs(jj[i, j]) > 0.5
        ]
        big.sort(key=lambda t: -abs(t[2]))
        lines.append(f"  {len(big)} couplings with |J| > 0.5 Hz; largest:")
        for i, j, v in big[:12]:
            lines.append(f"    J({self.labels[i]:>8s},{self.labels[j]:>8s}) = {v:8.2f} Hz")
        return "\n".join(lines)

    def __repr__(self) -> str:  # pragma: no cover
        return f"SpinSystem({self.n_spins} spins, dim={self.hilbert_dim}, name={self.name!r})"


def spin_system_from_molecule(
    molecule: Molecule,
    shifts: dict[int, float],
    j_matrix: np.ndarray | dict[tuple[int, int], float],
    *,
    isotopes: dict[int, str] | None = None,
    name: str = "",
    metadata: dict | None = None,
) -> SpinSystem:
    """Build a :class:`SpinSystem` from per-atom shifts and couplings.

    ``shifts`` maps molecule atom index -> chemical shift in ppm; only those
    atoms become spins.  ``j_matrix`` is either a full ``(n_atoms, n_atoms)``
    matrix indexed by molecule atom index, or a sparse dict of pairs.
    """
    atom_idx = sorted(shifts)
    iso_map = isotopes or {}
    spins = [
        Spin(
            isotope=get_isotope(iso_map.get(a, molecule.symbols[a])),
            shift=float(shifts[a]),
            label=f"{molecule.symbols[a]}{a}",
            atom_index=a,
        )
        for a in atom_idx
    ]
    n = len(atom_idx)
    pos = {a: k for k, a in enumerate(atom_idx)}
    jm = np.zeros((n, n))
    if isinstance(j_matrix, dict):
        for (a, b), v in j_matrix.items():
            if a in pos and b in pos:
                jm[pos[a], pos[b]] = jm[pos[b], pos[a]] = float(v)
    else:
        full = np.asarray(j_matrix, float)
        jm = full[np.ix_(atom_idx, atom_idx)]
    return SpinSystem(
        spins=spins, j_matrix=jm, coordinates=molecule.coords[atom_idx],
        name=name or molecule.name, metadata=metadata or {},
    )
