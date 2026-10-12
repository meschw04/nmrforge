"""The parameter-prediction interface.

Every route to NMR parameters -- rule-based increments, a graph neural
network, xtb geometries plus DFT, coupled cluster -- produces the same
object, :class:`NMRParameters`, so the spin-dynamics layer is completely
indifferent to where the numbers came from.  That is what makes a fidelity
ladder possible: swapping ``level="dft"`` for ``level="fast"`` changes the
accuracy and the runtime and nothing else.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field

import numpy as np

from ..core.molecule import Molecule
from ..core.nuclei import DEFAULT_ISOTOPE, get_isotope
from ..core.spin_system import Spin, SpinSystem

__all__ = ["NMRParameters", "Engine", "EngineError", "MissingSoftwareError"]


class EngineError(RuntimeError):
    """A calculation failed."""


class MissingSoftwareError(EngineError):
    """The external program this engine drives is not installed."""


@dataclass
class NMRParameters:
    """Computed NMR parameters for one molecule.

    Attributes
    ----------
    molecule:
        The structure these refer to; atom indices below index into it.
    shieldings:
        Absolute isotropic shielding in ppm per atom index.  This is what
        quantum chemistry actually computes; shifts are derived from it.
    shifts:
        Chemical shifts in ppm per atom index, already referenced.
    j_matrix:
        ``(n_atoms, n_atoms)`` scalar couplings in Hz, indexed by atom.
    shielding_tensors:
        Optional full ``(n_atoms, 3, 3)`` shielding tensors in ppm, needed
        for CSA and solid-state work.
    uncertainties:
        Optional per-atom shift uncertainty in ppm.  Engines that can
        estimate it should, because it is what an active-learning loop
        needs in order to decide whether to spend more compute.
    """

    molecule: Molecule
    shifts: dict[int, float] = field(default_factory=dict)
    shieldings: dict[int, float] = field(default_factory=dict)
    j_matrix: np.ndarray | None = None
    shielding_tensors: dict[int, np.ndarray] = field(default_factory=dict)
    uncertainties: dict[int, float] = field(default_factory=dict)
    level: str = "unknown"
    energy: float | None = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = self.molecule.n_atoms
        if self.j_matrix is None:
            self.j_matrix = np.zeros((n, n))
        self.j_matrix = np.asarray(self.j_matrix, float).reshape(n, n)
        self.j_matrix = 0.5 * (self.j_matrix + self.j_matrix.T)
        np.fill_diagonal(self.j_matrix, 0.0)

    # -- conversion -------------------------------------------------------

    def to_spin_system(
        self,
        nuclei: list[str] | None = None,
        *,
        include_elements: list[str] | None = None,
        drop_uncoupled_heteronuclei: bool = False,
        name: str = "",
    ) -> SpinSystem:
        """Build a :class:`SpinSystem` from these parameters.

        ``nuclei`` names the isotopes to include, e.g. ``["1H", "13C"]``.
        Atoms of elements not listed are simply left out, which is how a
        proton-only simulation is requested.
        """
        if nuclei is None:
            elements = include_elements or self.molecule.nmr_active_elements()
            nuclei = [DEFAULT_ISOTOPE[e] for e in elements if e in DEFAULT_ISOTOPE]
        wanted = {}
        for spec in nuclei:
            iso = get_isotope(spec)
            wanted[iso.element] = iso

        idx = [
            a for a in range(self.molecule.n_atoms)
            if self.molecule.symbols[a] in wanted and a in self.shifts
        ]
        if drop_uncoupled_heteronuclei and len(wanted) > 1:
            keep = []
            for a in idx:
                if self.molecule.symbols[a] == "H" or np.any(np.abs(self.j_matrix[a]) > 1e-6):
                    keep.append(a)
            idx = keep

        spins = [
            Spin(
                isotope=wanted[self.molecule.symbols[a]],
                shift=float(self.shifts[a]),
                label=f"{self.molecule.symbols[a]}{a}",
                atom_index=a,
            )
            for a in idx
        ]
        return SpinSystem(
            spins=spins,
            j_matrix=self.j_matrix[np.ix_(idx, idx)],
            coordinates=self.molecule.coords[idx],
            name=name or self.molecule.name,
            metadata={
                "level": self.level,
                "source": self.molecule.source,
                **self.metadata,
            },
        )

    def shift_table(self, element: str | None = None) -> str:
        rows = []
        for a in sorted(self.shifts):
            if element and self.molecule.symbols[a] != element:
                continue
            u = self.uncertainties.get(a)
            sig = self.shieldings.get(a)
            rows.append(
                f"  {a:>4} {self.molecule.symbols[a]:>3}  delta={self.shifts[a]:>9.3f} ppm"
                + (f"  sigma={sig:>9.3f}" if sig is not None else "")
                + (f"  +/-{u:.2f}" if u is not None else "")
            )
        return "\n".join([f"NMR parameters ({self.level})", *rows])

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"NMRParameters({self.molecule.formula}, level={self.level!r}, "
            f"{len(self.shifts)} shifts, |J|max={np.abs(self.j_matrix).max():.1f} Hz)"
        )


class Engine(abc.ABC):
    """Base class for a parameter-prediction backend."""

    #: Short name used in ``level=`` strings.
    name: str = "base"
    #: Rough accuracy, for reporting: (1H ppm, 13C ppm, J Hz).
    typical_error: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @abc.abstractmethod
    def compute(self, molecule: Molecule, **kwargs) -> NMRParameters:
        """Compute NMR parameters for one geometry."""

    def available(self) -> bool:
        """Whether this engine can actually run here."""
        return True

    def check(self) -> None:
        if not self.available():
            raise MissingSoftwareError(
                f"the {self.name!r} engine is not available on this machine"
            )

    def __repr__(self) -> str:  # pragma: no cover
        return f"{type(self).__name__}(name={self.name!r})"
