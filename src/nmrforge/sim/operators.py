"""Spin operators in the Zeeman product basis.

The product basis orders states so that spin 0 is the *slowest* varying
index (numpy ``kron`` ordering).  Every operator for a system of spins with
multiplicities ``(d0, d1, ..., dn)`` is built by Kronecker-expanding a
single-spin operator with identities on either side.

Operators are returned as dense complex arrays below a size threshold and
as CSR sparse matrices above it; both satisfy the same ``@`` interface, so
callers do not usually need to care.
"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache

import numpy as np
import scipy.sparse as sp

from ..core.nuclei import Isotope

__all__ = [
    "single_spin_operators",
    "SpinOperators",
    "magnetic_quantum_numbers",
    "coherence_order_map",
    "spin_m_vectors",
    "raising_indices",
]

#: Above this Hilbert dimension, operators are kept sparse.  Dense complex
#: matrices cost ``16 * d^2`` bytes -- 64 MB at d = 2048 -- and dense BLAS
#: comfortably beats sparse below that, so the crossover sits high.
SPARSE_THRESHOLD = 2048


@lru_cache(maxsize=64)
def single_spin_operators(two_i: int) -> dict[str, np.ndarray]:
    """Ix, Iy, Iz, I+, I-, E for a single spin with quantum number I = two_i/2.

    Uses the standard angular-momentum matrix elements
    ``<m'|I+|m> = sqrt(I(I+1) - m(m+1)) delta(m', m+1)`` with basis states
    ordered from m = +I down to m = -I, so that Iz = diag(I, I-1, ..., -I).
    """
    spin = Fraction(two_i, 2)
    dim = two_i + 1
    m = np.array([float(spin) - k for k in range(dim)])  # +I ... -I
    iz = np.diag(m).astype(complex)
    # I+ raises m by one: connects state k (m) to state k-1 (m+1)
    ip = np.zeros((dim, dim), dtype=complex)
    for k in range(1, dim):
        mm = m[k]
        ip[k - 1, k] = np.sqrt(float(spin) * (float(spin) + 1) - mm * (mm + 1))
    im = ip.conj().T
    return {
        "x": 0.5 * (ip + im),
        "y": -0.5j * (ip - im),
        "z": iz,
        "p": ip,
        "m": im,
        "e": np.eye(dim, dtype=complex),
    }


def magnetic_quantum_numbers(isotopes: list[Isotope]) -> np.ndarray:
    """Per-state total magnetic quantum number M = sum_i m_i, length = dim."""
    tot = np.zeros(1)
    for iso in isotopes:
        two_i = int(2 * iso.spin)
        m = np.array([float(iso.spin) - k for k in range(two_i + 1)])
        tot = (tot[:, None] + m[None, :]).ravel()
    return tot


def coherence_order_map(isotopes: list[Isotope], channel: str | None = None) -> np.ndarray:
    """Matrix ``p[a, b]`` of coherence orders of each density-matrix element.

    The coherence order of ``rho[a, b]`` is ``M_a - M_b``.  Restricting the
    sum to spins of one isotope gives that channel's coherence order, which
    is what heteronuclear pathway selection needs.
    """
    if channel is None:
        sel = isotopes
        m_tot = magnetic_quantum_numbers(sel)
    else:
        tot = np.zeros(1)
        for iso in isotopes:
            two_i = int(2 * iso.spin)
            m = np.array([float(iso.spin) - k for k in range(two_i + 1)])
            contrib = m if iso.name == channel else np.zeros_like(m)
            tot = (tot[:, None] + contrib[None, :]).ravel()
        m_tot = tot
    return m_tot[:, None] - m_tot[None, :]


def spin_m_vectors(isotopes) -> np.ndarray:
    """``m[i, a]``: the magnetic quantum number of spin *i* in basis state *a*.

    Everything diagonal in the product basis -- Zeeman terms, ``I_z I_z``
    couplings, thermal equilibrium -- is a function of these alone, and
    computing it from the vectors costs ``O(d)`` instead of the ``O(d^3)``
    of multiplying two dense matrices together.
    """
    mult = [iso.multiplicity for iso in isotopes]
    dim = int(np.prod(mult)) if mult else 1
    out = np.empty((len(isotopes), dim))
    for i, iso in enumerate(isotopes):
        m = np.array([float(iso.spin) - k for k in range(iso.multiplicity)])
        before = int(np.prod(mult[:i])) if i else 1
        after = int(np.prod(mult[i + 1:])) if i + 1 < len(mult) else 1
        out[i] = np.tile(np.repeat(m, after), before)
    return out


def raising_indices(isotopes, spin: int):
    """Where ``I+`` on one spin sends each basis state, and with what amplitude.

    Returns ``(source, target, value)``: ``I+`` has exactly one nonzero per
    column, so the operator is described by three short vectors rather than
    a matrix.
    """
    mult = [iso.multiplicity for iso in isotopes]
    dim = int(np.prod(mult)) if mult else 1
    after = int(np.prod(mult[spin + 1:])) if spin + 1 < len(mult) else 1
    iso = isotopes[spin]
    m = spin_m_vectors(isotopes)[spin]
    idx = np.arange(dim)
    # raising m moves one step earlier along this spin's axis, which the
    # product basis orders from +I downwards
    can_raise = ((idx // after) % iso.multiplicity) > 0
    src = idx[can_raise]
    tgt = src - after
    spin_q = float(iso.spin)
    val = np.sqrt(spin_q * (spin_q + 1) - m[src] * (m[src] + 1))
    return src, tgt, val


class SpinOperators:
    """Cached Cartesian and ladder operators for one spin system.

    Parameters
    ----------
    isotopes:
        The isotopes, in the same order as the spin system's ``spins``.
    force_sparse:
        Override the automatic dense/sparse choice.
    """

    def __init__(self, isotopes: list[Isotope], force_sparse: bool | None = None):
        self.isotopes = list(isotopes)
        self.mult = [iso.multiplicity for iso in self.isotopes]
        self.dim = int(np.prod(self.mult)) if self.mult else 1
        if force_sparse is None:
            self.sparse = self.dim > SPARSE_THRESHOLD
        else:
            self.sparse = force_sparse
        self._cache: dict[tuple[int, str], np.ndarray] = {}

    # -- single-spin operators in the full space --------------------------

    def op(self, spin: int, component: str):
        """Operator ``component`` ("x","y","z","p","m","e") on ``spin``."""
        key = (spin, component)
        if key in self._cache:
            return self._cache[key]
        blocks = []
        for k, iso in enumerate(self.isotopes):
            two_i = int(2 * iso.spin)
            ops = single_spin_operators(two_i)
            blocks.append(ops[component] if k == spin else ops["e"])
        out = _kron_all(blocks, self.sparse)
        self._cache[key] = out
        return out

    def sum_op(self, component: str, spins=None):
        """Sum of a component over a set of spins (default: all)."""
        spins = range(len(self.isotopes)) if spins is None else list(spins)
        spins = list(spins)
        if not spins:
            return self.zeros()
        out = self.op(spins[0], component)
        for s in spins[1:]:
            out = out + self.op(s, component)
        return out

    def channel_spins(self, isotope_name: str) -> list[int]:
        return [i for i, iso in enumerate(self.isotopes) if iso.name == isotope_name]

    def identity(self):
        if self.sparse:
            return sp.identity(self.dim, dtype=complex, format="csr")
        return np.eye(self.dim, dtype=complex)

    def zeros(self):
        if self.sparse:
            return sp.csr_matrix((self.dim, self.dim), dtype=complex)
        return np.zeros((self.dim, self.dim), dtype=complex)

    # -- derived quantities ----------------------------------------------

    def product(self, *terms):
        """Product operator from ``(spin, component)`` pairs, e.g. ``(0,"z"),(1,"x")``.

        Returns ``2^(k-1) * prod(I_i)`` for k factors, the usual normalisation
        in the product-operator formalism.
        """
        out = self.op(*terms[0])
        for t in terms[1:]:
            out = out @ self.op(*t)
        scale = 2.0 ** (len(terms) - 1)
        return scale * out

    def coherence_orders(self, channel: str | None = None) -> np.ndarray:
        return coherence_order_map(self.isotopes, channel)

    def __repr__(self) -> str:  # pragma: no cover
        return f"SpinOperators(n={len(self.isotopes)}, dim={self.dim}, sparse={self.sparse})"


def _kron_all(blocks, sparse: bool):
    if sparse:
        out = sp.csr_matrix(blocks[0], dtype=complex)
        for b in blocks[1:]:
            out = sp.kron(out, sp.csr_matrix(b, dtype=complex), format="csr")
        return out
    out = blocks[0]
    for b in blocks[1:]:
        out = np.kron(out, b)
    return out
