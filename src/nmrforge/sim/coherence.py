"""Coherence pathways as stacks of rank-one terms.

The density operator during a pulse sequence is never a generic matrix.
It starts as a sum of a few one-spin operators, and everything that
happens to it -- pulses, delays, evolution periods -- is a unitary
conjugation, which maps a rank-one operator ``|k><b|`` to another rank-one
operator ``|Uk><Ub|``.  Carrying the two *vectors* instead of the matrix
turns every step from ``O(d^3)`` into ``O(d^2)`` and cuts memory by a
factor of ``d``.

That matters more than it sounds.  An evolution period splits the state
into up to ``d^2`` eigen-coherences, and storing each as a full matrix
costs ``d^4`` numbers -- a gigabyte for a seven-spin system, and hopeless
beyond that.  As vectors it is ``d^3``, and because the *amplitudes* of all
``d^2`` branches can be computed before any vector is built, the weak ones
are discarded before they cost anything at all.

Coherence selection is the one operation that breaks rank one, and it
breaks it gently: masking by coherence order is block diagonal in the
total magnetic quantum number, so a masked rank-one term is a short sum of
rank-one terms, one per magnetic-quantum-number block, not a dense matrix.

Only cross-relaxation genuinely needs a dense operator, and by the time a
NOESY reaches its mixing period a purge has already removed everything but
the longitudinal part, so the dense fallback is cheap where it is used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Stack", "channel_m_values", "group_by_m"]


def channel_m_values(isotopes, channel: str | None) -> np.ndarray:
    """Total magnetic quantum number per basis state, optionally per channel."""
    tot = np.zeros(1)
    for iso in isotopes:
        two_i = int(2 * iso.spin)
        m = np.array([float(iso.spin) - k for k in range(two_i + 1)])
        contrib = m if (channel is None or iso.name == channel) else np.zeros_like(m)
        tot = (tot[:, None] + contrib[None, :]).ravel()
    return tot


def group_by_m(m_values: np.ndarray, tol: float = 1e-9):
    """Partition basis states by magnetic quantum number.

    Returns the distinct values and a list of index arrays.
    """
    keys = np.round(m_values / 0.5).astype(int)
    uniq = np.unique(keys)
    return uniq * 0.5, [np.flatnonzero(keys == u) for u in uniq]


@dataclass
class Stack:
    """A set of coherence branches, each a sum of rank-one terms.

    Branch ``i`` is ``sum_t coef[i, t] |ket[i, t]><bra[i, t]|``.  Branches
    are independent pathways that will end up as different peaks; terms
    within a branch are parts of the same operator.

    All branches carry the same number of terms so the whole thing stays a
    dense array and every operation is one BLAS call over the stack.
    """

    coef: np.ndarray  # (n_branches, n_terms) complex
    ket: np.ndarray  # (n_branches, n_terms, dim) complex
    bra: np.ndarray  # (n_branches, n_terms, dim) complex
    freqs: np.ndarray  # (n_branches, n_indirect) float, Hz
    dense: np.ndarray | None = None  # (n_branches, dim, dim), the escape hatch

    #: Indexed form.  Straight out of an evolution period every term is
    #: one eigen-coherence ``|v_a><v_b|``, so the whole set is described by
    #: two ``(n_branches, n_terms)`` index arrays into one shared
    #: eigenvector matrix.  Storing that instead of a quarter of a million
    #: explicit vectors is the difference between two gigabytes and two
    #: megabytes -- and a later unitary costs one matrix product on the
    #: shared basis rather than one per branch.
    ket_idx: np.ndarray | None = None
    bra_idx: np.ndarray | None = None
    basis_k: np.ndarray | None = None  # (dim, dim)
    basis_b: np.ndarray | None = None

    # -- construction -----------------------------------------------------

    @classmethod
    def from_operator(
        cls, rho: np.ndarray, tol: float = 1e-12, dense_fraction: float = 0.25
    ) -> Stack:
        """Wrap one Hermitian operator as a single branch.

        An eigendecomposition gives a sum of rank-one terms, which is the
        cheap representation when there are few of them.  But thermal
        equilibrium is ``sum_i gamma_i I_zi``: diagonal, and with almost as
        many distinct eigenvalues as the space has dimensions.  Carrying it
        as ``d`` rank-one terms then costs ``d^2`` numbers to store and
        turns every later contraction into a ``d``-fold sum -- worse than
        the dense matrix it is standing in for, which is only ``d^2`` to
        begin with and gets handled by one BLAS call.

        So past ``dense_fraction * d`` terms this keeps the dense form.  It
        is the difference between hundreds of megabytes per fragment and
        tens for a twelve-spin system.
        """
        from .linalg import eigh as _eigh_backend

        dim = rho.shape[0]
        # thermal equilibrium is diagonal, and diagonalising a diagonal
        # matrix is an expensive way to learn nothing
        off = rho - np.diag(np.diag(rho))
        if np.abs(off).max(initial=0.0) <= tol * max(np.abs(rho).max(), 1e-30):
            return cls(
                coef=np.ones((1, 1), complex), ket=None, bra=None,
                freqs=np.zeros((1, 0)),
                dense=np.asarray(rho, complex).reshape(1, dim, dim).copy(),
            )
        w, v = _eigh_backend(rho)
        keep = np.abs(w) > tol * max(np.abs(w).max(), 1e-30)
        n_terms = int(keep.sum())
        if n_terms > max(1, int(dense_fraction * dim)):
            return cls(
                coef=np.ones((1, 1), complex), ket=None, bra=None,
                freqs=np.zeros((1, 0)),
                dense=np.asarray(rho, complex).reshape(1, dim, dim).copy(),
            )
        w, v = w[keep], v[:, keep]
        return cls(
            coef=w.astype(complex).reshape(1, n_terms),
            ket=v.T.reshape(1, n_terms, dim).astype(complex),
            bra=v.T.reshape(1, n_terms, dim).astype(complex),
            freqs=np.zeros((1, 0)),
        )

    @property
    def indexed(self) -> bool:
        return self.ket_idx is not None and self.dense is None

    @property
    def n_branches(self) -> int:
        if self.dense is not None:
            return self.dense.shape[0]
        return self.coef.shape[0]

    @property
    def n_terms(self) -> int:
        return self.coef.shape[1]

    def group_by_frequency(self, bin_hz: float = 1e-6, max_width: int = 4096) -> Stack:
        """Fuse branches that share a frequency vector into one multi-term branch.

        This is what makes three and four dimensions tractable.  An
        evolution period splits the state into up to ``d^2`` branches, so
        without fusing them the count would be ``d^2`` per dimension and a
        3D experiment would carry ``d^4`` of them.  But branches that agree
        in every frequency so far are indistinguishable in the final
        spectrum and everything downstream is linear, so they can be added
        together and carried as one.  The fusion is exact, and it caps the
        branch count at the number of *distinct frequencies* rather than
        the number of matrix elements -- which for a refocused period, where
        hundreds of passive spin states give the same frequency, is a
        reduction of two or three orders of magnitude.
        """
        if not self.indexed or self.n_branches <= 1:
            return self
        keys = np.round(self.freqs / bin_hz).astype(np.int64)
        uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
        n_groups = len(uniq)
        if n_groups == self.n_branches:
            return self
        counts = np.bincount(inverse, minlength=n_groups)
        width = int(counts.max()) * self.n_terms
        if width > max_width:
            # One enormous group would make the padded array bigger than the
            # thing it replaces, so leave the branches alone; the detection
            # stage bins them by frequency anyway.
            return self
        order = np.argsort(inverse, kind="stable")
        slot = np.empty(len(inverse), int)
        slot[order] = np.arange(len(inverse)) - np.repeat(
            np.concatenate([[0], np.cumsum(counts)[:-1]]), counts
        )
        coef = np.zeros((n_groups, width), complex)
        ket = np.zeros((n_groups, width), int)
        bra = np.zeros((n_groups, width), int)
        for t in range(self.n_terms):
            col = slot * self.n_terms + t
            coef[inverse, col] = self.coef[:, t]
            ket[inverse, col] = self.ket_idx[:, t]
            bra[inverse, col] = self.bra_idx[:, t]
        return Stack(
            coef, None, None, uniq * bin_hz,
            ket_idx=ket, bra_idx=bra,
            basis_k=self.basis_k, basis_b=self.basis_b,
        )

    @property
    def dim(self) -> int:
        if self.dense is not None:
            return self.dense.shape[1]
        if self.indexed:
            return self.basis_k.shape[0]
        return self.ket.shape[2]

    def __len__(self) -> int:
        return self.n_branches

    # -- operations -------------------------------------------------------

    def conjugate(self, u: np.ndarray) -> Stack:
        """Apply a unitary: ``rho -> U rho U^dagger``."""
        if self.dense is not None:
            d = u @ self.dense @ u.conj().T
            return Stack(self.coef, self.ket, self.bra, self.freqs, dense=d)
        if self.indexed:
            # one matrix product on the shared basis covers every branch
            return Stack(
                self.coef, self.ket, self.bra, self.freqs,
                ket_idx=self.ket_idx, bra_idx=self.bra_idx,
                basis_k=u @ self.basis_k, basis_b=u @ self.basis_b,
            )
        ut = u.T
        return Stack(self.coef, self.ket @ ut, self.bra @ ut, self.freqs)

    def materialize(self) -> Stack:
        """Expand an indexed stack into explicit vectors."""
        if not self.indexed:
            return self
        ket = np.moveaxis(self.basis_k[:, self.ket_idx], 0, -1).copy()
        bra = np.moveaxis(self.basis_b[:, self.bra_idx], 0, -1).copy()
        return Stack(self.coef, ket, bra, self.freqs)

    def projected(self, v: np.ndarray, which: str = "ket", columns=None) -> np.ndarray:
        """``(V^dagger x)`` for every branch, optionally only some columns.

        For an indexed stack this is a single ``(dim, dim)`` product followed
        by a row gather, so the per-branch cost is a lookup rather than a
        matrix-vector product.
        """
        basis = self.basis_k if which == "ket" else self.basis_b
        idx = self.ket_idx if which == "ket" else self.bra_idx
        if self.indexed:
            m = basis.T @ v.conj()  # (dim, dim): m[a, c] = (V^dag v_a)_c
            out = m[idx]  # (n_branches, n_terms, dim)
            return out[..., columns] if columns is not None else out
        x = (self.ket if which == "ket" else self.bra) @ v.conj()
        return x[:, :, columns] if columns is not None else x

    def mask(self, groups: list[np.ndarray], allowed: list[tuple[int, int]]) -> Stack:
        """Keep only the listed (ket-group, bra-group) blocks.

        ``groups`` partitions the basis by magnetic quantum number and
        ``allowed`` lists the group pairs whose coherence order survives.
        Each surviving pair contributes one rank-one term per input term.
        """
        if self.dense is not None:
            keep = np.zeros((self.dim, self.dim), bool)
            for gi, gj in allowed:
                keep[np.ix_(groups[gi], groups[gj])] = True
            return Stack(self.coef, self.ket, self.bra, self.freqs,
                         dense=self.dense * keep)
        if not allowed:
            return self.empty()
        if self.indexed:
            return self.materialize().mask(groups, allowed)
        nb, nt, dim = self.ket.shape
        out_c, out_k, out_b = [], [], []
        for gi, gj in allowed:
            k = np.zeros_like(self.ket)
            b = np.zeros_like(self.bra)
            k[:, :, groups[gi]] = self.ket[:, :, groups[gi]]
            b[:, :, groups[gj]] = self.bra[:, :, groups[gj]]
            out_c.append(self.coef)
            out_k.append(k)
            out_b.append(b)
        return Stack(
            np.concatenate(out_c, axis=1),
            np.concatenate(out_k, axis=1),
            np.concatenate(out_b, axis=1),
            self.freqs,
        ).compress()

    def to_dense(self) -> np.ndarray:
        """Materialise the branches as full operators (only when unavoidable)."""
        if self.dense is not None:
            return self.dense
        st = self.materialize()
        return np.einsum("bt,bti,btj->bij", st.coef, st.ket, st.bra.conj())

    def as_dense(self) -> Stack:
        return Stack(self.coef, self.ket, self.bra, self.freqs, dense=self.to_dense())

    def compress(self, tol: float = 1e-14) -> Stack:
        """Drop terms that are zero in every branch."""
        if self.dense is not None or self.indexed:
            return self
        mag = np.abs(self.coef).max(axis=0) * np.maximum(
            np.abs(self.ket).max(axis=(0, 2)) * np.abs(self.bra).max(axis=(0, 2)), 0.0
        )
        keep = mag > tol * (mag.max() if mag.size else 1.0)
        if keep.all() or not keep.any():
            return self
        return Stack(self.coef[:, keep], self.ket[:, keep], self.bra[:, keep], self.freqs)

    def empty(self) -> Stack:
        return Stack(
            np.zeros((0, max(1, self.n_terms)), complex),
            np.zeros((0, max(1, self.n_terms), self.dim), complex),
            np.zeros((0, max(1, self.n_terms), self.dim), complex),
            np.zeros((0, self.freqs.shape[1])),
        )

    def magnitudes(self) -> np.ndarray:
        """A per-branch size, for pruning."""
        if self.dense is not None:
            return np.abs(self.dense).max(axis=(1, 2))
        return np.abs(self.coef).sum(axis=1)

    def select_branches(self, mask) -> Stack:
        if not isinstance(mask, slice):
            mask = np.asarray(mask)
        if self.dense is not None:
            # a dense stack may have been built from an indexed one, in
            # which case there are no explicit vectors to slice
            return Stack(
                self.coef[mask],
                None if self.ket is None else self.ket[mask],
                None if self.bra is None else self.bra[mask],
                self.freqs[mask], dense=self.dense[mask],
            )
        if self.indexed:
            return Stack(self.coef[mask], self.ket, self.bra, self.freqs[mask],
                         ket_idx=self.ket_idx[mask], bra_idx=self.bra_idx[mask],
                         basis_k=self.basis_k, basis_b=self.basis_b)
        return Stack(self.coef[mask], self.ket[mask], self.bra[mask], self.freqs[mask])

    def chunks(self, size: int):
        """Iterate over the branches in blocks, to bound peak memory."""
        n = self.n_branches
        size = max(1, int(size))
        for start in range(0, n, size):
            sl = slice(start, min(start + size, n))
            yield sl, self.select_branches(sl)
