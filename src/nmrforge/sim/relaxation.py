"""Dipolar cross relaxation: the NOE.

NOESY and ROESY cross peaks do not come from the coherent Hamiltonian at
all -- they come from *incoherent* dipolar relaxation during the mixing
period, so a purely unitary simulation produces a NOESY with a diagonal
and nothing else.  This module supplies the missing physics via the
Solomon equations, which is the standard and well-tested treatment.

The rates depend on internuclear distance as 1/r^6 and on the rotational
correlation time.  That r^-6 dependence is the whole reason NOESY is used
for structure: it is steep enough that a cross peak means "close", and it
is why the spin system has to carry coordinates, not just shifts and
couplings.

Spin diffusion is included automatically: propagating the full relaxation
matrix rather than treating pairs in isolation is what reproduces the
indirect transfer that makes long mixing times misleading.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "cross_relaxation_matrix",
    "dipolar_coupling_hz",
    "apply_cross_relaxation",
    "apply_exchange",
    "spectral_density",
]

MU0_OVER_4PI = 1.0e-7  # T m / A
HBAR = 1.054571817e-34  # J s
GAMMA_PER_MHZ_PER_T = 2.0 * np.pi * 1.0e6  # (MHz/T) -> (rad/s/T)
ANGSTROM = 1.0e-10


def spectral_density(omega: float, tau_c: float) -> float:
    """Lorentzian spectral density J(omega) = tau_c / (1 + (omega tau_c)^2)."""
    return tau_c / (1.0 + (omega * tau_c) ** 2)


def dipolar_coupling_hz(gamma_i_mhz: float, gamma_j_mhz: float, r_angstrom: float) -> float:
    """Dipolar coupling constant b_ij / 2pi in Hz.

    ``b_ij = -(mu0/4pi) gamma_i gamma_j hbar / r^3``.  In isotropic
    solution this averages to zero and does not appear in the Hamiltonian,
    but its mean square still drives relaxation.
    """
    gi = gamma_i_mhz * GAMMA_PER_MHZ_PER_T
    gj = gamma_j_mhz * GAMMA_PER_MHZ_PER_T
    r = r_angstrom * ANGSTROM
    return -MU0_OVER_4PI * gi * gj * HBAR / r**3 / (2.0 * np.pi)


def cross_relaxation_matrix(
    system,
    tau_c: float,
    field_tesla: float,
    *,
    rotating_frame: bool = False,
    leakage: float = 0.0,
    order_parameter: float = 1.0,
) -> np.ndarray:
    """The Solomon relaxation matrix R, in s^-1.

    ``R[i, j]`` for ``i != j`` is minus the cross-relaxation rate sigma_ij;
    ``R[i, i]`` is the total auto-relaxation rate.  Longitudinal
    magnetisation deviations from equilibrium evolve as
    ``d(dM)/dt = -R dM``.

    Parameters
    ----------
    rotating_frame:
        ``True`` gives the ROE rates, which are positive at every
        correlation time -- the reason ROESY exists for molecules near the
        ``omega tau_c = 1.12`` null where the NOE vanishes.
    leakage:
        An extra uniform auto-relaxation rate (s^-1) standing in for
        mechanisms not modelled here (paramagnetic, CSA, external protons).
    order_parameter:
        Generalised order parameter S^2 scaling the dipolar interaction, to
        crudely account for internal motion.
    """
    if system.coordinates is None:
        raise ValueError(
            "NOE/ROE mixing needs internuclear distances, but this spin system "
            "carries no coordinates. Build it from a Molecule, or set "
            "SpinSystem.coordinates."
        )
    xyz = np.asarray(system.coordinates, float)
    gammas = np.array([s.isotope.gamma_mhz_per_t for s in system.spins])
    omega = gammas * GAMMA_PER_MHZ_PER_T * field_tesla  # rad/s, signed

    d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    d = np.maximum(d, 0.5)  # guard against pathological geometries

    gi = gammas[:, None] * GAMMA_PER_MHZ_PER_T
    gj = gammas[None, :] * GAMMA_PER_MHZ_PER_T
    # (mu0/4pi)^2 hbar^2 gi^2 gj^2 / (10 r^6), in rad^2/s^2
    k = (
        order_parameter
        * (MU0_OVER_4PI**2)
        * (HBAR**2)
        * (gi**2)
        * (gj**2)
        / (10.0 * (d * ANGSTROM) ** 6)
    )

    wi = omega[:, None]
    wj = omega[None, :]
    j0 = spectral_density(0.0, tau_c)
    j_diff = tau_c / (1.0 + ((wi - wj) * tau_c) ** 2)
    j_i = tau_c / (1.0 + (wi * tau_c) ** 2)
    j_sum = tau_c / (1.0 + ((wi + wj) * tau_c) ** 2)

    if rotating_frame:
        # ROE: sigma = k (2 J(0) + 3 J(omega)), always positive
        sigma = k * (2.0 * j0 + 3.0 * j_i)
    else:
        # NOE: sigma = k (6 J(wi+wj) - J(wi-wj))
        sigma = k * (6.0 * j_sum - j_diff)
    rho_pair = k * (j_diff + 3.0 * j_i + 6.0 * j_sum)
    np.fill_diagonal(sigma, 0.0)
    np.fill_diagonal(rho_pair, 0.0)

    r = -sigma.copy()
    np.fill_diagonal(r, rho_pair.sum(axis=1) + leakage)
    # unlike-spin pairs relax each other but cross relaxation between
    # different isotopes is a heteronuclear NOE, kept with its own sign
    return r


def _axis_basis(sim, axis: str = "z"):
    """Normalised single-spin operators along ``axis`` and their Gram norms."""
    ops = [np.asarray(_dense(sim.ops.op(i, axis))) for i in range(sim.system.n_spins)]
    norms = np.array([np.real(np.trace(o @ o.conj().T)) for o in ops])
    return ops, norms


def _z_basis(sim):
    """Normalised Iz operators and their Gram normalisation."""
    return _axis_basis(sim, "z")


def _dense(a):
    return a.toarray() if hasattr(a, "toarray") else np.asarray(a)


def apply_cross_relaxation(
    sim, rho, tau: float, *, rotating_frame: bool = False, lock_axis: str = "x",
    recover: bool = True,
):
    """Propagate magnetisation through a NOESY or ROESY mixing period.

    The density operator is projected onto a basis of single-spin
    operators, the deviation from equilibrium is propagated with
    ``exp(-R tau)``, and the result is rebuilt.

    Which basis depends on the experiment.  A NOESY mixing period is a
    delay between two 90 deg pulses, so the magnetisation is *longitudinal*
    and the basis is ``Iz``; anything transverse has already been removed
    by the purge that every real NOESY has.  A ROESY mixing period is a
    spin lock, which holds the magnetisation *transverse*, along the lock
    axis, and destroys everything perpendicular to it -- so the basis is
    ``Ix`` and there is no equilibrium term to recover towards, because
    transverse magnetisation has no equilibrium value.
    """
    if tau <= 0.0:
        return rho
    r = cross_relaxation_matrix(
        sim.system, sim.config.tau_c, sim.config.field_tesla,
        rotating_frame=rotating_frame,
    )
    axis = lock_axis if rotating_frame else "z"
    ops, norms = _axis_basis(sim, axis)
    amp = np.array([
        np.trace(rho @ o.conj().T) / nrm for o, nrm in zip(ops, norms, strict=True)
    ])
    if rotating_frame or not recover:
        # Recovery towards equilibrium is not encoded by t1. Inside a 2D
        # experiment it belongs at F1 = 0 as an axial peak, which phase
        # cycling removes; added to every t1 branch it put a full share of
        # equilibrium magnetisation on branches whose own z-content cancels,
        # and they appeared as NOESY peaks at frequencies the molecule does
        # not have (11-19% of the intensity for ethyl acetate and ethanol).
        amp_eq = np.zeros_like(amp)
        if not rotating_frame:
            amp = amp.real.astype(complex)
    else:
        eq = _dense(sim.hb.equilibrium())
        amp_eq = np.array([
            np.trace(eq @ o.conj().T) / nrm for o, nrm in zip(ops, norms, strict=True)
        ])
        amp = amp.real.astype(complex)
        amp_eq = amp_eq.real.astype(complex)
    prop = _matrix_exp_neg(r, tau).astype(complex)
    amp_out = amp_eq + prop @ (amp - amp_eq)
    out = np.zeros_like(rho)
    for a, o in zip(amp_out, ops, strict=True):
        out = out + a * o
    return out


def apply_exchange(sim, rho, tau: float, rate_matrix=None):
    """Propagate through a chemical-exchange mixing period.

    ``rate_matrix`` is an ``(n, n)`` matrix of pseudo-first-order exchange
    rates in s^-1, where entry ``(i, j)`` is the rate of transfer from site
    j to site i.  With no matrix supplied this is a no-op, which is the
    honest answer: exchange rates are not predictable from structure.
    """
    if tau <= 0.0 or rate_matrix is None:
        return rho
    k = np.asarray(rate_matrix, float)
    if k.shape != (sim.system.n_spins,) * 2:
        raise ValueError(
            f"exchange_matrix must be {sim.system.n_spins}x{sim.system.n_spins}, got {k.shape}"
        )
    kk = k.copy()
    np.fill_diagonal(kk, 0.0)
    np.fill_diagonal(kk, -kk.sum(axis=0))
    ops, norms = _z_basis(sim)
    amp = np.array([np.real(np.trace(rho @ o)) / nrm for o, nrm in zip(ops, norms, strict=True)])
    amp_out = _matrix_exp(kk, tau) @ amp
    out = np.zeros_like(rho)
    for a, o in zip(amp_out, ops, strict=True):
        out = out + a * o
    return out


def _matrix_exp_neg(r, tau):
    w, v = np.linalg.eig(r)
    return np.real(v @ np.diag(np.exp(-w * tau)) @ np.linalg.inv(v))


def _matrix_exp(k, tau):
    w, v = np.linalg.eig(k)
    return np.real(v @ np.diag(np.exp(w * tau)) @ np.linalg.inv(v))
