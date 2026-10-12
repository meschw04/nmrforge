"""Device selection and the propagator helper fall back cleanly to the CPU.

Asserted: ``expm_herm`` matches a dense matrix exponential and is unitary,
free precession of transverse magnetisation picks up the phase
``exp(-i w t)``, ``t = 0`` gives the identity, and device selection honours
``NMRFORGE_NO_GPU``, rejects unknown dtypes and warns when a named card is
not usable.
"""

import numpy as np
import pytest
from scipy.linalg import expm

from nmrforge.sim import linalg


@pytest.fixture(autouse=True)
def _restore_state():
    saved = dict(linalg._STATE)
    yield
    linalg._STATE.clear()
    linalg._STATE.update(saved)


def _hermitian(n, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return a + a.conj().T


def test_expm_herm_matches_a_dense_exponential_and_is_unitary():
    h = _hermitian(8)
    u = linalg.expm_herm(h, 0.37)
    assert np.allclose(u, expm(-1j * h * 0.37))
    assert np.allclose(u @ u.conj().T, np.eye(8))


def test_expm_herm_at_zero_time_is_the_identity():
    assert np.array_equal(linalg.expm_herm(_hermitian(4), 0.0), np.eye(4))


def test_free_precession_phase_of_a_single_spin():
    # under H = w Iz the coherence |alpha><beta| picks up exp(-i w t)
    w, t = 2 * np.pi * 100.0, 1.25e-3
    iz = np.diag([0.5, -0.5])
    u = linalg.expm_herm(w * iz, t)
    rho = np.array([[0.0, 1.0], [0.0, 0.0]])        # I+ coherence
    evolved = u @ rho @ u.conj().T
    assert evolved[0, 1] == pytest.approx(np.exp(-1j * w * t))


def test_eigh_on_the_cpu_returns_numpy_eigenpairs():
    h = _hermitian(6, seed=3)
    w, v = linalg.eigh(h, force_cpu=True)
    assert np.all(np.diff(w) >= 0)
    assert np.allclose(h @ v, v * w)


def test_no_gpu_environment_variable_forces_the_cpu(monkeypatch):
    monkeypatch.setenv("NMRFORGE_NO_GPU", "1")
    assert linalg.gpu_available() is False
    assert linalg.set_device("auto") == "cpu"
    assert linalg.device_info().startswith("cpu (numpy)")


def test_set_device_cpu_and_dtype():
    assert linalg.set_device("cpu", dtype="complex64") == "cpu"
    assert linalg._STATE["dtype"] == "complex64"
    assert linalg.set_device(None) == "cpu"
    with pytest.raises(ValueError, match="complex128 or complex64"):
        linalg.set_device("cpu", dtype="float64")


def test_naming_an_unusable_card_warns_and_stays_on_the_cpu(monkeypatch):
    monkeypatch.setenv("NMRFORGE_NO_GPU", "1")
    with pytest.warns(RuntimeWarning, match="no CUDA device"):
        assert linalg.set_device("cuda:1") == "cpu"
    assert linalg._STATE["device"] is None


def test_small_matrices_stay_on_the_cpu_even_with_a_device_set():
    linalg._STATE.update(device="cuda:0", checked=True)
    h = _hermitian(linalg.GPU_MIN_DIM // 64)
    w, v = linalg.eigh(h)
    assert np.allclose(w, np.linalg.eigvalsh(h))
