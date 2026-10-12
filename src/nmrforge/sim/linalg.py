"""Dense linear algebra, on the GPU when that is faster.

The spin-dynamics engine spends almost all of its time in Hermitian
eigendecompositions: one per evolution period, one per distinct
propagator, one at detection.  Everything else is cheap by comparison.

On this class of problem a GPU is worth far more than the raw
double-precision throughput of a consumer card suggests.  Measured on an
RTX 2080 Ti against 64 CPU cores, for a 4096 x 4096 Hermitian complex
matrix -- a twelve-spin system:

======================  ==========  ==========
operation               CPU (64c)   GPU
======================  ==========  ==========
``eigh`` complex128        31 s        3.0 s
``eigh`` complex64         --          0.5 s
matmul complex128         1.4 s        1.1 s
======================  ==========  ==========

The tenfold gain on ``eigh`` in *full* double precision is the useful
one: it costs no accuracy and moves the practical ceiling up by about
two spins, which is the difference between a ten-spin molecule and a
twelve-spin one, or between 2D and 3D on the same system.

Single precision is offered but not the default.  It is six times faster
again, and for a Hamiltonian whose eigenvalues span tens of kilohertz a
relative error of 1e-7 is a fraction of a hertz -- usually harmless, but
"usually" is not a good default for a number someone will compare with
an experiment.

Transfers are not the bottleneck: a 4096-square complex matrix is 268 MB
each way, about 90 ms on PCIe, against 28 seconds saved.
"""

from __future__ import annotations

import os
import warnings

import numpy as np

__all__ = [
    "eigh",
    "expm_herm",
    "gpu_available",
    "set_device",
    "device_info",
    "GPU_MIN_DIM",
]

#: Below this dimension the transfer and launch overhead outweighs the
#: gain, so small matrices stay on the CPU.  Measured crossover is near
#: 512; this is deliberately above it.
GPU_MIN_DIM = 768

_STATE: dict = {"device": None, "checked": False, "torch": None, "dtype": "complex128"}


def _torch():
    if _STATE["torch"] is None and not _STATE["checked"]:
        _STATE["checked"] = True
        try:
            import torch

            _STATE["torch"] = torch
        except ImportError:
            _STATE["torch"] = False
    return _STATE["torch"] or None


def gpu_available() -> bool:
    """Whether a usable CUDA device is present."""
    if os.environ.get("NMRFORGE_NO_GPU"):
        return False
    t = _torch()
    try:
        return bool(t and t.cuda.is_available())
    except Exception:  # pragma: no cover - broken driver
        return False


def set_device(device: str | None = "auto", *, dtype: str = "complex128") -> str:
    """Choose where the heavy linear algebra runs.

    ``"auto"`` uses a GPU when one is present, ``"cpu"`` forces numpy,
    and an explicit ``"cuda:1"`` pins a card.  ``dtype`` may be
    ``"complex128"`` (default) or ``"complex64"``.
    """
    if dtype not in ("complex128", "complex64"):
        raise ValueError(f"dtype must be complex128 or complex64, got {dtype!r}")
    _STATE["dtype"] = dtype
    if device in (None, "cpu"):
        _STATE["device"] = None
        return "cpu"
    if device == "auto":
        _STATE["device"] = "cuda:0" if gpu_available() else None
        return _STATE["device"] or "cpu"
    if not gpu_available():
        warnings.warn(
            f"{device!r} requested but no CUDA device is usable; staying on the CPU",
            RuntimeWarning, stacklevel=2,
        )
        _STATE["device"] = None
        return "cpu"
    _STATE["device"] = device
    return device


def device_info() -> str:
    t = _torch()
    if not gpu_available():
        return "cpu (numpy)" + ("" if t else "; torch not installed")
    dev = _STATE["device"] or "cuda:0"
    idx = int(dev.split(":")[1]) if ":" in dev else 0
    free, total = t.cuda.mem_get_info(idx)
    return (f"{dev} {t.cuda.get_device_name(idx)}, "
            f"{free / 2**30:.1f}/{total / 2**30:.1f} GiB free, "
            f"dtype {_STATE['dtype']}")


def _active_device():
    """The device to use, resolving ``auto`` on first call."""
    if _STATE["device"] is None and not _STATE["checked"]:
        set_device("auto")
    return _STATE["device"]


def eigh(a: np.ndarray, *, force_cpu: bool = False):
    """Hermitian eigendecomposition, returning numpy arrays.

    Falls back to the CPU silently on any GPU failure -- running out of
    device memory partway through a long job should slow it down, not
    end it.
    """
    a = np.asarray(a)
    dev = None if force_cpu else _active_device()
    if dev is None or a.shape[-1] < GPU_MIN_DIM:
        return np.linalg.eigh(a)
    t = _torch()
    try:
        dtype = getattr(t, _STATE["dtype"])
        ta = t.as_tensor(a, dtype=dtype, device=dev)
        w, v = t.linalg.eigh(ta)
        out = (w.detach().cpu().numpy().astype(np.float64),
               v.detach().cpu().numpy().astype(np.complex128))
        del ta, w, v
        return out
    except Exception as exc:  # pragma: no cover - device-dependent
        warnings.warn(
            f"GPU eigh failed ({type(exc).__name__}: {str(exc)[:80]}); "
            "falling back to the CPU",
            RuntimeWarning, stacklevel=2,
        )
        try:
            t.cuda.empty_cache()
        except Exception:
            pass
        return np.linalg.eigh(a)


def expm_herm(h: np.ndarray, t_seconds: float) -> np.ndarray:
    """``exp(-i h t)`` for Hermitian ``h``, via its eigendecomposition."""
    if t_seconds == 0.0:
        return np.eye(h.shape[0], dtype=complex)
    w, v = eigh(h)
    return (v * np.exp(-1j * w * t_seconds)) @ v.conj().T
