"""Turning absolute shieldings into chemical shifts.

Quantum chemistry computes an absolute magnetic shielding; NMR reports a
shift relative to a reference compound.  There are two defensible ways to
bridge that gap and this module implements both.

**Reference-compound subtraction.**  Compute TMS at exactly the same level
of theory and take ``delta = sigma_ref - sigma``.  Conceptually clean, and
the only option for a nucleus with no fitted scaling data.

**Linear scaling.**  Fit ``sigma = intercept + slope * delta`` against a
benchmark set and invert it, ``delta = (sigma - intercept) / slope``.  This absorbs systematic error in the functional *and* the
basis *and* the geometry, and in practice beats reference subtraction by a
wide margin -- which is why the CHESHIRE protocol is built on it.  The
catch is that a scaling pair is only valid for the exact combination of
program, geometry level, NMR level and solvent model it was fitted for, so
they are stored keyed on all of those and a mismatch is reported rather
than silently ignored.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.nuclei import REFERENCE_COMPOUND, get_isotope
from .base import NMRParameters

__all__ = ["ScalingFactors", "SCALING_LIBRARY", "reference_shifts", "apply_scaling"]


@dataclass(frozen=True)
class ScalingFactors:
    """A fitted ``sigma = intercept + slope * delta`` relationship.

    This is the CHESHIRE convention: shielding is regressed *on* shift, so
    ``slope`` is close to -1 and ``intercept`` is close to the reference
    compound's shielding.  Shifts come back by inverting it.
    """

    nucleus: str
    slope: float
    intercept: float
    level: str
    source: str = ""
    rmsd: float | None = None

    def to_shift(self, shielding: float | np.ndarray):
        """Invert the fit: delta = (sigma - intercept) / slope."""
        return (np.asarray(shielding, float) - self.intercept) / self.slope


#: Scaling factors keyed by ``(nucleus, level)``.
#:
#: These are starting values, not a substitute for fitting against your own
#: pipeline.  A slope near -1 means the method tracks experiment well and
#: the correction is mostly an offset; a slope far from -1 means the method
#: systematically compresses or stretches the shift range.
SCALING_LIBRARY: dict[tuple[str, str], ScalingFactors] = {
    ("1H", "orca/PBE0/pcSseg-2"): ScalingFactors(
        "1H", -1.0, 31.5, "orca/PBE0/pcSseg-2",
        source="PROVISIONAL placeholder, not fitted. Refit before quoting.",
    ),
    ("13C", "orca/PBE0/pcSseg-2"): ScalingFactors(
        "13C", -1.0, 186.0, "orca/PBE0/pcSseg-2",
        source="PROVISIONAL placeholder, not fitted. Refit before quoting.",
    ),
}


def _load_delta50_factors() -> None:
    """Add DELTA50's fitted factors to the library, if the dataset is present.

    These are real regressions against experiment rather than the
    placeholders above -- 335 proton and 219 carbon shifts per solvent,
    r^2 above 0.995.  They are registered under both the NWChem level
    they were fitted for and the equivalent ORCA level, because
    :func:`nmrforge.validate.delta50.cross_check_orca` measures whether
    the two programs agree closely enough for that to be legitimate.
    """
    try:
        from ..validate.delta50 import (
            compose_with_cross_check,
            load_cross_check,
            scaling_library_entries,
        )
    except Exception:  # pragma: no cover - optional dependency path
        return
    try:
        SCALING_LIBRARY.update(scaling_library_entries("nwchem", "COSMO"))
    except Exception:
        return
    # ORCA does not inherit NWChem's factors unchanged: the two programs
    # differ enough in the shielding itself to matter.  Where the bridge
    # between them has been measured, compose it; where it has not, leave
    # ORCA without factors so that referencing falls back to computing the
    # reference compound rather than silently using the wrong numbers.
    cross = load_cross_check()
    if cross:
        try:
            SCALING_LIBRARY.update(compose_with_cross_check(cross, "orca", "CPCM"))
        except Exception:
            pass


_load_delta50_factors()


def _coupling_aliases(level: str) -> list[str]:
    """The level string the same protocol reports when couplings are on."""
    from .orca import j_suited_basis

    parts = level.split("/")
    if len(parts) < 3:
        return []
    j = j_suited_basis(parts[2])
    return [] if j == parts[2] else "/".join(parts[:2] + [j] + parts[3:]).split("\n")


def _load_fitted_factors() -> None:
    """Register the factors fitted in this package; these win where present.

    They are regressions against experiment for the exact program, basis,
    solvent model and geometry protocol this pipeline uses, so they are
    preferred over anything composed from another program's fit -- which
    is the difference between absorbing our own systematic error and
    absorbing someone else's.
    """
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "data" / "fitted_scaling.json"
    if not path.exists():
        return
    try:
        blob = json.loads(path.read_text())
    except Exception:  # pragma: no cover - corrupt file
        return
    level = blob["level"]
    for nucleus, f in blob.get("factors", {}).items():
        # Also register the level a coupling run reports. Requesting
        # couplings switches to a J-suited basis, so the same protocol
        # arrives under a different level string and would otherwise find
        # no factors at all. Measured, carbon shieldings differ by
        # 0.3-0.4 ppm between the two bases -- well inside the method's
        # own error -- but it is a transfer, and the source says so.
        for alias in _coupling_aliases(level):
            SCALING_LIBRARY[(nucleus, alias)] = ScalingFactors(
                nucleus=nucleus, slope=f["slope"], intercept=f["intercept"],
                level=alias, rmsd=f.get("held_out_rmsd_ppm"),
                source=(f"transferred from {level}, the basis these were "
                        f"fitted on; a coupling run uses the J-suited basis "
                        f"and its shieldings differ by about 0.3 ppm"))
        SCALING_LIBRARY[(nucleus, level)] = ScalingFactors(
            nucleus=nucleus, slope=f["slope"], intercept=f["intercept"],
            level=level,
            # a factor with its own note was fitted differently from the
            # file's common source (15N, on reference compounds)
            source=(f"{f.get('note') or blob['source']} Fitted on {f['n_points']} shifts from "
                    f"{f['n_molecules']} molecules, r2 = {f['r_squared']:.4f}; "
                    f"held-out MAE {f['held_out_mae_ppm']:.3f} ppm."),
            rmsd=f.get("held_out_rmsd_ppm"),
        )


_load_fitted_factors()


def apply_scaling(
    params: NMRParameters,
    factors: dict[str, ScalingFactors] | None = None,
    *,
    strict: bool = False,
) -> NMRParameters:
    """Convert shieldings to shifts using fitted scaling factors."""
    factors = factors or {}
    shifts = dict(params.shifts)
    for atom, sigma in params.shieldings.items():
        el = params.molecule.symbols[atom]
        iso = get_isotope(el).name
        f = factors.get(iso) or SCALING_LIBRARY.get((iso, params.level))
        if f is None:
            if strict:
                raise KeyError(
                    f"no scaling factors for {iso} at level {params.level!r}; "
                    "supply them explicitly or use reference_shifts()"
                )
            continue
        shifts[atom] = float(f.to_shift(sigma))
    out = params
    out.shifts = shifts
    out.metadata["referencing"] = "linear-scaling"
    return out


def reference_shifts(
    params: NMRParameters,
    reference_shieldings: dict[str, float],
    *,
    strict: bool = False,
) -> NMRParameters:
    """Convert shieldings to shifts by subtracting a reference shielding.

    ``reference_shieldings`` maps an isotope name to the absolute isotropic
    shielding of its reference compound computed at the *same* level, e.g.
    ``{"1H": 31.7, "13C": 186.4}`` for TMS.
    """
    shifts = dict(params.shifts)
    missing: set[str] = set()
    for atom, sigma in params.shieldings.items():
        el = params.molecule.symbols[atom]
        iso = get_isotope(el).name
        ref = reference_shieldings.get(iso)
        if ref is None:
            missing.add(iso)
            continue
        shifts[atom] = float(ref - sigma)
    if missing and strict:
        raise KeyError(
            f"no reference shielding supplied for {sorted(missing)}; "
            f"reference compounds are {[REFERENCE_COMPOUND.get(m, ('?',))[0] for m in sorted(missing)]}"
        )
    out = params
    out.shifts = shifts
    out.metadata["referencing"] = "reference-compound"
    out.metadata["reference_shieldings"] = dict(reference_shieldings)
    return out


def compute_reference(engine, isotopes: list[str], **kwargs) -> dict[str, float]:
    """Compute reference-compound shieldings with the given engine.

    Each reference compound is calculated once and the mean shielding over
    the equivalent reporting nuclei is returned (the twelve TMS protons, the
    four TMS carbons).  Results should be cached by the caller: the
    reference does not change between molecules at a fixed level.
    """
    from ..core.molecule import from_smiles

    out: dict[str, float] = {}
    for spec in isotopes:
        iso = get_isotope(spec)
        entry = REFERENCE_COMPOUND.get(iso.name)
        if entry is None:
            continue
        _name, smiles = entry
        mol = from_smiles(smiles, name=f"ref_{iso.name}")
        res = engine.compute(mol, **kwargs)
        idx = [a for a in res.shieldings if mol.symbols[a] == iso.element]
        if idx:
            out[iso.name] = float(np.mean([res.shieldings[a] for a in idx]))
    return out
