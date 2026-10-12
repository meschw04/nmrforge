"""Every axis must carry frequencies of the nucleus it is labelled with.

Indirect frequencies are stacked in the order a sequence reaches its
evolution periods; a sequence that evolves t2 before t1 (NOESY-HSQC) once
put 1H frequencies on its 15N axis and 15N on its 1H axis, read through the
wrong spectrometer frequency. Checking each axis against the shift range of
its nucleus catches any such permutation, because the ranges barely overlap
once converted through the wrong base frequency.
"""

import numpy as np
import pytest

import nmrforge as nf

RANGE = {"1H": (-3.0, 16.0), "13C": (-20.0, 240.0), "15N": (-420.0, 420.0)}

# (molecule, isotopomers) per experiment: small enough to simulate quickly,
# and containing every nucleus the experiment needs
CASES = {
    "cosy": ("CCO", "natural"), "tocsy": ("CCO", "natural"),
    "noesy": ("CCO", "natural"), "hsqc": ("CCO", "natural"),
    "hsqcedited": ("CCO", "natural"), "hmbc": ("CCO", "natural"),
    "hsqc15n": ("CNC=O", "natural"), "noesyhsqc": ("NC=O", "natural"),
    "tocsyhsqc": ("NC=O", "natural"), "hnco": ("NC=O", "labeled"),
    "hnca": ("NC=O", "labeled"),
}


@pytest.mark.parametrize("experiment", sorted(CASES))
def test_axes_hold_their_own_nucleus(experiment):
    smiles, iso = CASES[experiment]
    r = nf.predict(smiles, experiment, level="fast", isotopomers=iso)
    ppm = r.peaks.ppm_all()
    for d, nucleus in enumerate(r.peaks.nuclei):
        lo, hi = RANGE[nucleus.removeprefix("DQ-")]
        vals = ppm[:, d]
        inside = np.mean((vals > lo) & (vals < hi))
        assert inside > 0.99, (experiment, d, nucleus, vals.min(), vals.max())


@pytest.mark.parametrize("smiles", ["CC(=O)OCC", "CCO"])
def test_noesy_has_no_peaks_at_frequencies_the_molecule_lacks(smiles):
    """Equilibrium recovery added per t1 branch once put ~15% of NOESY at ghost F1s."""
    p = nf.parameters(smiles, level="fast")
    h = [v for i, v in p.shifts.items() if p.molecule.symbols[i] == "H"]
    r = nf.predict(smiles, "noesy", level="fast", params=p)
    f1 = r.peaks.ppm_all()[:, 1]
    inten = np.abs(r.peaks.intensities)
    ghost = (f1 < min(h) - 0.15) | (f1 > max(h) + 0.15)
    assert inten[ghost].sum() < 1e-3 * inten.sum()


def test_vendor_names_for_edited_hsqc_give_the_edited_experiment():
    for name in ("hsqcedetgpsisp", "hsqcedetgpsisp23", "hsqcedetgp"):
        assert nf.experiment(name).name.endswith("_me") or "edit" in nf.experiment(name).name
