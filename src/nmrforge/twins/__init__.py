"""Isospectrality: which molecules share an NMR spectrum.

A direct transfer of the funnel in Schwarting et al., *J. Chem. Phys.*
**161**, 044309 (2024), "Twins in rotational spectroscopy", stage for
stage:

===============================  ====================================
rotational                       NMR
===============================  ====================================
formula from co-run MS           unchanged
R = sqrt(A^2+B^2+C^2), sortable  ``spectral_radius`` over 13C shifts
each of A, B, C within 1%        ``transport_distance`` at linewidth
normalised squared-dipole ratio  J topology and cross-peak pattern
===============================  ====================================

The first two stages exist to make the third affordable: comparing every
pair in a corpus of n molecules is O(n^2), which is why the funnel sorts
on a cheap scalar and only compares within a window.

Two things differ from the rotational case and both make twins *more*
likely here, not less. The theory-experiment gap is relatively worse --
13C DFT at 1-2 ppm on a 200 ppm range against experimental precision
nearer 0.01 -- and fast exchange averages conformers rather than
resolving them, so NMR loses a disambiguator that rotational
spectroscopy has.

Measured, the problem turned out smaller than that argument suggests.
Fewer than one molecule in a hundred has a 13C twin at the graph
network's error, most twins are stereoisomers, and a single HMBC
separates most of the constitutional ones. ``examples/reproduce.py``
regenerates those numbers and ``docs/reproducing.md`` explains how.
"""

from .candidates import CandidateTwin, check_candidates
from .core import (
    Spectrum,
    TwinPair,
    candidate_pairs,
    find_twins,
    spectral_radius,
    transport_distance,
)

__all__ = ["Spectrum", "spectral_radius", "transport_distance",
           "candidate_pairs", "find_twins", "TwinPair", "check_candidates", "CandidateTwin"]
