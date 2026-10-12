"""nmrforge: turnkey simulation of 1D and multidimensional NMR spectra.

    >>> import nmrforge as nf
    >>> nf.predict("CCO", "hsqc").plot()

The package takes a molecule in any common format, computes NMR parameters
at a chosen level of theory, and runs a real spin-dynamics simulation of a
named pulse sequence, returning an exact analytic list of transitions in
any number of dimensions.
"""

from .api import LEVELS, Result, parameters, predict
from .core.molecule import Molecule, load
from .core.nuclei import ISOTOPES, get_isotope
from .core.spin_system import Spin, SpinSystem
from .experiments.library import available as experiments
from .experiments.library import describe as describe_experiments
from .experiments.library import get as experiment
from .processing.spectrum import Spectrum, render
from .sim.peaks import PeakList
from .sim.sequence import (
    Acquire,
    Delay,
    Dimension,
    Evolve,
    Mixing,
    Pulse,
    Purge,
    Select,
    Sequence,
)
from .sim.simulator import SimulationConfig, Simulator, simulate

__version__ = "0.1.0.dev0"

__all__ = [
    "predict", "parameters", "Result", "LEVELS",
    "load", "Molecule", "SpinSystem", "Spin",
    "experiments", "experiment", "describe_experiments",
    "Sequence", "Pulse", "Delay", "Evolve", "Acquire", "Select", "Mixing",
    "Purge", "Dimension",
    "Simulator", "SimulationConfig", "simulate", "PeakList",
    "Spectrum", "render",
    "get_isotope", "ISOTOPES",
    "__version__",
]
