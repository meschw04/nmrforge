"""Isotope data for NMR-active nuclei.

Gyromagnetic ratios are given as ``gamma / 2*pi`` in MHz/T, which is the
Larmor frequency per tesla.  They are derived from the IUPAC ``Xi``
values -- each isotope's frequency as a percentage of the 1H frequency in
the same field -- so a 600 MHz spectrometer gives 150.87 MHz for 13C and
60.81 MHz for 15N, matching what the instrument reports.

Sign matters and ``Xi`` does not carry it: a negative gamma means the
nucleus precesses the other way, which flips the sign of NOEs and of
heteronuclear coherence-transfer pathways.

References
----------
R. K. Harris et al., Pure Appl. Chem. 73, 1795 (2001); 80, 59 (2008).

Quadrupole moments Q are in barn (1e-28 m^2) and are only meaningful for
spin > 1/2.  They are unused for solution-state spin-1/2 work but are
needed for the solid-state / quadrupolar machinery.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "Isotope",
    "ISOTOPES",
    "DEFAULT_ISOTOPE",
    "REFERENCE_COMPOUND",
    "get_isotope",
    "default_isotope_for",
    "larmor_frequency",
    "field_from_proton_frequency",
]

PROTON_MHZ_PER_TESLA = 42.577478461  # CODATA 2018, MHz/T


@dataclass(frozen=True)
class Isotope:
    """A single NMR-active isotope."""

    name: str  # e.g. "13C"
    element: str  # e.g. "C"
    mass_number: int
    spin: Fraction  # nuclear spin quantum number I
    gamma_mhz_per_t: float  # gamma/2pi, MHz/T (signed)
    abundance: float  # natural abundance, fraction (0-1)
    quadrupole_barn: float = 0.0  # nuclear electric quadrupole moment

    @property
    def multiplicity(self) -> int:
        """Number of Zeeman states, 2I+1."""
        return int(2 * self.spin) + 1

    @property
    def is_spin_half(self) -> bool:
        return self.spin == Fraction(1, 2)

    @property
    def is_quadrupolar(self) -> bool:
        return self.spin > Fraction(1, 2)

    @property
    def relative_frequency(self) -> float:
        """Larmor frequency relative to 1H (the 'Xi' value, unsigned)."""
        return abs(self.gamma_mhz_per_t) / PROTON_MHZ_PER_TESLA

    def frequency_mhz(self, field_tesla: float) -> float:
        """Signed Larmor frequency in MHz at a given field."""
        return self.gamma_mhz_per_t * field_tesla

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.name


def _iso(name, element, a, spin, gamma, abund, q=0.0):
    return Isotope(name, element, a, Fraction(spin).limit_denominator(2), gamma, abund, q)


# fmt: off
_TABLE: list[Isotope] = [
    # name   el    A    I      gamma/2pi MHz/T   abundance    Q/barn
    _iso("1H",   "H",   1, "1/2",  42.577478461,  0.999885),
    _iso("2H",   "H",   2, "1",     6.535902,  0.000115,  0.00286),
    _iso("3H",   "H",   3, "1/2",  45.414831,  0.0),
    _iso("3He",  "He",  3, "1/2", -32.435283,  1.37e-6),
    _iso("6Li",  "Li",  6, "1",     6.265738,  0.0759,   -0.000808),
    _iso("7Li",  "Li",  7, "3/2",  16.547225,  0.9241,   -0.0400),
    _iso("9Be",  "Be",  9, "3/2",  -5.982908,  1.0,       0.0529),
    _iso("10B",  "B",  10, "3",     4.574379,  0.199,     0.08459),
    _iso("11B",  "B",  11, "3/2",  13.660547,  0.801,     0.04059),
    _iso("13C",  "C",  13, "1/2",  10.706115,  0.0107),
    _iso("14N",  "N",  14, "1",     3.076784,  0.99632,   0.02044),
    _iso("15N",  "N",  15, "1/2",  -4.315980,  0.00368),
    _iso("17O",  "O",  17, "5/2",  -5.771998,  0.00038,  -0.02558),
    _iso("19F",  "F",  19, "1/2",  40.062857,  1.0),
    _iso("21Ne", "Ne", 21, "3/2",  -3.361192,  0.0027,    0.1016),
    _iso("23Na", "Na", 23, "3/2",  11.262552,  1.0,       0.104),
    _iso("25Mg", "Mg", 25, "5/2",  -2.606438,  0.1,       0.1994),
    _iso("27Al", "Al", 27, "5/2",  11.094354,  1.0,       0.1466),
    _iso("29Si", "Si", 29, "1/2",  -8.458947,  0.04685),
    _iso("31P",  "P",  31, "1/2",  17.235679,  1.0),
    _iso("33S",  "S",  33, "3/2",   3.268247,  0.0076,   -0.0678),
    _iso("35Cl", "Cl", 35, "3/2",   4.171703,  0.7578,   -0.08165),
    _iso("37Cl", "Cl", 37, "3/2",   3.472502,  0.2422,   -0.06435),
    _iso("39K",  "K",  39, "3/2",   1.986824,  0.932581,  0.0585),
    _iso("41K",  "K",  41, "3/2",   1.090539,  0.067302,  0.0711),
    _iso("43Ca", "Ca", 43, "7/2",  -2.865477,  0.00135,  -0.0408),
    _iso("45Sc", "Sc", 45, "7/2",  10.342813,  1.0,      -0.22),
    _iso("47Ti", "Ti", 47, "5/2",  -2.400320,  0.0744,    0.302),
    _iso("49Ti", "Ti", 49, "7/2",  -2.400960,  0.0541,    0.247),
    _iso("51V",  "V",  51, "7/2",  11.199132,  0.9975,   -0.052),
    _iso("53Cr", "Cr", 53, "3/2",  -2.406690,  0.09501,  -0.15),
    _iso("55Mn", "Mn", 55, "5/2",  10.554624,  1.0,       0.33),
    _iso("57Fe", "Fe", 57, "1/2",   1.378564,  0.0212),
    _iso("59Co", "Co", 59, "7/2",  10.102390,  1.0,       0.42),
    _iso("61Ni", "Ni", 61, "3/2",  -3.804745,  0.011399,  0.162),
    _iso("63Cu", "Cu", 63, "3/2",  11.289620,  0.6917,   -0.220),
    _iso("65Cu", "Cu", 65, "3/2",  12.093576,  0.3083,   -0.204),
    _iso("67Zn", "Zn", 67, "5/2",   2.663989,  0.0410,    0.150),
    _iso("69Ga", "Ga", 69, "3/2",  10.219171,  0.60108,   0.171),
    _iso("71Ga", "Ga", 71, "3/2",  12.984728,  0.39892,   0.107),
    _iso("73Ge", "Ge", 73, "9/2",  -1.485237,  0.0773,   -0.19),
    _iso("75As", "As", 75, "3/2",   7.290377,  1.0,       0.314),
    _iso("77Se", "Se", 77, "1/2",   8.120169,  0.0763),
    _iso("79Br", "Br", 79, "3/2",  10.667353,  0.5069,    0.313),
    _iso("81Br", "Br", 81, "3/2",  11.498694,  0.4931,    0.262),
    _iso("87Rb", "Rb", 87, "3/2",  13.931544,  0.2783,    0.1335),
    _iso("85Rb", "Rb", 85, "5/2",   4.110831,  0.7217,    0.276),
    _iso("87Sr", "Sr", 87, "9/2",  -1.845232,  0.0700,    0.335),
    _iso("89Y",  "Y",  89, "1/2",  -2.086381,  1.0),
    _iso("91Zr", "Zr", 91, "5/2",  -3.958129,  0.1122,   -0.176),
    _iso("93Nb", "Nb", 93, "9/2",  10.421336,  1.0,      -0.32),
    _iso("95Mo", "Mo", 95, "5/2",  -2.774743,  0.1590,   -0.022),
    _iso("99Ru", "Ru", 99, "5/2",  -1.960757,  0.1276,    0.079),
    _iso("103Rh","Rh",103, "1/2",  -1.356709,  1.0),
    _iso("105Pd","Pd",105, "5/2",  -1.948388,  0.2233,    0.660),
    _iso("107Ag","Ag",107, "1/2",  -1.723459,  0.51839),
    _iso("109Ag","Ag",109, "1/2",  -1.981357,  0.48161),
    _iso("111Cd","Cd",111, "1/2",  -9.033016,  0.128),
    _iso("113Cd","Cd",113, "1/2",  -9.449294,  0.1222),
    _iso("115In","In",115, "9/2",   9.329845,  0.9571,    0.81),
    _iso("117Sn","Sn",117, "1/2", -15.171317,  0.0768),
    _iso("119Sn","Sn",119, "1/2", -15.877411,  0.0859),
    _iso("121Sb","Sb",121, "5/2",  10.189036,  0.5721,   -0.543),
    _iso("123Sb","Sb",123, "7/2",   5.517708,  0.4279,   -0.692),
    _iso("125Te","Te",125, "1/2", -13.433096,  0.0707),
    _iso("127I", "I", 127, "5/2",   8.518683,  1.0,      -0.696),
    _iso("129Xe","Xe",129, "1/2", -11.840876,  0.264006),
    _iso("131Xe","Xe",131, "3/2",   3.510054,  0.212324, -0.114),
    _iso("133Cs","Cs",133, "7/2",   5.584523,  1.0,      -0.00343),
    _iso("137Ba","Ba",137, "3/2",   4.731605,  0.11232,   0.245),
    _iso("139La","La",139, "7/2",   6.014342,  0.99910,   0.200),
    _iso("171Yb","Yb",171, "1/2",   7.450763,  0.1431),
    _iso("183W", "W", 183, "1/2",   1.773943,  0.1431),
    _iso("185Re","Re",185, "5/2",   9.590407,  0.3740,    2.18),
    _iso("187Re","Re",187, "5/2",   9.687058,  0.6260,    2.07),
    _iso("189Os","Os",189, "3/2",   3.306312,  0.1615,    0.856),
    _iso("195Pt","Pt",195, "1/2",   9.152789,  0.338),
    _iso("197Au","Au",197, "3/2",   0.736165,  1.0,       0.547),
    _iso("199Hg","Hg",199, "1/2",   7.625976,  0.1687),
    _iso("203Tl","Tl",203, "1/2",  24.321618,  0.29524),
    _iso("205Tl","Tl",205, "1/2",  24.560324,  0.70476),
    _iso("207Pb","Pb",207, "1/2",   8.907464,  0.221),
    _iso("209Bi","Bi",209, "9/2",   6.841898,  1.0,      -0.516),
]
# fmt: on

ISOTOPES: dict[str, Isotope] = {i.name: i for i in _TABLE}

#: The isotope assumed when the user names a bare element ("C" -> "13C").
#: For NMR this is the *observed* isotope, which is often not the most
#: abundant one (13C at 1.07%, 15N at 0.37%).
DEFAULT_ISOTOPE: dict[str, str] = {
    "H": "1H", "He": "3He", "Li": "7Li", "Be": "9Be", "B": "11B",
    "C": "13C", "N": "15N", "O": "17O", "F": "19F", "Ne": "21Ne",
    "Na": "23Na", "Mg": "25Mg", "Al": "27Al", "Si": "29Si", "P": "31P",
    "S": "33S", "Cl": "35Cl", "K": "39K", "Ca": "43Ca", "Sc": "45Sc",
    "Ti": "47Ti", "V": "51V", "Cr": "53Cr", "Mn": "55Mn", "Fe": "57Fe",
    "Co": "59Co", "Ni": "61Ni", "Cu": "63Cu", "Zn": "67Zn", "Ga": "71Ga",
    "Ge": "73Ge", "As": "75As", "Se": "77Se", "Br": "79Br", "Rb": "87Rb",
    "Sr": "87Sr", "Y": "89Y", "Zr": "91Zr", "Nb": "93Nb", "Mo": "95Mo",
    "Ru": "99Ru", "Rh": "103Rh", "Pd": "105Pd", "Ag": "109Ag", "Cd": "113Cd",
    "In": "115In", "Sn": "119Sn", "Sb": "121Sb", "Te": "125Te", "I": "127I",
    "Xe": "129Xe", "Cs": "133Cs", "Ba": "137Ba", "La": "139La", "Yb": "171Yb",
    "W": "183W", "Re": "187Re", "Os": "189Os", "Pt": "195Pt", "Au": "197Au",
    "Hg": "199Hg", "Tl": "205Tl", "Pb": "207Pb", "Bi": "209Bi",
}

#: IUPAC primary/secondary chemical-shift reference for each nucleus, as a
#: SMILES string.  Shifts are reported as delta = sigma_ref - sigma, where
#: sigma_ref is computed at the *same* level of theory.
REFERENCE_COMPOUND: dict[str, tuple[str, str]] = {
    # isotope: (name, SMILES)
    "1H": ("tetramethylsilane", "C[Si](C)(C)C"),
    "13C": ("tetramethylsilane", "C[Si](C)(C)C"),
    "29Si": ("tetramethylsilane", "C[Si](C)(C)C"),
    "15N": ("nitromethane", "C[N+](=O)[O-]"),
    "14N": ("nitromethane", "C[N+](=O)[O-]"),
    "19F": ("trichlorofluoromethane", "FC(Cl)(Cl)Cl"),
    "31P": ("phosphoric acid", "OP(=O)(O)O"),
    "11B": ("boron trifluoride etherate", "FB(F)F"),
    "17O": ("water", "O"),
    "77Se": ("dimethyl selenide", "C[Se]C"),
    "125Te": ("dimethyl telluride", "C[Te]C"),
    "119Sn": ("tetramethylstannane", "C[Sn](C)(C)C"),
    "207Pb": ("tetramethyllead", "C[Pb](C)(C)C"),
    "7Li": ("lithium chloride (aq)", "[Li+].[Cl-]"),
    "195Pt": ("hexachloroplatinate", "[Pt-2](Cl)(Cl)(Cl)(Cl)(Cl)Cl"),
}


def get_isotope(spec: str | Isotope) -> Isotope:
    """Resolve ``"13C"``, ``"C13"``, ``"C"`` or an :class:`Isotope` to an isotope.

    A bare element symbol maps through :data:`DEFAULT_ISOTOPE` to the
    isotope normally observed for that element.
    """
    if isinstance(spec, Isotope):
        return spec
    s = spec.strip()
    if s in ISOTOPES:
        return ISOTOPES[s]
    # "C13" / "c13" style
    alt = "".join(sorted(s, key=lambda c: not c.isdigit()))
    if alt in ISOTOPES:
        return ISOTOPES[alt]
    el = s.capitalize()
    if el in DEFAULT_ISOTOPE:
        return ISOTOPES[DEFAULT_ISOTOPE[el]]
    raise KeyError(
        f"unknown nucleus {spec!r}; expected e.g. '1H', '13C', or an element symbol"
    )


def default_isotope_for(element: str) -> Isotope:
    """The isotope normally observed for ``element``."""
    try:
        return ISOTOPES[DEFAULT_ISOTOPE[element.capitalize()]]
    except KeyError as exc:
        raise KeyError(f"no NMR-active default isotope known for element {element!r}") from exc


def larmor_frequency(isotope: str | Isotope, field_tesla: float) -> float:
    """Signed Larmor frequency in MHz."""
    return get_isotope(isotope).frequency_mhz(field_tesla)


def field_from_proton_frequency(proton_mhz: float) -> float:
    """Convert a spectrometer's quoted 1H frequency (e.g. 600) to tesla."""
    return proton_mhz / PROTON_MHZ_PER_TESLA
