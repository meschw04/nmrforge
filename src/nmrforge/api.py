"""The turnkey entry point.

    >>> import nmrforge as nf
    >>> result = nf.predict("CCO", "hsqc")
    >>> result.plot()

One function takes a structure in any format, a named experiment, and a
fidelity level, and returns something you can plot, tabulate or export.
Everything below it -- conformers, quantum chemistry, referencing, spin
system construction, isotopomers, fragmentation, spin dynamics, lineshapes
-- is arranged by the defaults here and can be overridden piece by piece.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .core.conformers import average_parameters, fast_exchange_groups
from .core.molecule import Molecule, load
from .core.nuclei import DEFAULT_ISOTOPE, get_isotope
from .core.spin_system import SpinSystem
from .engines.base import EngineError, NMRParameters
from .engines.empirical import EmpiricalEngine
from .experiments.library import available
from .experiments.library import get as get_experiment
from .processing.spectrum import Spectrum, render
from .sim.peaks import PeakList
from .sim.sequence import Sequence
from .sim.simulator import SimulationConfig, Simulator

__all__ = ["predict", "Result", "parameters", "LEVELS"]

#: The fidelity ladder.  Each rung trades runtime for accuracy; the
#: interface above them does not change.
LEVELS: dict[str, dict] = {
    "fast": {
        "engine": "empirical",
        "description": "substituent increments, no quantum chemistry",
        "cost": "milliseconds",
        # Measured against nmrshiftdb2, not estimated: 21k assigned carbons
        # and 800 protons in CDCl3.  The median is much better than the
        # mean -- 5.0 ppm for 13C against a mean of 7.9 -- because a long
        # tail of unusual environments drags the average.  Both are
        # reported; the mean is the honest headline.
        "error_1h_ppm": 0.70, "error_13c_ppm": 7.9, "error_j_hz": 1.5,
        "median_1h_ppm": 0.37, "median_13c_ppm": 5.0,
        "measured_on": "nmrshiftdb2, CDCl3, 1500 molecules",
    },
    "graph": {
        "engine": "graphnet",
        "description": "trained graph network for shifts, increments for "
                       "couplings; no quantum chemistry",
        "cost": "milliseconds",
        # Measured on DELTA50 with the benchmark held out of training, on
        # the same molecules and resonances as the DFT rungs. Carbon beats
        # PBE0/pcSseg-2 with fitted factors (2.226 ppm); proton does not
        # (0.081). Couplings are the empirical engine's, unchanged.
        "error_1h_ppm": 0.13, "error_13c_ppm": 1.34, "error_j_hz": 1.5,
        "rmsd_1h_ppm": 0.21, "rmsd_13c_ppm": 1.72,
        "measured_on": "DELTA50, 40 molecules, held out of training",
        "notes": "weights are CC BY-SA 4.0 from nmrshiftdb2, not MIT; "
                 "weakest on small strained rings -- see the model card",
    },
    "xtb": {
        "engine": "empirical", "geometry": "gfn2",
        "description": "GFN2-xTB geometry, increment parameters "
                       "(xtb computes no NMR parameters of its own)",
        "cost": "seconds",
        # the geometry helps the couplings, which use real dihedrals; it
        # does nothing for the shifts, which are graph-based
        "error_1h_ppm": 0.70, "error_13c_ppm": 7.9, "error_j_hz": 1.2,
    },
    "dft-fast": {
        "engine": "orca", "functional": "B3LYP", "basis": "6-31G*",
        "j_basis": "pcJ-0", "grid": "defgrid2", "geometry": "gfn2",
        "description": "quick DFT: usable shifts, rough couplings",
        "cost": "minutes",
        "error_1h_ppm": 0.25, "error_13c_ppm": 3.5, "error_j_hz": 1.0,
    },
    "dft-delta50": {
        "engine": "orca", "functional": "B3LYP", "basis": "6-311+G(2d,p)",
        "j_basis": "pcJ-1", "grid": "defgrid2", "geometry": "b3lyp/6-31G*",
        "description": "B3LYP/6-311+G(2d,p): the level DELTA50 fitted its "
                       "scaling factors for, so shifts come from a real "
                       "regression against experiment rather than a guess",
        "cost": "minutes to tens of minutes",
        "error_1h_ppm": 0.12, "error_13c_ppm": 1.95, "error_j_hz": 1.0,
        "measured_on": "DELTA50 fit: 335 protons, 219 carbons",
    },
    "dft": {
        "engine": "orca", "functional": "PBE0", "basis": "pcSseg-2",
        "j_basis": "pcJ-1", "grid": "defgrid2", "geometry": "b3lyp/6-31G*",
        "description": "production DFT: GIAO shieldings and all four Ramsey terms",
        "cost": "tens of minutes to hours",
        "error_1h_ppm": 0.12, "error_13c_ppm": 2.0, "error_j_hz": 0.6,
    },
    "delta": {
        # These must reproduce the protocol the correction was trained on,
        # exactly: PBE0/pcSseg-2/CPCM(chloroform) on a GFN2 geometry. A
        # correction is only meaningful against the errors it learned, so
        # the engine compares level strings and refuses a mismatch.
        "engine": "delta", "functional": "PBE0", "basis": "pcSseg-2",
        "grid": "defgrid2", "geometry": "gfn2", "solvent": "chloroform",
        "description": "DFT shieldings with a learned correction; the most "
                       "accurate shifts here, at full DFT cost",
        "cost": "tens of minutes to hours",
        # DELTA50, held out of training, same molecules and resonances as
        # the other rungs were scored on
        "error_1h_ppm": 0.064, "error_13c_ppm": 1.158, "error_j_hz": 1.5,
        "rmsd_1h_ppm": 0.083, "rmsd_13c_ppm": 1.977,
        "measured_on": "DELTA50, 40 molecules, held out of training",
        "notes": "shifts only -- couplings come from the increments, as the "
                 "correction predicts none; weights are CC BY-SA 4.0",
    },
    "pyscf": {
        "engine": "pyscf", "functional": "PBE0", "basis": "pcSseg-1", "geometry": "gfn2",
        "description": "open-source DFT: GIAO shieldings from pySCF in the gas phase, "
                       "couplings from the increments unless couplings=True",
        "cost": "minutes",
        "notes": "no ORCA needed; pip install nmrforge[pyscf]",
    },
    "dft-high": {
        "engine": "orca", "functional": "revDSD-PBEP86-D4", "basis": "pcSseg-3",
        "j_basis": "pcJ-2", "grid": "defgrid3", "geometry": "pbe0/def2-SVP",
        "description": "double-hybrid shieldings; expensive",
        "cost": "hours to days",
        "error_1h_ppm": 0.08, "error_13c_ppm": 1.2, "error_j_hz": 0.5,
    },
}


@dataclass
class Result:
    """Everything produced by one prediction."""

    molecule: Molecule
    experiment: Sequence
    peaks: PeakList
    spin_systems: list[SpinSystem] = field(default_factory=list)
    parameters: NMRParameters | None = None
    config: SimulationConfig | None = None
    timings: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def ndim(self) -> int:
        return self.peaks.ndim

    def spectrum(self, **kwargs) -> Spectrum:
        """Render the peak list onto a grid (1D and 2D only)."""
        return render(self.peaks, **kwargs)

    def plot(self, **kwargs):
        """Plot the result; nD above 2 is shown as a peak map."""
        from .processing.plot import plot_result

        return plot_result(self, **kwargs)

    def table(self, top: int = 30) -> str:
        return self.peaks.table(top=top)

    def export(self, path, **kwargs):
        """Write the result for other NMR software, format chosen by extension.

        ``.jdx`` writes JCAMP-DX (1D or 2D spectrum); ``.nmredata.sdf``
        writes NMReDATA (structure plus assigned signals). Both load in
        NMRium. See :mod:`nmrforge.io.export`.
        """
        from .io.export import export

        return export(self, path, **kwargs)

    def peak_table(self, tol_hz: float = 1.0, top: int = 40) -> str:
        return self.peaks.merge(tol_hz).prune(1e-3).table(top=top)

    def summary(self) -> str:
        lines = [
            f"{self.experiment.name}  on  {self.molecule.formula} "
            f"({self.molecule.smiles or self.molecule.name})",
            f"  level        : {self.parameters.level if self.parameters else '?'}",
            f"  field        : {self.config.field_mhz if self.config else '?'} MHz",
            f"  dimensions   : {self.ndim}  ({'/'.join(self.peaks.nuclei)})",
            f"  transitions  : {len(self.peaks)}",
            f"  spin systems : {len(self.spin_systems)} "
            f"(sizes {[s.n_spins for s in self.spin_systems]})",
        ]
        if self.timings:
            lines.append(
                "  timings      : "
                + ", ".join(f"{k} {v:.2f}s" for k, v in self.timings.items())
            )
        for w in self.warnings:
            lines.append(f"  ! {w}")
        return "\n".join(lines)

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"Result({self.experiment.name}, {self.molecule.formula}, "
            f"{self.ndim}D, {len(self.peaks)} transitions)"
        )


def parameters(
    structure,
    level: str = "fast",
    *,
    engine=None,
    conformers: int = 1,
    solvent: str | None = None,
    nprocs: int = 8,
    symmetrize: bool = True,
    **engine_kwargs,
) -> NMRParameters:
    """Compute NMR parameters without simulating a spectrum.

    ``conformers`` greater than one generates an ensemble, computes every
    member and Boltzmann averages the result.  ``symmetrize`` averages over
    topologically equivalent atoms, which is almost always what you want:
    the three protons of a methyl are one resonance no matter which
    rotamer a single geometry happens to have frozen them in.
    """
    mol = load(structure)
    eng, meta = _make_engine(level, engine, solvent=solvent, nprocs=nprocs, **engine_kwargs)

    geometry_protocol = meta.get("geometry") if isinstance(meta, dict) else None
    if geometry_protocol and geometry_protocol not in ("none",):
        from .engines.geometry import optimize as optimize_geometry

        opt = optimize_geometry(mol, geometry_protocol, solvent=solvent,
                                nprocs=nprocs)
        mol = opt.molecule
        if opt.note:
            import warnings

            warnings.warn(f"geometry: {opt.note}", RuntimeWarning, stacklevel=2)

    if conformers > 1:
        from .core.conformers import generate_conformers

        ens = generate_conformers(mol, n=conformers)
        results = []
        for conf in ens:
            r = eng.compute(conf.molecule, **engine_kwargs)
            if not r.shifts and r.shieldings:
                r = _reference(r, eng, meta)
            results.append(r)
        params = average_parameters(results, ens.weights)
        params.molecule = mol
    else:
        params = eng.compute(mol, **engine_kwargs)
        if not params.shifts and params.shieldings:
            params = _reference(params, eng, meta)

    if symmetrize:
        params = _symmetrize(params)
    return params


def predict(
    structure,
    experiment: str | Sequence = "1h",
    level: str = "fast",
    *,
    field: float = 400.0,
    nuclei: list[str] | None = None,
    isotopomers: str = "natural",
    max_spins: int = 9,
    linewidth: float | dict[str, float] | None = None,
    carriers: dict[str, float] | None = None,
    engine=None,
    solvent: str | None = None,
    nprocs: int = 8,
    tau_c: float | None = None,
    threshold: float = 1e-5,
    autophase: bool = True,
    conformers: int = 1,
    symmetrize: bool = True,
    params: NMRParameters | None = None,
    verbose: bool = False,
    **sequence_params,
) -> Result:
    """Predict an NMR spectrum for a molecule.

    Parameters
    ----------
    structure:
        SMILES, InChI, a path to an XYZ/SDF/MOL/PDB file, the contents of
        one, an RDKit molecule, or a :class:`~nmrforge.core.molecule.Molecule`.
    experiment:
        A registered experiment name (``"1h"``, ``"cosy"``, ``"hsqc"``,
        ``"hmbc"``, ``"noesy"``, ``"hnco"``, ...), a vendor pulse program
        name, or a :class:`~nmrforge.sim.sequence.Sequence` you built
        yourself.  ``nmrforge.experiments()`` lists them.
    level:
        A rung of :data:`LEVELS`: ``"fast"``, ``"xtb"``, ``"dft-fast"``,
        ``"dft"``, ``"dft-high"``.
    field:
        Spectrometer 1H frequency in MHz.
    nuclei:
        Which isotopes to include.  Defaults to what the experiment needs.
    isotopomers:
        ``"natural"`` simulates each singly-labelled isotopomer separately
        and sums them with natural-abundance weights.  This is what makes a
        natural-abundance HSQC correct and a 13C-13C INADEQUATE correctly
        weak.  ``"labeled"`` puts every heteronucleus in at once, which is
        right for an isotopically enriched sample and wrong otherwise.
    max_spins:
        Fragments larger than this are split at their weakest couplings.
        Cost grows as ``4^n``, so raising this past about 11 gets slow.
    tau_c:
        Rotational correlation time in seconds, needed for NOESY/ROESY.
        Estimated from molecular size when not given.
    conformers:
        Number of conformers to generate and Boltzmann average over.  For
        anything with a rotatable bond this is usually the largest single
        improvement available, and a bigger one than moving up a rung of
        ``level``.
    symmetrize:
        Average parameters over topologically equivalent atoms, so that
        exchange-averaged groups behave as one resonance.

    Returns
    -------
    Result
        With ``.peaks`` (the exact nD transition list), ``.spectrum()`` and
        ``.plot()``.
    """
    t0 = time.perf_counter()
    timings: dict[str, float] = {}
    warnings_: list[str] = []

    mol = load(structure)
    seq = experiment if isinstance(experiment, Sequence) else get_experiment(
        experiment, **{k: v for k, v in sequence_params.items() if k in _FACTORY_ARGS}
    )
    seq = seq.with_params(**sequence_params)
    timings["load"] = time.perf_counter() - t0

    # -- parameters ------------------------------------------------------
    t = time.perf_counter()
    if params is None:
        params = parameters(
            mol, level, engine=engine, conformers=conformers,
            solvent=solvent, nprocs=nprocs, symmetrize=symmetrize,
        )
    timings["parameters"] = time.perf_counter() - t

    # -- spin systems ----------------------------------------------------
    wanted = nuclei or _nuclei_for(seq, mol)
    systems, weights = _build_systems(params, wanted, isotopomers, max_spins, warnings_)

    # -- simulate --------------------------------------------------------
    t = time.perf_counter()
    cfg = SimulationConfig(
        field_mhz=field,
        carriers_ppm=carriers or {},
        linewidth_hz=linewidth if linewidth is not None else _default_linewidths(wanted),
        amplitude_threshold=threshold,
        tau_c=tau_c if tau_c is not None else _estimate_tau_c(mol),
    )
    lists = []
    for sysm, w in zip(systems, weights, strict=True):
        if sysm.n_spins == 0:
            continue
        try:
            pl = Simulator(sysm, cfg).run(seq)
        except ValueError as exc:
            # a fragment may simply not contain the nuclei this experiment
            # detects; that is normal, not an error
            if "contains no" in str(exc):
                continue
            raise
        if len(pl):
            lists.append(pl.scaled(w))
    timings["simulate"] = time.perf_counter() - t

    if not lists:
        hetero = [n for n in wanted if n != "1H"]
        hint = ""
        # a channel can exist in the molecule but have no shifts, when the
        # engine does not predict that nucleus; say so rather than claim
        # the molecule provides it
        element = {n: get_isotope(n).element for n in seq.channels}
        unpredicted = [n for n in seq.channels if n in wanted and not any(
            params.molecule.symbols[i] == element[n] for i in params.shifts)]
        if unpredicted:
            hint = (f"\n  The engine produced no shifts for {', '.join(unpredicted)}; "
                    "use a level that predicts that nucleus, or pass params= with them.")
        elif isotopomers == "natural" and len(hetero) > 1:
            # two rare nuclei in the same molecule is a part-in-25-000 event,
            # which is exactly why triple-resonance experiments are run on
            # labelled samples rather than at natural abundance
            joint = 1.0
            for n in hetero:
                joint *= get_isotope(n).abundance
            hint = (
                f"\n  This experiment needs {' and '.join(hetero)} in the *same* "
                f"molecule, which at natural abundance happens in {joint:.1e} of "
                "them. That is why triple-resonance experiments are run on "
                'isotopically enriched samples: pass isotopomers="labeled".'
            )
        raise ValueError(
            f"experiment {seq.name!r} produced no signal for {mol.formula}. "
            f"It detects {seq.acquire.channel} and needs channels "
            f"{seq.channels}; the molecule provides {wanted}." + hint
        )
    peaks = PeakList.concatenate(lists)
    if autophase:
        phi = _sequence_phase(seq, cfg)
        if phi is None:
            peaks = peaks.autophase(reference="sum")
        else:
            peaks = peaks.scaled(np.exp(-1j * phi))
            peaks.metadata["phase0_deg"] = float(np.degrees(phi))
    peaks.metadata.update({
        "molecule": mol.smiles or mol.name,
        "formula": mol.formula,
        "level": params.level,
        "experiment": seq.name,
        "isotopomers": isotopomers,
    })

    if verbose:
        print(f"[nmrforge] {seq.name}: {len(peaks)} transitions from "
              f"{len(systems)} spin system(s) in {sum(timings.values()):.2f} s")

    return Result(
        molecule=mol, experiment=seq, peaks=peaks, spin_systems=systems,
        parameters=params, config=cfg, timings=timings, warnings=warnings_,
    )


# ---------------------------------------------------------------------------
# internals
# ---------------------------------------------------------------------------

#: Elements whose observed isotope is spin-1/2 and effectively always
#: present, so they belong in every spin system rather than in an
#: isotopomer of their own.
_ALWAYS_PRESENT_ELEMENTS = {
    e for e, iso in DEFAULT_ISOTOPE.items()
    if get_isotope(iso).is_spin_half and get_isotope(iso).abundance > 0.95
}

_FACTORY_ARGS = {
    "nucleus", "source", "target", "flip", "decouple", "refocused",
    "angle", "mixing", "target_ppm", "spin_lock_hz", "multiplicity_edited",
    "nuc_a", "nuc_b", "decouple_direct",
}


#: Cache of zero-order phases, keyed by sequence name, parameters and field.
_PHASE_CACHE: dict[tuple, float | None] = {}


def _sequence_phase(seq: Sequence, cfg: SimulationConfig) -> float | None:
    """The zero-order receiver phase this sequence needs, from a reference sample.

    Different sequences leave the detected magnetisation along different
    axes, so the raw amplitudes carry a constant phase offset that has
    nothing to do with the chemistry.  It could be removed by phasing on
    the strongest peak, but that is the wrong rule for an experiment whose
    whole point is that some peaks are negative: in a multiplicity-edited
    HSQC of a molecule with more CH2 than CH, phasing on the strongest peak
    inverts the entire convention.

    So the phase is taken the way a spectroscopist takes it -- once, from a
    standard sample, per experiment.  The reference here is a small spin
    system with one of everything the sequence needs, and the convention it
    fixes is the usual one: CH and CH3 positive, CH2 negative.
    """
    key = (seq.name, tuple(sorted((k, v) for k, v in seq.parameters.items()
                                  if isinstance(v, (int, float)))),
           cfg.field_mhz, tuple(sorted(cfg.carriers_ppm.items())))
    if key in _PHASE_CACHE:
        return _PHASE_CACHE[key]
    try:
        ref = _reference_system(seq)
        ref_cfg = SimulationConfig(
            field_mhz=cfg.field_mhz, carriers_ppm=dict(cfg.carriers_ppm),
            tau_c=cfg.tau_c, amplitude_threshold=1e-10,
        )
        pl = Simulator(ref, ref_cfg).run(seq)
        if len(pl) == 0:
            phi = None
        else:
            total = pl.amplitudes.sum()
            if abs(total) < 1e-9 * pl.intensities.max():
                total = pl.amplitudes[int(np.argmax(pl.intensities))]
            phi = float(np.angle(total))
    except Exception:
        phi = None
    _PHASE_CACHE[key] = phi
    return phi


def _reference_system(seq: Sequence) -> SpinSystem:
    """A minimal spin system carrying one of everything a sequence needs.

    One CH pair per heteronuclear channel plus a coupled proton pair, with
    textbook couplings and a realistic geometry so that NOE mixing has
    distances to work with.
    """
    from .core.spin_system import Spin

    p = seq.parameters
    nuclei: list[str] = []
    for c in list(seq.channels) + [d.nucleus for d in seq.dimensions]:
        n = get_isotope(c.removeprefix("DQ-")).name
        if n not in nuclei:
            nuclei.append(n)
    if "1H" not in nuclei:
        nuclei.insert(0, "1H")

    spins, coords, labels = [], [], []
    for n in nuclei:
        iso = get_isotope(n)
        base = {"1H": 4.0, "13C": 60.0, "15N": 120.0, "19F": -120.0}.get(n, 0.0)
        step = {"1H": 2.0, "13C": 40.0, "15N": 20.0}.get(n, 10.0)
        for k in range(2):
            spins.append(Spin(iso, base + k * step, f"{n}{k}"))
            labels.append(n)
            coords.append([1.6 * len(coords), 0.0, 0.0])

    m = len(spins)
    j = np.zeros((m, m))
    j_ch = float(p.get("J_CH", 145.0))
    j_hh = float(p.get("J_HH", 7.0))
    j_cc = float(p.get("J_CC", 55.0))
    j_lr = float(p.get("J_LR", 8.0))
    for a in range(m):
        for b in range(a + 1, m):
            na, nb = labels[a], labels[b]
            if na == nb == "1H":
                j[a, b] = j_hh
            elif na == nb:
                j[a, b] = j_cc
            elif "1H" in (na, nb):
                # one-bond for the matching index, long-range otherwise, so
                # both HSQC-type and HMBC-type transfers have something to use
                j[a, b] = j_ch if (a % 2) == (b % 2) else j_lr
            else:
                j[a, b] = j_lr
            j[b, a] = j[a, b]
    return SpinSystem(spins, j, coordinates=np.array(coords), name="phase-reference")


def _symmetrize(params: NMRParameters) -> NMRParameters:
    """Average parameters over groups that exchange fast on the NMR timescale.

    A single geometry freezes a methyl into one rotamer, giving its three
    protons three different shifts and three different vicinal couplings
    -- one anti near 11 Hz and two gauche near 4 Hz for a typical C-C bond.
    The experiment sees the rotational average of all three, near 7 Hz, and
    one proton resonance.  Averaging over the topologically equivalent set
    recovers that without needing to sample the rotamers explicitly.
    """
    groups = fast_exchange_groups(params.molecule)
    if not groups:
        return params
    return average_parameters([params], [1.0], equivalence=groups)


def _make_engine(level: str, engine, **kw):
    if engine is not None:
        return engine, {}
    if level not in LEVELS:
        raise KeyError(
            f"unknown level {level!r}; choose from {', '.join(LEVELS)} "
            "or pass engine=..."
        )
    meta = LEVELS[level]
    if meta["engine"] == "empirical":
        return EmpiricalEngine(), meta
    if meta["engine"] == "delta":
        from .engines.delta import DeltaEngine
        from .engines.orca import OrcaEngine, OrcaSettings

        base = OrcaEngine(OrcaSettings(
            functional=meta["functional"], basis=meta["basis"],
            grid=meta.get("grid", "defgrid2"),
            solvent=kw.get("solvent") or meta.get("solvent") or "chloroform",
            geometry_protocol=meta.get("geometry", "gfn2"),
            # shieldings only: asking for couplings would move the basis to
            # its J-suited analogue and the correction would no longer match
            # the protocol it was trained on
            couplings=False, nprocs=kw.get("nprocs", 8)))
        eng = DeltaEngine(base, device=kw.get("device", "cpu"))
        if not eng.available():
            raise EngineError(
                "level 'delta' needs ORCA, PyTorch and the shipped "
                "correction; use level='dft' for uncorrected DFT")
        return eng, meta
    if meta["engine"] == "pyscf":
        from .engines.pyscf_engine import PySCFEngine, PySCFSettings

        eng = PySCFEngine(PySCFSettings(
            functional=meta["functional"], basis=meta["basis"],
            geometry_protocol=meta.get("geometry", "gfn2"),
            couplings=bool(kw.get("couplings", False)), threads=kw.get("nprocs", 4)))
        if not eng.available():
            from .engines.base import MissingSoftwareError

            raise MissingSoftwareError(
                "level 'pyscf' needs pySCF with its properties module; "
                "pip install nmrforge[pyscf]")
        return eng, meta
    if meta["engine"] == "graphnet":
        from .engines.graphnet import GraphNetEngine

        eng = GraphNetEngine(device=kw.get("device", "cpu"))
        if not eng.available():
            raise EngineError(
                "level 'graph' needs PyTorch and the shipped weights; "
                "install nmrforge[ml], or use level='fast' for the "
                "increment-only predictor")
        return eng, meta
    from .engines.orca import OrcaEngine, OrcaSettings

    settings = OrcaSettings(
        functional=meta["functional"], basis=meta["basis"],
        j_basis=meta.get("j_basis", "pcJ-1"), grid=meta.get("grid", "defgrid2"),
        solvent=kw.get("solvent") or "chloroform", nprocs=kw.get("nprocs", 8),
    )
    eng = OrcaEngine(settings)
    if not eng.available():
        from .engines.base import MissingSoftwareError

        raise MissingSoftwareError(
            f"level {level!r} needs ORCA, which was not found. Set $NMRFORGE_ORCA "
            "to the executable, or use level='fast'."
        )
    return eng, meta


def _reference(params, engine, meta):
    from .engines.referencing import SCALING_LIBRARY, apply_scaling, reference_shifts

    isos = {get_isotope(params.molecule.symbols[a]).name for a in params.shieldings}
    if any((i, params.level) in SCALING_LIBRARY for i in isos):
        return apply_scaling(params)
    from .engines.referencing import compute_reference

    refs = compute_reference(engine, sorted(isos))
    return reference_shifts(params, refs)


def _nuclei_for(seq: Sequence, mol: Molecule) -> list[str]:
    """Which isotopes to put in the spin system for this experiment.

    The channels the sequence uses, plus any nucleus that is simply always
    there.  19F and 31P are spin-1/2 and effectively 100 % abundant, so
    they split a proton spectrum whether or not the experiment mentions
    them -- leaving them out would predict a clean singlet where the
    instrument shows a doublet.
    """
    present = {DEFAULT_ISOTOPE[e] for e in mol.nmr_active_elements()}
    wanted = []
    for c in seq.channels:
        iso = get_isotope(c).name
        if iso in present and iso not in wanted:
            wanted.append(iso)
    for d in seq.dimensions:
        iso = get_isotope(d.nucleus.removeprefix("DQ-")).name
        if iso in present and iso not in wanted:
            wanted.append(iso)
    for iso_name in sorted(present):
        iso = get_isotope(iso_name)
        if iso.is_spin_half and iso.abundance > 0.95 and iso_name not in wanted:
            wanted.append(iso_name)
    return wanted or ["1H"]


def _default_linewidths(nuclei) -> dict[str, float]:
    base = {"1H": 1.0, "13C": 3.0, "15N": 5.0, "19F": 2.0, "31P": 3.0, "29Si": 3.0}
    return {n: base.get(n, 2.0) for n in nuclei}


def _estimate_tau_c(mol: Molecule) -> float:
    """Rough rotational correlation time from molecular weight.

    Uses the Stokes-Einstein-Debye estimate for a sphere in water at 300 K,
    about 0.5 ns per 10 kDa, floored at 20 ps.  It only has to be good
    enough to get the *sign* and rough size of the NOE right, which it is;
    supply ``tau_c`` explicitly when the answer matters.
    """
    from rdkit.Chem import Descriptors

    mw = Descriptors.MolWt(mol.rdkit_mol) if mol.rdkit_mol else 100.0
    return float(max(20e-12, 0.5e-9 * mw / 10_000.0 + 1.5e-12 * mw**0.9))


def _build_systems(params, wanted, isotopomers, max_spins, warnings_):
    """Construct the spin systems to simulate, with their statistical weights."""
    # only *rare* nuclei generate isotopomers; 19F and 31P are always present
    hetero = [n for n in wanted
              if n != "1H" and get_isotope(n).abundance < 0.95]
    if isotopomers == "labeled" or not hetero:
        sysm = params.to_spin_system(wanted)
        frags = sysm.fragment(max_spins=max_spins)
        _warn_truncation(frags, warnings_)
        return frags, [1.0] * len(frags)

    # Natural abundance: a molecule almost never contains two rare spins at
    # once, so the sample is a mixture of singly-labelled isotopomers.
    # Simulating them separately is both correct and much cheaper than one
    # fully labelled system.
    mol = params.molecule
    systems: list[SpinSystem] = []
    weights: list[float] = []
    for iso_name in hetero:
        iso = get_isotope(iso_name)
        sites = [
            a for a in range(mol.n_atoms)
            if mol.symbols[a] == iso.element and a in params.shifts
        ]
        for site in sites:
            always = {
                a for a in params.shifts
                if mol.symbols[a] in _ALWAYS_PRESENT_ELEMENTS
            }
            keep = always | {a for a in params.shifts if mol.symbols[a] == "H"} | {site}
            sub = _restrict(params, keep, wanted)
            if len(sub.spins) > max_spins:
                # Too big to simulate whole. Splitting at the weakest couplings
                # would cut the long-range C-H couplings (a few Hz) before the
                # H-H ones, stranding a quaternary carbon and losing its HMBC
                # peaks. Keep the site and the protons coupled to it instead.
                sub = _site_neighbourhood(sub, site)
            for frag in sub.fragment(max_spins=max_spins):
                if any(s.isotope.name == iso_name for s in frag.spins):
                    systems.append(frag)
                    weights.append(iso.abundance)
    if not systems:  # heteronuclei requested but none present
        sysm = params.to_spin_system(["1H"])
        frags = sysm.fragment(max_spins=max_spins)
        return frags, [1.0] * len(frags)
    _warn_truncation(systems, warnings_)
    return systems, weights


def _site_neighbourhood(system: SpinSystem, site: int, min_hz: float = 1.0) -> SpinSystem:
    """The rare-spin site and every spin coupled to it by at least ``min_hz``,
    the couplings that can produce a cross peak."""
    k = next(i for i, sp in enumerate(system.spins) if sp.atom_index == site)
    j = np.asarray(system.j_matrix)
    idx = [i for i in range(len(system.spins)) if i == k or abs(j[k, i]) >= min_hz]
    return system.subsystem(idx)


def _restrict(params, keep_atoms, wanted) -> SpinSystem:
    full = params.to_spin_system(wanted)
    idx = [i for i, s in enumerate(full.spins) if s.atom_index in keep_atoms]
    return full.subsystem(idx)


def _warn_truncation(frags, warnings_):
    for f in frags:
        thr = f.metadata.get("truncated_at_hz")
        if thr:
            warnings_.append(
                f"a spin system was split by discarding couplings below "
                f"{thr:.2f} Hz to keep it simulable; raise max_spins for exactness"
            )
            break


def experiments(category: str | None = None) -> list[str]:
    """List the registered experiments."""
    return available(category)
