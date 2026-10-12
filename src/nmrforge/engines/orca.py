"""ORCA backend: DFT and wavefunction NMR parameters.

ORCA is the production path for accuracy.  This module writes the input,
runs it, and parses shieldings and the full scalar-coupling matrix back
out.

Two things about ORCA's input format are easy to get wrong and are handled
here so callers never meet them:

* The ``%eprnmr`` block must appear **after** the coordinate block.  ORCA
  aborts with "nuclear properties are requested but no coordinates have
  been read" otherwise.
* ``Nuclei = ...`` in ``%eprnmr`` is 1-based, while ``SpinSpinAtomPairs``
  is 0-based.  The generator works in 0-based atom indices throughout and
  converts at the boundary.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..core.molecule import Molecule
from .base import Engine, EngineError, NMRParameters

__all__ = ["OrcaEngine", "OrcaSettings", "find_orca", "parse_orca_output"]


def find_orca(hint: str | os.PathLike | None = None) -> Path | None:
    """Locate an ORCA executable.

    Search order: explicit hint, ``$NMRFORGE_ORCA``, ``$ORCA_PATH``, a
    vendored copy under the project, then ``PATH``.  ORCA installations are
    commonly a directory containing ``orca``, so a directory is accepted.
    """
    candidates: list[Path] = []
    for h in (hint, os.environ.get("NMRFORGE_ORCA"), os.environ.get("ORCA_PATH")):
        if h:
            candidates.append(Path(h))
    here = Path(__file__).resolve().parents[3]
    candidates += sorted(here.glob("vendor/orca_*/orca"), reverse=True)
    which = shutil.which("orca")
    if which:
        candidates.append(Path(which))
    for c in candidates:
        p = c / "orca" if c.is_dir() else c
        if p.is_file() and os.access(p, os.X_OK):
            return p.resolve()
    return None


def _mpi_major(mpirun: Path) -> int | None:
    try:
        out = subprocess.run([str(mpirun), "--version"], capture_output=True,
                             text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"Open MPI\)?\s+(\d+)\.", out)
    return int(m.group(1)) if m else None


def find_mpi(orca: Path) -> Path | None:
    """The bin directory of an OpenMPI that this ORCA build can run under.

    ORCA's parallel binaries are linked against one OpenMPI major version,
    named in the distribution directory (``..._openmpi418_...``).  Run
    under another -- here, a 3.1 that happened to be first on ``PATH`` --
    and every job dies in its first collective with ``MPI_Type_match_size``
    while ORCA still exits 0.  That failed 126 of 126 jobs of a campaign
    which had worked the day before under a shell with a different
    ``PATH``, so the choice is made here rather than left to the shell.

    Search order: ``$NMRFORGE_MPI_HOME``, ``$CONDA_PREFIX``, then every
    ``mpirun`` on ``PATH``.  Returns None when no candidate matches.
    """
    m = re.search(r"openmpi(\d)", orca.parent.name)
    want = int(m.group(1)) if m else None
    candidates: list[Path] = []
    for home in (os.environ.get("NMRFORGE_MPI_HOME"), os.environ.get("CONDA_PREFIX")):
        if home:
            candidates.append(Path(home) / "bin" / "mpirun")
    for d in os.environ.get("PATH", "").split(os.pathsep):
        if d:
            candidates.append(Path(d) / "mpirun")
    seen: set[Path] = set()
    for c in candidates:
        try:
            usable = c not in seen and c.is_file() and os.access(c, os.X_OK)
        except OSError:  # an unreadable directory on PATH
            usable = False
        if not usable:
            continue
        seen.add(c)
        major = _mpi_major(c)
        if major is not None and (want is None or major == want):
            return c.parent
    return None


@dataclass
class OrcaSettings:
    """What ORCA should be asked to do.

    The defaults are a deliberate compromise: PBE0 with a segmented
    polarisation-consistent basis is close to the best functional/basis
    pairing for shieldings at a cost that finishes, and couplings are
    computed with all four Ramsey terms only for the pairs that matter.
    """

    functional: str = "PBE0"
    basis: str = "pcSseg-2"
    #: Basis for the coupling step.  ``None`` picks the J-suited analogue
    #: of ``basis``.  This field existed from the start and the ``dft`` and
    #: ``high`` rungs have always named pcJ bases here -- it was simply
    #: never passed to the input generator, so every coupling ran in the
    #: shielding basis.  That matters more than any other setting: the
    #: Fermi-contact term samples the density *at* the nucleus and the
    #: segmented shielding bases contract the core in a way that destroys
    #: it.  Against a measured 34.6 Hz for 1J(CC) in ethane, pcSseg-1
    #: gives 45.7 and pcSseg-2 gives 149.7, while pcJ-1 gives 33.4 and
    #: pcJ-2 gives 30.6 -- the larger shielding basis being the worse one
    #: is the mark of a contraction artefact, not an incomplete basis.
    j_basis: str | None = None
    solvent: str | None = "chloroform"
    solvent_model: str = "CPCM"
    grid: str = "defgrid2"
    scf: str = "TightSCF"
    aux: str = "AutoAux"
    extra_keywords: list[str] = field(default_factory=list)
    extra_blocks: str = ""

    #: Compute shieldings at all.  A geometry optimisation does not need
    #: them, and asking for them anyway costs a full NMR calculation per
    #: job for nothing.
    shieldings: bool = True
    couplings: bool = True
    #: Which element pairs to compute couplings for.  Every pair is
    #: expensive (roughly 10 CP-SCF solves per nucleus), so restricting to
    #: the pairs that produce visible multiplets is the difference between
    #: hours and days.
    coupling_pairs: list[tuple[str, str]] = field(
        default_factory=lambda: [("H", "H"), ("C", "H")]
    )
    #: Only the Fermi-contact term.  Much cheaper and, for H-H after the
    #: standard 0.9117 scaling, no less accurate.  Never use it for pairs
    #: involving fluorine, where the paramagnetic spin-orbit term dominates.
    fermi_contact_only: bool = False
    fc_scale: float = 1.0
    coupling_r_threshold: float = 5.0  # angstrom

    #: How the geometry was produced.  Recorded in the level string
    #: because a scaling factor absorbs geometry error along with
    #: everything else, so factors fitted on one protocol do not transfer
    #: to another.
    geometry_protocol: str = "as-supplied"
    nprocs: int = 8
    #: Memory per core.  ORCA multiplies this by ``nprocs``, so it is the
    #: quantity that decides how many jobs fit at once; 1.5 GB is ample
    #: for a shielding calculation on a small organic molecule and lets
    #: twice as many run concurrently as the old 3 GB did.
    maxcore_mb: int = 1500
    optimize: bool = False
    relativistic: str | None = None  # e.g. "ZORA"

    def basis_used(self) -> str:
        """The basis the calculation actually runs in.

        Requesting couplings switches to a J-suited basis, and the level
        string has to say so: a scaling factor belongs to the protocol it
        was fitted on, and a level string that names a basis the job did
        not use is how the wrong factor gets applied without anyone
        noticing.
        """
        if self.couplings:
            return self.j_basis or j_suited_basis(self.basis)
        return self.basis

    def level_string(self) -> str:
        s = f"orca/{self.functional}/{self.basis_used()}"
        if self.solvent:
            s += f"/{self.solvent_model}({self.solvent})"
        if self.geometry_protocol and self.geometry_protocol != "as-supplied":
            s += f"//{self.geometry_protocol}"
        return s


#: Shielding basis -> the J-suited basis of comparable size.
_J_BASIS = {
    "pcsseg-0": "pcJ-0", "pcsseg-1": "pcJ-1", "pcsseg-2": "pcJ-2",
    "pcsseg-3": "pcJ-3", "pcsseg-4": "pcJ-4",
    "pcs-0": "pcJ-0", "pcs-1": "pcJ-1", "pcs-2": "pcJ-2", "pcs-3": "pcJ-3",
}


def j_suited_basis(basis: str) -> str:
    """A basis fit to compute scalar couplings with.

    Already-J-suited bases are left alone; anything else is mapped onto
    the pcJ family, falling back to pcJ-2, which reproduces 1J(CC) and
    1J(CH) to a few Hz.
    """
    key = basis.strip().lower()
    if key.startswith(("pcj", "aug-pcj")):
        return basis
    return _J_BASIS.get(key, "pcJ-2")


class OrcaEngine(Engine):
    """Drive ORCA for shieldings and scalar couplings."""

    name = "orca"
    typical_error = (0.12, 2.0, 0.6)

    def __init__(
        self,
        settings: OrcaSettings | None = None,
        executable: str | os.PathLike | None = None,
        scratch: str | os.PathLike | None = None,
        keep_files: bool = False,
        timeout: float | None = None,
        seconds_per_atom: float = 300.0,
        min_timeout: float = 1800.0,
    ):
        self.settings = settings or OrcaSettings()
        self.executable = find_orca(executable)
        self.scratch = Path(scratch) if scratch else None
        self.keep_files = keep_files
        self.timeout = timeout
        self.seconds_per_atom = seconds_per_atom
        self.min_timeout = min_timeout

    def deadline_for(self, molecule) -> float | None:
        """How long this molecule is allowed before the job is abandoned.

        An explicit ``timeout`` wins; ``timeout=0`` means wait forever.
        Otherwise the allowance scales with size, because a fixed number
        is either too short for a large molecule or useless for a small
        one.

        There has to be *some* limit. ORCA's MPI layer can lose its ranks
        mid-run -- "recv failed: Connection reset by peer" -- and the
        surviving workers then busy-wait on dead sockets at full CPU
        instead of exiting. One such job sat for thirteen hours on the
        last atom of a campaign that had otherwise finished, and with no
        deadline it would have sat there indefinitely.
        """
        if self.timeout is not None:
            return self.timeout or None
        n = getattr(molecule, "n_atoms", 0) or 0
        return max(self.min_timeout, self.seconds_per_atom * n)

    def available(self) -> bool:
        return self.executable is not None

    # -- input generation -------------------------------------------------

    def build_input(self, molecule: Molecule, settings: OrcaSettings | None = None) -> str:
        s = settings or self.settings
        # A coupling calculation needs a J-suited basis or the one-bond
        # values come out tens of percent high; see OrcaSettings.j_basis.
        kw = ["!", s.functional, s.basis_used()]
        if s.aux:
            kw.append(s.aux)
        if s.shieldings:
            kw.append("NMR")
        kw += [s.scf, s.grid]
        if s.optimize:
            kw.append("Opt")
        if s.relativistic:
            kw.append(s.relativistic)
        if s.solvent:
            kw.append(f"{s.solvent_model}({s.solvent})")
        kw += s.extra_keywords
        lines = [" ".join(kw)]
        lines.append(f"%maxcore {s.maxcore_mb}")
        if s.nprocs > 1:
            lines.append(f"%pal nprocs {s.nprocs} end")
        if s.extra_blocks:
            lines.append(s.extra_blocks.rstrip())

        # coordinates MUST precede %eprnmr
        lines.append(f"* xyz {molecule.charge} {molecule.multiplicity}")
        for sym, (x, y, z) in zip(molecule.symbols, molecule.coords, strict=True):
            lines.append(f"  {sym:<3s} {x:>16.10f} {y:>16.10f} {z:>16.10f}")
        lines.append("*")

        if not s.shieldings:
            return "\n".join(lines) + "\n"

        elements = sorted(set(molecule.symbols))
        nmr_elements = [e for e in elements if e in _NMR_ELEMENTS]
        block = ["%eprnmr", "  Ori = GIAO"]
        j_elements: set[str] = set()
        if s.couplings:
            for a, b in s.coupling_pairs:
                j_elements.update((a, b))
        term = "ssfc" if s.fermi_contact_only else "ssall"
        for e in nmr_elements:
            props = ["shift"]
            if e in j_elements:
                props.append(term)
            block.append(f"  Nuclei = all {e} {{ {', '.join(props)} }}")
        if s.couplings:
            pairs = " ".join(f"{{{a} {b}}}" for a, b in s.coupling_pairs)
            block.append(f"  SpinSpinElemPairs {pairs}")
            block.append(f"  SpinSpinRThresh {s.coupling_r_threshold}")
        block.append("end")
        lines.extend(block)
        return "\n".join(lines) + "\n"

    # -- running ----------------------------------------------------------

    def compute(
        self,
        molecule: Molecule,
        *,
        settings: OrcaSettings | None = None,
        workdir: str | os.PathLike | None = None,
        reference_shieldings: dict[str, float] | None = None,
        **_,
    ) -> NMRParameters:
        self.check()
        s = settings or self.settings
        wd = Path(workdir) if workdir else _make_scratch(self.scratch, molecule.name)
        wd.mkdir(parents=True, exist_ok=True)
        inp = wd / "nmr.inp"
        out = wd / "nmr.out"
        inp.write_text(self.build_input(molecule, s))

        def tidy() -> None:
            """Drop the scratch, keeping only what a human would want to read.

            Called on every exit path, not just the successful one.  A
            failed or timed-out job is exactly the one that leaves the
            most behind -- an abandoned SCF can hold several GB of
            integrals -- so cleaning only on success means a long
            campaign's disk use is set by its failure rate.
            """
            if self.keep_files or workdir is not None:
                return
            for f in wd.glob("*"):
                if f.suffix in (".out", ".inp"):
                    continue
                if f.is_dir():
                    shutil.rmtree(f, ignore_errors=True)
                else:
                    f.unlink(missing_ok=True)

        env = dict(os.environ)
        orca_dir = str(self.executable.parent)
        path, libs = [orca_dir], [orca_dir]
        if s.nprocs > 1:
            if not hasattr(self, "_mpi_bin"):
                self._mpi_bin = find_mpi(self.executable)
            if self._mpi_bin is None:
                tidy()
                raise EngineError(
                    f"no OpenMPI matching {self.executable.parent.name} was found; "
                    "set NMRFORGE_MPI_HOME to its install prefix, or use nprocs=1")
            path.append(str(self._mpi_bin))
            libs.append(str(self._mpi_bin.parent / "lib"))
        env["PATH"] = os.pathsep.join(path + [env.get("PATH", "")])
        env["LD_LIBRARY_PATH"] = os.pathsep.join(libs + [env.get("LD_LIBRARY_PATH", "")])
        deadline = self.deadline_for(molecule)
        try:
            with out.open("w") as fh:
                # Its own session, so the whole job can be killed as a group.
                # ORCA launches MPI workers that do not die with the launcher;
                # signalling only the child leaves them spinning and orphaned.
                proc = subprocess.Popen(
                    [str(self.executable), inp.name],
                    cwd=wd, stdout=fh, stderr=subprocess.STDOUT,
                    env=env, start_new_session=True,
                )
                try:
                    proc.wait(timeout=deadline)
                except subprocess.TimeoutExpired:
                    _kill_group(proc)
                    tidy()
                    raise EngineError(
                        f"ORCA exceeded {deadline:.0f} s on {molecule.name!r} "
                        f"({getattr(molecule, 'n_atoms', '?')} atoms) and was "
                        f"killed; output in {out}") from None
        except OSError as exc:
            tidy()
            raise EngineError(f"could not run ORCA: {exc}") from exc

        text = out.read_text(errors="replace")
        if "ORCA TERMINATED NORMALLY" not in text:
            tidy()
            raise EngineError(
                f"ORCA failed (exit {proc.returncode}). Last lines:\n"
                + "\n".join(text.splitlines()[-25:])
            )
        params = parse_orca_output(text, molecule)
        params.level = s.level_string()
        params.metadata.update({"workdir": str(wd), "input": inp.read_text()})
        if s.fermi_contact_only and s.fc_scale != 1.0:
            params.j_matrix = params.j_matrix * s.fc_scale
            params.metadata["fc_scale"] = s.fc_scale
        tidy()
        return params


_NMR_ELEMENTS = {
    "H", "B", "C", "N", "O", "F", "Al", "Si", "P", "S", "Cl", "Se", "Br",
    "Sn", "Te", "I", "Pt", "Hg", "Tl", "Pb", "Li", "Na", "V", "Co", "Cd",
}


def parse_orca_output(text: str, molecule: Molecule) -> NMRParameters:
    """Parse shieldings and the coupling matrix from an ORCA output file."""
    n = molecule.n_atoms
    shieldings: dict[int, float] = {}
    tensors: dict[int, np.ndarray] = {}

    shieldings.update(_parse_shielding_summary(text))

    for tm in re.finditer(
        r"Nucleus\s+(\d+)([A-Za-z]+)\s*:.*?Total\s+shielding\s+tensor.*?\n"
        r"((?:\s*-?\d+\.\d+\s+-?\d+\.\d+\s+-?\d+\.\d+\s*\n){3})",
        text, re.S,
    ):
        idx = int(tm.group(1))
        rows = [[float(x) for x in ln.split()] for ln in tm.group(3).strip().splitlines()]
        tensors[idx] = np.array(rows)

    j = _parse_coupling_matrix(text, n)

    return NMRParameters(
        molecule=molecule,
        shieldings=shieldings,
        shifts={},  # filled in by the referencing step
        j_matrix=j,
        shielding_tensors=tensors,
        level="orca",
        energy=_last_float(text, r"FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)"),
    )


_SHIELD_ROW = re.compile(r"^\s*(\d+)\s+([A-Za-z]{1,3})\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$")


def _parse_shielding_summary(text: str) -> dict[int, float]:
    """Isotropic shieldings from ORCA's 'CHEMICAL SHIELDING SUMMARY' table.

    Scanned line by line rather than with one big regex: the table is
    preceded by blank lines and a rule, and its length varies, so anchoring
    on the row format is far more robust across ORCA versions.
    """
    out: dict[int, float] = {}
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if "CHEMICAL SHIELDING SUMMARY" not in line:
            continue
        seen = False
        for row in lines[i + 1 : i + 12 + 4 * len(lines)]:
            m = _SHIELD_ROW.match(row)
            if m:
                out[int(m.group(1))] = float(m.group(3))
                seen = True
            elif seen and row.strip() and not row.lstrip().startswith("-"):
                break
    return out


def _parse_coupling_matrix(text: str, n_atoms: int) -> np.ndarray:
    """Parse ORCA's column-wrapped 'SUMMARY OF ISOTROPIC COUPLING CONSTANTS'.

    The table is printed six columns at a time, with both the header row and
    the row labels carrying an atom index and element symbol, so we key off
    those indices rather than position.
    """
    j = np.zeros((n_atoms, n_atoms))
    m = re.search(
        r"SUMMARY OF ISOTROPIC COUPLING CONSTANTS J \(Hz\)\s*\n-+\n(.*?)(?:\n\s*\n|\Z)",
        text, re.S,
    )
    if not m:
        return j
    cols: list[int] = []
    for line in m.group(1).splitlines():
        if not line.strip():
            continue
        tokens = line.split()
        # a header line is pairs of (index, element) with no numeric values
        if _is_header(tokens):
            cols = [int(tokens[i]) for i in range(0, len(tokens), 2)]
            continue
        if len(tokens) >= 3 and tokens[0].isdigit() and not _is_float(tokens[1]):
            row = int(tokens[0])
            vals = [float(v) for v in tokens[2:] if _is_float(v)]
            for c, v in zip(cols, vals, strict=False):
                if row < n_atoms and c < n_atoms:
                    j[row, c] = v
    j = 0.5 * (j + j.T)
    np.fill_diagonal(j, 0.0)
    return j


def _is_header(tokens: list[str]) -> bool:
    if len(tokens) < 2 or len(tokens) % 2:
        return False
    return all(
        tokens[i].isdigit() and tokens[i + 1].isalpha() for i in range(0, len(tokens), 2)
    )


def _is_float(s: str) -> bool:
    try:
        float(s)
    except ValueError:
        return False
    return True


def _last_float(text: str, pattern: str) -> float | None:
    hits = re.findall(pattern, text)
    return float(hits[-1]) if hits else None


def _kill_group(proc) -> None:
    """Kill a job and every process it started, politely then not."""
    import signal

    try:
        group = os.getpgid(proc.pid)
    except OSError:
        group = None
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            if group is not None:
                os.killpg(group, sig)
            else:
                proc.send_signal(sig)
        except OSError:
            return
        try:
            proc.wait(timeout=10)
            return
        except subprocess.TimeoutExpired:
            continue


def _make_scratch(base: Path | None, name: str) -> Path:
    import tempfile

    root = base or Path(
        os.environ.get("NMRFORGE_SCRATCH", tempfile.gettempdir())
    ) / "nmrforge"
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"{_safe(name)}_", dir=root))


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)[:40] or "mol"
