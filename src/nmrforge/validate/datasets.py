"""The datasets this package validates and trains against.

A registry rather than a document, so the code can say what it has, what
it is missing, and exactly where each missing piece comes from.

    nmrforge data              # what is here and what is not
    nmrforge data --fetch      # download everything reachable

Some sources cannot be fetched from a script at all -- they sit behind a
bot challenge, a login, or an access request, or their terms forbid
automated collection. Those are marked ``manual`` with the URL and the
exact filenames to drop in, so the gap is a short errand rather than a
mystery.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

__all__ = ["Dataset", "DATASETS", "data_root", "status", "describe", "fetch"]


def data_root() -> Path:
    """Where raw datasets live.  Override with ``$NMRFORGE_DATA``."""
    env = os.environ.get("NMRFORGE_DATA")
    if env:
        return Path(env).expanduser()
    return Path(__file__).resolve().parents[3] / "data" / "raw"


@dataclass(frozen=True)
class DataFile:
    name: str
    size_mb: float | None = None
    url: str | None = None  # direct link, when there is one
    optional: bool = False


@dataclass(frozen=True)
class Dataset:
    """One external dataset, and how to get hold of it."""

    key: str
    title: str
    what: str
    use: str
    page: str
    files: tuple[DataFile, ...] = ()
    license: str = "see source"
    redistributable: bool = False
    #: ``"auto"``   -- reachable from a script, ``fetch()`` will get it.
    #: ``"manual"`` -- blocked, gated, or forbidden; a human must fetch it.
    #: ``"runtime"`` -- fetched on demand by the code that uses it.
    access: str = "auto"
    blocked_reason: str = ""
    citation: str = ""
    notes: str = ""

    @property
    def directory(self) -> Path:
        return data_root() / self.key

    def present(self) -> list[str]:
        """Which expected files are here, matching names as glob patterns.

        A dataset arrives under whatever name its source gives it, and
        under whatever directory layout the person unzipping it chose, so
        demanding an exact filename at the top level reports files as
        missing while they sit right there. A pattern without wildcards
        still matches only itself, so the strict entries stay strict.
        """
        d = self.directory
        if not d.is_dir():
            return []
        return [f.name for f in self.files
                if any(m.is_file() for m in d.rglob(f.name))]

    def missing(self) -> list[str]:
        have = set(self.present())
        return [f.name for f in self.files if f.name not in have and not f.optional]

    @property
    def complete(self) -> bool:
        return bool(self.files) and not self.missing()


SF = "https://sourceforge.net/projects/nmrshiftdb2/files/data"
#: marks a README that ``write_placeholders`` may overwrite
GENERATED = "Written by `nmrforge data --init`."

DATASETS: tuple[Dataset, ...] = (
    Dataset(
        key="gissmo",
        title="GISSMO",
        what="658 spin Hamiltonians refined against experimental 1H spectra, "
             "with the experimental and simulated spectra alongside",
        use="validates the spin-dynamics engine with the parameter problem "
            "removed — the first test that should pass",
        page="https://gissmo.bmrb.io/library",
        access="runtime",
        license="BMRB open archive",
        redistributable=True,
        citation="Dashti et al., Anal. Chem. 89, 12201 (2017); 90, 10646 (2018)",
        notes="Fetched per entry by nmrforge.validate.gissmo into the user "
              "cache, about 4 MB each. Nothing to do by hand.",
    ),
    Dataset(
        key="nmrshiftdb2",
        title="nmrshiftdb2",
        what="~272k structures and ~70k measured 1D spectra, plus an NMReDATA "
             "export carrying assignments",
        use="the standard 1D benchmark; its 2018/2024 splits are what make "
            "numbers comparable with NMRNet and CASCADE-2.0",
        page=f"{SF}/",
        files=(
            DataFile("nmrshiftdb2withsignals.sd", 158.6, f"{SF}/nmrshiftdb2withsignals.sd/download"),
            DataFile("nmrshiftdb2.nmredata.sd", 284.4, f"{SF}/nmrshiftdb2.nmredata.sd/download"),
            DataFile("nmrshiftdb2withsignals_3d.sd", 94.0, f"{SF}/nmrshiftdb2withsignals_3d.sd/download", optional=True),
        ),
        access="manual",
        blocked_reason="SourceForge download pages need a browser",
        license="nmrshiftdb2 licence (ODbL-derived). Clause 4.5 names NMR "
                "prediction software and requires an OSI licence — MIT "
                "satisfies it. Share-alike applies to any derived subset "
                "we publish.",
        redistributable=False,
        notes="Files dated 2026-03-15. nmrshiftdb2.sd (138.5 MB) is the same "
              "structures without signals and is not needed.",
    ),
    Dataset(
        key="delta50",
        title="DELTA50",
        what="50 small organic molecules with carefully measured 1H and 13C "
             "shifts, plus 650 DFT shielding calculations across 12 solvents",
        use="fitting and checking the linear scaling factors, and the "
            "held-out benchmark for every shift predictor here",
        page="https://zenodo.org/records/18622993",
        files=(DataFile("*DELTA50*.zip", None, None),),
        access="manual",
        blocked_reason="download the archive from the Zenodo record",
        license="CC BY 4.0",
        redistributable=True,
        citation="Cohen et al., Molecules 28, 2449 (2023), doi:10.3390/molecules28062449",
        notes="Any filename is fine; the loader reads whatever archive or "
              "CSV is in the directory.",
    ),
    Dataset(
        key="nmrxiv",
        title="nmrXiv",
        what="8,017 public spectra, 2,921 of them 2D (HSQC 785, HMBC 707, "
             "COSY 600, NOESY 409, TOCSY 88)",
        use="the 2D validation set — there is no ready-made permissive 2D "
            "peak-list corpus, so this is the raw material for building one",
        page="https://nmrxiv.org/api/v1/",
        access="auto",
        license="CC BY 4.0",
        redistributable=True,
        notes="REST API. A downloader is not written yet.",
    ),
    Dataset(
        key="bmrb-metabolomics",
        title="BMRB metabolomics",
        what="3,409 entry directories, 1,732 experimental, with raw Bruker "
             "1D and 2D (COSY/TOCSY/HSQC/HMBC)",
        use="2D validation against real acquisitions, including lineshape "
            "and acquisition artefacts a peak list cannot show",
        page="https://bmrb.io/ftp/pub/bmrb/metabolomics/",
        access="auto",
        license="BMRB open archive",
        redistributable=True,
    ),
    Dataset(
        key="hmdb",
        title="HMDB",
        what="experimental and ~313k predicted 1H/13C spectra with solvent "
             "and pH recorded",
        use="1D validation with solvent conditions attached, which most "
            "sources omit",
        page="https://hmdb.ca/downloads",
        files=(DataFile("hmdb_nmr_spectra.zip", None, None),),
        access="manual",
        blocked_reason="a Cloudflare challenge blocks scripted downloads",
        license="HMDB terms — free for academic use, not redistributable",
        redistributable=False,
    ),
    Dataset(
        key="2dnmrgym",
        title="2DNMRGym",
        what="22,348 HSQC spectra, 479 of them expert-annotated",
        use="the largest experimental 2D corpus in existence; evaluation only",
        page="https://huggingface.co/datasets/Kaiyuan-Wang/2DNMRGym",
        files=(DataFile("*train_data.json", None, None),
               DataFile("*eval_data.json", None, None),),
        access="manual",
        blocked_reason="the dataset is access-gated on HuggingFace; request access first",
        license="CC BY-NC 4.0 — NonCommercial",
        redistributable=False,
        notes="Evaluation only. Must not be redistributed and must not "
              "contaminate any shipped model weights. Keep out of CI.",
    ),
    Dataset(
        key="multimodal-spectroscopic",
        title="Multimodal Spectroscopic Dataset (Alberts et al.)",
        what="790k molecules with simulated 1H, 13C, HSQC, IR and MS, 10.4 GB",
        use="large-scale ML pretraining for the delta-learning phase",
        page="https://zenodo.org/records/11611178",
        files=(DataFile("multimodal_spectroscopic_dataset.zip", 10400.0, None),),
        access="manual",
        blocked_reason="a 10 GB archive, downloaded from the Zenodo record",
        license="CDLA-Sharing-1.0",
        redistributable=False,
        citation="Alberts et al., NeurIPS 2024 Datasets & Benchmarks; "
                 "arXiv:2407.17492",
        notes="Simulated with MestReNova, so it is a target for *imitation* "
              "rather than ground truth. Low priority until the engine is "
              "being used to generate a better version.",
    ),
    Dataset(
        key="papers",
        title="Spectra from individual papers",
        what="one-off experimental spectra for the modes no database covers: "
             "2D INADEQUATE and ADEQUATE, 19F 2D, quadrupolar nuclei, "
             "quantitative NOE build-ups, benchtop, heavy spin-1/2",
        use="the only validation that exists for most of the experiment "
            "library — for these the current count is zero, so one good "
            "spectrum changes what can be claimed",
        page="see docs/datasets.md for the ranked list and what makes a "
             "usable record",
        access="manual",
        blocked_reason="these exist only in papers and their supporting "
                       "information, not in any database",
        license="per paper — record it alongside",
        redistributable=False,
        notes="One subdirectory per spectrum: the structure (SMILES or a "
              "MOL file), a metadata file giving field, solvent, nucleus, "
              "experiment and the tuning parameters that matter, and "
              "either a peak list with intensities or the raw FID. "
              "See the README in this directory for a template.",
    ),
    Dataset(
        key="geom",
        title="GEOM-Drug",
        what="304,466 drug-like molecules with conformer ensembles; the twin "
             "study reads only the SMILES list in summary_drugs.json",
        use="the size and chemistry sweeps of the twin study",
        page="https://doi.org/10.7910/DVN/JNGTDF",
        files=(DataFile("summary_drugs.json", None, None),),
        access="manual",
        blocked_reason="summary_drugs.json is inside rdkit_folder.tar.gz "
                       "(a 50 GB download) on Harvard Dataverse",
        license="CC0 1.0",
        redistributable=True,
        citation="Axelrod and Gomez-Bombarelli, Sci. Data 9, 185 (2022), "
                 "doi:10.1038/s41597-022-01288-4",
        notes="Only summary_drugs.json is needed; its SHA-256 is frozen in "
              "data/frozen/inputs.json.",
    ),
    Dataset(
        key="qm9",
        title="QM9",
        what="133,885 small organic molecules (up to nine heavy atoms) with "
             "DFT geometries",
        use="the twin census on small molecules, by size and composition",
        page="https://doi.org/10.6084/m9.figshare.c.978904.v5",
        files=(DataFile("dsgdb9nsd_*.xyz", None, None),),
        access="manual",
        blocked_reason="unpack dsgdb9nsd.xyz.tar.bz2 from the figshare "
                       "collection into this directory",
        license="CC0",
        redistributable=True,
        citation="Ramakrishnan et al., Sci. Data 1, 140022 (2014), "
                 "doi:10.1038/sdata.2014.22",
    ),
    Dataset(
        key="bmrb-stats",
        title="BMRB chemical shift statistics",
        what="per-atom shift means and standard deviations for the twenty "
             "amino acids, pooled over the BMRB archive",
        use="how well each triple-resonance experiment types a residue "
            "(examples/residue_confusion.py)",
        page="https://bmrb.io/ftp/pub/bmrb/statistics/chem_shifts/",
        files=(DataFile("aa_filt.csv", None,
                        "https://bmrb.io/ftp/pub/bmrb/statistics/chem_shifts/aa_filt.csv"),),
        access="auto",
        license="BMRB open archive",
        redistributable=True,
        citation="Hoch et al., Nucleic Acids Res. 51, D368 (2023), "
                 "doi:10.1093/nar/gkac1050",
        notes="BMRB updates these statistics over time; the SHA-256 of the "
              "file the study used is frozen in data/frozen/inputs.json.",
    ),
    Dataset(
        key="nmredata-fixtures",
        title="cheminfo NMReDATA test data",
        what="a handful of NMReDATA SDFs with assigned 1D and 2D "
             "correlations, one deliberately containing an error",
        use="fast unit-test fixtures, including a free negative test",
        page="https://github.com/cheminfo/nmredata-data-test",
        access="auto",
        license="MIT",
        redistributable=True,
    ),
)

BY_KEY = {d.key: d for d in DATASETS}


def status() -> list[tuple[Dataset, str]]:
    """Each dataset with a one-word state."""
    out = []
    for d in DATASETS:
        if d.access == "runtime":
            state = "on demand"
        elif not d.files:
            state = "no local files expected"
        elif d.complete:
            state = "present"
        elif d.present():
            state = "partial"
        else:
            state = "missing"
        out.append((d, state))
    return out


def describe() -> str:
    """A plain-text report of what is here and what is not."""
    lines = [f"data root: {data_root()}", ""]
    for d, state in status():
        lines.append(f"[{state:>10}]  {d.title}")
        lines.append(f"              {d.what}")
        lines.append(f"              use: {d.use}")
        if d.access == "manual":
            lines.append(f"              GET  {d.page}")
            if d.blocked_reason:
                lines.append(f"              why by hand: {d.blocked_reason}")
            for f in d.missing():
                lines.append(f"              PUT  {d.directory / f}")
        lines.append(f"              licence: {d.license}")
        if d.notes:
            lines.append(f"              note: {d.notes}")
        lines.append("")
    return "\n".join(lines)


def fetch(key: str, *, timeout: float = 600.0) -> list[Path]:
    """Download a dataset that is reachable from here."""
    d = BY_KEY[key]
    if d.access == "manual":
        raise RuntimeError(
            f"{d.title} cannot be fetched from a script ({d.blocked_reason}). "
            f"Download it from {d.page} and put it in {d.directory}."
        )
    import requests

    out = []
    d.directory.mkdir(parents=True, exist_ok=True)
    for f in d.files:
        if not f.url:
            continue
        dest = d.directory / f.name
        if dest.exists():
            out.append(dest)
            continue
        r = requests.get(f.url, timeout=timeout, stream=True)
        r.raise_for_status()
        with dest.open("wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
        out.append(dest)
    return out


def write_placeholders() -> list[Path]:
    """Create the directory tree with a README in each, so the gaps are obvious."""
    written = []
    for d in DATASETS:
        if d.access == "runtime":
            continue
        d.directory.mkdir(parents=True, exist_ok=True)
        readme = d.directory / "README.md"
        if readme.exists() and GENERATED not in readme.read_text():
            continue  # written by hand, as for papers/; keep it
        body = [
            f"# {d.title}",
            "",
            d.what,
            "",
            f"**Used for:** {d.use}",
            "",
            f"**Source:** {d.page}",
            f"**Licence:** {d.license}",
            f"**Redistributable:** {'yes' if d.redistributable else 'no — keep out of git and out of any release'}",
        ]
        if d.access == "manual":
            body += ["", f"**Fetch by hand.** {d.blocked_reason}.", "",
                     "Put these files in this directory:", ""]
            body += [f"- `{f.name}`"
                     + (f"  (~{f.size_mb:.0f} MB)" if f.size_mb else "")
                     + ("  *(optional)*" if f.optional else "")
                     for f in d.files] or ["- whatever the download gives you"]
        else:
            body += ["", "Fetch with `nmrforge data --fetch`."]
        if d.citation:
            body += ["", f"**Cite:** {d.citation}"]
        if d.notes:
            body += ["", d.notes]
        body += ["", "---", "", GENERATED + " Record where the files came "
                 "from and when, so the provenance survives. Nothing in "
                 "`data/raw/` is tracked by git except this README."]
        readme.write_text("\n".join(body) + "\n")
        written.append(readme)
    return written
