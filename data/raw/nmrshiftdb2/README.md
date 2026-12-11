# nmrshiftdb2

~272k structures and ~70k measured 1D spectra, plus an NMReDATA export carrying assignments

**Used for:** the standard 1D benchmark; its 2018/2024 splits are what make numbers comparable with NMRNet and CASCADE-2.0

**Source:** https://sourceforge.net/projects/nmrshiftdb2/files/data/
**Licence:** nmrshiftdb2 licence (ODbL-derived). Clause 4.5 names NMR prediction software and requires an OSI licence — MIT satisfies it. Share-alike applies to any derived subset we publish.
**Redistributable:** the raw files no — keep them out of git and out of any release. The derived shift table (`data/ml/nmrshiftdb_shifts.jsonl`, from `examples/extract_shifts.py`) is deposited as its own Zenodo record (10.5281/zenodo.25025991), separate from the code archive (10.5281/zenodo.25018349), under the same nmrshiftdb2 Data License, as share-alike requires, so that a rerun does not depend on SourceForge still serving the 2026-03-15 files.

**Fetch by hand.** SourceForge download pages need a browser.

Put these files in this directory:

- `nmrshiftdb2withsignals.sd`  (~159 MB)
- `nmrshiftdb2.nmredata.sd`  (~284 MB)
- `nmrshiftdb2withsignals_3d.sd`  (~94 MB)  *(optional)*

Files dated 2026-03-15. nmrshiftdb2.sd (138.5 MB) is the same structures without signals and is not needed.

---

Written by `nmrforge data --init`. Record where the files came from and when, so the provenance survives. Nothing in `data/raw/` is tracked by git except this README.
