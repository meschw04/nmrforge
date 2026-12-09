# BMRB chemical shift statistics

per-atom shift means and standard deviations for the twenty amino acids, pooled over the BMRB archive

**Used for:** how well each triple-resonance experiment types a residue (examples/residue_confusion.py)

**Source:** https://bmrb.io/ftp/pub/bmrb/statistics/chem_shifts/
**Licence:** BMRB open archive
**Redistributable:** yes

Fetch with `nmrforge data --fetch`.

**Cite:** Hoch et al., Nucleic Acids Res. 51, D368 (2023), doi:10.1093/nar/gkac1050

BMRB updates these statistics in place, and the copy the original study used (SHA-256 20d68c24...) could no longer be downloaded by November 2026. The file retrieved on 2026-11-23 is therefore committed here (an exception to the rule that nothing in data/raw/ is tracked) and its hash frozen in data/frozen/inputs.json. Against the earlier file it moves each experiment's typing accuracy by at most 0.03 percentage points, which changes no published value.

---

Written by `nmrforge data --init`. Record where the files came from and when, so the provenance survives. Nothing in `data/raw/` is tracked by git except the READMEs and, here, aa_filt.csv.
