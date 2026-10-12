# GEOM-Drug

304,466 drug-like molecules with conformer ensembles; the twin study reads only the SMILES list in summary_drugs.json

**Used for:** the size and chemistry sweeps of the twin study

**Source:** https://doi.org/10.7910/DVN/JNGTDF
**Licence:** CC0 1.0
**Redistributable:** yes

**Fetch by hand.** summary_drugs.json is inside rdkit_folder.tar.gz (a 50 GB download) on Harvard Dataverse.

Put these files in this directory:

- `summary_drugs.json`

**Cite:** Axelrod and Gomez-Bombarelli, Sci. Data 9, 185 (2022), doi:10.1038/s41597-022-01288-4

Only summary_drugs.json is needed; its SHA-256 is frozen in data/frozen/inputs.json.

---

Written by `nmrforge data --init`. Record where the files came from and when, so the provenance survives. Nothing in `data/raw/` is tracked by git except this README.
