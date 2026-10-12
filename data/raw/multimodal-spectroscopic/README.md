# Multimodal Spectroscopic Dataset (Alberts et al.)

790k molecules with simulated 1H, 13C, HSQC, IR and MS, 10.4 GB

**Used for:** large-scale ML pretraining for the delta-learning phase

**Source:** https://zenodo.org/records/11611178
**Licence:** CDLA-Sharing-1.0
**Redistributable:** no — keep out of git and out of any release

**Fetch by hand.** a 10 GB archive, downloaded from the Zenodo record.

Put these files in this directory:

- `multimodal_spectroscopic_dataset.zip`  (~10400 MB)

**Cite:** Alberts et al., NeurIPS 2024 Datasets & Benchmarks; arXiv:2407.17492

Simulated with MestReNova, so it is a target for *imitation* rather than ground truth. Low priority until the engine is being used to generate a better version.

---

Written by `nmrforge data --init`. Record where the files came from and when, so the provenance survives. Nothing in `data/raw/` is tracked by git except this README.
