# GISSMO test fixtures

Three `spin_simulation.xml` files from the GISSMO library, downloaded
2026-09-21 from `https://gissmo.bmrb.io/entry/<id>/simulation_1/`.

| file | compound | spins |
|---|---|---|
| `bmse000001.xml` | 1,3-diaminopropane | 6 |
| `bmse000003.xml` | 2'-deoxyguanosine | 8 |
| `bmse000006.xml` | ATP | 8 + 2 ³¹P via additional couplings |
| `bmse001141.xml` | 2-methylnaphthalene-1,4-dione | a `merged` matrix plus two `sub_matrix_*` pieces |

They are here so the parser and the spin-dynamics engine can be tested
without a network. Only the parameter files are vendored; the experimental
and simulated spectra (several MB each) are downloaded on demand into the
user cache.

GISSMO is part of the BMRB open archive. Cite:

- Dashti et al., *Anal. Chem.* **89**, 12201 (2017), doi:10.1021/acs.analchem.7b02884
- Dashti et al., *Anal. Chem.* **90**, 10646 (2018), doi:10.1021/acs.analchem.8b02660
