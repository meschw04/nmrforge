# NMReDATA test fixtures

Vendored from [cheminfo/nmredata-data-test](https://github.com/cheminfo/nmredata-data-test),
MIT licensed (see `LICENSE`), redistributable.

Real NMReDATA SDF files carrying assigned 1D shifts, J values, and — the
reason they are here — assigned **2D correlations**: HSQC
(`NMREDATA_2D_13C_1J_1H`), HMBC (`NMREDATA_2D_13C_NJ_1H`) and COSY
(`NMREDATA_2D_1H_NJ_1H`). Each correlation names the two assignment
labels it connects, and the assignment block gives each label its shift,
so a cross-peak list in ppm falls straight out.

`caryophyllene_oxide_full_assignments_hasError__*` deliberately contains
an error. It is here as a negative test: a validator that reports it as
clean is not checking anything.
