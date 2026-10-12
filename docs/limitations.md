# Limitations

Written down so you find them here rather than in a referee report.

## Spin-system size

The Hilbert space is 2^N for N spin-½ nuclei, and an evolution period can split
the state into up to d² coherences. Measured on a 1D ¹H spectrum of a linear
coupled chain at 500 MHz:

| coupled spins | dimension | 1D | peak memory |
|---|---|---|---|
| 8 | 256 | 0.07 s | 0.1 GB |
| 10 | 1024 | 0.9 s | 0.4 GB |
| 11 | 2048 | 3.9 s | 1.4 GB |
| 12 | 4096 | 37 s | 2.3 GB |
| ≥ 13 | ≥ 8192 | impractical | |

A 2D experiment on the same system costs roughly an order of magnitude more.
The scaling is the eigendecompositions, which are irreducibly O(d³). The
operator *construction* used to dominate and no longer does.

`predict(..., max_spins=N)` splits anything larger by discarding its weakest
couplings, and records the threshold used in `result.warnings`. Fragmentation
is **exact** when the discarded couplings are genuinely below the linewidth and
an **approximation** otherwise.

**Splitting by coupling strength can cut a transfer path an experiment needs.**
The weakest couplings are cut first, and some of the weakest are exactly the
ones heteronuclear experiments run on: ¹J(N,C′) is about 11–15 Hz. In a
labelled sample of N-methylacetamide (11 spins, above the default
`max_spins=9`), the split removes it and HNCO returns no signal, although the
sequence works on formamide and N-methylformamide. Until the splitter keeps
one-bond couplings intact, raise `max_spins` for triple-resonance work, at the
cost above.

Fragmentation is *not* valid for NOESY: a dipolar network cannot be cut, because
spin diffusion is precisely the indirect transfer that cutting removes.

Not yet implemented, and the reason the ceiling is where it is: mz-blocking,
permutation symmetry for equivalent groups (a methyl is S₃), and Kuprov-style
restricted state spaces, which together are what let Spinach reach proteins.

**Dimensionality compounds this.** An evolution period splits the state into up
to d² coherence branches. Branches that share a frequency are fused, which is
exact and is what makes 3D possible at all, but where the frequencies really do
differ the count multiplies from one dimension to the next. A 3D experiment on
a seven-spin system takes about a minute and a half; a 3D on a molecule twice
that size is not currently practical. 4D works but only on small spin systems.

## Spin echoes and strong coupling

An incremented period containing a 180° pulse is treated by its average
Hamiltonian, ½(H + RHR). That is the exact propagator only where the two
commute. For a homonuclear pair with both partners inverted they do not, so
those couplings are truncated to their secular I_zI_z form during the period.

Consequence: genuinely strongly coupled pairs lose their second-order artefacts
in J-resolved and similar echo-based experiments. Weakly coupled systems, which
are most of them, are exact. Nothing outside an echo is affected; ordinary
COSY, HSQC and 1D spectra keep the full bilinear coupling and reproduce roofing
and ABX patterns correctly.

## Relaxation

Modelled where it *creates* signal:

- dipolar cross relaxation (NOESY, ROESY) through the full Solomon matrix,
  including spin diffusion;
- chemical exchange, when you supply a rate matrix (exchange rates are not
  predictable from structure and are not invented).

Not modelled: T₁/T₂ as an explicit relaxation superoperator during evolution
(linewidths are imposed at the rendering step instead), CSA and quadrupolar
relaxation, cross-correlated relaxation (so no TROSY line-narrowing), and
scalar relaxation of the second kind.

`tau_c` is estimated from molecular weight by a Stokes–Einstein–Debye argument.
It is good enough to get the sign and rough size of an NOE right, and should be
supplied explicitly when the answer matters.

## Pulses

Pulses are ideal and instantaneous by default: no offset dependence, no B₁
inhomogeneity, no phase transients. Set `nutation_hz` on a `Pulse` for a finite
one, which then includes offset effects and coupling evolution during the pulse.

Selective pulses are specified by a ppm window and are treated as ideal within
it. Real shaped pulses (Gaussian, EBURP, WURST) and adiabatic sweeps are not
implemented, so WATERGATE and solvent-suppression artefacts cannot be studied.

Broadband decoupling is the ideal limit, in which the decoupled channel contributes
neither shift nor coupling. Decoupling sidebands and Bloch–Siegert shifts are
therefore absent.

## Coherence selection

Phase cycles and gradients are replaced by exact coherence-order filtering, and
quadrature detection by selecting a single pathway. This is the intended limit
of both, and is one simulation instead of sixteen. It means artefacts that
*arise from imperfect cancellation* cannot appear, such as t₁ noise, axial
peaks, incompletely suppressed images and quad images. A literal phase-cycling mode
would be needed to study those and is not implemented.

## Parameters

- The **empirical** engine (`fast`, `xtb`) is increment tables. Measured on
  nmrshiftdb2, its ¹³C error has a median of 5.0 ppm and a mean of 7.9 ppm,
  worse on strained, conjugated or organometallic systems. Use it for
  topology and multiplet structure, not to choose between candidate
  structures. The `graph` level costs the same and is far more accurate.
- The **graph network** cannot see stereochemistry, and it is weakest on
  small strained rings. Its model card in `src/nmrforge/data/models/` lists
  where it fails.
- **Conformational averaging usually dominates the error budget** for anything
  flexible. Above `dft-fast`, more electronic-structure accuracy is wasted
  unless the ensemble and the solvent model improve too.
- **Linear scaling factors** belong to one program, geometry protocol,
  NMR level and solvent model. The package ships factors fitted against
  experiment for its production protocol
  (`src/nmrforge/data/fitted_scaling.json`) and uses DELTA50's published
  factors for `dft-delta50`. Any other combination falls back to computing
  the reference compound at the same level, and the two gas-phase
  placeholders in `SCALING_LIBRARY` say so in their `source`. Fit your own
  with `examples/fit_scaling.py` before quoting numbers from a new
  protocol.
- **Couplings need a J-suited basis, and the code now insists on one.** The
  Fermi-contact term samples the electron density *at* the nucleus, and the
  segmented shielding bases contract the core in a way that destroys it.
  Measured against a literature 34.6 Hz for ¹J(CC) in ethane: pcSseg-1 gives
  45.7 and pcSseg-2 gives 149.7, while pcJ-1 gives 33.4 and pcJ-2 gives 30.6.
  The larger shielding basis is the worse one, which is a contraction
  artefact rather than an incomplete basis. Requesting couplings therefore
  switches to the pcJ analogue of whatever basis was asked for; shift-only
  calculations keep the shielding basis, which is what the fitted scaling
  factors belong to. Long-range H–H is barely affected, so a proton-only
  validation will not catch this. ¹J(CH) and ¹J(CC), which HSQC, HMBC,
  INADEQUATE and ADEQUATE all rest on, are the ones that suffer.
- ORCA's **B3LYP is a poor choice for ¹J(CH)**. Benchmarks put its error near
  16 Hz against about 3.5 Hz for PBE. The `dft` rung uses PBE0 for that reason.
- Fermi-contact-only couplings are cheap and, after the standard 0.9117
  scaling, accurate for H–H. Never use them for anything involving fluorine,
  where the paramagnetic spin–orbit term can be thousands of hertz.
- Relativistic effects are off by default. Anything past about Z = 36 needs
  ZORA or DKH, and heavy-atom effects on light-atom shifts need spin–orbit.

## Isotopomers

At natural abundance the default is to simulate each singly-labelled isotopomer
separately and sum with abundance weights, which is what makes a
natural-abundance HSQC correct and an INADEQUATE correctly weak. Doubly rare
isotopomers are **not** included, so ¹³C–¹³C satellites in a ¹H spectrum are
absent. Pass `isotopomers="labeled"` for an enriched sample.

## Solid state

Not implemented. `SpinSystem` carries fields for dipolar couplings and CSA
tensors and the Hamiltonian builder has secular dipolar terms, but there is no
MAS averaging, no powder grid and no Floquet treatment. For solid-state work
use `mrsimulator` or SIMPSON today.
