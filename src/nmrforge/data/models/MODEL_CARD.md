# Shipped shift predictors

Two message-passing networks over the molecular graph, one per nucleus,
predicting an isotropic chemical shift for every atom. No quantum
chemistry at inference: a prediction is a forward pass, milliseconds on
a CPU.

| file | nucleus | DELTA50 MAE | DELTA50 RMSD | nmrshiftdb2 hold-out MAE |
|---|---|---|---|---|
| `shift_gnn_13c.pt` | ¹³C | 1.344 ppm | 1.721 ppm | 1.908 ppm |
| `shift_gnn_1h.pt`  | ¹H  | 0.134 ppm | 0.205 ppm | 0.233 ppm |
| `delta_gnn.pt` | ¹³C | 1.158 ppm | 1.977 ppm | 1.870 ppm |
| `delta_gnn.pt` | ¹H  | 0.064 ppm | 0.083 ppm | 0.222 ppm |

`delta_gnn.pt` is different in kind from the other two. It does not
predict a shift; it predicts the *residual* against a scaled DFT
shielding, so it needs a DFT calculation as input and is only valid for
the protocol it was trained on —
`orca/PBE0/pcSseg-2/CPCM(chloroform)//gfn2`. The engine compares level
strings and refuses a mismatch, because correcting errors a calculation
did not make produces a plausible-looking number that means nothing.
Reach it with `level="delta"`; it is the most accurate rung here on both
nuclei, at full DFT cost. Its carbon RMSD is worse than the plain
network's, so it is the better of the two on a typical atom and the
worse on a hard one.

Against DFT on the same 40 DELTA50 molecules and the same resonances —
PBE0/pcSseg-2/CPCM(chloroform) on GFN2 geometries, with scaling factors
fitted in this package:

| | ¹³C MAE | ¹³C RMSD | ¹H MAE | ¹H RMSD |
|---|---|---|---|---|
| DFT + fitted scaling | 2.226 | 2.884 | **0.081** | **0.110** |
| these models | **1.344** | **1.721** | 0.134 | 0.205 |
| DFT + learned correction | 1.158 | 1.977 | 0.064 | 0.083 |

Clearly better than that DFT protocol on **carbon**, at roughly 1/10,000
of its cost. On **proton these models lose to DFT** — 0.134 against
0.081 — so if protons are what you care about and you can afford the
calculation, run it.

(An earlier version of this card reported DFT at 0.141 ppm for ¹H and
called the network level with it. That figure came from a stale fit file
whose ¹H slope was −1.1406 against the shipped −1.0653; it understated
DFT by most of a factor of two. The numbers above use the factors this
package actually ships.)

## How they were evaluated

DELTA50's molecules were **excluded from training** before any of this
was measured. 39 of its 50 molecules also occur in nmrshiftdb2, so
without that exclusion the benchmark would report recall, not
prediction. Splits are by structure via InChIKey, with stereoisomers
kept together.

Both methods are scored on shifts collapsed onto the molecular graph's
equivalence classes, so neither is credited for counting a methyl's
three protons as three independent successes.

## Where they fail

Small strained rings remain the weak point, and the failure is large
rather than graceful:

| | measured | these models | DFT |
|---|---|---|---|
| cyclopropane ¹³C | −3.15 | 5.5 | −4.8 |
| oxirane ¹³C | 40.94 | 38.1 | 36.0 |

Cyclopropane is the worst case in DELTA50 at ~8.7 ppm. Ring strain is an
electronic effect the graph only partly captures, and three-membered
rings are 3.9% of the training data. **If your molecule has a
three-membered ring, prefer DFT.** Two of 40 DELTA50 molecules exceed
5 ppm error, against eight of 40 for DFT, so outside that class these
models are the more reliable of the two.

Other limits worth knowing:

- Trained overwhelmingly on CDCl₃ and neat-liquid data. Solvent is not
  an input; strongly solvent-shifted protons (OH, NH) will be off.
- Exchangeable protons are largely unassigned in the training data and
  are not predicted reliably.
- Elements outside C, H, N, O, F, P, S, Cl, Br, I, Si, B fall into an
  "other" slot and get no element-specific head.
- No coupling constants. Shifts only.

## Provenance and licence

Trained on nmrshiftdb2 (nmrshiftdb2 Data License, an ODbL-based share-alike license). **The weights are distributed
under CC BY-SA 4.0**, not the package's MIT licence — redistributing
them or anything derived from them requires the same terms and credit to
nmrshiftdb2. See `LICENSE-MODELS` at the repository root.

No NonCommercial data went into them: 2DNMRGym and NP-MRD were kept out
of training deliberately, so there is no NonCommercial obligation.

Weights are stored at half precision, which costs 0.004 ppm on carbon
and halves the download; they are widened to single precision on load.

Rebuild with `examples/train_gnn.py --hold-out-delta50 --ignore-stereo`,
selecting on `C` or `H` — the two nuclei do not reach their best at the
same epoch.
