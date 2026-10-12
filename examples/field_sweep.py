"""How distinguishing power depends on magnet strength.

Two sources of broadening compete, and they scale differently:

* **Instrumental**: a linewidth fixed in Hz, and J multiplets fixed in Hz,
  both shrink in ppm as the field rises. At low field multiplets spread
  across more of the spectrum and overlap, and second-order effects
  reshape them once shift differences approach J.
* **Prediction**: our 1H error is 0.134 ppm whatever the magnet. A
  predicted spectrum is really a distribution over spectra, and averaging
  over that uncertainty smears every line by the same number of ppm.

So the prediction is that field matters only where the instrumental term
is comparable to the prediction term -- for 1H, at benchtop fields -- and
that above that, a better magnet buys nothing because the forward map is
the limit. Running with and without the prediction term separates the
two.

The measure is Jensen-Shannon divergence in bits between the two spectra
normalised to unit area. It is the mutual information between which
molecule produced a spectrum and a single unit of its intensity: 1 bit is
fully distinguishable, 0 identical. KL divergence would be the other
obvious choice, and it is the wrong one here -- it is asymmetric, and
infinite as soon as one spectrum has intensity where the other has none,
which in the narrow-line limit is almost always.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from scipy.signal import fftconvolve

import nmrforge as nf
from nmrforge.ml.dataset import load_jsonl
from nmrforge.twins import find_twins

RDLogger.DisableLog("rdApp.*")

GRID = np.arange(-1.0, 14.0, 0.0002)          # ppm


def render(peaks, field_mhz: float, linewidth_hz: float, sigma_ppm: float):
    """A normalised 1H spectrum on the shared grid."""
    ppm = np.asarray(peaks.ppm_all()).ravel()
    inten = np.abs(np.asarray(peaks.intensities).real).ravel()
    keep = (ppm > GRID[0]) & (ppm < GRID[-1]) & (inten > 0)
    stick = np.zeros_like(GRID)
    np.add.at(stick, np.searchsorted(GRID, ppm[keep]), inten[keep])
    step = GRID[1] - GRID[0]
    # Lorentzian: FWHM fixed in Hz, so its width in ppm falls as 1/B0
    hwhm = 0.5 * linewidth_hz / field_mhz
    x = np.arange(-min(2000 * hwhm, 2.0), min(2000 * hwhm, 2.0) + step, step)
    kernel = hwhm / np.pi / (x * x + hwhm * hwhm)
    spec = fftconvolve(stick, kernel / kernel.sum(), mode="same")
    if sigma_ppm > 0:
        # prediction uncertainty: the same number of ppm at every field
        g = np.arange(-5 * sigma_ppm, 5 * sigma_ppm + step, step)
        gk = np.exp(-0.5 * (g / sigma_ppm) ** 2)
        spec = fftconvolve(spec, gk / gk.sum(), mode="same")
    spec = np.clip(spec, 0, None)
    total = spec.sum()
    return spec / total if total > 0 else spec


def js_bits(p, q) -> float:
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fields", type=float, nargs="+",
                    default=[43, 60, 80, 100, 200, 400, 600, 1200])
    ap.add_argument("--linewidth-hz", type=float, default=1.0)
    ap.add_argument("--sigma-ppm", type=float, default=0.134,
                    help="1H prediction error to fold in; ours on DELTA50")
    ap.add_argument("--sigmas", type=float, nargs="+", default=None,
                    help="sweep several prediction errors off one set of "
                         "simulations: at what forward-map accuracy does a "
                         "bigger magnet start to pay?")
    ap.add_argument("--threshold", type=float, default=1.344)
    ap.add_argument("--pairs", type=int, default=60)
    ap.add_argument("--max-protons", type=int, default=22)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data/field_sweep.json"))
    args = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).parent))
    from find_twins import build_corpus

    corpus = build_corpus(load_jsonl(Path("data/ml/nmrshiftdb_shifts.jsonl")))

    def n_h(smiles):
        m = Chem.MolFromSmiles(smiles)
        return sum(a.GetTotalNumHs() for a in m.GetAtoms()) if m else 999

    def distinct(a, b):
        return a.extra["inchikey"].split("-")[0] != b.extra["inchikey"].split("-")[0]

    twins = [p for p in find_twins(corpus, threshold=args.threshold,
                                   require_distinct=distinct)
             if n_h(p.a.smiles) <= args.max_protons]
    twins = twins[:args.pairs]

    # the baseline: same formula, same peak count, but NOT a 13C twin
    twin_keys = {(p.a.identifier, p.b.identifier) for p in twins}
    groups: dict[tuple, list] = {}
    for s in corpus:
        if n_h(s.smiles) <= args.max_protons:
            groups.setdefault((s.formula, s.n), []).append(s)
    rng = random.Random(args.seed)
    baseline = []
    pools = [g for g in groups.values() if len(g) >= 2]
    while pools and len(baseline) < len(twins):
        a, b = rng.sample(rng.choice(pools), 2)
        if (a.identifier, b.identifier) not in twin_keys and distinct(a, b):
            baseline.append((a, b))
    print(f"{len(twins)} 13C twin pairs and {len(baseline)} same-formula "
          f"non-twin pairs, at most {args.max_protons} protons", flush=True)

    params: dict[str, object] = {}
    peaks_cache: dict[tuple, object] = {}

    def spectrum(s, field):
        key = (s.identifier, field)
        if key not in peaks_cache:
            if s.identifier not in params:
                params[s.identifier] = nf.parameters(s.smiles, level="graph")
            peaks_cache[key] = nf.predict(s.smiles, "1h", params=params[s.identifier],
                                          field=field).peaks
        return peaks_cache[key]

    if args.sigmas:
        sweep = {"fields": args.fields, "sigmas": args.sigmas, "sets": {}}
        skipped = []
        for label, pairs in (("twins", [(p.a, p.b) for p in twins]),
                             ("non-twins", baseline)):
            grid = {str(sg): {str(f): [] for f in args.fields} for sg in args.sigmas}
            for a, b in pairs:
                # all fields or none: appending as it went left a pair that
                # failed part-way counted at some fields and not others
                try:
                    row = {}
                    for f in args.fields:
                        pa, pb = spectrum(a, f), spectrum(b, f)
                        for sg in args.sigmas:
                            row[(str(sg), str(f))] = js_bits(
                                render(pa, f, args.linewidth_hz, sg),
                                render(pb, f, args.linewidth_hz, sg))
                except Exception as exc:
                    print(f"  skipped a pair: {type(exc).__name__}"[:80])
                    skipped.append({"set": label, "a": a.smiles, "b": b.smiles,
                                    "error": f"{type(exc).__name__}: {exc}"[:200]})
                    continue
                for (sg, f), v in row.items():
                    grid[sg][f].append(v)
            sweep["sets"][label] = {sg: {f: float(np.median(v)) for f, v in row.items() if v}
                                    for sg, row in grid.items()}
            print(f"  {label} done", flush=True)
        print("\nmedian JS (bits), twins -- rows: prediction error, columns: field")
        print(f"{'sigma ppm':>10s} " + " ".join(f"{f:>7.0f}" for f in args.fields))
        for sg in args.sigmas:
            row = sweep["sets"]["twins"][str(sg)]
            print(f"{sg:10.3f} " + " ".join(f"{row[str(f)]:7.3f}" for f in args.fields))
        sweep["skipped"] = skipped
        args.out.write_text(json.dumps(sweep, indent=1))
        print(f"\nwritten {args.out}")
        return 0

    results = {"fields": args.fields, "linewidth_hz": args.linewidth_hz,
               "sigma_ppm": args.sigma_ppm, "sets": {}}
    for label, pairs in (("twins", [(p.a, p.b) for p in twins]),
                         ("non-twins", baseline)):
        table = {f: {"ideal": [], "ours": []} for f in args.fields}
        for k, (a, b) in enumerate(pairs):
            try:
                row = []
                for f in args.fields:
                    pa, pb = spectrum(a, f), spectrum(b, f)
                    for tag, sig in (("ideal", 0.0), ("ours", args.sigma_ppm)):
                        row.append((f, tag, js_bits(
                            render(pa, f, args.linewidth_hz, sig),
                            render(pb, f, args.linewidth_hz, sig))))
            except Exception as exc:        # a pair that will not simulate
                print(f"  skipped a pair: {type(exc).__name__}: {exc}"[:110])
                continue
            for f, tag, v in row:
                table[f][tag].append(v)
                continue
            if (k + 1) % 10 == 0:
                print(f"  {label}: {k + 1}/{len(pairs)}", flush=True)
        results["sets"][label] = {
            str(f): {t: {"median": float(np.median(v)), "q1": float(np.percentile(v, 25)),
                         "q3": float(np.percentile(v, 75)), "n": len(v)}
                     for t, v in d.items() if v}
            for f, d in table.items()}

    print("\nmedian Jensen-Shannon divergence, bits (1 = fully distinguishable)")
    print(f"{'field MHz':>10s} {'twins ideal':>12s} {'twins ours':>11s} "
          f"{'others ideal':>13s} {'others ours':>12s}")
    for f in args.fields:
        t = results["sets"]["twins"][str(f)]
        o = results["sets"]["non-twins"][str(f)]
        print(f"{f:10.0f} {t['ideal']['median']:12.3f} {t['ours']['median']:11.3f} "
              f"{o['ideal']['median']:13.3f} {o['ours']['median']:12.3f}")

    args.out.write_text(json.dumps(results, indent=1))
    print(f"\nwritten {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
