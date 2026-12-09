"""Train the delta-learning correction on top of scaled DFT shieldings.

The network predicts the *residual* between a measured shift and the
scaled DFT value, not the shift itself, so it inherits whatever the
quantum chemistry already got right -- ring strain and heavy-atom
neighbours being the cases the plain graph model demonstrably misses --
and only has to learn what the DFT protocol systematically gets wrong:
a fixed functional and basis, an approximate solvent model, and one
optimised geometry standing in for a conformer ensemble.

The baseline is printed before training. A correction that fails to
improve on the scaled shielding it started from has learned nothing
useful, and that is the number to judge it against -- not the plain
network, which is solving a different problem with far more data.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from rdkit import RDLogger

from nmrforge.ml.dataset import load_jsonl, parse_smiles, split_by_molecule
from nmrforge.ml.delta import (
    baseline_shifts,
    join_to_graphs,
    load_pairs,
    summarise_baseline,
)
from nmrforge.ml.features import ATOM_TYPES, featurize
from nmrforge.ml.model import ShiftGNN, masked_huber

RDLogger.DisableLog("rdApp.*")
NUCLEUS_OF = {"C": "13C", "H": "1H"}


def build(records, factors):
    """Graphs whose target is the residual, carrying the baseline along."""
    graphs, baselines = [], []
    for r in records:
        mol = parse_smiles(r.smiles)
        if mol is None:
            continue
        elements = {i: a.GetSymbol() for i, a in enumerate(mol.GetAtoms())}
        base = baseline_shifts(r, factors, elements)
        if not base:
            continue
        residual = {i: r.shifts[i] - v for i, v in base.items()}
        g = featurize(mol, residual)
        if g is None or not g.n_labelled:
            continue
        # the scaled DFT shift, per atom, NaN where there is none
        b = np.full(g.n_atoms, np.nan, dtype=np.float32)
        for i, v in base.items():
            b[i] = v
        graphs.append(g)
        baselines.append(b)
    return graphs, baselines


def collate(graphs, baselines, device):
    xs, eis, eas, ys, els, bs = [], [], [], [], [], []
    offset = 0
    for g, b in zip(graphs, baselines, strict=True):
        xs.append(torch.from_numpy(g.x))
        eis.append(torch.from_numpy(g.edge_index) + offset)
        eas.append(torch.from_numpy(g.edge_attr))
        ys.append(torch.from_numpy(g.target))
        els.append(torch.from_numpy(g.element))
        bs.append(torch.from_numpy(b))
        offset += g.n_atoms
    return (torch.cat(xs).to(device), torch.cat(eis, dim=1).to(device),
            torch.cat(eas).to(device), torch.cat(ys).to(device),
            torch.cat(els).to(device), torch.cat(bs).to(device))


def evaluate(model, graphs, baselines, device, batch_size):
    """Error of (baseline + predicted residual) against the measurement."""
    model.eval()
    per_element: dict[int, list] = {}
    with torch.no_grad():
        for i in range(0, len(graphs), batch_size):
            x, ei, ea, y, el, b = collate(graphs[i:i + batch_size],
                                          baselines[i:i + batch_size], device)
            pred = model(x, ei, ea, el)
            mask = torch.isfinite(y) & torch.isfinite(b)
            err = (pred[mask] - y[mask]).abs().cpu().numpy()
            for k, e in zip(el[mask].cpu().numpy(), err, strict=True):
                per_element.setdefault(int(k), []).append(float(e))
    return {ATOM_TYPES[k]: (float(np.mean(v)), len(v))
            for k, v in sorted(per_element.items())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=Path,
                    default=Path("data/delta_learning_set.json"))
    ap.add_argument("--graphs", type=Path,
                    default=Path("data/ml/nmrshiftdb_shifts.jsonl"))
    ap.add_argument("--factors", type=Path,
                    default=Path("src/nmrforge/data/fitted_scaling.json"))
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--select-on", default="C", choices=("C", "H"))
    ap.add_argument("--hold-out-delta50", action="store_true",
                    help="drop DELTA50's molecules, so the published "
                         "benchmark can judge this model too")
    ap.add_argument("--out", type=Path, default=Path("data/ml/delta_gnn.pt"))
    ap.add_argument("--seed", type=int, default=0,
                    help="seeds the weight initialisation; the shipped weights predate "
                         "this option, so they are reproduced by hash, not bit for bit")
    args = ap.parse_args(argv)
    torch.manual_seed(args.seed)

    if not args.pairs.exists():
        alt = args.pairs.with_suffix(".partial.json")
        if alt.exists():
            print(f"{args.pairs} not written yet; using {alt}", flush=True)
            args.pairs = alt
        else:
            print(f"no campaign output at {args.pairs}", file=sys.stderr)
            return 1

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    pairs, level = load_pairs(args.pairs)
    factors = json.loads(args.factors.read_text())["factors"]
    print(f"device: {device}\nDFT level: {level}", flush=True)

    records = {r.entry_id: r for r in load_jsonl(args.graphs)}
    joined, report = join_to_graphs(pairs, records)
    print(report, flush=True)
    if not joined:
        print("nothing joined; the campaign and the graph dataset do not "
              "share entries", file=sys.stderr)
        return 1

    cache: dict[str, dict[int, str]] = {}

    def elements(smiles):
        if smiles not in cache:
            m = parse_smiles(smiles)
            cache[smiles] = {i: a.GetSymbol() for i, a in enumerate(m.GetAtoms())}
        return cache[smiles]

    print("\nscaled DFT alone -- what the correction has to beat:")
    for el, (mae, n) in summarise_baseline(joined, factors, elements).items():
        print(f"  {NUCLEUS_OF.get(el, el):4s} MAE {mae:7.3f} ppm  ({n} atoms)")

    if args.hold_out_delta50:
        # 20 of DELTA50's 50 molecules were sampled into the campaign, so
        # without this the benchmark would be scoring recall again -- the
        # same trap the plain network needed guarding against.
        from nmrforge.ml.dataset import exclude_structures
        from nmrforge.validate import delta50 as d50

        joined, dropped = exclude_structures(
            joined, [m.smiles for m in d50.load_molecules().values()])
        print(f"held DELTA50 out: {dropped} molecules dropped, "
              f"{len(joined)} left", flush=True)

    split = split_by_molecule(joined, ignore_stereo=True)
    t0 = time.time()
    train = build(split.train, factors)
    val = build(split.val, factors)
    test = build(split.test, factors)
    print(f"\ngraphs: {len(train[0])} train / {len(val[0])} val / "
          f"{len(test[0])} test [{time.time() - t0:.0f} s]", flush=True)
    if not train[0]:
        print("no usable training graphs", file=sys.stderr)
        return 1

    model = ShiftGNN(width=args.width, depth=args.depth).to(device)
    # the residual is centred near zero and small, unlike a shift; give each
    # head its own spread so the heads do not start by predicting a shift
    centre, scale = {}, {}
    for k in range(len(ATOM_TYPES)):
        vals = np.concatenate([g.target[(g.element == k) & np.isfinite(g.target)]
                               for g in train[0]] or [np.array([])])
        if vals.size > 20:
            centre[k], scale[k] = float(vals.mean()), float(vals.std())
    model.set_standardisation(centre, scale)
    print("residual standardisation: " + ", ".join(
        f"{ATOM_TYPES[k]} {centre[k]:+.2f}+/-{scale[k]:.2f}" for k in sorted(centre)),
        flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    steps = args.epochs * max(1, len(train[0]) // args.batch_size + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
    best = float("inf")
    rng = np.random.default_rng(0)

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train[0]))
        total = n_batches = 0
        for i in range(0, len(order), args.batch_size):
            idx = order[i:i + args.batch_size]
            x, ei, ea, y, el, b = collate([train[0][j] for j in idx],
                                          [train[1][j] for j in idx], device)
            loss = masked_huber(model(x, ei, ea, el), y, delta=1.0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if sched.last_epoch < sched.total_steps - 1:
                sched.step()
            total += loss.item()
            n_batches += 1

        stats = evaluate(model, val[0], val[1], device, args.batch_size)
        summary = "  ".join(f"{k} {v[0]:.3f}" for k, v in stats.items()
                            if k in ("C", "H"))
        score = stats.get(args.select_on, (float("inf"), 0))[0]
        flag = ""
        if score < best:
            best = score
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "width": args.width,
                        "depth": args.depth, "centre": centre, "scale": scale,
                        "dft_level": level, "factors": factors,
                        "predicts": "residual against scaled DFT shielding"},
                       args.out)
            flag = "  *"
        print(f"  epoch {epoch:3d}  loss {total / max(1, n_batches):7.4f}   "
              f"val residual MAE  {summary}{flag}", flush=True)

    ckpt = torch.load(args.out, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    final = evaluate(model, test[0], test[1], device, args.batch_size)
    print("\n=== held-out test: DFT + learned correction ===")
    for el, (mae, n) in final.items():
        print(f"  {NUCLEUS_OF.get(el, el):4s} MAE {mae:7.3f} ppm   ({n} atoms)")
    Path(str(args.out) + ".json").write_text(json.dumps(
        {"test_mae": {k: v[0] for k, v in final.items()},
         "n_atoms": {k: v[1] for k, v in final.items()},
         "dft_level": level, "epochs": args.epochs}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
