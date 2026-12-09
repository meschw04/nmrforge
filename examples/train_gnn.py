"""Train the per-atom shift predictor on nmrshiftdb2.

This is rung zero of the learned ladder: structure in, shift out, no
quantum chemistry. It establishes what the graph alone is worth, which
is the baseline any delta-learning model has to beat to justify the DFT
it consumes.

    python examples/train_gnn.py --epochs 60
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

from nmrforge.ml.dataset import exclude_structures, load_jsonl, parse_smiles, split_by_molecule
from nmrforge.ml.features import ATOM_FEATURE_DIM, ATOM_TYPES, BOND_FEATURE_DIM, featurize
from nmrforge.ml.model import ShiftGNN, masked_huber

RDLogger.DisableLog("rdApp.*")
NUCLEUS_OF = {"C": "13C", "H": "1H"}


def build(records, nuclei):
    """Featurise once, up front: the graphs are small and reused every epoch."""
    graphs = []
    for r in records:
        mol = parse_smiles(r.smiles)
        if mol is None:
            continue
        merged: dict[int, float] = {}
        for nucleus in nuclei:
            merged.update(r.shifts.get(nucleus, {}))
        if not merged:
            continue
        g = featurize(mol, merged)
        if g is not None and g.n_labelled:
            graphs.append(g)
    return graphs


def collate(batch, device):
    """Concatenate graphs into one disconnected graph, offsetting edges."""
    xs, eis, eas, ys, els = [], [], [], [], []
    offset = 0
    for g in batch:
        xs.append(torch.from_numpy(g.x))
        eis.append(torch.from_numpy(g.edge_index) + offset)
        eas.append(torch.from_numpy(g.edge_attr))
        ys.append(torch.from_numpy(g.target))
        els.append(torch.from_numpy(g.element))
        offset += g.n_atoms
    return (torch.cat(xs).to(device), torch.cat(eis, dim=1).to(device),
            torch.cat(eas).to(device), torch.cat(ys).to(device),
            torch.cat(els).to(device))


def evaluate(model, graphs, device, batch_size):
    model.eval()
    per_element: dict[int, list] = {}
    with torch.no_grad():
        for i in range(0, len(graphs), batch_size):
            x, ei, ea, y, el = collate(graphs[i:i + batch_size], device)
            pred = model(x, ei, ea, el)
            mask = torch.isfinite(y)
            err = (pred[mask] - y[mask]).abs().cpu().numpy()
            for k, e in zip(el[mask].cpu().numpy(), err, strict=True):
                per_element.setdefault(int(k), []).append(float(e))
    return {ATOM_TYPES[k]: (float(np.mean(v)), len(v))
            for k, v in sorted(per_element.items())}


def _selection_score(stats, criterion: str, scale) -> float:
    """Which epoch counts as the best one.

    Carbon and proton do not peak together: with the full proton set in
    play, the epoch that minimises carbon error is not the epoch that
    minimises proton error, and selecting on carbon alone -- as this did
    -- quietly saves a worse proton model than the run actually reached.
    "balanced" compares each element against its own spread so that
    12 ppm of carbon and 0.3 ppm of proton mean the same thing.
    """
    if criterion in ("C", "H"):
        return stats.get(criterion, (float("inf"), 0))[0]
    parts = []
    for element, (mae, _n) in stats.items():
        k = ATOM_TYPES.index(element) if element in ATOM_TYPES else None
        spread = scale.get(k) if k is not None else None
        if spread:
            parts.append(mae / spread)
    return float(np.mean(parts)) if parts else float("inf")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/ml/nmrshiftdb_shifts.jsonl"))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, default=Path("data/ml/shift_gnn.pt"))
    ap.add_argument("--hold-out-delta50", action="store_true",
                    help="drop DELTA50's molecules from training, so the "
                         "published benchmark becomes a fair test set")
    ap.add_argument("--select-on", default="C", choices=("C", "H", "balanced"),
                    help="which validation error picks the saved epoch; "
                         "carbon and proton do not peak together")
    ap.add_argument("--ignore-stereo", action="store_true",
                    help="keep stereoisomers in the same split")
    ap.add_argument("--seed", type=int, default=0,
                    help="seeds the weight initialisation; the shipped weights predate "
                         "this option, so they are reproduced by hash, not bit for bit")
    args = ap.parse_args(argv)
    torch.manual_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)

    records = load_jsonl(args.data, limit=args.limit)
    print(f"{len(records)} records", flush=True)

    if args.hold_out_delta50:
        # 39 of DELTA50's 50 molecules also sit in nmrshiftdb2, so without
        # this the benchmark measures recall rather than generalisation.
        from nmrforge.validate import delta50 as d50

        records, dropped = exclude_structures(
            records, [m.smiles for m in d50.load_molecules().values()])
        print(f"held DELTA50 out of training: {dropped} records dropped, "
              f"{len(records)} left", flush=True)

    split = split_by_molecule(records, ignore_stereo=args.ignore_stereo)
    nuclei = ("13C", "1H")
    t0 = time.time()
    train = build(split.train, nuclei)
    val = build(split.val, nuclei)
    test = build(split.test, nuclei)
    print(f"graphs: {len(train)} train / {len(val)} val / {len(test)} test "
          f"[{time.time() - t0:.0f} s]", flush=True)
    print(f"labelled atoms: {sum(g.n_labelled for g in train)} train, "
          f"{sum(g.n_labelled for g in test)} test", flush=True)

    model = ShiftGNN(width=args.width, depth=args.depth).to(device)
    # standardise per element from the training set, so each head starts
    # centred on its own distribution instead of learning the offset
    centre, scale = {}, {}
    for k in range(len(ATOM_TYPES)):
        vals = np.concatenate([g.target[(g.element == k) & np.isfinite(g.target)]
                               for g in train] or [np.array([])])
        if vals.size > 20:
            centre[k], scale[k] = float(vals.mean()), float(vals.std())
    model.set_standardisation(centre, scale)
    print("standardisation: " + ", ".join(
        f"{ATOM_TYPES[k]} {centre[k]:.1f}+/-{scale[k]:.1f}" for k in sorted(centre)),
        flush=True)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * max(1, len(train) // args.batch_size + 1))
    best = float("inf")
    rng = np.random.default_rng(0)

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train))
        total = n_batches = 0
        for i in range(0, len(order), args.batch_size):
            batch = [train[j] for j in order[i:i + args.batch_size]]
            x, ei, ea, y, el = collate(batch, device)
            loss = masked_huber(model(x, ei, ea, el), y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if sched.last_epoch < sched.total_steps - 1:
                sched.step()
            total += loss.item()
            n_batches += 1
        stats = evaluate(model, val, device, args.batch_size)
        summary = "  ".join(f"{k} {v[0]:.3f}" for k, v in stats.items() if k in ("C", "H"))
        score = _selection_score(stats, args.select_on, scale)
        flag = ""
        if score < best:
            best = score
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "width": args.width,
                        "depth": args.depth, "centre": centre, "scale": scale,
                        "atom_feature_dim": ATOM_FEATURE_DIM,
                        "bond_feature_dim": BOND_FEATURE_DIM}, args.out)
            flag = "  *"
        print(f"  epoch {epoch:3d}  loss {total / max(1, n_batches):7.4f}   "
              f"val MAE  {summary}{flag}", flush=True)

    ckpt = torch.load(args.out, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    final = evaluate(model, test, device, args.batch_size)
    print("\n=== held-out test (split by structure) ===")
    for element, (mae, n) in final.items():
        nucleus = NUCLEUS_OF.get(element, element)
        print(f"  {nucleus:4s}  MAE {mae:7.3f} ppm   ({n} atoms)")
    Path(str(args.out) + ".json").write_text(json.dumps(
        {"test_mae": {k: v[0] for k, v in final.items()},
         "n_atoms": {k: v[1] for k, v in final.items()},
         "epochs": args.epochs, "width": args.width, "depth": args.depth}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
