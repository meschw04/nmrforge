"""Figures for the Supplementary Information.

Drawn with the main-figure helpers (same palette, automatic Title Case) and
written as PDFs into docs/paper/si/figures, where si.tex looks for them.
Each figure is skipped quietly if its input data are not there yet.

    NMRFORGE_PAPER_FIGURES=1 python examples/make_si_figures.py
"""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

os.environ["NMRFORGE_PAPER_FIGURES"] = "1"
sys.path.insert(0, str(Path(__file__).parent))

import make_figures as mf  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from make_figures import THEMES, figure, line, save, style  # noqa: E402

mf.PAPER_OUT = Path("docs/paper/si/figures")
DATA = Path("data")
T = THEMES["light"]
METHODS = (("gnn", "graph network"), ("dft", "DFT, fitted scaling"), ("delta", "DFT, learned correction"))


def draw_molecule(smiles, w=360, h=250):
    from matplotlib.image import imread
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D

    mol = Chem.RemoveHs(Chem.MolFromSmiles(smiles))
    drawer = rdMolDraw2D.MolDraw2DCairo(w, h)
    opts = drawer.drawOptions()
    opts.useBWAtomPalette()
    opts.setBackgroundColour((1, 1, 1, 1))
    opts.bondLineWidth = 2
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return imread(io.BytesIO(drawer.GetDrawingText()), format="png")


def classes(mol, shifts, element, carbon_bound=False):
    """Collapse per-atom shifts of one element to symmetry classes:
    (mean shift, atoms in the class), one entry per class with a shift."""
    from rdkit import Chem

    rank = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    size = {}
    for a in mol.GetAtoms():
        size[rank[a.GetIdx()]] = size.get(rank[a.GetIdx()], 0) + 1
    groups = {}
    for i, v in shifts.items():
        atom = mol.GetAtomWithIdx(int(i))
        if atom.GetSymbol() != element:
            continue
        if carbon_bound and atom.GetNeighbors()[0].GetSymbol() != "C":
            continue
        groups.setdefault(rank[int(i)], []).append(float(v))
    return sorted((float(np.mean(v)), size[k]) for k, v in groups.items())


# ------------------------------------------------------------------ S: DELTA50 errors
def delta50_errors():
    d = json.loads((DATA / "delta50_three_way.json").read_text())
    fig, axes = figure(T, w=7.2, h=3.8, ncols=2)
    rng = np.random.default_rng(0)
    for ax, nuc, label in zip(axes, ("13C", "1H"), ("¹³C", "¹H"), strict=True):
        style(ax, T)
        vals = [np.array(d[nuc][m]["errors_ppm"]) for m, _ in METHODS]
        vals = [np.abs(v) for v in vals]
        bp = ax.boxplot(vals, positions=range(3), widths=0.55, showfliers=False, patch_artist=True,
                        medianprops={"color": T["ink"], "linewidth": 2},
                        whiskerprops={"color": T["muted"]}, capprops={"color": T["muted"]})
        for k, (patch, v) in enumerate(zip(bp["boxes"], vals, strict=True)):
            col = T["series"][k]
            patch.set_facecolor(col)
            patch.set_alpha(0.22)
            patch.set_edgecolor(col)
            ax.scatter(k + rng.uniform(-0.17, 0.17, len(v)), v, s=9, color=col, alpha=0.75,
                       linewidth=0, zorder=3)
            ax.text(k, v.max() * 1.04, f"MAE {v.mean():.3g}",
                    ha="center", va="bottom", fontsize=7.5, color=T["ink2"])
        ax.set_xticks(range(3), ["Graph\nNetwork", "DFT,\nScaling", "DFT,\nCorrection"])
        ax.set_ylabel(f"{label} absolute error (ppm)")
        ax.set_ylim(0, max(v.max() for v in vals) * 1.15)
        ax.set_title(f"{label}, {d[nuc]['n_shifts']} resonances, {d[nuc]['n_molecules']} molecules",
                     loc="left", fontsize=9.5, color=T["ink"])
    fig.subplots_adjust(wspace=0.32)
    save(fig, "si_delta50_errors", "light")


# ------------------------------------------------------------------ S: field heat map
def field_heatmap():
    path = DATA / "field_sigma_sweep.json"
    if not path.exists():
        return
    d = json.loads(path.read_text())
    fields, sigmas = d["fields"], d["sigmas"]
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("ramp", ["#ffffff"] + T["ramp"])
    fig, axes = figure(T, w=9.6, h=3.6, ncols=2)
    for ax, key, label in zip(axes, ("twins", "non-twins"), ("Twin Pairs", "Non-Twin Pairs"),
                              strict=True):
        m = np.array([[d["sets"][key][str(s)][str(f)] for f in fields] for s in sigmas])
        im = ax.imshow(m, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i in range(len(sigmas)):
            for j in range(len(fields)):
                ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if m[i, j] > 0.55 else T["ink"])
        ax.set_xticks(range(len(fields)), [str(f) for f in fields])
        ax.set_yticks(range(len(sigmas)), ["0 (Perfect)"] + [f"{s:g}" for s in sigmas[1:]])
        ax.tick_params(labelsize=8.5, length=0, labelcolor=T["ink2"])
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_xlabel("spectrometer frequency (MHz)")
        if key == "twins":
            ax.set_ylabel("¹H prediction error σ (ppm)")
        else:
            ax.set_yticklabels([])
        ax.set_title(label, loc="left", fontsize=9.5, color=T["ink"])
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("JS divergence (bits)", color=T["ink2"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, length=0, labelcolor=T["ink2"])
    fig.subplots_adjust(wspace=0.06, right=0.88)
    save(fig, "si_field_heatmap", "light")


# ------------------------------------------------------------------ S: measured pairs
def mirror_sticks(ax, series, xlabel):
    """series: list of (classes, sign, color, measured?). Measured sticks are
    solid lines, predicted ones are thin lines ending in an open circle."""
    top = max((n for cls, *_ in series for _s, n in cls), default=1)
    for cls, sign, color, measured in series:
        for shift, n in cls:
            h = sign * n / top
            if measured:
                ax.vlines(shift, 0, h, color=color, linewidth=2.2, zorder=3)
            else:
                ax.vlines(shift, 0, 0.8 * h, color=color, linewidth=0.8, alpha=0.8, zorder=2)
                ax.scatter([shift], [0.8 * h], s=16, facecolors="white", edgecolors=color,
                           linewidths=1, zorder=4)
    allx = [s_ for cls, *_ in series for s_, _n in cls]
    pad = 0.06 * (max(allx) - min(allx)) + (0.3 if "¹H" in xlabel else 4)
    ax.set_xlim(max(allx) + pad, min(allx) - pad)
    ax.axhline(0, color=T["axis"], linewidth=1)
    ax.set_ylim(-1.15, 1.15)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlabel, fontsize=8.5)


def measured_pairs():
    import nmrforge as nf
    from nmrforge.ml.dataset import load_jsonl, parse_smiles

    d = json.loads((DATA / "measured_twins.json").read_text())["rows"]
    wanted = {r[k] for r in d for k in ("entry_a", "entry_b")}
    recs = {r.entry_id: r for r in load_jsonl(DATA / "ml/nmrshiftdb_shifts.jsonl")
            if r.entry_id in wanted}
    names = ["2-Isobutyl-4-methylthiazole / 5-Methyl Isomer", "2,3- / 3,4-Dichlorobenzyl Alcohol",
             "PCB 33 / PCB 18", "PCB 95 / PCB 87", "PCB 8 / PCB 7"]
    n = len(d)
    fig = plt.figure(figsize=(11, 2.3 * n + 0.6), dpi=200)
    fig.patch.set_facecolor("white")
    # molecule A on the left, its spectra against B's in the middle, B on the right,
    # the same layout as the main-text figures of twin pairs
    grid = fig.add_gridspec(n, 4, width_ratios=[0.8, 1.6, 1.3, 0.8], hspace=0.75, wspace=0.14,
                            top=0.95, bottom=0.06, left=0.01, right=0.99)
    for i, (row, name) in enumerate(zip(d, names, strict=True)):
        spec = {}
        for col, key, color in ((0, "a", T["series"][0]), (3, "b", T["series"][1])):
            ax = fig.add_subplot(grid[i, col])
            ax.imshow(draw_molecule(row[key], 300, 230))
            ax.set_axis_off()
            ax.set_title("A" if key == "a" else "B", fontsize=9, color=color, loc="left")
            rec = recs[row[f"entry_{key}"]]
            mol = parse_smiles(rec.smiles)
            p = nf.parameters(row[key], level="graph")
            pm = p.molecule.rdkit_mol
            spec[key] = {"13C": (classes(mol, rec.shifts.get("13C", {}), "C"),
                                 classes(pm, p.shifts, "C")),
                         "1H": (classes(mol, rec.shifts.get("1H", {}), "H", carbon_bound=True),
                                classes(pm, p.shifts, "H", carbon_bound=True))}
        for col, nuc, lab in ((1, "13C", "¹³C (ppm)"), (2, "1H", "¹H (ppm)")):
            ax = fig.add_subplot(grid[i, col])
            style(ax, T, grid_axis=None)
            series = []
            for key, sign, color in (("a", 1, T["series"][0]), ("b", -1, T["series"][1])):
                meas, pred = spec[key][nuc]
                series += [(meas, sign, color, True), (pred, sign, color, False)]
            mirror_sticks(ax, series, lab)
            if col == 1:
                ax.set_title(name, loc="left", fontsize=9, color=T["ink"])
    handles = [plt.Line2D([], [], color=T["ink2"], lw=2.2, label="measured"),
               plt.Line2D([], [], color=T["ink2"], lw=0.8, marker="o", markerfacecolor="white",
                          label="predicted, graph network"),
               plt.Line2D([], [], color=T["series"][0], lw=2.2, label="molecule A, up"),
               plt.Line2D([], [], color=T["series"][1], lw=2.2, label="molecule B, down")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.0))
    save(fig, "si_measured_pairs", "light")


# ------------------------------------------------------------------ S: dissimilar pairs, 1H
def dissimilar_1h(n=4):
    import nmrforge as nf
    from nmrforge.ml.dataset import load_jsonl, parse_smiles

    d = json.loads((DATA / "twin_dissimilar.json").read_text())["1.344"]["examples"][:n]
    wanted = {r[k] for r in d for k in ("id_a", "id_b")}
    recs = {r.entry_id: r for r in load_jsonl(DATA / "ml/nmrshiftdb_shifts.jsonl")
            if r.entry_id in wanted}
    fig = plt.figure(figsize=(9.6, 2.35 * n + 0.6), dpi=200)
    fig.patch.set_facecolor("white")
    grid = fig.add_gridspec(n, 3, width_ratios=[1, 1.7, 1], hspace=0.7, wspace=0.08,
                            top=0.95, bottom=0.08, left=0.02, right=0.98)
    for i, row in enumerate(d):
        series, worst = [], []
        for col, key, sign, color in ((0, "a", 1, T["series"][0]), (2, "b", -1, T["series"][1])):
            ax = fig.add_subplot(grid[i, col])
            ax.imshow(draw_molecule(row[key]))
            ax.set_axis_off()
            ax.set_title("A" if key == "a" else "B", fontsize=9, color=color, loc="left")
            p = nf.parameters(row[key], level="graph")
            pred = classes(p.molecule.rdkit_mol, p.shifts, "H", carbon_bound=True)
            series.append((pred, sign, color, False))
            rec = recs.get(row[f"id_{key}"])
            if rec is not None and rec.shifts.get("1H"):
                meas = classes(parse_smiles(rec.smiles), rec.shifts["1H"], "H", carbon_bound=True)
                if len(meas) == len(pred):          # only complete measured lists
                    series.append((meas, sign, color, True))
            worst.append(pred)
        ax = fig.add_subplot(grid[i, 1])
        style(ax, T, grid_axis=None)
        mirror_sticks(ax, series, "¹H (ppm)")
        pa, pb = (np.array([s_ for s_, _n in x]) for x in worst)
        gap = (f"Worst Peak {np.max(np.abs(np.sort(pa) - np.sort(pb))):.2f} ppm, Predicted"
               if len(pa) == len(pb) else f"{len(pa)} Against {len(pb)} ¹H Resonances")
        ax.set_title(f"{row['formula']}   {gap}", loc="left", fontsize=9, color=T["ink2"])
    handles = [plt.Line2D([], [], color=T["ink2"], lw=2.2, label="measured, where complete"),
               plt.Line2D([], [], color=T["ink2"], lw=0.8, marker="o", markerfacecolor="white",
                          label="predicted, graph network")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8.5)
    save(fig, "si_dissimilar_1h", "light")


# ------------------------------------------------------------------ S: skeleton share
def skeleton_share():
    d = json.loads((DATA / "twin_skeleton_split.json").read_text())
    xs = sorted(float(k) for k in d)
    key = {float(k): k for k in d}
    ys = [100 * d[key[x]]["different_skeleton"] / max(1, d[key[x]]["pairs"]) for x in xs]
    fig, (ax,) = figure(T, w=6.4, h=3.8)
    style(ax, T)
    line(ax, xs, ys, T["series"][0], T)
    for x, y in zip(xs, ys, strict=True):
        ax.annotate(f"{y:.0f}%\n({d[key[x]]['pairs']})", (x, y), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=7.5, color=T["ink2"])
    ax.set_ylim(0, 100)
    ax.set_xlim(0, 3.25)
    for x, lab in ((1.344, "graph network"), (2.226, "DFT, scaling")):
        ax.axvline(x, color=T["muted"], linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        ax.text(x, 97, f" {lab}", color=T["muted"], fontsize=8, ha="left", va="top")
    ax.set_xlabel("¹³C tolerance (ppm)")
    ax.set_ylabel("constitutional twin pairs (%)")
    save(fig, "si_skeleton_share", "light")


# ------------------------------------------------------------------ S: Tanimoto
def tanimoto():
    path = DATA / "twin_rates_by_mode.json"
    if not path.exists():
        print("twin_rates_by_mode.json not there yet, Tanimoto figure skipped")
        return
    d = json.loads(path.read_text())["tanimoto"]
    tw, nt = np.array(d["twins"]), np.array(d["non_twins_same_formula_and_count"])
    from scipy.stats import gaussian_kde

    def kde(v, bw=0.06):
        """Density on [0, 1], reflected at both ends so no mass leaks past them."""
        x = np.linspace(0, 1, 400)
        k = gaussian_kde(np.concatenate([v, -v, 2 - v]), bw_method=bw)
        return x, 3 * k(x)

    fig, (ax,) = figure(T, w=6.4, h=3.8)
    style(ax, T)
    peaks = []
    for v, col, lab in ((nt, T["series"][1], "same-formula non-twins"),
                        (tw, T["series"][0], "twin pairs")):
        x, y = kde(v)
        ax.fill_between(x, y, color=col, alpha=0.25, linewidth=0)
        ax.plot(x, y, color=col, linewidth=2)
        med = float(np.median(v))
        ax.plot([med, med], [0, np.interp(med, x, y)], color=col, linewidth=1.2, linestyle=(0, (3, 2)))
        peaks.append((x[np.argmax(y)], y.max(), col, f"{lab}\nn = {len(v):,}, median {med:.2f}"))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, max(p[1] for p in peaks) * 1.3)
    # each label beside its own curve's peak, on the side away from the other curve
    (x0, y0, c0, l0), (x1, y1, c1, l1) = peaks
    ax.text(x0 + 0.06, y0 * 1.02, l0, color=c0, fontsize=9, va="bottom", ha="left")
    ax.text(x1 - 0.06, y1 * 1.02, l1, color=c1, fontsize=9, va="bottom", ha="right")
    ax.set_xlabel("Tanimoto similarity (Morgan, radius 2)")
    ax.set_ylabel("density")
    save(fig, "si_tanimoto", "light")


def showcase_offsets():
    """Caryophyllene oxide HSQC and HMBC predicted from the structure, each
    assigned correlation joined to its measured position."""
    path = DATA / "showcase.json"
    if not path.exists():
        print("showcase.json not there yet, offsets figure skipped")
        return
    d = json.loads(path.read_text())["showcase"]
    t = T
    pred_c, meas_c = t["series"][0], t["series"][1]
    fig = plt.figure(figsize=(10.5, 4.6), dpi=200)
    fig.patch.set_facecolor(t["surface"])
    grid = fig.add_gridspec(1, 2, wspace=0.22, top=0.9, bottom=0.12, left=0.07, right=0.98)
    for k, (key, lab) in enumerate((("hsqc", "a  HSQC"), ("hmbc", "b  HMBC"))):
        ax = fig.add_subplot(grid[0, k])
        style(ax, t, grid_axis="both")
        p = d[key]
        mf._render2d(ax, p["x"], p["y"], p["i"], t, pred_c, (5.2, 0.6), (160, 10), 0.03, 1.5, n=420)
        disp = d["displacements"][key]
        for ph, pc, mh, mc in disp:
            ax.plot([ph, mh], [pc, mc], color=t["muted"], lw=0.8, zorder=3)
        m = d["measured"][key]
        ax.scatter([c[0] for c in m], [c[1] for c in m], marker="x", s=22, color=meas_c, lw=1.1, zorder=4)
        dh = np.median([abs(r[0] - r[2]) for r in disp])
        dc = np.median([abs(r[1] - r[3]) for r in disp])
        ax.set_title(f"median offset {dh:.2f} ppm ¹H, {dc:.1f} ppm ¹³C",
                     loc="right", fontsize=8.5, color=t["ink2"])
        ax.set_xlim(5.2, 0.6)
        ax.set_ylim(160, 10)
        ax.set_xlabel("¹H (ppm)")
        ax.set_ylabel("¹³C (ppm)")
        ax.set_title(lab, loc="left", fontsize=10.5, color=t["ink"])
        if key == "hsqc":   # its lower right is empty
            ax.plot([], [], color=pred_c, lw=1, label="predicted from structure")
            ax.scatter([], [], marker="x", color=meas_c, label="measured")
            ax.plot([], [], color=t["muted"], lw=0.8, label="shift error")
            mf.legend(ax, t, loc="lower right", fontsize=8.5)
    save(fig, "si_showcase_offsets", "light")


def main() -> int:
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    which = sys.argv[1:] or ["delta50", "field", "measured", "dissimilar", "skeleton", "tanimoto", "offsets"]
    jobs = {"delta50": delta50_errors, "field": field_heatmap, "measured": measured_pairs,
            "dissimilar": dissimilar_1h, "skeleton": skeleton_share, "tanimoto": tanimoto,
            "offsets": showcase_offsets}
    needs_shifts = {"measured", "dissimilar"}
    for name in which:
        if name in needs_shifts and not (DATA / "ml/nmrshiftdb_shifts.jsonl").exists():
            print(f"  {name} skipped: needs data/ml/nmrshiftdb_shifts.jsonl "
                  "(examples/extract_shifts.py)", flush=True)
            continue
        jobs[name]()
        print(f"  {name} done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
