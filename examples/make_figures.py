"""Figures for the isospectrality study, drawn for light and dark surfaces.

Colours are the validated categorical slots (in fixed order, never
cycled) and a single-hue blue ramp for anything ordered. Every figure is
written twice, ``*_light.png`` and ``*_dark.png``, so a page can follow
the reader's theme; the dark set is its own validated steps, not an
inversion of the light one.
"""

from __future__ import annotations

import json
import os
import sys
from math import sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

OUT = Path("docs/figures")
DATA = Path("data")

THEMES = {
    "light": dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", muted="#898781",
                  grid="#e1e0d9", axis="#c3c2b7",
                  series=["#2a78d6", "#eb6834", "#1baf7a", "#eda100"],
                  ramp=["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf",
                        "#184f95", "#0d366b"]),
    "dark": dict(surface="#1a1a19", ink="#ffffff", ink2="#c3c2b7", muted="#898781",
                 grid="#2c2c2a", axis="#383835",
                 series=["#3987e5", "#d95926", "#199e70", "#c98500"],
                 ramp=["#1b2533", "#104281", "#1c5cab", "#2a78d6", "#5598e7",
                       "#86b6ef", "#cde2fb"]),
}


def _luminance(rgb):
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast(rgb, hex_ink):
    """WCAG contrast ratio between a cell colour and an ink."""
    ink = [int(hex_ink[k:k + 2], 16) / 255 for k in (1, 3, 5)]
    a, b = sorted((_luminance(rgb), _luminance(ink)), reverse=True)
    return (a + 0.05) / (b + 0.05)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * max(0, c - h), 100 * min(1, c + h))


def style(ax, t, *, grid_axis="y"):
    ax.set_facecolor(t["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t["axis"])
        ax.spines[side].set_linewidth(1)
    ax.tick_params(colors=t["muted"], labelcolor=t["ink2"], labelsize=9, length=0, pad=6)
    if grid_axis:
        ax.grid(axis=grid_axis, color=t["grid"], linewidth=1, linestyle="-")
        ax.set_axisbelow(True)
    ax.xaxis.label.set_color(t["ink2"])
    ax.yaxis.label.set_color(t["ink2"])


def figure(t, w=7.2, h=4.2, ncols=1, sharey=False):
    fig, axes = plt.subplots(1, ncols, figsize=(w, h), sharey=sharey, dpi=200)
    fig.patch.set_facecolor(t["surface"])
    return fig, (axes if ncols > 1 else [axes])


PAPER = os.environ.get("NMRFORGE_PAPER_FIGURES") == "1"
PAPER_OUT = Path("docs/paper/manuscript/figures")


def title(fig, t, text, sub=None):
    if PAPER:
        return
    fig.text(0.012, 0.975, text, ha="left", va="top", fontsize=12.5,
             fontweight="semibold", color=t["ink"])
    if sub:
        # a fixed distance below the title, not a fraction of the figure,
        # so tall figures do not push the subtitle away from its heading
        fig.text(0.012, 0.975 - 0.27 / fig.get_figheight(), sub, ha="left", va="top",
                 fontsize=9.5, color=t["ink2"])


SMALL_WORDS = {"a", "an", "the", "and", "or", "nor", "of", "in", "on", "at", "to", "for", "by",
               "as", "vs", "per", "via", "but"}
KEEP = {"ppm", "n", "nmrshiftdb2", "bits", "nmrforge", "s", "d", "t", "q"}


def title_case(text: str) -> str:
    """Title Case for figure text: capitalise words of four or more letters and
    any first word, leave short function words, units, isotopes and names alone."""
    import re

    def fix_line(line_):
        words = list(re.finditer(r"[A-Za-z][A-Za-z0-9]*", line_))
        out, last = [], 0
        # a leading lowercase panel letter ("d  HSQC") stays as it is
        first = 1 if words and re.match(r"[a-z]\s", line_) else 0
        for k, m in enumerate(words):
            w = m.group(0)
            if k < first:
                pass
            elif w.isalpha() and w.islower() and w not in KEEP and (k == first or w not in SMALL_WORDS):
                w = w[0].upper() + w[1:]
            out += [line_[last:m.start()], w]
            last = m.end()
        return "".join(out) + line_[last:]

    return "\n".join(fix_line(x) for x in text.split("\n"))


def _title_case_figure(fig):
    for ax in fig.axes:
        ax.set_xlabel(title_case(ax.get_xlabel()))
        ax.set_ylabel(title_case(ax.get_ylabel()))
        for txt in (ax.title, ax._left_title, ax._right_title):   # keeps font and colour
            if txt.get_text():
                txt.set_text(title_case(txt.get_text()))
        leg = ax.get_legend()
        if leg is not None:
            for txt in leg.get_texts():
                txt.set_text(title_case(txt.get_text()))
            if leg.get_title() is not None:
                leg.get_title().set_text(title_case(leg.get_title().get_text()))
        for txt in ax.texts:
            txt.set_text(title_case(txt.get_text()))
    for leg in fig.legends:
        for txt in leg.get_texts():
            txt.set_text(title_case(txt.get_text()))


def save(fig, name, theme):
    _title_case_figure(fig)
    if PAPER:
        PAPER_OUT.mkdir(parents=True, exist_ok=True)
        fig.savefig(PAPER_OUT / f"{name}.pdf", facecolor="white", bbox_inches="tight",
                    pad_inches=0.05)
        plt.close(fig)
        return
    fig.savefig(OUT / f"{name}_{theme}.png", facecolor=fig.get_facecolor(),
                bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def line(ax, x, y, color, t, **kw):
    ax.plot(x, y, color=color, linewidth=2, solid_capstyle="round",
            solid_joinstyle="round", marker="o", markersize=6.5,
            markerfacecolor=color, markeredgecolor=t["surface"], markeredgewidth=1.6,
            zorder=3, **kw)


def legend(ax, t, **kw):
    leg = ax.legend(**{"frameon": False, "fontsize": 9, "numpoints": 1, "handlelength": 1.8, **kw})
    for h in leg.legend_handles:
        if hasattr(h, "set_markeredgecolor"):
            h.set_markeredgecolor(h.get_color())
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])
    if leg.get_title():
        leg.get_title().set_color(t["ink2"])
    return leg


def ref_line_low(ax, x, label, t):
    """A reference line labelled just above the axis, clear of the data."""
    ax.axvline(x, color=t["muted"], linewidth=1, zorder=1)
    lo, hi = ax.get_ylim()
    ax.text(x, lo + 0.03 * (hi - lo), f" {label}", color=t["muted"],
            fontsize=8.5, ha="left", va="bottom")


def ref_line(ax, x, label, t, ymax_frac=0.97):
    ax.axvline(x, color=t["muted"], linewidth=1, zorder=1)
    ax.text(x, ax.get_ylim()[1] * ymax_frac, f" {label}", color=t["muted"],
            fontsize=8.5, ha="left", va="top")


# ------------------------------------------------------------------ 1
def twin_rate(t, theme):
    nmr = json.loads((DATA / "twins_nmrshiftdb.json").read_text())
    qm9 = json.loads((DATA / "twins_qm9.json").read_text())
    fig, (ax,) = figure(t)
    style(ax, t)
    for data, color, label in ((nmr, t["series"][0], "nmrshiftdb2, measured ¹³C"),
                               (qm9, t["series"][1], "QM9, predicted ¹³C")):
        xs = sorted(float(k) for k in data["levels"])
        ys = [100 * data["levels"][str(x) if str(x) in data["levels"] else f"{x}"]["molecules"]
              / data["corpus"] for x in xs]
        line(ax, xs, ys, color, t, label=label)
        ax.annotate(label.split(",")[0], (xs[-1], ys[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=t["ink2"])
    ax.set_xlabel("worst-peak tolerance, ¹³C (ppm)")
    ax.set_ylabel("molecules with a twin (%)")
    ax.set_ylim(bottom=0)
    ax.set_xlim(0, 3.45)
    ref_line_low(ax, 1.344, "graph network error", t)
    ref_line_low(ax, 2.226, "DFT + scaling error", t)
    legend(ax, t, loc="upper left")
    title(fig, t, "How Often a ¹³C Spectrum Has a Twin",
          "Same Formula, Every Resonance Within the Tolerance")
    fig.subplots_adjust(top=0.84)
    save(fig, "01_twin_rate", theme)


# ------------------------------------------------------------------ 2
def skeleton_share(t, theme):
    d = json.loads((DATA / "twin_skeleton_split.json").read_text())
    xs = sorted(float(k) for k in d)
    ys = [100 * d[str(x)]["different_skeleton"] / max(1, d[str(x)]["pairs"]) for x in xs]
    fig, (ax,) = figure(t)
    style(ax, t)
    line(ax, xs, ys, t["series"][0], t)
    for x, y in zip(xs, ys, strict=True):
        if x in (0.1, 1.344, 2.226, 3.0):
            ax.annotate(f"{y:.0f}%", (x, y), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=9, color=t["ink2"])
    ax.set_ylim(0, 100)
    ax.set_xlim(0, 3.2)
    ax.set_xlabel("worst-peak tolerance, ¹³C (ppm)")
    ax.set_ylabel("twins with a different skeleton (%)")
    ref_line(ax, 1.344, "graph network error", t)
    ref_line(ax, 2.226, "DFT + scaling error", t, 0.9)
    title(fig, t, "Looser Matching Finds More Constitutional Twins",
          "Measured nmrshiftdb2 Spectra, the Rest Are Stereoisomers or Tautomers")
    fig.subplots_adjust(top=0.84)
    save(fig, "02_skeleton_share", theme)


# ------------------------------------------------------------------ 3
def power_by_size(t, theme):
    raw = json.loads((DATA / "twins_geom_1p344.json").read_text())["by_size"]
    d = {b: {**v, "pairs": v["pairs_scored"]} for b, v in raw.items()
         if v.get("pairs_scored", 0) >= 10}
    bins = [b for b in ("1-4", "5-7", "8-10", "11-14", "15-20", "21-30", "31+") if b in d]
    x = np.arange(len(bins))
    rates = DATA / "twin_rates_by_mode.json"
    if rates.exists():
        fig, (a0, ax) = figure(t, w=11.5, h=4.4, ncols=2)
        style(a0, t)
        r = json.loads(rates.read_text())["mode_rate_by_size"]
        sb = [b for b in ("8-10", "11-14", "15-20", "21-30") if b in r]  # the bins of panel b
        names0 = {"13C": "¹³C alone", "1H": "+ ¹H", "hsqc": "+ HSQC", "cosy": "+ COSY", "hmbc": "+ HMBC"}
        colors0 = [t["muted"]] + t["series"]
        for k, (key, label) in enumerate(names0.items()):
            ys = [r[b][key] for b in sb]
            line(a0, np.arange(len(sb)), ys, colors0[k], t, label=label)
            lo_hi = [wilson(round(r[b][key] * r[b]["molecules"] / 100), r[b]["molecules"]) for b in sb]
            a0.fill_between(np.arange(len(sb)), [a for a, _ in lo_hi], [b for _, b in lo_hi],
                            color=colors0[k], alpha=0.10, linewidth=0, zorder=1)
        a0.set_xticks(np.arange(len(sb)), [f"{b}\nn={r[b]['molecules']:,}" for b in sb])
        a0.set_xlabel("distinct ¹³C resonances per molecule")
        a0.set_ylabel("molecules with a twin (%)")
        a0.set_ylim(bottom=0)
        legend(a0, t, loc="upper left", fontsize=8)
        a0.set_title("a  How Often a Molecule Has a Twin", loc="left", fontsize=10, color=t["ink"])
        ax.set_title("b  Share of Twins Each Experiment Separates", loc="left", fontsize=10, color=t["ink"])
    else:
        fig, (ax,) = figure(t, h=4.4)
    style(ax, t)
    names = {"1H": "¹H", "hsqc": "HSQC", "cosy": "COSY", "hmbc": "HMBC"}
    for k, (key, label) in enumerate(names.items()):
        ys = [d[b][key] for b in bins]
        line(ax, x, ys, t["series"][k], t, label=label)
        lo_hi = [wilson(round(d[b][key] * d[b]["pairs"] / 100), d[b]["pairs"]) for b in bins]
        ax.fill_between(x, [a for a, _ in lo_hi], [b for _, b in lo_hi],
                        color=t["series"][k], alpha=0.10, linewidth=0, zorder=1)
    ax.set_xticks(x, [f"{b}\nn={d[b]['pairs']}" for b in bins])
    ax.set_xlabel("distinct ¹³C resonances per molecule")
    ax.set_ylabel("¹³C twins separated (%)")
    ax.set_ylim(40, 100)
    ax.set_xlim(-0.3, len(bins) - 0.7)
    if not rates.exists():
        legend(ax, t, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    title(fig, t, "HMBC Separates Constitutional Twins at Every Size",
          "GEOM-Drug at 1.344 ppm, Bands Are 95% Wilson Intervals")
    fig.subplots_adjust(top=0.84, wspace=0.28)
    save(fig, "03_power_by_size", theme)


# ------------------------------------------------------------------ 4
def chemistry_heatmap(t, theme):
    d = {k: v for k, v in json.loads((DATA / "twins_geom_1p344.json").read_text())
         ["by_chemistry"].items() if k != "other"}
    rows = sorted(d, key=lambda r: -d[r]["hmbc"])
    cols = [("1H", "¹H"), ("hsqc", "HSQC"), ("cosy", "COSY"), ("hmbc", "HMBC")]
    m = np.array([[d[r][c] for c, _ in cols] for r in rows])
    cmap = LinearSegmentedColormap.from_list("ramp", t["ramp"])
    fig, (ax,) = figure(t, w=6.4, h=4.3)
    style(ax, t, grid_axis=None)
    # every value lies between ~50 and 100, so a 0-100 scale bunches the
    # cells in mid-ramp; start at 40 to spread them
    lo = 40
    ax.imshow(m, cmap=cmap, vmin=lo, vmax=100, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            # pick ink from the cell as rendered, not from the value: the
            # ramp runs opposite ways in the two themes
            # Whichever ink has the higher WCAG contrast. A threshold on
            # gamma-encoded brightness put dark ink on mid-blue cells.
            ink = max(("#0b0b0b", "#ffffff"),
                      key=lambda c: contrast(cmap(max(0.0, (m[i, j] - lo) / (100 - lo)))[:3], c))
            ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=9.5,
                    color=ink)
    ax.set_xticks(range(len(cols)), [c for _, c in cols])
    ax.set_yticks(range(len(rows)), [f"{r}  (n={d[r]['pairs']})" for r in rows])
    ax.tick_params(axis="x", top=True, bottom=False, labeltop=True, labelbottom=False)
    for s in ax.spines.values():
        s.set_visible(False)
    # a hairline of surface between cells
    for k in range(1, m.shape[0]):
        ax.axhline(k - 0.5, color=t["surface"], linewidth=2)
    for k in range(1, m.shape[1]):
        ax.axvline(k - 0.5, color=t["surface"], linewidth=2)
    title(fig, t, "HMBC Leads in Every Chemistry",
          "GEOM-Drug Constitutional Twins at 1.344 ppm")
    fig.subplots_adjust(top=0.80)
    save(fig, "04_power_by_chemistry", theme)


# ------------------------------------------------------------------ 5
def nitrogen(t, theme):
    lo = json.loads((DATA / "twin_nitrogen_tol9.json").read_text())["rows"]
    hi = json.loads((DATA / "twin_nitrogen_tol4.json").read_text())["rows"]
    combos = [("hmbc", "HMBC"), ("1H + hsqc + cosy + hmbc", "all ¹H/¹³C modes"),
              ("hmbc + hsqc15n", "HMBC + ¹⁵N-HSQC"), ("hmbc + 15N", "HMBC + 1D ¹⁵N")]
    fig, (ax,) = figure(t, h=3.9)
    style(ax, t, grid_axis="x")
    for k, (field, label, color) in enumerate((("n_containing_pct", "all nitrogen-containing", t["series"][0]),
                                               ("amide_pct", "amides only (n = 20)", t["series"][1]))):
        for i, (key, _) in enumerate(combos):
            y = i + (0.16 if k == 0 else -0.16)
            a, b = lo[key][field], hi[key][field]
            ax.plot([a, b], [y, y], color=color, linewidth=2, solid_capstyle="round", zorder=2)
            ax.plot([a, b], [y, y], "o", color=color, markersize=6.5,
                    markeredgecolor=t["surface"], markeredgewidth=1.6, zorder=3,
                    label=label if i == 0 else None)
    ax.set_yticks(range(len(combos)), [c for _, c in combos])
    ax.set_xlim(0, 100)
    ax.set_xlabel("¹³C twins broken (%); each span runs from ¹⁵N error 9.2 to 4.0 ppm")
    legend(ax, t, loc="upper left")
    title(fig, t, "Adding ¹⁵N to Nitrogen-Containing Twins",
          "Span Reflects How Well ¹⁵N Is Predicted")
    fig.subplots_adjust(top=0.82, left=0.24)
    save(fig, "05_nitrogen", theme)


# ------------------------------------------------------------------ 6
def field_sweep(t, theme):
    d = json.loads((DATA / "field_sweep.json").read_text())
    fields = d["fields"]
    fig, axes = figure(t, w=8.4, h=4.0, ncols=2, sharey=True)
    for ax, tag, name in ((axes[0], "ideal", "perfect forward map"),
                          (axes[1], "ours", f"our forward map (¹H error {d['sigma_ppm']} ppm)")):
        style(ax, t)
        for k, (label, key) in enumerate((("¹³C twins", "twins"),
                                          ("other same-formula pairs", "non-twins"))):
            rows = [d["sets"][key][str(float(f))] if str(float(f)) in d["sets"][key]
                    else d["sets"][key][str(f)] for f in fields]
            med = [r[tag]["median"] for r in rows]
            ax.fill_between(fields, [r[tag]["q1"] for r in rows], [r[tag]["q3"] for r in rows],
                            color=t["series"][k], alpha=0.12, linewidth=0)
            line(ax, fields, med, t["series"][k], t, label=label)
        ax.set_xscale("log")
        shown = [f for f in fields if f != 80]
        ax.set_xticks(shown, [f"{f:g}" for f in shown])
        ax.minorticks_off()
        ax.set_ylim(0, 1)
        ax.set_xlabel("¹H frequency (MHz)")
        ax.set_title(name, fontsize=9.5, color=t["ink2"], loc="left")
    axes[0].set_ylabel("Jensen–Shannon divergence (bits)")
    legend(axes[1], t, loc="upper left")
    title(fig, t, "A Bigger Magnet Helps Only With Small Prediction Error",
          "Median Over Pairs With Interquartile Band, 1 Bit Is Fully Distinguishable")
    fig.subplots_adjust(top=0.80, wspace=0.08)
    save(fig, "06_field_sweep", theme)


# ------------------------------------------------------------------ 7
def sigma_sweep(t, theme):
    path = DATA / "field_sigma_sweep.json"
    if not path.exists():
        return False
    d = json.loads(path.read_text())
    fields, sigmas = d["fields"], d["sigmas"]
    ramp = t["ramp"][1:] if theme == "light" else t["ramp"][1:]
    fig, (ax,) = figure(t)
    style(ax, t)
    for k, sg in enumerate(sigmas):
        row = d["sets"]["twins"][str(sg)]
        color = ramp[min(len(ramp) - 1, k)]
        ys = [row[str(f)] for f in fields]
        line(ax, fields, ys, color, t)
        ax.annotate("perfect" if sg == 0 else f"{sg:g} ppm", (fields[-1], ys[-1]), xytext=(7, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=t["ink2"])
    ax.set_xscale("log")
    shown = [f for f in fields if f != 80]
    ax.set_xticks(shown, [f"{f:g}" for f in shown])
    ax.minorticks_off()
    ax.set_ylim(0, max(0.68, ax.get_ylim()[1]))
    ax.set_xlim(fields[0] * 0.9, fields[-1] * 1.6)
    ax.set_xlabel("spectrometer frequency (MHz)")
    ax.set_ylabel("JS divergence (bits)")
    ax.text(fields[-1] * 1.08, ax.get_ylim()[1] * 1.0, "¹H error", fontsize=8.5,
            color=t["muted"], ha="left", va="top")
    title(fig, t, "Prediction Accuracy Needed Before the Magnet Matters",
          "Median Jensen–Shannon Divergence Between ¹H Spectra of ¹³C Twins")
    fig.subplots_adjust(top=0.84)
    save(fig, "07_sigma_sweep", theme)
    return True


# ------------------------------------------------------------------ 8, 9
def residues(t, theme):
    d = json.loads((DATA / "residue_confusion.json").read_text())
    exps = d["experiments"]
    order = sorted(exps, key=lambda e: exps[e]["accuracy"])
    fig, (ax,) = figure(t, h=4.2)
    style(ax, t, grid_axis="x")
    vals = [100 * exps[e]["accuracy"] for e in order]
    ax.barh(range(len(order)), vals, height=0.52, color=t["series"][0], zorder=2)
    for i, v in enumerate(vals):
        ax.text(v + 1.2, i, f"{v:.0f}%", va="center", fontsize=9, color=t["ink2"])
    ax.axvline(5, color=t["muted"], linewidth=1, zorder=1)
    ax.set_ylim(-1.1, len(order) - 0.5)
    ax.text(5.6, -0.95, "chance, 1 in 20", color=t["muted"], fontsize=8.5, va="bottom")
    ax.set_yticks(range(len(order)),
                  [o.replace("13C", "¹³C").replace("15N", "¹⁵N").replace("1H", "¹H")
                   for o in order])
    ax.set_xlim(0, 100)
    ax.set_xlabel("residue type identified correctly (%)")
    title(fig, t, "Experiments That Tell Amino-Acid Fragments Apart",
          "Pooled BMRB Shift Distributions, All Twenty Weighted Equally")
    fig.subplots_adjust(top=0.84, left=0.2)
    save(fig, "08_residue_accuracy", theme)

    res = d["residues"]
    one = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
           "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
           "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
           "TYR": "Y", "VAL": "V"}
    m = np.array(exps["HNCACB"]["matrix"]) * 100
    cmap = LinearSegmentedColormap.from_list("ramp", t["ramp"])
    fig, (ax,) = figure(t, w=6.4, h=6.0)
    style(ax, t, grid_axis=None)
    im = ax.imshow(m, cmap=cmap, vmin=0, vmax=100)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=t["muted"], labelcolor=t["ink2"], labelsize=8.5, length=0)
    cb.set_label("% of the row", color=t["ink2"], fontsize=9)
    ax.set_xticks(range(20), [one[r] for r in res], fontsize=8.5)
    ax.set_yticks(range(20), [f"{r} {one[r]}" for r in res], fontsize=8.5)
    ax.set_xlabel("assigned as")
    ax.set_ylabel("true fragment")
    for s in ax.spines.values():
        s.set_visible(False)
    title(fig, t, "Where HNCACB Confuses Fragments",
          "Rows Are True Fragment Types, Columns the Most Likely Assignment")
    fig.subplots_adjust(top=0.88)
    save(fig, "09_residue_confusion_hncacb", theme)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    skipped = set()
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    for theme, t in THEMES.items():
        if PAPER and theme != "light":
            continue
        twin_rate(t, theme)
        skeleton_share(t, theme)
        power_by_size(t, theme)
        chemistry_heatmap(t, theme)
        field_sweep(t, theme)
        done = sigma_sweep(t, theme)
        residues(t, theme)
        if (DATA / "ml/nmrshiftdb_shifts.jsonl").exists():
            dissimilar_pairs(t, theme)
        else:
            skipped.add("10 (needs data/ml/nmrshiftdb_shifts.jsonl from examples/extract_shifts.py)")
        robustness(t, theme)
        stereo_noise(t, theme)
        pipeline_figure(t, theme)
        showcase_figure(t, theme)
        rate_and_skeleton(t, theme)
        near_misses(t, theme)
    if not done:
        skipped.add("07 (sigma sweep not finished)")
    print(f"figures written to {OUT}/"
          + "".join(f"\n  skipped figure {s}" for s in sorted(skipped)))
    return 0




# ------------------------------------------------------------------ 10
def dissimilar_pairs(t, theme, n=4):
    """Unlike structures, near-identical measured 13C, as a mirror plot."""
    import io

    from matplotlib.image import imread
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D

    d = json.loads((DATA / "twin_dissimilar.json").read_text())["1.344"]["examples"][:n]
    from nmrforge.core.conformers import fast_exchange_groups
    from nmrforge.ml.dataset import load_jsonl, parse_smiles

    wanted = {row[k] for row in d for k in ("id_a", "id_b")}
    records = {r.entry_id: r for r in load_jsonl(DATA / "ml/nmrshiftdb_shifts.jsonl")
               if r.entry_id in wanted}

    def resonances(entry):
        """Measured 13C: (shift, equivalent carbons, attached protons) per resonance."""
        rec = records[entry]
        mol = parse_smiles(rec.smiles)
        rep = {a: g[0] for g in fast_exchange_groups(mol) for a in g}
        groups = {}
        for i, v in rec.shifts["13C"].items():
            groups.setdefault(rep.get(int(i), int(i)), []).append((int(i), float(v)))
        out = []
        for cls in groups.values():
            atom = mol.GetAtomWithIdx(cls[0][0])
            n_equiv = sum(1 for a in range(mol.GetNumAtoms()) if rep.get(a, a) == rep.get(atom.GetIdx(), atom.GetIdx()))
            n_h = sum(1 for nb in atom.GetNeighbors() if nb.GetSymbol() == "H")
            out.append((float(np.mean([v for _i, v in cls])), n_equiv, n_h))
        return out

    def draw(smiles):
        mol = Chem.RemoveHs(Chem.MolFromSmiles(smiles))
        drawer = rdMolDraw2D.MolDraw2DCairo(360, 260)
        opts = drawer.drawOptions()
        # black-and-white atoms: CPK blue and green would compete with the
        # two series colours that say which molecule is which
        opts.useBWAtomPalette()
        if theme == "dark":
            rdMolDraw2D.SetDarkMode(opts)
            opts.updateAtomPalette({k: (1.0, 1.0, 1.0) for k in range(1, 119)})
        opts.setBackgroundColour(tuple(int(t["surface"][i:i + 2], 16) / 255 for i in (1, 3, 5)) + (1,))
        opts.bondLineWidth = 2
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        return imread(io.BytesIO(drawer.GetDrawingText()), format="png")

    fig = plt.figure(figsize=(9.6, 2.35 * n + 0.9), dpi=200)
    fig.patch.set_facecolor(t["surface"])
    grid = fig.add_gridspec(n, 3, width_ratios=[1, 1.7, 1], hspace=0.55, wspace=0.08,
                            top=1 - 1.25 / (2.35 * n + 0.9), bottom=0.05, left=0.02, right=0.98)
    for i, row in enumerate(d):
        for col, key, color in ((0, "a", t["series"][0]), (2, "b", t["series"][1])):
            ax = fig.add_subplot(grid[i, col])
            ax.imshow(draw(row[key]))
            ax.set_axis_off()
            ax.add_patch(plt.Rectangle((0.02, 0.9), 0.05, 0.06, transform=ax.transAxes,
                                       color=color, clip_on=False))
        ax = fig.add_subplot(grid[i, 1])
        style(ax, t, grid_axis=None)
        res = {key: resonances(row[f"id_{key}"]) for key in ("a", "b")}
        top = max(n for key in res for _s, n, _h in res[key])
        allx = [s_ for key in res for s_, _n, _h in res[key]]
        min_gap = 0.022 * (max(allx) - min(allx) + 16)   # label width in ppm, roughly
        for key, sign, color in (("a", 1, t["series"][0]), ("b", -1, t["series"][1])):
            last, level = None, 0
            for shift, n, n_h in sorted(res[key]):
                h = sign * n / top
                ax.vlines(shift, 0, h, color=color, linewidth=2)
                # stagger labels of peaks closer than a label's width
                level = level + 1 if last is not None and shift - last < min_gap else 0
                last = shift
                ax.text(shift, h + sign * (0.06 + 0.16 * (level % 2)), "sdtq"[int(n_h)],
                        ha="center", va="bottom" if sign > 0 else "top", fontsize=7.5,
                        color=t["ink2"])
        a = np.array([s_ for s_, _n, _h in res["a"]])
        b = np.array([s_ for s_, _n, _h in res["b"]])
        ax.axhline(0, color=t["axis"], linewidth=1)
        span = (min(a.min(), b.min()) - 8, max(a.max(), b.max()) + 8)
        ax.set_xlim(span[1], span[0])           # NMR convention: high ppm on the left
        ax.set_ylim(-1.55, 1.55)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("¹³C (ppm), measured", fontsize=8.5)
        ax.set_title(f"{row['formula']}   Tanimoto {row['tanimoto']:.2f}   "
                     f"worst peak {row['c13_worst_ppm']:.2f} ppm",
                     fontsize=9, color=t["ink2"], loc="left")
    title(fig, t, "Unlike Structures With Near-Identical ¹³C Spectra",
          "Least Similar Measured Twin Pairs, Height by Equivalent Carbons, s d t q by Attached Protons")
    save(fig, "10_dissimilar_pairs", theme)


# ------------------------------------------------------------------ 11, 12
def geom(t, theme):
    """GEOM-Drug: the large-molecule bins nmrshiftdb2 left thin."""
    path = DATA / "twins_geom_2p226.json"
    if not path.exists():
        return False
    g = json.loads(path.read_text())["by_size"]
    bins = [b for b in ("1-4", "5-7", "8-10", "11-14", "15-20", "21-30", "31+")
            if b in g and g[b].get("pairs_scored", 0) >= 10]
    x = np.arange(len(bins))
    fig, (ax,) = figure(t, h=4.4)
    style(ax, t)
    names = {"1H": "¹H", "hsqc": "HSQC", "cosy": "COSY", "hmbc": "HMBC"}
    for k, (key, label) in enumerate(names.items()):
        ys = [g[b][key] for b in bins]
        line(ax, x, ys, t["series"][k], t, label=label)
        if key == "hmbc":
            lo_hi = [wilson(round(g[b][key] * g[b]["pairs_scored"] / 100),
                            g[b]["pairs_scored"]) for b in bins]
            ax.fill_between(x, [a for a, _ in lo_hi], [c for _, c in lo_hi],
                            color=t["series"][k], alpha=0.12, linewidth=0, zorder=1)
    ax.set_xticks(x, [f"{b}\nn={g[b]['pairs_scored']}" for b in bins])
    ax.set_xlabel("¹³C resonances per molecule (twin pairs scored per bin)")
    ax.set_ylabel("¹³C twins each experiment breaks (%)")
    ax.set_ylim(0, 100)
    legend(ax, t, ncol=4, loc="upper left")
    title(fig, t, "Separating Power by Size in GEOM-Drug",
          "Predicted ¹³C Twins at 2.226 ppm, Band Is the 95% Interval for HMBC")
    fig.subplots_adjust(top=0.84)
    save(fig, "11_geom_power_by_size", theme)

    # the two corpora on one axis: HMBC only, the strongest single mode
    n = json.loads((DATA / "twin_chemistry.json").read_text())["separating_power_by_size"]
    fig, (ax,) = figure(t, h=4.2)
    style(ax, t)
    order = ["1-4", "5-7", "8-10", "11-14", "15-20", "21-30", "31+"]
    pos = {b: i for i, b in enumerate(order)}
    nmr_bins = {"1-4": "1-4", "5-7": "5-7", "8-10": "8-10", "11-14": "11-14",
                "15-20": "15-20", "21+": "21-30"}   # nmrshiftdb2 pools 21 and up
    xs = [pos[v] for k, v in nmr_bins.items() if k in n]
    ys = [n[k]["hmbc"] for k in nmr_bins if k in n]
    line(ax, xs, ys, t["series"][0], t, label="nmrshiftdb2, measured ¹³C twins")
    gx = [pos[b] for b in bins]
    line(ax, gx, [g[b]["hmbc"] for b in bins], t["series"][1], t,
         label="GEOM-Drug, predicted ¹³C twins")
    ax.set_xticks(range(len(order)), [o if o != "21-30" else "21-30\n(21+ for\nnmrshiftdb2)"
                                      for o in order])
    ax.set_xlabel("¹³C resonances per molecule")
    ax.set_ylabel("¹³C twins HMBC breaks (%)")
    ax.set_ylim(0, 100)
    legend(ax, t, loc="upper right")
    title(fig, t, "HMBC Reach Against Molecular Size in Two Corpora",
          "HMBC Alone at a 2.226 ppm ¹³C Tolerance")
    fig.subplots_adjust(top=0.84)
    save(fig, "12_hmbc_two_corpora", theme)
    return True


# ------------------------------------------------------------------ 13
def robustness(t, theme):
    """HMBC's lead under a mis-stated error, and without peak counting."""
    tol = json.loads((DATA / "tolerance_sensitivity.json").read_text())["corpora"]["GEOM-Drug"]
    pc = json.loads((DATA / "peak_count_robustness.json").read_text())["GEOM-Drug"]
    names = {"1H": "¹H", "hsqc": "HSQC", "cosy": "COSY", "hmbc": "HMBC"}
    fig, (a1, a2) = figure(t, w=7.6, h=4.3, ncols=2, sharey=True)
    for ax in (a1, a2):
        style(ax, t)
    scales = sorted(tol, key=float)
    xs = [float(k) for k in scales]
    for k, (key, label) in enumerate(names.items()):
        line(a1, xs, [tol[s][key] for s in scales], t["series"][k], t, label=label)
    a1.set_xscale("log")
    a1.set_xticks(xs, [f"×{x:g}" for x in xs])
    a1.minorticks_off()
    a1.set_xlabel("tolerance scale (× DELTA50 error)")
    a1.set_ylabel("pairs separated (%)")
    a1.axvline(1.0, color=t["muted"], linewidth=1, zorder=1)
    a1.text(1.0, 3, " as measured", color=t["muted"], fontsize=8.5, ha="left", va="bottom")

    drops = [0.0, 0.1, 0.3, 0.5]
    rules = ["count-free", "dropout 0.1", "dropout 0.3", "dropout 0.5"]
    ends = {}
    for k, key in enumerate(names):
        row = pc["separated_pct"][key]
        line(a2, drops, [row[r] for r in rules], t["series"][k], t)
        # the rule used elsewhere, which also credits a different peak count;
        # staggered so near-equal values (1H and HSQC) do not hide each other
        a2.plot([-0.018 + 0.012 * k], [row["counted"]], marker="o", markersize=7,
                linestyle="none", markerfacecolor=t["surface"],
                markeredgecolor=t["series"][k], markeredgewidth=1.6, zorder=4)
        ends[key] = row["dropout 0.5"]
    # end labels, pushed apart where lines finish close together
    placed = []
    for key in sorted(ends, key=ends.get):
        y = ends[key]
        if placed and y - placed[-1] < 4.5:
            y = placed[-1] + 4.5
        placed.append(y)
        a2.text(0.515, y, f" {names[key]}", color=t["ink2"], fontsize=9,
                ha="left", va="center")
    a2.set_xticks(drops, ["0", "10", "30", "50"])
    a2.set_xlim(-0.04, 0.6)
    a2.set_xlabel("correlations removed (%)")
    a1.set_ylim(0, 100)
    handles, labels = a1.get_legend_handles_labels()
    leg = fig.legend(handles, labels, ncol=4, frameon=False, fontsize=9,
                     loc="upper left", bbox_to_anchor=(0.07, 0.885))
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])
    title(fig, t, "HMBC Holds Its Lead Under Any Tolerance and Without Peak Counts",
          "GEOM-Drug Constitutional Twins, 497 Pairs")
    fig.subplots_adjust(top=0.79, wspace=0.08)
    save(fig, "13_robustness", theme)


# ------------------------------------------------------------------ 14
def stereo_noise(t, theme):
    """Mirror-image controls under ETKDG and CREST ensembles, for 13C and 1H."""
    runs = {name: {r["pair_id"]: r for r in json.loads((DATA / f).read_text())["controls"]}
            for name, f in (("ETKDG", "stereo_twins.json"), ("CREST", "stereo_twins_crest.json"))}
    floor = 0.001            # plotting floor for gaps at numerical noise
    fig, axes = figure(t, w=7.2, h=4.4, ncols=2)
    rng = np.random.default_rng(0)
    for ax, tag, (key, nucleus, err) in zip(axes, "ab", (("gap_C", "¹³C", 1.158), ("gap_H", "¹H", 0.064)),
                                            strict=True):
        style(ax, t)
        both = sorted(k for k in set(runs["ETKDG"]) & set(runs["CREST"])
                      if runs["ETKDG"][k][key] is not None and runs["CREST"][k][key] is not None)
        vals = [[max(runs[n][k][key], floor) for k in both] for n in ("ETKDG", "CREST")]
        bp = ax.boxplot(vals, positions=[0, 1], widths=0.5, showfliers=False, patch_artist=True,
                        medianprops={"color": t["ink"], "linewidth": 2},
                        whiskerprops={"color": t["muted"]}, capprops={"color": t["muted"]},
                        boxprops={"linewidth": 1})
        for patch, col in zip(bp["boxes"], (t["series"][0], t["series"][2]), strict=True):
            patch.set_facecolor(col)
            patch.set_alpha(0.25)
            patch.set_edgecolor(col)
        for x, v, col in ((0, vals[0], t["series"][0]), (1, vals[1], t["series"][2])):
            ax.scatter(x + rng.uniform(-0.12, 0.12, len(v)), v, s=16, color=col,
                       edgecolor=t["surface"], linewidth=0.6, zorder=3)
            med = float(np.median(v))
            ax.text(x + 0.3, med, f"{med:.3f}", color=t["ink2"], fontsize=8.5, va="center")
        ax.axhline(err, color=t["muted"], linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        ax.set_yscale("log")
        ax.set_ylim(floor * 0.7, err * 8)
        ax.set_xlim(-0.55, 1.6)
        ax.set_xticks([0, 1], ["ETKDG", "CREST"])
        ax.set_ylabel(f"largest {nucleus} gap (ppm)")
        ax.set_title(f"{tag}  {nucleus}, {len(both)} Controls", loc="left", fontsize=9.5, color=t["ink"])
    title(fig, t, "A Better Conformer Search Removes the Noise",
          "Mirror-Image Controls Should Show No Gap, Same Molecules Under Both Searches")
    fig.subplots_adjust(top=0.82, wspace=0.35)
    save(fig, "14_stereo_noise", theme)




# ------------------------------------------------------------------ 15
def rate_and_skeleton(t, theme):
    """Twin rate against tolerance for 13C and 1H, and what remains after each experiment.
    (The skeleton share, once panel b, is now Supplementary Fig. S, from skeleton_share.)"""
    n = json.loads((DATA / "twins_nmrshiftdb.json").read_text())
    q = json.loads((DATA / "twins_qm9.json").read_text())
    path = DATA / "twin_rates_by_mode.json"
    if not path.exists():
        return
    g = json.loads(path.read_text())
    fig, (a1, a2, a3) = figure(t, w=12.6, h=4.2, ncols=3)
    for ax in (a1, a2, a3):
        style(ax, t)

    styles = {"Graph network": "-", "DFT": (0, (5, 3)), "Corrected DFT": (0, (1.5, 2))}

    def methods(ax, values, fracs):
        """Each forward map's error as a vertical line, told apart by dash style."""
        for x, (name, ls) in zip(values, styles.items(), strict=True):
            ax.axvline(x, color=t["muted"], linewidth=1.2, linestyle=ls, zorder=1, label=name)

    xs = sorted(float(k) for k in n["levels"])
    line(a1, xs, [100 * n["levels"][str(x) if str(x) in n["levels"] else f"{x:g}"]["molecules"]
                   / n["corpus"] for x in xs], t["series"][0], t, label="nmrshiftdb2")
    xq = sorted(float(k) for k in q["levels"])
    line(a1, xq, [100 * q["levels"][k]["molecules"] / q["corpus"]
                   for k in sorted(q["levels"], key=float)], t["series"][1], t, label="QM9")
    xg = sorted(float(k) for k in g["c13_rate"])
    line(a1, xg, [g["c13_rate"][k]["pct"] for k in sorted(g["c13_rate"], key=float)],
         t["series"][2], t, label="GEOM-Drug")
    a1.set_xlim(0, 3.1)
    methods(a1, (1.344, 2.226, 1.158), (0.97, 0.97, 0.97))
    a1.set_xlabel("¹³C tolerance (ppm)")
    a1.set_ylabel("molecules with a twin (%)")
    # label each line at its end rather than in a legend the method lines cross
    h, lab = a1.get_legend_handles_labels()
    keep = [k for k, name in enumerate(lab) if name not in styles]
    legend(a1, t, handles=[h[k] for k in keep], labels=[lab[k] for k in keep],
           loc="upper left", fontsize=8.5, handlelength=1.2)
    a1.set_title("a  ¹³C", loc="left", fontsize=10, color=t["ink"])

    xh = sorted(float(k) for k in g["h1_rate"])
    line(a2, xh, [g["h1_rate"][k]["pct"] for k in sorted(g["h1_rate"], key=float)],
         t["series"][2], t, label="GEOM-Drug, constitutional")
    a2.set_xlim(0, max(xh) * 1.03)
    methods(a2, (0.134, 0.081, 0.064), (0.97, 0.97, 0.97))
    h, lab = a2.get_legend_handles_labels()
    keep = [k for k, name in enumerate(lab) if name in styles]
    legend(a2, t, handles=[h[k] for k in keep], labels=[lab[k] for k in keep],
           loc="lower right", fontsize=8.5, title="DELTA50 Error", title_fontsize=8.5)
    a2.set_xlabel("¹H tolerance (ppm)")
    a2.set_ylabel("molecules with a twin (%)")
    a2.set_title("b  ¹H", loc="left", fontsize=10, color=t["ink"])

    names = {"13C": "¹³C alone", "13c_dept": "+ DEPT", "1H": "+ ¹H", "1h_int": "+ ¹H integrals",
             "hsqc": "+ HSQC", "cosy": "+ COSY", "hmbc": "+ HMBC", "all": "+ all of these"}
    scales = sorted(g["mode_rate_by_scale"], key=float)
    # 1H-type experiments in blue shades, HSQC/COSY/HMBC as elsewhere, DEPT purple, all in ink
    colors = {"13C": t["muted"], "13c_dept": "#8e5bd6", "1H": t["series"][0], "1h_int": "#7fb3ea",
              "hsqc": t["series"][1], "cosy": t["series"][2], "hmbc": t["series"][3], "all": t["ink"]}
    for key, label in names.items():
        ys = [max(g["mode_rate_by_scale"][sc][key], 1e-3) for sc in scales]
        line(a3, [float(sc) for sc in scales], ys, colors[key], t, label=label)
    a3.set_yscale("log")
    a3.set_ylim(top=30)
    a3.axvline(1.0, color=t["muted"], linewidth=1, zorder=1)
    a3.set_xlabel("tolerance scale (× DELTA50 error)")
    a3.set_ylabel("molecules still with a twin (%)")
    legend(a3, t, loc="upper left", fontsize=7.5, ncol=2)
    a3.set_title("c  After Each Experiment", loc="left", fontsize=10, color=t["ink"])
    title(fig, t, "Twins Are Rare, and a Second Experiment Makes Them Rarer",
          "Vertical Lines Mark the DELTA50 Error of Each Forward Map")
    fig.subplots_adjust(top=0.82, wspace=0.3)
    save(fig, "15_rate_and_skeleton", theme)


# ------------------------------------------------------------------ 16
NEAR_MISS_PICKS = [
    ("CCN=C1S/C(=C\\c2ccc(OC)c(OCC)c2)", "Methoxy and Ethoxy Exchanged"),
    ("Cc1ccc(S(=O)(=O)N2CCN(C(=O)c3ccccc3)CC2)cc1", "Sulfonyl and Benzoyl Exchanged"),
    ("c1ccc(-c2nnc(CSc3nnc(-c4cccs4)o3)o2)cc1", "CH₂–S and S–CH₂ Exchanged"),
    ("C[C@H](NC(=O)c1nc[nH]c1C(=O)N[C@@H](Cc1ccccc1)C(=O)OC(C)(C)C)", "Ester Groups Exchanged"),
]


def near_misses(t, theme):
    """Twin pairs no 2D experiment separates: same pieces, swapped across a silent junction."""
    import io

    from matplotlib.image import imread
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D

    import nmrforge as nf
    from nmrforge.twins.dimensions import cross_peaks

    path = DATA / "near_misses.json"
    if not path.exists():
        return
    surv = json.loads(path.read_text())["survivors"]
    picks = []
    for frag, label in NEAR_MISS_PICKS:
        row = next((r for r in surv if r["a"].startswith(frag) or r["b"].startswith(frag)), None)
        if row:
            picks.append((row, label))

    from rdkit.Chem import rdFMCS

    def differing(sa, sb):
        """Heavy atoms outside the maximum common substructure (bond orders and ring
        membership must match), i.e. where the two isomers are put together differently."""
        ma, mb = Chem.MolFromSmiles(sa), Chem.MolFromSmiles(sb)
        res = rdFMCS.FindMCS([ma, mb], ringMatchesRingOnly=True, completeRingsOnly=True,
                             bondCompare=rdFMCS.BondCompare.CompareOrderExact, timeout=10)
        core = Chem.MolFromSmarts(res.smartsString)
        out = []
        for m in (ma, mb):
            hit = set(m.GetSubstructMatch(core)) if core is not None else set()
            outside = {a.GetIdx() for a in m.GetAtoms() if a.GetIdx() not in hit}
            # include the common atoms the differing part hangs from, to show the junction
            junction = {nb.GetIdx() for i in outside for nb in m.GetAtomWithIdx(i).GetNeighbors()}
            out.append(sorted(outside | junction))
        return out

    def draw(smiles, highlight, color):
        mol = Chem.MolFromSmiles(smiles)
        drawer = rdMolDraw2D.MolDraw2DCairo(420, 300)
        opts = drawer.drawOptions()
        opts.useBWAtomPalette()
        if theme == "dark":
            rdMolDraw2D.SetDarkMode(opts)
            opts.updateAtomPalette({k: (1.0, 1.0, 1.0) for k in range(1, 119)})
        opts.setBackgroundColour(tuple(int(t["surface"][i:i + 2], 16) / 255 for i in (1, 3, 5)) + (1,))
        opts.bondLineWidth = 2
        rgb = tuple(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)) + (0.45,)
        bonds = [b.GetIdx() for b in mol.GetBonds()
                 if b.GetBeginAtomIdx() in highlight and b.GetEndAtomIdx() in highlight]
        drawer.DrawMolecule(mol, highlightAtoms=highlight, highlightBonds=bonds,
                            highlightAtomColors={a: rgb for a in highlight},
                            highlightBondColors={b: rgb for b in bonds})
        drawer.FinishDrawing()
        return imread(io.BytesIO(drawer.GetDrawingText()), format="png")

    n = len(picks)
    fig = plt.figure(figsize=(11, 2.9 * n + 0.9), dpi=200)
    fig.patch.set_facecolor(t["surface"])
    grid = fig.add_gridspec(n, 3, width_ratios=[1.2, 1, 1.2], hspace=0.55, wspace=0.2,
                            top=1 - 1.25 / (2.9 * n + 0.9), bottom=0.06, left=0.02, right=0.98)
    for i, (row, label) in enumerate(picks):
        diff = differing(row["a"], row["b"])
        peaks = {}
        for col, key, color, hl in ((0, "a", t["series"][0], diff[0]), (2, "b", t["series"][1], diff[1])):
            ax = fig.add_subplot(grid[i, col])
            ax.imshow(draw(row[key], hl, color))
            ax.set_axis_off()
            ax.set_title("Molecule A" if key == "a" else "Molecule B", loc="center", fontsize=9,
                         color=color)
            p = nf.parameters(row[key], level="graph")
            peaks[key] = np.array(cross_peaks(p.molecule.rdkit_mol, p.shifts, "hmbc"))
        ax = fig.add_subplot(grid[i, 1])
        style(ax, t, grid_axis="both")
        a, b = peaks["a"], peaks["b"]
        ax.scatter(a[:, 0], a[:, 1], s=46, facecolors="none", edgecolors=t["series"][0],
                   linewidths=1.4, zorder=3, label="A")
        ax.scatter(b[:, 0], b[:, 1], s=14, color=t["series"][1], zorder=4, label="B")
        ax.invert_xaxis()
        ax.invert_yaxis()
        ax.set_xlabel("¹H (ppm)", fontsize=8.5)
        ax.set_ylabel("¹³C (ppm)", fontsize=8.5)
        ax.set_title(f"{label}\nHMBC, Worst Peak {row['experiments']['hmbc']['worst_tolerances']:.2f} "
                     "Tolerances", loc="center", fontsize=9, color=t["ink2"])
    title(fig, t, "Twins That Survive Every 2D Experiment",
          "Same Pieces Joined Differently (Shaded Where They Differ), Every HMBC Correlation Within the Error")
    save(fig, "16_near_misses", theme)


# ------------------------------------------------------------------ opening figures
def _mol_image(molblock_or_smiles, t, theme, size=(420, 320), notes=None, groups=None):
    """RDKit drawing as an image array, with optional atom notes and coloured atom groups."""
    import io

    from matplotlib.image import imread
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D

    if "\n" in molblock_or_smiles:
        mol = Chem.RemoveHs(Chem.MolFromMolBlock(molblock_or_smiles, removeHs=False))
    else:
        mol = Chem.MolFromSmiles(molblock_or_smiles)
    drawer = rdMolDraw2D.MolDraw2DCairo(*size)
    opts = drawer.drawOptions()
    opts.useBWAtomPalette()
    if theme == "dark":
        rdMolDraw2D.SetDarkMode(opts)
        opts.updateAtomPalette({k: (1.0, 1.0, 1.0) for k in range(1, 119)})
    opts.setBackgroundColour(tuple(int(t["surface"][i:i + 2], 16) / 255 for i in (1, 3, 5)) + (1,))
    opts.bondLineWidth = 2
    opts.annotationFontScale = 0.62
    if notes:
        for a, txt in notes.items():
            if a < mol.GetNumAtoms():
                mol.GetAtomWithIdx(a).SetProp("atomNote", txt)
    hl, hl_col, hb, hb_col = [], {}, [], {}
    for color, atoms in (groups or []):
        rgb = tuple(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)) + (0.45,)
        for a in atoms:
            if a < mol.GetNumAtoms():
                hl.append(a)
                hl_col[a] = rgb
        for b in mol.GetBonds():
            if b.GetBeginAtomIdx() in atoms and b.GetEndAtomIdx() in atoms:
                hb.append(b.GetIdx())
                hb_col[b.GetIdx()] = rgb
    drawer.DrawMolecule(mol, highlightAtoms=hl, highlightAtomColors=hl_col,
                        highlightBonds=hb, highlightBondColors=hb_col)
    drawer.FinishDrawing()
    return imread(io.BytesIO(drawer.GetDrawingText()), format="png")


def _render2d(ax, x, y, inten, t, color, xlim, ylim, wx, wy, n=300):
    """Draw a 2D peak list as contours, the way a processed spectrum looks."""
    gx = np.linspace(*xlim, n)
    gy = np.linspace(*ylim, n)
    X, Y = np.meshgrid(gx, gy)
    Z = np.zeros_like(X)
    for xi, yi, ii in zip(x, y, inten, strict=True):
        Z += abs(ii) * np.exp(-((X - xi) / wx) ** 2 - ((Y - yi) / wy) ** 2)
    if Z.max() > 0:
        Z /= Z.max()
        ax.contour(X, Y, Z, levels=[0.04, 0.12, 0.3, 0.6], colors=color, linewidths=0.9)


def pipeline_figure(t, theme):
    """Structure to spectrum, step by step, for ethyl acetate: a graphical abstract.

    Six cards in two rows inside one frame that stands for nmrforge. The path
    snakes: left to right along the top, down, and right to left along the
    bottom, so every arrow is short and the order is never in doubt."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    from rdkit import Chem

    path = DATA / "showcase.json"
    if not path.exists():
        return
    d = json.loads(path.read_text())["pipeline"]
    W, H = 10.0, 6.6
    fig = plt.figure(figsize=(W, H), dpi=200)
    fig.patch.set_facecolor(t["surface"])
    blue, orange, green, amber = t["series"]

    # the frame that stands for nmrforge, with the logo and name inside its top
    fx0, fy0, fx1, fy1 = 0.015, 0.015, 0.985, 0.985
    fig.patches.append(FancyBboxPatch((fx0, fy0), fx1 - fx0, fy1 - fy0, transform=fig.transFigure,
                                      boxstyle="round,pad=0,rounding_size=0.025",
                                      facecolor=t["surface"], edgecolor=blue, linewidth=2.0,
                                      zorder=-2))
    logo = Path("docs/branding/logo/nmrforge_logo_filled_1024.png")
    if logo.exists():
        lax = fig.add_axes([0.035, 0.885, 0.06, 0.085])
        lax.imshow(plt.imread(logo))
        lax.set_axis_off()
    fig.text(0.10, 0.927, "nmrforge", fontsize=20, fontweight="bold", color=t["ink"], va="center")
    fig.text(0.29, 0.927, "Any Molecule In, Any Assigned NMR Spectrum Out, From 1D to 4D",
             fontsize=12, color=t["ink2"], va="center")

    # card geometry, centred in the frame below its header:
    # row 1 runs 1-2-3, row 2 runs 4-5-6 back from the right
    cw, ch, gap, vgap = 0.28, 0.375, 0.05, 0.07
    x0 = (fx0 + fx1) / 2 - (3 * cw + 2 * gap) / 2
    xs = [x0, x0 + cw + gap, x0 + 2 * (cw + gap)]
    area0, area1 = fy0, 0.87
    y_bot = (area0 + area1) / 2 - (2 * ch + vgap) / 2
    y_top = y_bot + ch + vgap
    slots = [(xs[0], y_top), (xs[1], y_top), (xs[2], y_top),
             (xs[2], y_bot), (xs[1], y_bot), (xs[0], y_bot)]
    heads = ["Structure", "NMR Parameters", "Spin Systems", "Pulse Sequence",
             "Assigned Peak List", "Spectrum"]
    cards = []
    for k, ((x, y), head) in enumerate(zip(slots, heads, strict=True)):
        fig.patches.append(FancyBboxPatch((x, y), cw, ch, transform=fig.transFigure,
                                          boxstyle="round,pad=0,rounding_size=0.015",
                                          facecolor=t["surface"], edgecolor=t["muted"],
                                          linewidth=1.0, zorder=-1))
        fig.text(x + 0.012, y + ch - 0.018, f"{k + 1}", fontsize=15, fontweight="bold",
                 color=blue, va="top")
        fig.text(x + 0.045, y + ch - 0.02, head, fontsize=12.5, color=t["ink"], va="top")
        cards.append(fig.add_axes([x + 0.02, y + 0.03, cw - 0.04, ch - 0.1]))

    el = d["elements"]
    heavy = [i for i, e in enumerate(el) if e != "H"]
    mb = Chem.MolFromMolBlock(d["molblock"], removeHs=False)
    sh = {int(k): v for k, v in d["shifts"].items()}

    # 1 structure
    ax = cards[0]
    pos = ax.get_position()   # the drawing above, the SMILES beneath it
    ax.set_position([pos.x0, pos.y0 + 0.06, pos.width, pos.height - 0.06])
    ax.imshow(_mol_image(d["smiles"], t, theme, size=(560, 300)))
    ax.set_axis_off()
    fig.text(pos.x0 + pos.width / 2, pos.y0 + 0.02, d["smiles"], ha="center", va="bottom",
             fontsize=12, family="monospace", color=t["ink"])

    # 2 parameters: shifts on the structure, couplings beside it
    notes = {}
    for a in heavy:
        atom = mb.GetAtomWithIdx(a)
        if atom.GetSymbol() != "C":
            continue
        hs = [nb.GetIdx() for nb in atom.GetNeighbors() if nb.GetSymbol() == "H"]
        txt = f"{sh.get(a, float('nan')):.1f}"
        if hs:
            txt += f" | {np.mean([sh[h] for h in hs if h in sh]):.2f}"
        notes[heavy.index(a)] = txt
    ax = cards[1]
    ax.imshow(_mol_image(d["molblock"], t, theme, size=(560, 360), notes=notes))
    ax.set_axis_off()

    # 3 spin systems
    ax = cards[2]
    groups = []
    for k, ss in enumerate(d["spin_systems"]):
        atoms = set()
        for sidx in ss:
            if sidx < 0:
                continue
            a = mb.GetAtomWithIdx(sidx)
            host = sidx if a.GetSymbol() != "H" else a.GetNeighbors()[0].GetIdx()
            atoms.add(heavy.index(host))
        if atoms:
            groups.append(([orange, blue, green, amber][k % 4], atoms))
    ax.imshow(_mol_image(d["molblock"], t, theme, size=(560, 360), groups=groups))
    ax.set_axis_off()

    # 4 pulse sequence: HSQC schematic
    ax = cards[3]
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.6, 6.2)
    for y, lab in ((4.3, "¹H"), (1.5, "¹³C")):
        ax.plot([0.9, 9.9], [y, y], color=t["muted"], lw=1.2)
        ax.text(0.0, y + 0.15, lab, fontsize=12, color=t["ink"], va="bottom")
    for x, ch_, kind in ((1.0, "H", 90), (2.0, "H", 180), (2.0, "C", 180), (3.0, "H", 90),
                         (3.0, "C", 90), (4.55, "H", 180), (6.0, "H", 90), (6.0, "C", 90),
                         (7.0, "H", 180), (7.0, "C", 180)):
        y = 4.3 if ch_ == "H" else 1.5
        ax.add_patch(plt.Rectangle((x, y), 0.2 if kind == 90 else 0.4, 1.1,
                                   color=blue if kind == 90 else orange, lw=0))
    ax.annotate("", xy=(5.8, 1.15), xytext=(3.4, 1.15),
                arrowprops=dict(arrowstyle="<->", color=t["muted"], lw=1.0))
    ax.text(4.6, 0.45, "t₁", ha="center", fontsize=12, color=t["ink2"])
    tt = np.linspace(8.0, 9.9, 300)
    ax.plot(tt, 4.3 + 0.9 * np.exp(-(tt - 8) * 1.3) * np.cos(30 * (tt - 8)), color=t["ink"], lw=0.9)
    ax.add_patch(plt.Rectangle((8.0, 1.5), 1.9, 0.3, color=t["muted"], alpha=0.5, lw=0))
    ax.text(8.95, 2.0, "decouple", ha="center", fontsize=9, color=t["ink2"])
    ax.text(0.0, 5.9, "HSQC", fontsize=11, color=t["ink"], fontweight="bold")

    # 5 assigned peak list: one row per HSQC peak, with the atoms behind it
    ax = cards[4]
    ax.set_axis_off()
    rows = []
    for a in heavy:
        atom = mb.GetAtomWithIdx(a)
        hs = [nb.GetIdx() for nb in atom.GetNeighbors() if nb.GetSymbol() == "H"]
        if atom.GetSymbol() == "C" and hs:
            label = {3: "CH₃", 2: "CH₂", 1: "CH"}[len(hs)]
            rows.append((np.mean([sh[h] for h in hs]), sh[a], f"C{a + 1}, {label}"))
    rows.sort(reverse=True)
    cols = ["¹H", "¹³C", "Atoms"]
    xs_t = [0.08, 0.38, 0.66]
    for x, c in zip(xs_t, cols, strict=True):
        ax.text(x, 0.88, c, fontsize=11, fontweight="bold", color=t["ink"], transform=ax.transAxes)
    ax.plot([0.03, 0.97], [0.83, 0.83], color=t["muted"], lw=1, transform=ax.transAxes)
    for r, (h, c, lab) in enumerate(rows):
        y = 0.68 - r * 0.2
        for x, v in zip(xs_t, (f"{h:.2f}", f"{c:.1f}", lab), strict=True):
            ax.text(x, y, v, fontsize=11.5, color=t["ink"], transform=ax.transAxes,
                    family="monospace" if x < 0.6 else None)

    # 6 spectrum: HSQC with the 1H spectrum above
    ax = cards[5]
    style(ax, t, grid_axis="both")
    hq = d["hsqc"]
    _render2d(ax, hq["x"], hq["y"], hq["i"], t, blue, (5.0, 0.5), (75, 5), 0.04, 1.2)
    ax.set_xlim(5.0, 0.5)
    ax.set_ylim(75, 5)
    ax.set_xlabel("¹H (ppm)", fontsize=10)
    ax.set_ylabel("¹³C (ppm)", fontsize=10)
    pos = ax.get_position()
    ax.set_position([pos.x0 + 0.035, pos.y0 + 0.045, pos.width - 0.04, pos.height - 0.09])
    top = ax.inset_axes([0.0, 1.0, 1.0, 0.2])
    tr = d["trace_1h"]
    top.plot(tr["ppm"], tr["y"], color=blue, lw=0.8)
    top.set_xlim(5.0, 0.5)
    top.set_axis_off()

    # the snake: 1 -> 2 -> 3, down, 4 -> 5 -> 6
    def arrow(p0, p1, rad=0.0):
        fig.patches.append(FancyArrowPatch(p0, p1, transform=fig.transFigure, arrowstyle="-|>",
                                           mutation_scale=22, color=blue, lw=2.4,
                                           connectionstyle=f"arc3,rad={rad}"))
    ym_top, ym_bot = y_top + ch / 2, y_bot + ch / 2
    arrow((xs[0] + cw + 0.004, ym_top), (xs[1] - 0.004, ym_top))
    arrow((xs[1] + cw + 0.004, ym_top), (xs[2] - 0.004, ym_top))
    arrow((xs[2] + cw / 2, y_top - 0.004), (xs[2] + cw / 2, y_bot + ch + 0.004))
    arrow((xs[2] - 0.004, ym_bot), (xs[1] + cw + 0.004, ym_bot))
    arrow((xs[1] - 0.004, ym_bot), (xs[0] + cw + 0.004, ym_bot))
    save(fig, "00_pipeline", theme)


def showcase_figure(t, theme):
    """Caryophyllene oxide predicted from its structure, with the measured assignments overlaid."""
    path = DATA / "showcase.json"
    if not path.exists():
        return
    d = json.loads(path.read_text())["showcase"]
    m = d["measured"]
    pred_c, meas_c = t["series"][0], t["series"][1]
    fig = plt.figure(figsize=(12.5, 7.6), dpi=200)
    fig.patch.set_facecolor(t["surface"])
    grid = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.3, top=0.88, bottom=0.08, left=0.06, right=0.98)

    ax = fig.add_subplot(grid[0, 0])
    ax.imshow(_mol_image(d["smiles"], t, theme, size=(460, 380)))
    ax.set_axis_off()
    ax.set_title("a  Caryophyllene Oxide", loc="left", fontsize=10, color=t["ink"])

    # b 1H: predicted trace, measured shifts as a rug below
    ax = fig.add_subplot(grid[0, 1])
    style(ax, t)
    tr = d["trace_1h"]
    ax.plot(tr["ppm"], tr["y"], color=pred_c, lw=0.9, label="predicted")
    ax.vlines(m["1H"], -0.16, -0.04, color=meas_c, lw=1.2, label="measured")
    ax.set_xlim(5.2, 0.6)
    ax.set_ylim(-0.2, 1.05)
    ax.set_yticks([])
    ax.set_xlabel("¹H (ppm)")
    legend(ax, t, loc="upper left", fontsize=8)
    ax.set_title("b  ¹H, 500 MHz", loc="left", fontsize=10, color=t["ink"])

    # c 13C: predicted above the axis, measured mirrored below
    ax = fig.add_subplot(grid[0, 2])
    style(ax, t)
    ax.vlines(d["predicted_shifts"]["13C"], 0, 1, color=pred_c, lw=1.2)
    ax.vlines(m["13C"], -1, 0, color=meas_c, lw=1.2)
    ax.axhline(0, color=t["muted"], lw=0.8)
    ax.set_xlim(160, 10)
    ax.set_ylim(-1.15, 1.15)
    ax.set_yticks([0.5, -0.5], ["Predicted", "Measured"], fontsize=8.5)
    ax.set_xlabel("¹³C (ppm)")
    ax.set_title("c  ¹³C, Proton-Decoupled", loc="left", fontsize=10, color=t["ink"])

    # d, e 2D maps simulated from the measured shifts, so they test the
    # simulation alone; measured assignments as crosses. The same maps
    # predicted from the structure are in the SI, with their offsets.
    fm = d.get("from_measured", d)
    for k, (key, lab, lim) in enumerate((("hsqc", "d  HSQC", ((5.2, 0.6), (160, 10))),
                                         ("hmbc", "e  HMBC", ((5.2, 0.6), (160, 10))))):
        ax = fig.add_subplot(grid[1, k])
        style(ax, t, grid_axis="both")
        p = fm[key]
        _render2d(ax, p["x"], p["y"], p["i"], t, pred_c, lim[0], lim[1], 0.03, 1.5, n=420)
        off = {tuple(c) for c in m.get("unplaced", {}).get(key, [])}
        on = [c for c in m[key] if tuple(c) not in off]
        ax.scatter([c[0] for c in on], [c[1] for c in on], marker="x", s=22,
                   color=meas_c, lw=1.1, zorder=4)
        if off:
            ax.scatter([c[0] for c in off], [c[1] for c in off], marker="o", s=22,
                       facecolor="none", edgecolor=t["muted"], lw=1.0, zorder=4)
        ax.set_xlim(*lim[0])
        ax.set_ylim(*lim[1])
        ax.set_xlabel("¹H (ppm)")
        ax.set_ylabel("¹³C (ppm)")
        ax.set_title(lab, loc="left", fontsize=10, color=t["ink"])
        if key == "hsqc":   # its lower right is empty
            ax.plot([], [], color=pred_c, lw=1, label="simulated from measured shifts")
            ax.scatter([], [], marker="x", color=meas_c, label="measured")
            ax.scatter([], [], marker="o", facecolor="none", edgecolor=t["muted"],
                       label="measured, label not placeable")
            legend(ax, t, loc="lower right", fontsize=8)

    # f 3D HSQC-TOCSY as strips: one strip per HSQC peak, TOCSY partners along it
    ax = fig.add_subplot(grid[1, 2])
    style(ax, t, grid_axis="y")
    p3 = fm["hsqctocsy3d"]
    # dimension 0 is the HSQC proton and dimension 1 its carbon, which together
    # pick the strip; dimension 2 is the TOCSY proton
    pp = [np.asarray(v) for v in p3["ppm"]]
    inten = np.abs(np.asarray(p3["i"]))
    # one strip per HSQC peak: multiplet components within 0.05 ppm 1H and
    # 0.6 ppm 13C belong to the same peak, so cluster them first
    keys = []
    for h, c in sorted(zip(pp[0], pp[1], strict=True), key=lambda x: (x[1], x[0])):
        for k, (c0, h0, n0) in enumerate(keys):
            if abs(c - c0) < 0.6 and abs(h - h0) < 0.05:
                keys[k] = ((c0 * n0 + c) / (n0 + 1), (h0 * n0 + h) / (n0 + 1), n0 + 1)
                break
        else:
            keys.append((float(c), float(h), 1))
    keys = [(c, h) for c, h, _ in keys]
    # strips with the most TOCSY partners, at most nine, in carbon order
    def partners(c, h):
        return int(((np.abs(pp[1] - c) < 0.6) & (np.abs(pp[0] - h) < 0.05)).sum())
    keys = sorted(sorted(keys, key=lambda k: -partners(*k))[:9])
    for s, (c, h) in enumerate(keys):
        sel = (np.abs(pp[1] - c) < 0.6) & (np.abs(pp[0] - h) < 0.05)
        ax.add_patch(plt.Rectangle((s - 0.4, 0.6), 0.8, 4.6, color=t["grid"], alpha=0.35, lw=0, zorder=0))
        ax.plot([s - 0.4, s + 0.4], [h, h], color=t["muted"], lw=0.8, zorder=2)
        if sel.any():
            w = inten[sel] / inten.max()
            ax.scatter(np.full(sel.sum(), s), pp[2][sel], s=12 + 50 * w, color=pred_c, zorder=3)
        # measured COSY partners of this strip's proton: no 3D spectrum was
        # measured, but every COSY partner should also be a TOCSY partner
        cos = [b for a, b in m["cosy"] if abs(a - h) < 0.05] + [a for a, b in m["cosy"] if abs(b - h) < 0.05]
        cos = sorted({round(v, 2) for v in cos if abs(v - h) > 0.02})
        if cos:
            ax.scatter(np.full(len(cos), s + 0.22), cos, marker="x", s=20, color=meas_c, lw=1.1, zorder=4)
    ax.set_xticks(range(len(keys)), [f"{c:.0f}\n{h:.2f}" for c, h in keys], fontsize=7.5)
    ax.set_xlim(-0.6, len(keys) - 0.4)
    ax.set_ylim(5.2, 0.6)
    ax.set_xlabel("Strip at ¹³C / ¹H (ppm)")
    ax.set_ylabel("TOCSY ¹H (ppm)")
    ax.set_title("f  3D HSQC-TOCSY Strips, Simulated", loc="left", fontsize=10, color=t["ink"])
    ax.scatter([], [], s=25, color=pred_c, label="simulated TOCSY")
    ax.scatter([], [], marker="x", color=meas_c, label="measured COSY")
    legend(ax, t, loc="lower right", fontsize=8)

    lvl = "DFT With Learned Correction" if d.get("level") == "delta" else "Graph Network"
    title(fig, t, "One Structure, Any Experiment",
          f"Caryophyllene Oxide, 1D Predicted From Its Structure ({lvl}), "
          "2D and 3D Simulated From Measured Shifts")
    save(fig, "00_showcase", theme)


if __name__ == "__main__":
    sys.exit(main())
