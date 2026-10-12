"""Write predicted spectra in the formats other NMR software reads.

Two formats cover the tools people actually use, NMRium, MestReNova,
TopSpin and the cheminfo libraries among them.

* **JCAMP-DX**, the IUPAC exchange format, for the spectrum itself. One
  dimension is written as ``XYDATA``; two dimensions as ``NTUPLES``, the
  layout Bruker's own exporter produces and NMRium reads.
* **NMReDATA**, an SD file whose tags carry the assignment: which atoms
  give which signal, the 1D signal lists, and the HSQC correlations. A
  measured spectrum rarely comes with an assignment; a predicted one always
  does, and this is the format that keeps it.

Both are checked by parsing them with the cheminfo libraries NMRium uses
(``jcampconverter`` and ``nmredata``; see tests/test_export.py).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

__all__ = ["write_jcamp", "write_nmredata", "export"]

_SOLVENT = {"chloroform": "CDCl3", None: "CDCl3"}


def _nucleus_tag(n: str) -> str:
    mass = "".join(c for c in n if c.isdigit())
    return f"^{mass}{n[len(mass):]}"


def _affn_rows(values: np.ndarray, per_line: int = 10):
    """Integer ordinates, a fixed number per line, with their abscissa index."""
    for start in range(0, len(values), per_line):
        yield start, values[start:start + per_line]


def write_jcamp(result, path, *, points=None, title: str | None = None) -> Path:
    """Write a 1D or 2D result as JCAMP-DX.

    ``points`` sets the grid (a number, or one per axis); a 2D spectrum at
    the rendering default can be tens of megabytes as text, so 2D defaults
    to 1024 x 512.
    """
    path = Path(path)
    if result.ndim not in (1, 2):
        raise ValueError("JCAMP-DX export covers 1D and 2D; write the peak list for higher "
                         "dimensions, or export a 2D plane")
    if points is None:
        points = 32768 if result.ndim == 1 else (1024, 512)
    spec = result.spectrum(points=points)
    name = title or f"{result.molecule.smiles or result.molecule.name} {result.experiment.name}"
    head = [f"##TITLE= {name}", "##JCAMP-DX= 5.01", "##ORIGIN= nmrforge (predicted)",
            "##OWNER= public domain"]
    lines = (_jcamp_1d(spec, head) if result.ndim == 1 else _jcamp_2d(spec, head, result))
    path.write_text("\n".join(lines) + "\n")
    return path


def _scale(y: np.ndarray) -> tuple[np.ndarray, float]:
    peak = float(np.abs(y).max()) or 1.0
    factor = peak / 2.0e8          # keep integers well inside 32-bit range
    return np.round(y / factor).astype(np.int64), factor


def _jcamp_1d(spec, head):
    ax = spec.axes[0]
    hz = ax.ppm * ax.base_frequency            # descending, as displayed
    y, factor = _scale(np.asarray(spec.data, float))
    step = (hz[-1] - hz[0]) / (len(hz) - 1)
    lines = head + [
        "##DATA TYPE= NMR SPECTRUM", "##DATA CLASS= XYDATA",
        f"##.OBSERVE FREQUENCY= {ax.base_frequency:.6f}",
        f"##.OBSERVE NUCLEUS= {_nucleus_tag(ax.nucleus)}",
        "##.SOLVENT NAME= CDCl3",
        "##XUNITS= HZ", "##YUNITS= ARBITRARY UNITS",
        "##XFACTOR= 1.0", f"##YFACTOR= {factor:.10g}",
        f"##FIRSTX= {hz[0]:.6f}", f"##LASTX= {hz[-1]:.6f}",
        f"##DELTAX= {step:.10g}",
        f"##MAXY= {int(y.max())}", f"##MINY= {int(y.min())}",
        f"##NPOINTS= {len(y)}", f"##FIRSTY= {int(y[0])}",
        "##XYDATA= (X++(Y..Y))",
    ]
    for start, chunk in _affn_rows(y):
        lines.append(f"{hz[0] + start * step:.6f} " + " ".join(str(int(v)) for v in chunk))
    lines.append("##END=")
    return lines


def _jcamp_2d(spec, head, result):
    f2, f1 = spec.axes[0], spec.axes[1]        # direct, indirect
    data = np.asarray(spec.data, float)        # rows: F1, columns: F2
    z, factor = _scale(data)
    hz1, hz2 = f1.ppm * f1.base_frequency, f2.ppm * f2.base_frequency
    n1, n2 = len(hz1), len(hz2)
    lines = head + [
        "##DATA TYPE= nD NMR SPECTRUM", "##DATA CLASS= NTUPLES",
        f"##.OBSERVE FREQUENCY= {f2.base_frequency:.6f}",
        f"##.OBSERVE NUCLEUS= {_nucleus_tag(f2.nucleus)}",
        "##.SOLVENT NAME= CDCl3",
        f"##.PULSE SEQUENCE= {result.experiment.name}",
        "##NUM DIM= 2",
        "##NTUPLES= nD NMR SPECTRUM",
        "##VAR_NAME= FREQUENCY1, FREQUENCY2, SPECTRUM",
        "##SYMBOL= F1, F2, Y",
        f"##.NUCLEUS= {f1.nucleus}, {f2.nucleus}",
        "##VAR_TYPE= INDEPENDENT, INDEPENDENT, DEPENDENT",
        "##VAR_FORM= AFFN, AFFN, AFFN",
        f"##VAR_DIM= {n1}, {n2}, {n2}",
        "##UNITS= HZ, HZ, ARBITRARY UNITS",
        f"##.OBSERVE FREQUENCY= {f1.base_frequency:.6f}, {f2.base_frequency:.6f}, ",
        f"##FIRST= {hz1[0]:.6f}, {hz2[0]:.6f}, 1",
        f"##LAST= {hz1[-1]:.6f}, {hz2[-1]:.6f}, {n2}",
        f"##MIN= {hz1.min():.6f}, {hz2.min():.6f}, {int(z.min())}",
        f"##MAX= {hz1.max():.6f}, {hz2.max():.6f}, {int(z.max())}",
        f"##FACTOR= 1, 1, {factor:.10g}",
    ]
    for i in range(n1):
        lines.append(f"##PAGE= F1= {hz1[i]:.6f}")
        lines.append("##DATA TABLE= (F2++(Y..Y)), PROFILE")
        for start, chunk in _affn_rows(z[i]):
            lines.append(f"{start + 1} " + " ".join(str(int(v)) for v in chunk))
    lines += ["##END NTUPLES= nD NMR SPECTRUM", "##END="]
    return lines


# --------------------------------------------------------------------------
# NMReDATA

def _classes(mol, shifts):
    """Equivalence classes of atoms that carry shifts, in a stable order."""
    from ..core.conformers import fast_exchange_groups

    rep = {}
    for group in fast_exchange_groups(mol.rdkit_mol):
        for a in group:
            rep[a] = group[0]
    classes: dict[int, list[int]] = {}
    for a in sorted(shifts):
        classes.setdefault(rep.get(a, a), []).append(a)
    return list(classes.values())


def write_nmredata(result, path, *, solvent: str | None = None) -> Path:
    """Write the structure and its assigned predicted signals as NMReDATA (SDF).

    Atoms are numbered as in the SDF block (1-based, hydrogens explicit).
    Labels are ``H1``, ``C1``... per equivalence class; the 1D lists give
    one signal per class, and HSQC correlations pair each proton class
    with the carbon it is bonded to.
    """
    from rdkit import Chem

    path = Path(path)
    params, mol = result.parameters, result.molecule
    if params is None:
        raise ValueError("this result carries no parameters to assign")
    rd = Chem.Mol(mol.rdkit_mol)
    conf = rd.GetConformer() if rd.GetNumConformers() else None
    if conf is None or len(mol.coords) == rd.GetNumAtoms():
        conf = Chem.Conformer(rd.GetNumAtoms())
        for i, xyz in enumerate(np.asarray(mol.coords, float)):
            conf.SetAtomPosition(i, xyz.tolist())
        rd.RemoveAllConformers()
        rd.AddConformer(conf, assignId=True)
    block = Chem.MolToMolBlock(rd)

    field = result.config.field_mhz if result.config else 400.0
    from ..core.nuclei import get_isotope

    labels, assignment, by_atom = {}, [], {}
    count: dict[str, int] = {}
    for members in _classes(mol, params.shifts):
        el = mol.symbols[members[0]]
        count[el] = count.get(el, 0) + 1
        label = f"{el}{count[el]}"
        shift = float(np.mean([params.shifts[a] for a in members]))
        labels[label] = (el, shift, members)
        for a in members:
            by_atom[a] = label
        assignment.append(f"{label}, {shift:.4f}, " + ", ".join(str(a + 1) for a in members))

    def larmor(nucleus):
        iso = get_isotope(nucleus)
        return field * iso.gamma_mhz_per_t / get_isotope("1H").gamma_mhz_per_t

    tags = {
        "NMREDATA_VERSION": ["1.1"],
        "NMREDATA_LEVEL": ["0"],
        "NMREDATA_ID": [f"Predicted by nmrforge, level {params.level}"],
        "NMREDATA_SOLVENT": [solvent or _SOLVENT.get(result.parameters.metadata.get("solvent"),
                                                     "CDCl3")],
        "NMREDATA_TEMPERATURE": ["298"],
        "NMREDATA_ASSIGNMENT": assignment,
    }
    for nucleus, el in (("1H", "H"), ("13C", "C"), ("15N", "N")):
        sig = [(lab, v) for lab, v in labels.items() if v[0] == el]
        if not sig:
            continue
        rows = [f"Larmor={abs(larmor(nucleus)):.4f}"]
        for lab, (_e, shift, members) in sorted(sig, key=lambda kv: -kv[1][1]):
            rows.append(f"{shift:.4f}, L={lab}, N={len(members)}" if el == "H"
                        else f"{shift:.4f}, L={lab}")
        tags[f"NMREDATA_1D_{nucleus}"] = rows
    hsqc = []
    for lab, (el, _s, members) in labels.items():
        if el != "H":
            continue
        heavy = rd.GetAtomWithIdx(members[0]).GetNeighbors()
        if heavy and heavy[0].GetSymbol() == "C" and heavy[0].GetIdx() in by_atom:
            pair = f"{by_atom[heavy[0].GetIdx()]}/{lab}"
            if pair not in hsqc:
                hsqc.append(pair)
    if hsqc:
        tags["NMREDATA_2D_13C_1J_1H"] = [f"Larmor={field:.4f}", "CorType=HSQC"] + hsqc

    out = [block.rstrip("\n")]
    for tag, rows in tags.items():
        out.append(f"> <{tag}>")
        out.extend(r + "\\" if len(rows) > 1 else r for r in rows)
        out.append("")
    out.append("$$$$")
    path.write_text("\n".join(out) + "\n")
    return path


def export(result, path, **kwargs) -> Path:
    """Write ``result`` in the format named by the file extension.

    ``.jdx``/``.dx``/``.jcamp`` give JCAMP-DX, ``.nmredata``/``.sdf`` give
    NMReDATA.
    """
    suffix = "".join(Path(path).suffixes).lower()
    if suffix.endswith((".jdx", ".dx", ".jcamp")):
        return write_jcamp(result, path, **kwargs)
    if suffix.endswith((".nmredata", ".sdf", ".nmredata.sdf")):
        return write_nmredata(result, path, **kwargs)
    raise ValueError(f"unknown export format {suffix!r}; use .jdx or .nmredata.sdf")
