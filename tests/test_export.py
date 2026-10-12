"""Export to JCAMP-DX and NMReDATA, checked by reading the files back.

When Node.js and the cheminfo parsers NMRium uses are available
(NMRFORGE_NMRJS pointing at a directory with jcampconverter and nmredata
installed), the files are also parsed by those, which is the real test of
whether NMRium will load them.
"""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import nmrforge as nf


def _records(text):
    return {ln.split("=", 1)[0][2:].strip(): ln.split("=", 1)[1].strip()
            for ln in text.splitlines() if ln.startswith("##") and "=" in ln}


def test_jcamp_1d_round_trip(tmp_path):
    r = nf.predict("CC(=O)OCC", "1h")
    path = r.export(tmp_path / "x.jdx")
    text = path.read_text()
    rec = _records(text)
    assert rec["DATA TYPE"] == "NMR SPECTRUM" and rec[".OBSERVE NUCLEUS"] == "^1H"
    n = int(rec["NPOINTS"])
    rows = [ln.split() for ln in text.split("##XYDATA= (X++(Y..Y))")[1].splitlines()
            if ln and not ln.startswith("##")]
    y = np.array([int(v) for row in rows for v in row[1:]], float)
    assert len(y) == n
    hz = float(rec["FIRSTX"]) + np.arange(n) * float(rec["DELTAX"])
    ppm_peak = hz[np.argmax(y)] / float(rec[".OBSERVE FREQUENCY"])
    p = r.parameters
    expected = [v for i, v in p.shifts.items() if p.molecule.symbols[i] == "H"]
    assert min(abs(ppm_peak - e) for e in expected) < 0.05


def test_jcamp_2d_has_ntuples_pages(tmp_path):
    r = nf.predict("CCO", "hsqc")
    text = r.export(tmp_path / "x.jdx", points=(256, 128)).read_text()
    rec = _records(text)
    assert rec["DATA CLASS"] == "NTUPLES" and rec[".NUCLEUS"] == "13C, 1H"
    assert text.count("##PAGE= F1=") == 128


def test_nmredata_assignment_reads_back(tmp_path):
    from rdkit import Chem

    r = nf.predict("CC(=O)OCC", "1h")
    path = r.export(tmp_path / "x.nmredata.sdf")
    mol = next(iter(Chem.SDMolSupplier(str(path), removeHs=False)))
    assert mol.GetNumAtoms() == r.molecule.n_atoms
    rows = [ln.rstrip("\\") for ln in mol.GetProp("NMREDATA_ASSIGNMENT").splitlines()]
    assert len(rows) == 7                                  # 4 carbon + 3 proton classes
    atoms = sorted(int(a) for row in rows for a in row.split(",")[2:])
    assert atoms == sorted(i + 1 for i in r.parameters.shifts
                           if r.molecule.symbols[i] in "CH")
    assert "CorType=HSQC" in mol.GetProp("NMREDATA_2D_13C_1J_1H")


@pytest.mark.skipif(not (os.environ.get("NMRFORGE_NMRJS") and shutil.which("node")),
                    reason="set NMRFORGE_NMRJS to a directory with jcampconverter and nmredata")
def test_nmrium_parsers_read_the_files(tmp_path):
    js = Path(os.environ["NMRFORGE_NMRJS"])
    nf.predict("CC(=O)OCC", "hsqc").export(tmp_path / "h.jdx", points=(256, 128))
    nf.predict("CC(=O)OCC", "1h").export(tmp_path / "e.nmredata.sdf")
    script = js / "_nmrforge_check.mjs"
    script.write_text("""
import { readFileSync } from 'fs';
import { convert } from 'jcampconverter';
import { parseSDF, getNMReData } from 'nmredata';
const d = convert(readFileSync(process.argv[2], 'utf8'), {noContour: true, xy: true}).flatten[0].minMax;
const n = getNMReData({filename: 'e', ...parseSDF(readFileSync(process.argv[3], 'utf8'), {mixedEOL: true})});
console.log(JSON.stringify({rows: d.z.length, cols: d.z[0].length, minY: d.minY, maxY: d.maxY,
                            tags: Object.keys(n)}));
""")
    import json

    out = subprocess.run(["node", str(script), str(tmp_path / "h.jdx"),
                          str(tmp_path / "e.nmredata.sdf")], cwd=js, capture_output=True,
                         text=True, check=True).stdout
    got = json.loads(out)
    assert (got["rows"], got["cols"]) == (128, 256)
    assert got["minY"] < 20 < got["maxY"] < 200
    assert {"ASSIGNMENT", "1D_1H", "2D_13C_1J_1H"} <= set(got["tags"])
