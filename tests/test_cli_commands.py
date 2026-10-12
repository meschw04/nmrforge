"""The CLI commands print what they claim and write the files they promise.

Asserted: ``predict`` prints a summary and peak table and writes a PNG and a
CSV whose ppm columns match the result; ``params`` tabulates the shifts the
API returns; ``experiments --category`` filters; ``doctor`` names every
external program; ``data`` reports and initialises a dataset tree offline.
"""

import csv

import pytest
from typer.testing import CliRunner

from nmrforge.cli import app

runner = CliRunner()
WIDE = {"COLUMNS": "250"}


def _invoke(args, env=None):
    result = runner.invoke(app, args, env={**WIDE, **(env or {})})
    assert result.exit_code == 0, result.output
    return result.output


def test_predict_prints_summary_and_writes_plot_and_csv(tmp_path):
    png, peaks = tmp_path / "cosy.png", tmp_path / "cosy.csv"
    out = _invoke(["predict", "CCO", "-e", "cosy", "-l", "fast", "--nprocs", "1",
                   "--out", str(png), "--peaks", str(peaks)])

    assert "cosy" in out and "C2H6O" in out
    assert "peak list written" in out and "plot written" in out
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    rows = list(csv.reader(peaks.open()))
    assert rows[0] == ["F0_1H_ppm", "F1_1H_ppm", "intensity", "phase_deg"]
    body = [[float(x) for x in r] for r in rows[1:]]
    assert len(body) > 0
    # ethanol protons sit between 1 and 4 ppm on both axes
    for f2, f1, inten, phase in body:
        assert 0.5 < f2 < 5.0 and 0.5 < f1 < 5.0
        assert inten >= 0.0
        assert -180.0 <= phase <= 180.0
    # a COSY has a diagonal: some peaks sit at F1 == F2
    assert any(abs(f2 - f1) < 0.01 for f2, f1, *_ in body)


def test_predict_1d_csv_has_one_ppm_column_with_the_methyl_and_methylene(tmp_path):
    import nmrforge as nf

    peaks = tmp_path / "c.csv"
    _invoke(["predict", "CCO", "-e", "13c", "--nprocs", "1", "--peaks", str(peaks)])
    rows = list(csv.reader(peaks.open()))
    assert rows[0] == ["F0_13C_ppm", "intensity", "phase_deg"]
    got = sorted(float(r[0]) for r in rows[1:])
    want = sorted(nf.predict("CCO", "13c").peaks.ppm(0))
    assert got == pytest.approx(want, abs=1e-4)


def test_predict_rejects_an_unknown_experiment():
    result = runner.invoke(app, ["predict", "CCO", "-e", "nosuch"])
    assert result.exit_code != 0
    assert "unknown experiment" in str(result.exception)


def test_params_lists_the_shifts_the_api_computes():
    import nmrforge as nf

    p = nf.parameters("CCO", "fast")
    out = _invoke(["params", "CCO", "--level", "fast", "--nprocs", "1"])

    assert "C2H6O" in out and p.level in out
    for atom, shift in p.shifts.items():
        assert f"{shift:.3f}" in out, atom
    assert "couplings above 1 Hz" in out
    assert "H-H" in out or "C-H" in out


@pytest.mark.parametrize("category, inside, outside", [
    ("3D", "hnca", "cosy"),
    ("2D-homo", "cosy", "hsqc"),
])
def test_experiments_category_filter(category, inside, outside):
    from nmrforge.experiments.library import CATEGORIES

    assert CATEGORIES[inside] == category
    out = _invoke(["experiments", "--category", category])
    names = {line.split("│")[1].strip() for line in out.splitlines()
             if line.count("│") >= 5}
    assert inside in names
    assert outside not in names
    assert names <= {n for n, c in CATEGORIES.items() if c == category}


def test_experiments_unknown_category_lists_nothing():
    out = _invoke(["experiments", "-c", "7D"])
    assert "hsqc" not in out


def test_doctor_reports_every_external_program():
    out = _invoke(["doctor"])
    for name in ("ORCA", "xtb", "crest", "pyscf"):
        assert name in out
    assert "level='fast' runs with no external" in out


def test_data_reports_missing_datasets_in_an_empty_root(tmp_path):
    from nmrforge.validate.datasets import DATASETS

    out = _invoke(["data"], env={"NMRFORGE_DATA": str(tmp_path)})
    assert str(tmp_path) in out.replace("\n", "")
    assert "missing" in out
    manual = [d for d in DATASETS if d.access == "manual" and d.files]
    if manual:
        assert "To fetch by hand" in out
    assert list(tmp_path.iterdir()) == []


def test_data_init_writes_a_readme_per_dataset_and_can_filter(tmp_path):
    from nmrforge.validate.datasets import DATASETS

    key = next(d.key for d in DATASETS if d.access != "runtime")
    out = _invoke(["data", "--init", key], env={"NMRFORGE_DATA": str(tmp_path)})

    expected = {d.key for d in DATASETS if d.access != "runtime"}
    made = {p.name for p in tmp_path.iterdir() if (p / "README.md").exists()}
    assert made == expected
    assert f"created {len(expected)} dataset directories" in out
    shown = [d.title for d in DATASETS if d.title in out]
    assert shown == [d.title for d in DATASETS if d.key == key]
