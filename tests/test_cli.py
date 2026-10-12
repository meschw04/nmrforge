"""The command-line entry points named in the Supplementary Information run."""

from typer.testing import CliRunner

from nmrforge.cli import app

runner = CliRunner()


def test_levels_lists_every_level():
    from nmrforge.api import LEVELS

    result = runner.invoke(app, ["levels"], env={"COLUMNS": "250"})
    assert result.exit_code == 0, result.output
    for name in LEVELS:
        assert name in result.output


def test_experiments_lists_hsqc():
    result = runner.invoke(app, ["experiments"])
    assert result.exit_code == 0, result.output
    assert "hsqc" in result.output
