"""ORCA must run under the OpenMPI major version it was built for."""

from pathlib import Path

from nmrforge.engines.orca import find_mpi


def _fake_mpirun(root: Path, version: str) -> Path:
    bin_ = root / "bin"
    bin_.mkdir(parents=True)
    exe = bin_ / "mpirun"
    exe.write_text(f"#!/bin/sh\necho 'mpirun (Open MPI) {version}'\n")
    exe.chmod(0o755)
    return bin_


def test_a_mismatched_openmpi_on_path_is_skipped(tmp_path, monkeypatch):
    orca = tmp_path / "orca_6_1_1_linux_x86-64_shared_openmpi418" / "orca"
    orca.parent.mkdir()
    old = _fake_mpirun(tmp_path / "old", "3.1.4")
    new = _fake_mpirun(tmp_path / "new", "4.1.4")
    monkeypatch.delenv("NMRFORGE_MPI_HOME", raising=False)
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.setenv("PATH", f"{old}:{new}")
    assert find_mpi(orca) == new


def test_no_matching_openmpi_is_reported_not_guessed(tmp_path, monkeypatch):
    orca = tmp_path / "orca_6_1_1_linux_x86-64_shared_openmpi418" / "orca"
    orca.parent.mkdir()
    old = _fake_mpirun(tmp_path / "old", "3.1.4")
    monkeypatch.delenv("NMRFORGE_MPI_HOME", raising=False)
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.setenv("PATH", str(old))
    assert find_mpi(orca) is None


def test_the_environment_variable_wins(tmp_path, monkeypatch):
    orca = tmp_path / "orca_6_1_1_linux_x86-64_shared_openmpi418" / "orca"
    orca.parent.mkdir()
    a = _fake_mpirun(tmp_path / "a", "4.1.8")
    b = _fake_mpirun(tmp_path / "b", "4.1.4")
    monkeypatch.setenv("NMRFORGE_MPI_HOME", str(b.parent))
    monkeypatch.setenv("PATH", str(a))
    assert find_mpi(orca) == b
