"""The external-dataset registry."""
import pytest

from nmrforge.validate import datasets as ds


def test_every_dataset_says_where_it_comes_from():
    for d in ds.DATASETS:
        assert d.title and d.what and d.use
        assert d.page, f"{d.key} has no source"
        assert d.license, f"{d.key} has no licence"


def test_manual_datasets_explain_why_and_where():
    """A blocked source is only useful if it says what to do instead."""
    for d in ds.DATASETS:
        if d.access != "manual":
            continue
        assert d.blocked_reason, f"{d.key} is manual but does not say why"
        assert d.page.startswith("http") or "docs/" in d.page


def test_noncommercial_sources_are_flagged_unredistributable():
    """CC BY-NC data must never end up in something we ship."""
    for d in ds.DATASETS:
        if "NC" in d.license or "NonCommercial" in d.license:
            assert not d.redistributable, f"{d.key} is NC but marked redistributable"


def test_keys_are_unique_and_path_safe():
    keys = [d.key for d in ds.DATASETS]
    assert len(keys) == len(set(keys))
    assert all(k.replace("-", "").isalnum() for k in keys)


def test_status_covers_every_dataset():
    assert len(ds.status()) == len(ds.DATASETS)
    assert all(state for _d, state in ds.status())


def test_describe_names_the_destination_for_missing_files(tmp_path, monkeypatch):
    monkeypatch.setenv("NMRFORGE_DATA", str(tmp_path))
    text = ds.describe()
    assert str(tmp_path) in text
    assert "nmrshiftdb2withsignals.sd" in text


def test_fetching_a_blocked_source_says_what_to_do_instead(tmp_path, monkeypatch):
    monkeypatch.setenv("NMRFORGE_DATA", str(tmp_path))
    with pytest.raises(RuntimeError, match="Download it from"):
        ds.fetch("nmrshiftdb2")


def test_placeholders_are_written_with_provenance(tmp_path, monkeypatch):
    monkeypatch.setenv("NMRFORGE_DATA", str(tmp_path))
    written = ds.write_placeholders()
    assert written
    for p in written:
        body = p.read_text()
        assert "Licence:" in body
        assert "Redistributable:" in body


def test_present_and_missing_track_the_filesystem(tmp_path, monkeypatch):
    monkeypatch.setenv("NMRFORGE_DATA", str(tmp_path))
    d = ds.BY_KEY["nmrshiftdb2"]
    assert not d.complete
    d.directory.mkdir(parents=True, exist_ok=True)
    for name in d.missing():
        (d.directory / name).write_text("stub")
    assert d.complete
    assert not d.missing()
