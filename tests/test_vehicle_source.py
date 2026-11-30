"""Offline contracts for byte-preserving vehicle snapshots."""

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from kobalos.cli import main
from kobalos.vehicles import source


@pytest.fixture
def collection(tmp_path):
    root = tmp_path / "originals"
    (root / "nested").mkdir(parents=True)
    (root / "nested/car.jpg").write_bytes(b"not even a decodable image")
    (root / "empty.png").write_bytes(b"")
    return root


def test_independent_versioned_verified_copies(collection, tmp_path):
    output = tmp_path / "snapshots"
    first = source.import_snapshot(collection, output_root=output)
    second = source.import_snapshot(collection, output_root=output)
    assert first != second
    inventory_bytes = (first / "inventory.json").read_bytes()
    inventory = json.loads(inventory_bytes)
    manifest = json.loads((first / "manifest.json").read_text())
    assert manifest["file_count"] == 2
    assert manifest["total_bytes"] == len(b"not even a decodable image")
    assert manifest["inventory_sha256"] == hashlib.sha256(inventory_bytes).hexdigest()
    assert manifest["source_path"] == str(collection)
    assert manifest["code_revision"]
    for row in inventory:
        original = collection / row["path"]
        copy = first / "images" / row["path"]
        assert copy.read_bytes() == original.read_bytes()
        assert row["sha256"] == hashlib.sha256(original.read_bytes()).hexdigest()
        assert row["size_bytes"] == original.stat().st_size
        assert copy.stat().st_ino != original.stat().st_ino
    (collection / "nested/car.jpg").write_bytes(b"changed")
    assert (first / "images/nested/car.jpg").read_bytes() == b"not even a decodable image"


@pytest.mark.parametrize("kind", ["file", "directory", "fifo"])
def test_reject_links_and_special_files(collection, tmp_path, kind):
    bad = collection / "bad"
    if kind == "fifo":
        os.mkfifo(bad)
    else:
        bad.symlink_to(collection / ("empty.png" if kind == "file" else "nested"))
    output = tmp_path / "snapshots"
    with pytest.raises(ValueError, match="regular|symlink"):
        source.import_snapshot(collection, output_root=output)
    assert not output.exists() or not list(output.iterdir())


@pytest.mark.parametrize("placement", ["inside", "same", "parent"])
def test_reject_overlap(collection, placement):
    output = {"inside": collection / "copies", "same": collection, "parent": collection.parent}[
        placement
    ]
    with pytest.raises(ValueError, match="overlap"):
        source.import_snapshot(collection, output_root=output)
    assert not (collection / "copies").exists()


def test_reject_unsafe_output_and_linked_roots(collection, tmp_path):
    alias = tmp_path / "alias"
    alias.symlink_to(collection, target_is_directory=True)
    for path in (alias, collection / ".." / "originals"):
        with pytest.raises(ValueError, match="symlink|unsafe"):
            source.import_snapshot(path, output_root=tmp_path / "output")
    with pytest.raises(ValueError, match="symlink"):
        source.import_snapshot(collection, output_root=alias / "output")


def test_disk_space_checked_before_copy(collection, tmp_path, monkeypatch):
    monkeypatch.setattr(source.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    output = tmp_path / "snapshots"
    with pytest.raises(ValueError, match="space"):
        source.import_snapshot(collection, output_root=output)
    assert not list(output.iterdir())


@pytest.mark.parametrize("failure", ["write", "changed", "added", "corrupt"])
def test_failed_copy_cleans_staging(collection, tmp_path, monkeypatch, failure):
    original = source._copy_file

    def interrupted(*args, **kwargs):
        result = original(*args, **kwargs)
        if failure == "write":
            raise OSError("disk failure")
        if failure == "changed":
            (collection / "nested/car.jpg").write_bytes(b"changed bytes")
        if failure == "added":
            (collection / "new.jpg").write_bytes(b"new")
        if failure == "corrupt":
            Path(args[2]).write_bytes(b"corrupt copy")
        return result

    monkeypatch.setattr(source, "_copy_file", interrupted)
    output = tmp_path / "snapshots"
    with pytest.raises((ValueError, OSError)):
        source.import_snapshot(collection, output_root=output)
    assert not list(output.iterdir())


def test_publication_never_overwrites_even_empty_directory(tmp_path):
    staged = tmp_path / "stage"
    staged.mkdir()
    (staged / "data").write_bytes(b"bytes")
    target = tmp_path / "existing"
    target.mkdir()
    with pytest.raises(FileExistsError):
        source._publish(staged, target)
    assert list(target.iterdir()) == []
    assert staged.exists()


@pytest.mark.parametrize("name", ["bad\\\\name.jpg", "bad\nname.jpg"])
def test_unsafe_relative_names(collection, tmp_path, name):
    (collection / name).write_bytes(b"bad name")
    with pytest.raises(ValueError, match="unsafe"):
        source.import_snapshot(collection, output_root=tmp_path / "output")


def test_hash_reread_detects_changed_bytes_with_same_metadata(collection, tmp_path, monkeypatch):
    signature = source._signature
    # Model a filesystem with coarse/unreliable change timestamps.
    monkeypatch.setattr(source, "_signature", lambda info: signature(info)[:4])
    copy_file = source._copy_file

    def mutate(*args):
        result = copy_file(*args)
        if args[1] == "nested/car.jpg":
            (collection / "nested/car.jpg").write_bytes(b"x" * len(b"not even a decodable image"))
        return result

    monkeypatch.setattr(source, "_copy_file", mutate)
    with pytest.raises(ValueError, match="source changed bytes"):
        source.import_snapshot(collection, output_root=tmp_path / "output")
    assert list((tmp_path / "output").iterdir()) == []


def test_empty_directories_preserved(tmp_path):
    collection = tmp_path / "empty"
    (collection / "nested").mkdir(parents=True)
    snapshot = source.import_snapshot(collection, output_root=tmp_path / "output")
    assert (snapshot / "images/nested").is_dir()
    assert json.loads((snapshot / "inventory.json").read_text()) == []


def test_scan_errors_are_not_silently_omitted(collection, tmp_path, monkeypatch):
    def unreadable(*args, onerror, **kwargs):
        onerror(PermissionError("unreadable subtree"))
        return iter(())

    monkeypatch.setattr(source.os, "fwalk", unreadable)
    with pytest.raises(PermissionError, match="unreadable"):
        source.import_snapshot(collection, output_root=tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_publication_failure_cleans_staging(collection, tmp_path, monkeypatch):
    def fail(*args):
        raise OSError("publication failed")

    monkeypatch.setattr(source, "_publish", fail)
    with pytest.raises(OSError, match="publication failed"):
        source.import_snapshot(collection, output_root=tmp_path / "output")
    assert list((tmp_path / "output").iterdir()) == []


def test_cli(collection, tmp_path, capsys):
    assert (
        main(
            [
                "vehicles",
                "import",
                "--source",
                str(collection),
                "--output-root",
                str(tmp_path / "output"),
            ]
        )
        == 0
    )
    assert "snapshot:" in capsys.readouterr().out
    assert main(["vehicles", "import", "--source", str(tmp_path / "missing")]) == 1
    assert "vehicles import:" in capsys.readouterr().err
