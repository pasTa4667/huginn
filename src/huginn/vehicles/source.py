"""Independent, byte-preserving local vehicle snapshots; no image decoding or network.

The source must be quiescent during import. Metadata checks and a second complete
hash pass detect changes; this is not a filesystem point-in-time snapshot against
an adversarial concurrent writer. Publication is atomic, not a power-loss backup.
"""

import ctypes
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

_CHUNK = 1024 * 1024


def _safe_absolute(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if ".." in path.parts:
        raise ValueError(f"unsafe path: {value}")
    path = path.absolute()
    for part in (*reversed(path.parents), path):
        if part.is_symlink():
            raise ValueError(f"symlink path component: {part}")
    return path


def _signature(info: os.stat_result) -> tuple[int, ...]:
    return (
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _scan(root: Path) -> dict[str, tuple[int, ...]]:
    def fail(error: OSError) -> None:
        raise error

    entries = {}
    for directory, folders, files, descriptor in os.fwalk(
        root, follow_symlinks=False, onerror=fail
    ):
        for name in sorted(folders + files):
            relative = (Path(directory) / name).relative_to(root).as_posix()
            if "\\" in relative or any(ord(char) < 32 for char in relative):
                raise ValueError(f"unsafe relative path: {relative!r}")
            info = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
            if not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)):
                raise ValueError(
                    f"expected regular file or directory, not symlink/special: {relative}"
                )
            entries[relative] = _signature(info)
    return dict(sorted(entries.items()))


def _open_file(root: Path, relative: str) -> int:
    """Open beneath root without following symlinks, including intermediate folders."""
    descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        parts = Path(relative).parts
        for part in parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        # NONBLOCK avoids blocking if a regular file was replaced with a FIFO.
        return os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=descriptor)
    finally:
        os.close(descriptor)


def _read_file(root: Path, relative: str, expected: tuple[int, ...], output=None) -> str:
    with os.fdopen(_open_file(root, relative), "rb") as stream:
        if _signature(os.fstat(stream.fileno())) != expected:
            raise ValueError(f"source changed: {relative}")
        digest = hashlib.sha256()
        size = 0
        while chunk := stream.read(_CHUNK):
            size += len(chunk)
            if size > expected[3]:
                raise ValueError(f"source changed: {relative}")
            digest.update(chunk)
            if output is not None:
                output.write(chunk)
        if size != expected[3] or _signature(os.fstat(stream.fileno())) != expected:
            raise ValueError(f"source changed: {relative}")
    return digest.hexdigest()


def _copy_file(root: Path, relative: str, destination: Path, expected: tuple[int, ...]) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as output:
        return _read_file(root, relative, expected, output)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _publish(staged: Path, destination: Path) -> None:
    """Atomic no-replace directory rename on supported macOS/Linux hosts.

    Path.rename alone can silently replace an existing empty directory on POSIX.
    Fail closed on other platforms instead of weakening the publication contract.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        rename = libc.renamex_np
        rename.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
        args = (os.fsencode(staged), os.fsencode(destination), 4)  # RENAME_EXCL
    elif sys.platform == "linux":
        rename = libc.renameat2
        rename.argtypes = (
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        )
        args = (-100, os.fsencode(staged), -100, os.fsencode(destination), 1)  # RENAME_NOREPLACE
    else:
        raise OSError("atomic no-replace publication requires macOS or Linux")
    rename.restype = ctypes.c_int
    if rename(*args) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(destination))


def _code_provenance() -> dict:
    repository = Path(__file__).resolve().parents[3]
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repository, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=repository,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        # no git, as in the Docker image: the revision it was built from, if recorded
        revision, dirty = os.environ.get("HUGINN_CODE_REVISION") or None, None
    return {"code_revision": revision, "code_dirty": dirty}


def import_snapshot(
    source: str | Path, *, output_root: str | Path = "data/vehicles/sources"
) -> Path:
    """Copy every regular file, verify both trees, then publish a unique snapshot.

    Reject links/special files and overlapping trees before copying. Originals
    are opened read-only; malformed image bytes are intentionally preserved.
    Requires payload space plus 1 KiB/entry and 1 MiB metadata headroom. Read-only
    access may update filesystem access times, but never image bytes or mtimes.
    """
    original = _safe_absolute(source)
    root = _safe_absolute(output_root)
    if original == root or original in root.parents or root in original.parents:
        raise ValueError("source and output trees overlap")
    if not original.is_dir():
        raise ValueError(f"source is not a directory: {original}")
    root_signature = _signature(original.stat())
    entries = _scan(original)
    files = {name: info for name, info in entries.items() if stat.S_ISREG(info[2])}
    total_bytes = sum(info[3] for info in files.values())
    root.mkdir(parents=True, exist_ok=True)
    required = total_bytes + len(entries) * 1024 + _CHUNK
    if shutil.disk_usage(root).free < required:
        raise ValueError(f"insufficient disk space: need at least {required} bytes")
    created = datetime.now(UTC)
    snapshot_id = f"{created:%Y%m%dT%H%M%S.%fZ}-{uuid4().hex}"
    with TemporaryDirectory(prefix=".import-", dir=root) as temporary:
        staged = Path(temporary) / "snapshot"
        images = staged / "images"
        images.mkdir(parents=True)
        # Preserve empty subdirectories too, although only files enter the inventory.
        for name, info in entries.items():
            if stat.S_ISDIR(info[2]):
                (images / name).mkdir(parents=True, exist_ok=True)
        inventory = []
        for name, info in files.items():
            checksum = _copy_file(original, name, images / name, info)
            inventory.append({"path": name, "size_bytes": info[3], "sha256": checksum})
        # Verify copied bytes and re-read source bytes independently before publication.
        for row in inventory:
            name = row["path"]
            if _sha256(images / name) != row["sha256"]:
                raise ValueError(f"copied bytes do not match: {name}")
            if _read_file(original, name, files[name]) != row["sha256"]:
                raise ValueError(f"source changed bytes: {name}")
        if _scan(original) != entries or _signature(original.stat()) != root_signature:
            raise ValueError("source changed during import")
        raw_inventory = (json.dumps(inventory, indent=2, ensure_ascii=True) + "\n").encode()
        (staged / "inventory.json").write_bytes(raw_inventory)
        manifest = {
            "format_version": 1,
            "snapshot_id": snapshot_id,
            "created_at": created.isoformat(),
            "source_path": str(original),
            "source_provenance": "local filesystem; independent byte copies; no decoding",
            "source_verification": "metadata and full SHA-256 reread before publication",
            "file_count": len(files),
            "total_bytes": total_bytes,
            "inventory_sha256": hashlib.sha256(raw_inventory).hexdigest(),
            **_code_provenance(),
        }
        (staged / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        destination = root / snapshot_id
        _publish(staged, destination)
    return destination
