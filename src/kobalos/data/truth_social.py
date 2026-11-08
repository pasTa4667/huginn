"""Pinned public Truth Social archive: bounded retrieval and verified local records.

Content is preserved, not cleaned, attributed, deduplicated, or selected for labels.
The JSON parser materializes the archive in memory, bounded by MAX_ARCHIVE_BYTES.
"""

import hashlib
import json
import math
import re
from collections.abc import Iterator
from datetime import UTC, datetime
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.request import urlopen
from uuid import uuid4

REPOSITORY = "https://github.com/stiles/trump-truth-social-archive"
ARCHIVE_REVISION = "40a883423715efc76c2f7f157cd9485e73708168"
ARCHIVE_URL = (
    "https://raw.githubusercontent.com/stiles/trump-truth-social-archive/"
    f"{ARCHIVE_REVISION}/data/truth_archive.json"
)
ARCHIVE_SHA256 = "97a45b0f6756729279a189e0eb606368b0e9c0beb20a5a52868241cf4f6555e3"
LICENSE_URL = f"{REPOSITORY}/blob/{ARCHIVE_REVISION}/LICENSE"
MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
DOWNLOAD_DEADLINE_SECONDS = 120
FIELDS = ("id", "created_at", "content", "url", "media")


def _timestamp(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
        if parsed.tzinfo is None:
            raise ValueError("timezone required")
        return parsed.astimezone(UTC)
    except (ValueError, OverflowError) as exc:
        raise ValueError("invalid timestamp (expected ISO 8601 with timezone)") from exc


def _validate_archive(raw: bytes) -> tuple[list[dict], dict]:
    try:
        rows = json.loads(raw.decode("utf-8"))
    except (UnicodeError, ValueError) as exc:
        raise ValueError("archive is not valid UTF-8 JSON") from exc
    if not isinstance(rows, list) or not rows:
        raise ValueError("archive must be a nonempty JSON array")

    seen = {}
    earliest = latest = None
    for index, row in enumerate(rows):
        if (
            not isinstance(row, dict)
            or any(not isinstance(row.get(key), str) for key in FIELDS[:4])
            or not isinstance(row.get("media"), list)
            or not re.fullmatch(r"[1-9][0-9]*", row["id"])
        ):
            raise ValueError(
                f"invalid archive record {index}: expected ID/timestamp/content/URL/media"
            )
        try:
            created_at = _timestamp(row["created_at"])
        except ValueError as exc:
            raise ValueError(f"archive record {index}: {exc}") from exc
        if not re.fullmatch(rf"https://truthsocial\.com/@[A-Za-z0-9_]+/{row['id']}", row["url"]):
            raise ValueError(f"archive record {index}: URL does not match Truth Social post ID")
        if row["id"] in seen and seen[row["id"]] != row:
            raise ValueError(f"archive record {index}: conflicting duplicate ID {row['id']}")
        seen[row["id"]] = row
        earliest = min(earliest, created_at) if earliest else created_at
        latest = max(latest, created_at) if latest else created_at

    return rows, {
        "record_count": len(rows),
        "unique_post_count": len(seen),
        "duplicate_id_count": len(rows) - len(seen),
        "nonempty_content_count": sum(bool(row["content"].strip()) for row in rows),
        "earliest_created_at": earliest.isoformat(),
        "latest_created_at": latest.isoformat(),
        "field_counts": {key: sum(key in row for row in rows) for key in FIELDS},
    }


def _download(destination: Path, *, timeout: float, max_bytes: int) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    deadline = monotonic() + DOWNLOAD_DEADLINE_SECONDS
    try:
        with urlopen(ARCHIVE_URL, timeout=timeout) as response, destination.open("xb") as output:
            if response.status != 200:
                raise ValueError(f"archive download failed: HTTP {response.status}")
            declared = response.headers.get("Content-Length")
            if declared is not None:
                try:
                    declared = int(declared)
                except ValueError as exc:
                    raise ValueError("invalid download Content-Length") from exc
                if declared < 0:
                    raise ValueError("invalid download Content-Length")
                if declared > max_bytes:
                    raise ValueError("archive download exceeds size limit")
            while True:
                if monotonic() > deadline:
                    raise ValueError("archive download failed: total time limit exceeded")
                # One socket read lets the deadline interrupt a slow trickle of bytes.
                chunk = response.read1(min(64 * 1024, max_bytes - size + 1))
                if not chunk:
                    break
                size += len(chunk)
                if size > max_bytes:
                    raise ValueError("archive download exceeds size limit")
                output.write(chunk)
                digest.update(chunk)
            if declared is not None and size != declared:
                raise ValueError("download size does not match Content-Length (possibly truncated)")
    except (OSError, HTTPException) as exc:
        raise ValueError(f"archive download failed: {exc}") from exc
    checksum = digest.hexdigest()
    if checksum != ARCHIVE_SHA256:
        raise ValueError("archive SHA-256 does not match the approved pinned snapshot")
    return size, checksum


def fetch_archive(
    *,
    output_root: str | Path = "data/tariffs/sources",
    timeout: float = 30,
    max_bytes: int = MAX_ARCHIVE_BYTES,
) -> Path:
    """Save exact bytes and provenance; publish a unique directory only on success.

    The per-socket timeout and total deadline bound slow downloads; the deadline
    is checked between reads, so a final read can take up to one socket timeout.
    The size limit cannot be raised beyond the supported local parser bound.
    """
    if not math.isfinite(timeout) or not 0 < timeout <= DOWNLOAD_DEADLINE_SECONDS:
        raise ValueError("timeout must be positive and at most 120 seconds")
    if not 0 < max_bytes <= MAX_ARCHIVE_BYTES:
        raise ValueError("max_bytes must be positive and at most 64 MiB")
    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fetch-", dir=root) as temporary:
        staged = Path(temporary) / "snapshot"
        staged.mkdir()
        archive = staged / "archive.json"
        size, checksum = _download(archive, timeout=timeout, max_bytes=max_bytes)
        _, summary = _validate_archive(archive.read_bytes())
        retrieved_at = datetime.now(UTC)
        snapshot_id = f"{retrieved_at:%Y%m%dT%H%M%S.%fZ}-{uuid4().hex[:8]}"
        manifest = {
            "format_version": 1,
            "snapshot_id": snapshot_id,
            "retrieved_at": retrieved_at.isoformat(),
            "repository": REPOSITORY,
            "revision": ARCHIVE_REVISION,
            "url": ARCHIVE_URL,
            "sha256": checksum,
            "size_bytes": size,
            "license_url": LICENSE_URL,
            **summary,
        }
        (staged / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        snapshot = root / snapshot_id
        if snapshot.exists():
            raise FileExistsError(f"snapshot already exists: {snapshot}")
        staged.rename(snapshot)
    return snapshot


def _load_snapshot(snapshot: Path) -> tuple[dict, list[dict]]:
    try:
        with (snapshot / "manifest.json").open("rb") as file:
            manifest = json.loads(file.read(64 * 1024))
        expected = {
            "format_version": 1,
            "snapshot_id": snapshot.name,
            "repository": REPOSITORY,
            "revision": ARCHIVE_REVISION,
            "url": ARCHIVE_URL,
            "sha256": ARCHIVE_SHA256,
            "license_url": LICENSE_URL,
        }
        if not isinstance(manifest, dict) or any(manifest.get(k) != v for k, v in expected.items()):
            raise ValueError("incompatible manifest provenance")
        _timestamp(manifest.get("retrieved_at", ""))
        with (snapshot / "archive.json").open("rb") as file:
            raw = file.read(MAX_ARCHIVE_BYTES + 1)
        if len(raw) > MAX_ARCHIVE_BYTES or len(raw) != manifest.get("size_bytes"):
            raise ValueError("archive size mismatch")
        if hashlib.sha256(raw).hexdigest() != manifest["sha256"]:
            raise ValueError("archive SHA-256 mismatch")
        rows, summary = _validate_archive(raw)
        if any(manifest.get(k) != v for k, v in summary.items()):
            raise ValueError("archive summary mismatch")
        return manifest, rows
    except (OSError, ValueError, TypeError) as exc:
        raise ValueError(f"invalid archive snapshot: {exc}") from exc


class TruthSocialSource:
    """Read verified local structured records, with a small TextSource adapter.

    Record order, duplicate identical rows, empty content, HTML, and Unicode are
    preserved. Every iteration revalidates local integrity without network access.
    """

    def __init__(self, snapshot: str | Path) -> None:
        self.snapshot = Path(snapshot).resolve()
        self._manifest, _ = _load_snapshot(self.snapshot)

    @property
    def provenance(self) -> dict[str, str]:
        return {
            key: self._manifest[key]
            for key in ("repository", "revision", "url", "sha256", "license_url", "snapshot_id")
        }

    def iter_records(self) -> Iterator[dict]:
        manifest, rows = _load_snapshot(self.snapshot)
        if manifest != self._manifest:
            raise ValueError("archive snapshot manifest changed after source construction")
        yield from rows

    def iter_texts(self) -> Iterator[str]:
        for row in self.iter_records():
            yield row["content"]
