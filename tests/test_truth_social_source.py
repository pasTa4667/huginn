import hashlib
import io
import json
from datetime import UTC, datetime
from urllib.error import HTTPError, URLError

import pytest

from kobalos.cli import main
from kobalos.data import truth_social


def post(post_id="123", **changes):
    return {
        "id": post_id,
        "created_at": "2025-03-20T01:02:03Z",
        "content": "Text &amp; Unicode café\nunchanged",
        "url": f"https://truthsocial.com/@realDonaldTrump/{post_id}",
        "media": [],
        **changes,
    }


@pytest.fixture
def serve(monkeypatch):
    def setup(rows=None, *, raw=None, headers=None, error=None):
        payload = raw if raw is not None else json.dumps(rows, ensure_ascii=False).encode()
        monkeypatch.setattr(truth_social, "ARCHIVE_SHA256", hashlib.sha256(payload).hexdigest())
        calls = []

        def urlopen(url, *, timeout):
            calls.append((url, timeout))
            if error:
                raise error
            response = io.BytesIO(payload)
            response.headers = (
                headers if headers is not None else {"Content-Length": str(len(payload))}
            )
            response.status = 200
            return response

        monkeypatch.setattr(truth_social, "urlopen", urlopen)
        return payload, calls

    return setup


def test_defaults_match_approved_pin():
    assert truth_social.ARCHIVE_REVISION == "40a883423715efc76c2f7f157cd9485e73708168"
    assert truth_social.ARCHIVE_URL == (
        "https://raw.githubusercontent.com/stiles/trump-truth-social-archive/"
        "40a883423715efc76c2f7f157cd9485e73708168/data/truth_archive.json"
    )
    assert truth_social.ARCHIVE_SHA256 == (
        "97a45b0f6756729279a189e0eb606368b0e9c0beb20a5a52868241cf4f6555e3"
    )


def test_fetch_preserves_bytes_records_and_allowlisted_provenance(tmp_path, serve, monkeypatch):
    monkeypatch.delenv("X_BEARER_TOKEN", raising=False)
    monkeypatch.setenv("PRIVATE_TEST_SECRET", "must-not-be-recorded")
    rows = [post(), post("124", created_at="2025-03-19T22:00:00-04:00", content=""), post()]
    raw, calls = serve(rows)
    first = truth_social.fetch_archive(output_root=tmp_path)
    second = truth_social.fetch_archive(output_root=tmp_path)
    assert first != second
    assert first.parent == second.parent == tmp_path.resolve()
    assert (first / "archive.json").read_bytes() == (second / "archive.json").read_bytes() == raw
    manifest = json.loads((first / "manifest.json").read_text())
    assert set(manifest) == {
        "format_version",
        "snapshot_id",
        "retrieved_at",
        "repository",
        "revision",
        "url",
        "sha256",
        "size_bytes",
        "license_url",
        "record_count",
        "unique_post_count",
        "duplicate_id_count",
        "nonempty_content_count",
        "earliest_created_at",
        "latest_created_at",
        "field_counts",
    }
    assert manifest["format_version"] == 1
    assert manifest["snapshot_id"] == first.name
    assert manifest["sha256"] == hashlib.sha256(raw).hexdigest()
    assert manifest["size_bytes"] == len(raw)
    assert manifest["revision"] == truth_social.ARCHIVE_REVISION
    assert manifest["url"] == truth_social.ARCHIVE_URL
    assert manifest["license_url"].endswith(f"/{truth_social.ARCHIVE_REVISION}/LICENSE")
    assert datetime.fromisoformat(manifest["retrieved_at"]).tzinfo == UTC
    assert manifest["record_count"] == 3
    assert manifest["unique_post_count"] == 2
    assert manifest["duplicate_id_count"] == 1
    assert manifest["nonempty_content_count"] == 2
    assert manifest["earliest_created_at"] == "2025-03-20T01:02:03+00:00"
    assert manifest["latest_created_at"] == "2025-03-20T02:00:00+00:00"
    assert manifest["field_counts"] == dict.fromkeys(
        ["id", "created_at", "content", "url", "media"], 3
    )
    source = truth_social.TruthSocialSource(first)
    assert list(source.iter_records()) == rows
    assert list(source.iter_texts()) == [row["content"] for row in rows]
    assert source.provenance["sha256"] == manifest["sha256"]
    source.provenance["sha256"] = "modified"
    assert source.provenance["sha256"] == manifest["sha256"]
    assert calls == [(truth_social.ARCHIVE_URL, 30)] * 2
    assert "must-not-be-recorded" not in (first / "manifest.json").read_text()
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([first.name, second.name])


@pytest.mark.parametrize(
    "rows, message",
    [
        ({}, "nonempty JSON array"),
        ([], "nonempty JSON array"),
        ([None], "record 0"),
        ([post(id=123)], "record 0"),
        ([post(content=None)], "record 0"),
        ([post(media={})], "record 0"),
        ([post(created_at="not-a-date")], "timestamp"),
        ([post(created_at="2025-03-20T00:00:00")], "timestamp"),
        ([post(url="https://truthsocial.com/@realDonaldTrump/999")], "URL"),
        ([post(url="https://example.com/@realDonaldTrump/123")], "URL"),
        ([post(url="http://truthsocial.com/@realDonaldTrump/123")], "URL"),
        ([post(url="https://truthsocial.com/@realDonaldTrump/123?access_token=secret")], "URL"),
        ([post(), post(content="conflicting text")], "conflicting duplicate ID"),
    ],
)
def test_invalid_records_leave_no_snapshot(tmp_path, serve, rows, message):
    serve(rows)
    with pytest.raises(ValueError, match=message):
        truth_social.fetch_archive(output_root=tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("raw", [b"[broken", b"\xff", b'[{"id":"123"}]'])
def test_invalid_json_or_missing_fields_fail_without_snapshot(tmp_path, serve, raw):
    serve(raw=raw)
    with pytest.raises(ValueError):
        truth_social.fetch_archive(output_root=tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "headers,limit,message",
    [
        ({"Content-Length": "999999"}, 1000, "size limit"),
        ({}, 10, "size limit"),
        ({"Content-Length": "999"}, 1000, "Content-Length"),
        ({"Content-Length": "bad"}, 1000, "Content-Length"),
    ],
)
def test_download_bounds_and_truncation(tmp_path, serve, headers, limit, message):
    serve([post()], headers=headers)
    with pytest.raises(ValueError, match=message):
        truth_social.fetch_archive(output_root=tmp_path, max_bytes=limit)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "error",
    [
        HTTPError(truth_social.ARCHIVE_URL, 503, "unavailable", {}, None),
        URLError("network unavailable"),
        TimeoutError("timed out"),
    ],
)
def test_http_failures_leave_no_snapshot(tmp_path, serve, error):
    serve([post()], error=error)
    with pytest.raises(ValueError, match="download failed"):
        truth_social.fetch_archive(output_root=tmp_path)
    assert not list(tmp_path.iterdir())


def test_partial_socket_reads_do_not_wait_for_a_full_buffer(tmp_path, serve, monkeypatch):
    payload, _ = serve([post()])

    class PartialResponse(io.BytesIO):
        headers = {}
        status = 200

        def read(self, size=-1):
            # HTTPResponse.read(n) may wait to fill n bytes despite a slow trickle.
            raise TimeoutError("buffered read waited for a full buffer")

        def read1(self, size=-1):
            return super().read(min(size, 7))

    monkeypatch.setattr(truth_social, "urlopen", lambda *a, **k: PartialResponse(payload))
    snapshot = truth_social.fetch_archive(output_root=tmp_path)
    assert (snapshot / "archive.json").read_bytes() == payload


def test_total_download_deadline_leaves_no_snapshot(tmp_path, serve, monkeypatch):
    serve([post()])
    clock = iter([0, truth_social.DOWNLOAD_DEADLINE_SECONDS + 1])
    monkeypatch.setattr(truth_social, "monotonic", lambda: next(clock))
    with pytest.raises(ValueError, match="total time limit"):
        truth_social.fetch_archive(output_root=tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "settings",
    [
        {"timeout": 0},
        {"timeout": float("inf")},
        {"timeout": 121},
        {"max_bytes": 0},
        {"max_bytes": truth_social.MAX_ARCHIVE_BYTES + 1},
    ],
)
def test_invalid_bounds_fail_before_http_or_files(tmp_path, serve, settings):
    _, calls = serve([post()])
    with pytest.raises(ValueError):
        truth_social.fetch_archive(output_root=tmp_path, **settings)
    assert not calls
    assert not list(tmp_path.iterdir())


def test_publication_failure_cleans_staging_and_keeps_prior_snapshot(tmp_path, serve, monkeypatch):
    serve([post()])
    previous = truth_social.fetch_archive(output_root=tmp_path)
    original = (previous / "manifest.json").read_bytes()

    def fail_rename(*args, **kwargs):
        raise OSError("simulated publication failure")

    monkeypatch.setattr(truth_social.Path, "rename", fail_rename)
    with pytest.raises(OSError, match="publication failure"):
        truth_social.fetch_archive(output_root=tmp_path)
    assert list(tmp_path.iterdir()) == [previous]
    assert (previous / "manifest.json").read_bytes() == original


def test_checksum_mismatch_is_not_published(tmp_path, serve, monkeypatch):
    serve([post()])
    monkeypatch.setattr(truth_social, "ARCHIVE_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        truth_social.fetch_archive(output_root=tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("tamper", ["archive", "manifest", "missing"])
def test_local_reload_checks_integrity_without_network(tmp_path, serve, monkeypatch, tamper):
    serve([post()])
    snapshot = truth_social.fetch_archive(output_root=tmp_path)
    source = truth_social.TruthSocialSource(snapshot)
    if tamper == "archive":
        (snapshot / "archive.json").write_text("[]")
    elif tamper == "manifest":
        manifest_path = snapshot / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["record_count"] = 999
        manifest_path.write_text(json.dumps(manifest))
    else:
        (snapshot / "manifest.json").unlink()

    def unexpected_network(*args, **kwargs):
        raise AssertionError("local reading must not use the network")

    monkeypatch.setattr(truth_social, "urlopen", unexpected_network)
    with pytest.raises(ValueError, match="snapshot"):
        list(source.iter_records())


def test_cli_fetch_and_readable_failure(tmp_path, serve, capsys, monkeypatch):
    serve([post()])
    assert main(["tariffs", "fetch", "--output-root", str(tmp_path)]) == 0
    assert str(next(tmp_path.iterdir())) in capsys.readouterr().out

    def unavailable(*args, **kwargs):
        raise URLError("down")

    monkeypatch.setattr(truth_social, "urlopen", unavailable)
    assert main(["tariffs", "fetch", "--output-root", str(tmp_path)]) == 1
    assert "download failed" in capsys.readouterr().err
    assert len(list(tmp_path.iterdir())) == 1
