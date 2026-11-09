import csv
import hashlib
import io
import json
from pathlib import Path

import pytest

from kobalos.cli import main
from kobalos.data import truth_social
from kobalos.tariffs.dataset import clean_text, prepare_candidates


def post(post_id, content, **changes):
    return {
        "id": str(post_id),
        "created_at": "2025-03-20T01:00:00Z",
        "content": content,
        "url": f"https://truthsocial.com/@realDonaldTrump/{post_id}",
        "media": [],
        **changes,
    }


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    def create(rows):
        raw = json.dumps(rows, ensure_ascii=True).encode()
        monkeypatch.setattr(truth_social, "ARCHIVE_SHA256", hashlib.sha256(raw).hexdigest())

        def urlopen(*args, **kwargs):
            response = io.BytesIO(raw)
            response.status = 200
            response.headers = {"Content-Length": str(len(raw))}
            return response

        monkeypatch.setattr(truth_social, "urlopen", urlopen)
        path = truth_social.fetch_archive(output_root=tmp_path / "sources")

        def forbidden(*args, **kwargs):
            pytest.fail("preparation must not use the network")

        monkeypatch.setattr(truth_social, "urlopen", forbidden)
        return path

    return create


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("<p>Hello &amp; café</p><p>Next<br>line &lt; 5</p>", "Hello & café Next line < 5"),
        ('  A\n\t"quote",\u00a0B  ', 'A "quote", B'),
        ("café — 中文 😀 François", "café — 中文 😀 François"),
        ("price < 5 &amp; cost > 2", "price < 5 & cost > 2"),
        ("&lt;b&gt;literal&lt;/b&gt;", "<b>literal</b>"),
        ("We’re ready — café 😀".encode().decode("latin-1"), "We’re ready — café 😀"),
    ],
)
def test_conservative_cleaning(raw, expected):
    text, actions, problems = clean_text(raw)
    assert text == expected
    assert not problems
    if raw == "We’re ready — café 😀".encode().decode("latin-1"):
        assert "latin1_utf8_repair" in actions


@pytest.mark.parametrize(
    "raw",
    ["bad � text", "mixed café â\x80\x99", "literal \\u2019", "bad \x00 text", "bad \ud800", "â€™"],
)
def test_unresolved_encoding_is_flagged_not_guessed(raw):
    _, _, problems = clean_text(raw)
    assert "unresolved_encoding" in problems


def test_deterministic_order_duplicates_exclusions_and_untouched_source(tmp_path, snapshot):
    rows = [
        post(10, "<p>Same &amp; text</p>"),
        post(2, "Same & text"),
        post(3, "Another topic", created_at="2025-03-19T21:00:00-04:00"),
        post(4, "Old", created_at="2025-03-19T23:59:59Z"),
        post(5, "", media=["image.jpg"]),
        post(6, "Unknown speaker", url="https://truthsocial.com/@someone/6"),
        post(7, "bad � text"),
        post(8, "https://example.org/article", media=["image.jpg"]),
        post(9, 'A self contained, "quoted" caption', media=["image.jpg"]),
        post(11, "<script>hidden()</script>Visible"),
        post(12, "tariffs are discussed here"),
        post(13, '<img src="missing.jpg">'),
    ]
    rows.append(rows[1].copy())
    source = snapshot(rows)
    before = {p.name: p.read_bytes() for p in source.iterdir()}
    batch = prepare_candidates(source, output_root=tmp_path / "labeling")
    labels = read_csv(batch / "labels.csv")
    assert [r["post_id"] for r in labels] == ["2", "3", "9", "12"]
    assert labels[1]["created_at"] == "2025-03-20T01:00:00+00:00"
    assert labels[2]["text"] == 'A self contained, "quoted" caption'
    assert "media_context" in labels[2]["review_flags"]
    assert all(r["tariff_related"] == r["impact_bullish"] == "" for r in labels)
    assert all(r["review_status"] == "pending" for r in labels)
    exclusions = read_csv(batch / "exclusions.csv")
    assert {r["reason"] for r in exclusions} >= {
        "before_start",
        "no_text",
        "account_mismatch",
        "unresolved_encoding",
        "link_only",
        "exact_text_duplicate",
        "duplicate_id",
        "unsupported_html",
    }
    assert next(r for r in exclusions if r["post_id"] == "10")["duplicate_of"] == "2"
    posts = json.loads((batch / "posts.json").read_text())
    assert next(r for r in posts if r["post_id"] == "2")["raw_record_index"] == 1
    assert all(r["source_url"].endswith("/" + r["post_id"]) for r in posts)
    assert {p.name: p.read_bytes() for p in source.iterdir()} == before
    assert not read_csv(batch / "replacements.csv")


def test_repost_markers_are_reviewed_without_inventing_post_type_metadata(tmp_path, snapshot):
    source = snapshot(
        [
            post(1, "RT @someone"),
            post(2, "RT @someone: Complete displayed quotation"),
            post(3, "Ordinary self-contained text", reblogs_count=500),
        ]
    )
    batch = prepare_candidates(source, output_root=tmp_path / "labeling")
    labels = read_csv(batch / "labels.csv")
    assert [row["post_id"] for row in labels] == ["2", "3"]
    assert "possible_repost" in labels[0]["review_flags"]
    assert "possible_repost" not in labels[1]["review_flags"]
    exclusions = read_csv(batch / "exclusions.csv")
    assert exclusions[0]["reason"] == "missing_context"


def test_first_300_and_replacement_order_ignore_labels_and_input_order(tmp_path, snapshot):
    # Numeric ID ties, not lexicographic order; each text is distinct even after cleaning.
    source = snapshot([post(i, f"Example {i}") for i in range(305, 0, -1)])
    batch = prepare_candidates(source, output_root=tmp_path / "labeling")
    labels = read_csv(batch / "labels.csv")
    replacements = read_csv(batch / "replacements.csv")
    assert [int(r["post_id"]) for r in labels] == list(range(1, 301))
    assert [int(r["post_id"]) for r in replacements] == list(range(301, 306))
    assert [int(r["selection_rank"]) for r in labels + replacements] == list(range(1, 306))
    assert all(not r["tariff_related"] and not r["impact_bullish"] for r in labels + replacements)


def test_near_duplicate_review_is_lexical_and_does_not_remove_rows(tmp_path, snapshot):
    source = snapshot(
        [
            post(3, "alpha beta gamma delta epsilon zeta eta theta iota ten"),
            post(2, "alpha beta gamma delta epsilon zeta eta theta iota nine"),
            post(1, "alpha beta gamma delta epsilon zeta eta theta iota nine ten"),
            post(4, "An unrelated sentence about a completely different subject"),
        ]
    )
    batch = prepare_candidates(source, output_root=tmp_path / "labeling")
    pairs = read_csv(batch / "duplicate_review.csv")
    assert [(r["earlier_post_id"], r["later_post_id"]) for r in pairs] == [("1", "2"), ("1", "3")]
    assert all(r["decision"] == r["review_notes"] == "" for r in pairs)
    assert len(read_csv(batch / "labels.csv")) == 4
    assert all("near_duplicate" in r["review_flags"] for r in read_csv(batch / "labels.csv")[:3])


def test_artifacts_bind_context_guide_and_source_and_do_not_overwrite(tmp_path, snapshot):
    source = snapshot([post(1, "Readable example")])
    first = prepare_candidates(source, output_root=tmp_path / "labeling")
    before = {p.name: p.read_bytes() for p in first.iterdir()}
    second = prepare_candidates(source, output_root=tmp_path / "labeling")
    assert first != second
    assert before == {p.name: p.read_bytes() for p in first.iterdir()}
    manifest = json.loads((first / "manifest.json").read_text())
    assert manifest["source"]["snapshot_path"] == str(source.resolve())
    assert manifest["source"]["sha256"] == truth_social.ARCHIVE_SHA256
    assert manifest["guide_status"] == "draft_pending_checkpoint_a"
    assert manifest["counts"]["selected"] == 1
    for name, digest in manifest["initial_file_sha256"].items():
        assert hashlib.sha256((first / name).read_bytes()).hexdigest() == digest
    assert "future prices" in (first / "guide.md").read_text()
    assert "SECRET" not in (first / "manifest.json").read_text()


def test_cli_and_invalid_input_leave_no_complete_batch(tmp_path, snapshot, capsys):
    source = snapshot([post(1, "Text")])
    output = tmp_path / "labeling"
    assert main(["tariffs", "prepare", str(source), "--output-root", str(output)]) == 0
    assert "review" in capsys.readouterr().out
    batches = list(output.iterdir())
    (source / "archive.json").write_bytes(b"broken")
    assert main(["tariffs", "prepare", str(source), "--output-root", str(output)]) == 1
    assert "invalid archive snapshot" in capsys.readouterr().err
    assert list(output.iterdir()) == batches


def test_write_failure_does_not_publish_batch(tmp_path, snapshot, monkeypatch):
    source = snapshot([post(1, "Text")])
    original = Path.write_text

    def fail_manifest(self, *args, **kwargs):
        if self.name == "manifest.json":
            raise OSError("disk full")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_manifest)
    with pytest.raises(OSError, match="disk full"):
        prepare_candidates(source, output_root=tmp_path / "labeling")
    assert not list((tmp_path / "labeling").iterdir())
