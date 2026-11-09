import csv
import hashlib
import io
import json
from pathlib import Path

import pytest

from kobalos.cli import main
from kobalos.data import truth_social
from kobalos.tariffs import dataset
from kobalos.tariffs.dataset import CSV_FIELDS, PAIR_FIELDS, clean_text, prepare_candidates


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


def save_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def reviewed_batch(tmp_path, snapshot):
    # Reverse archive order, equivalent UTC offsets, and tied times exercise numeric ordering.
    source = snapshot(
        [
            post(
                i,
                f"Example {i}",
                created_at="2025-03-19T21:00:00-04:00" if i % 2 else "2025-03-20T01:00:00Z",
            )
            for i in range(305, 0, -1)
        ]
    )
    batch = prepare_candidates(source, output_root=tmp_path / "labeling")
    rows = read_csv(batch / "labels.csv")
    for i, row in enumerate(rows):
        row.update(
            tariff_related=str(i % 2),
            impact_bullish=str((i // 2) % 2) if i % 2 else "",
            review_status="accepted",
            review_notes="Reviewed synthetic example",
        )
    save_csv(batch / "labels.csv", CSV_FIELDS, rows)
    return batch


def freeze(batch, root):
    return dataset.freeze_dataset(batch, output_root=root, review_approved=True)


def test_freeze_chronology_masking_provenance_and_nonoverwrite(tmp_path, reviewed_batch):
    before = {p.name: p.read_bytes() for p in reviewed_batch.iterdir()}
    root = tmp_path / "datasets"
    first = freeze(reviewed_batch, root)
    frozen = {p.name: p.read_bytes() for p in first.iterdir()}
    second = freeze(reviewed_batch, root)
    assert first != second
    assert frozen == {p.name: p.read_bytes() for p in first.iterdir()}
    assert before == {p.name: p.read_bytes() for p in reviewed_batch.iterdir()}
    splits = json.loads((first / "splits.json").read_text())
    assert splits == {
        "train": [str(i) for i in range(1, 201)],
        "validation": [str(i) for i in range(201, 251)],
        "test": [str(i) for i in range(251, 301)],
    }
    assert len(set().union(*(set(ids) for ids in splits.values()))) == 300
    posts = json.loads((first / "posts.json").read_text())
    assert [r["post_id"] for r in posts] == [str(i) for i in range(1, 301)]
    assert posts[0]["tariff_related"] == 0 and posts[0]["impact_bullish"] is None
    assert posts[1]["tariff_related"] == 1 and posts[1]["impact_bullish"] == 0
    manifest = json.loads((first / "manifest.json").read_text())
    assert manifest["review"]["checkpoint_a_and_labels_approved"] is True
    assert manifest["review"]["checkpoint_b_approved"] is False
    assert manifest["class_warnings"] == []
    assert manifest["counts"]["train"]["tariff_related"] == {"0": 100, "1": 100}
    assert manifest["counts"]["validation"]["impact_bullish"] == {"0": 13, "1": 12}
    for name, digest in manifest["file_sha256"].items():
        assert hashlib.sha256((first / name).read_bytes()).hexdigest() == digest
    for name, digest in manifest["labeling"]["file_sha256"].items():
        assert hashlib.sha256(before[name]).hexdigest() == digest
    assert (
        manifest["labeling"]["manifest_sha256"]
        == hashlib.sha256(before["manifest.json"]).hexdigest()
    )
    assert manifest["source"] == json.loads(before["manifest.json"])["source"]


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda rows: rows.pop(), "IDs/count/order"),
        (lambda rows: rows.append(rows[0].copy()), "IDs/count/order"),
        (lambda rows: rows[0].update(post_id="999999"), "context"),
        (lambda rows: rows[0].update(text="Changed text"), "context"),
        (lambda rows: rows[0].update(created_at="2025-03-20T01:00:00"), "context"),
        (lambda rows: rows[0].update(source_url="https://example.org"), "context"),
        (lambda rows: rows[0].update(raw_record_index="2"), "context"),
        (lambda rows: rows[0].update(selection_rank="301"), "context"),
        (lambda rows: rows.reverse(), "context"),
        (lambda rows: rows[0].update(tariff_related=""), "binary tariff"),
        (lambda rows: rows[0].update(tariff_related="true"), "binary tariff"),
        (lambda rows: rows[1].update(impact_bullish=""), "binary impact"),
        (lambda rows: rows[1].update(impact_bullish="2"), "binary impact"),
        (lambda rows: rows[0].update(impact_bullish="0"), "non-tariff impact"),
        (lambda rows: rows[0].update(review_status="unknown"), "300 accepted"),
        (lambda rows: rows[0].update(review_status="pending"), "300 accepted"),
        (lambda rows: rows[0].update(review_status="excluded"), "300 accepted"),
    ],
)
def test_freeze_rejects_invalid_labels_and_context(tmp_path, reviewed_batch, change, message):
    rows = read_csv(reviewed_batch / "labels.csv")
    change(rows)
    save_csv(reviewed_batch / "labels.csv", CSV_FIELDS, rows)
    root = tmp_path / "datasets"
    with pytest.raises(ValueError, match=message):
        freeze(reviewed_batch, root)
    assert not root.exists()


def test_freeze_replacements_require_a_fully_reviewed_prefix(tmp_path, reviewed_batch):
    labels = read_csv(reviewed_batch / "labels.csv")
    pool = read_csv(reviewed_batch / "replacements.csv")
    labels[0].update(
        review_status="excluded",
        tariff_related="",
        impact_bullish="",
        review_notes="Missing context",
    )
    pool[1].update(review_status="accepted", tariff_related="0", review_notes="Reviewed")
    save_csv(reviewed_batch / "labels.csv", CSV_FIELDS, labels)
    save_csv(reviewed_batch / "replacements.csv", CSV_FIELDS, pool)
    with pytest.raises(ValueError, match="unresolved"):
        freeze(reviewed_batch, tmp_path / "datasets")
    pool[0].update(review_status="excluded", review_notes="Missing context")
    save_csv(reviewed_batch / "replacements.csv", CSV_FIELDS, pool)
    result = freeze(reviewed_batch, tmp_path / "datasets")
    splits = json.loads((result / "splits.json").read_text())
    assert splits["train"] == [str(i) for i in range(2, 202)]
    assert splits["test"][-1] == "302"
    pool[0]["review_notes"] = " "
    save_csv(reviewed_batch / "replacements.csv", CSV_FIELDS, pool)
    with pytest.raises(ValueError, match="exclusion notes"):
        freeze(reviewed_batch, tmp_path / "datasets")


@pytest.mark.parametrize("name", ["posts.json", "guide.md", "exclusions.csv"])
def test_freeze_rejects_immutable_preparation_tampering(tmp_path, reviewed_batch, name):
    with (reviewed_batch / name).open("ab") as file:
        file.write(b" ")
    with pytest.raises(ValueError, match="checksum"):
        freeze(reviewed_batch, tmp_path / "datasets")


def test_freeze_rejects_source_tampering(tmp_path, reviewed_batch):
    manifest = json.loads((reviewed_batch / "manifest.json").read_text())
    source = Path(manifest["source"]["snapshot_path"])
    (source / "archive.json").write_bytes(b"[]")
    with pytest.raises(ValueError, match="archive"):
        freeze(reviewed_batch, tmp_path / "datasets")


def test_freeze_duplicate_review_and_transitive_leakage(tmp_path, reviewed_batch):
    pairs = [
        dict(earlier_post_id="1", later_post_id="201", similarity="", decision="", review_notes=""),
    ]
    save_csv(reviewed_batch / "duplicate_review.csv", PAIR_FIELDS, pairs)
    with pytest.raises(ValueError, match="unresolved duplicate"):
        freeze(reviewed_batch, tmp_path / "datasets")
    pairs[0].update(decision="duplicate", review_notes="Same announcement")
    save_csv(reviewed_batch / "duplicate_review.csv", PAIR_FIELDS, pairs)
    with pytest.raises(ValueError, match="duplicate group"):
        freeze(reviewed_batch, tmp_path / "datasets")
    pairs[0]["decision"] = "distinct"
    save_csv(reviewed_batch / "duplicate_review.csv", PAIR_FIELDS, pairs)
    freeze(reviewed_batch, tmp_path / "datasets")
    # Even a confirmed transitive connection through the unused tail cannot leak.
    pairs = [
        dict(
            earlier_post_id=i,
            later_post_id="305",
            similarity="",
            decision="duplicate",
            review_notes="Same",
        )
        for i in ("1", "201")
    ]
    save_csv(reviewed_batch / "duplicate_review.csv", PAIR_FIELDS, pairs)
    with pytest.raises(ValueError, match="duplicate group"):
        freeze(reviewed_batch, tmp_path / "datasets")


@pytest.mark.parametrize(
    "pair",
    [
        ("999", "201", "distinct", "Reviewed"),
        ("201", "1", "distinct", "Reviewed"),
        ("1", "201", "keep", "Reviewed"),
        ("1", "201", "distinct", ""),
    ],
)
def test_freeze_rejects_invalid_duplicate_decisions(tmp_path, reviewed_batch, pair):
    left, right, decision, notes = pair
    rows = [dict(zip(PAIR_FIELDS, (left, right, "", decision, notes), strict=True))]
    save_csv(reviewed_batch / "duplicate_review.csv", PAIR_FIELDS, rows)
    with pytest.raises(ValueError, match="duplicate review"):
        freeze(reviewed_batch, tmp_path / "datasets")


def test_freeze_reports_absent_classes_without_rebalancing(tmp_path, reviewed_batch, capsys):
    rows = read_csv(reviewed_batch / "labels.csv")
    for row in rows[250:]:
        row.update(tariff_related="0", impact_bullish="")
    save_csv(reviewed_batch / "labels.csv", CSV_FIELDS, rows)
    assert (
        main(
            [
                "tariffs",
                "freeze",
                str(reviewed_batch),
                "--approve-review",
                "--output-root",
                str(tmp_path / "datasets"),
            ]
        )
        == 0
    )
    assert "checkpoint B" in capsys.readouterr().out
    result = next((tmp_path / "datasets").iterdir())
    manifest = json.loads((result / "manifest.json").read_text())
    assert manifest["counts"]["test"]["tariff_related"] == {"0": 50, "1": 0}
    assert manifest["counts"]["test"]["impact_bullish"] == {"0": 0, "1": 0}
    assert any("test" in warning for warning in manifest["class_warnings"])
    assert json.loads((result / "splits.json").read_text())["test"] == [
        str(i) for i in range(251, 301)
    ]


def test_freeze_requires_approval_and_handles_cli_failure(tmp_path, reviewed_batch, capsys):
    root = tmp_path / "datasets"
    args = ["tariffs", "freeze", str(reviewed_batch), "--output-root", str(root)]
    assert main(args) == 1
    assert "approve-review" in capsys.readouterr().err
    assert not root.exists()
    (reviewed_batch / "labels.csv").write_text("bad,header\n")
    assert main([*args, "--approve-review"]) == 1
    assert "CSV" in capsys.readouterr().err
    assert not root.exists()


@pytest.mark.parametrize("tampering", ["delete", "similarity", "duplicate"])
def test_freeze_binds_original_lexical_pairs(tmp_path, snapshot, tampering):
    source = snapshot(
        [
            post(i, f"Example {i}")
            if i > 2
            else post(
                i,
                "alpha beta gamma delta epsilon zeta eta theta iota "
                + ("one" if i == 1 else "two one"),
            )
            for i in range(1, 303)
        ]
    )
    batch = prepare_candidates(source, output_root=tmp_path / "labeling")
    labels = read_csv(batch / "labels.csv")
    for row in labels:
        row.update(tariff_related="0", impact_bullish="", review_status="accepted")
    save_csv(batch / "labels.csv", CSV_FIELDS, labels)
    pairs = read_csv(batch / "duplicate_review.csv")
    assert len(pairs) == 1
    pairs[0].update(decision="distinct", review_notes="Different meaning")
    save_csv(batch / "duplicate_review.csv", PAIR_FIELDS, pairs)
    freeze(batch, tmp_path / "datasets")
    if tampering == "delete":
        pairs.clear()
    elif tampering == "similarity":
        pairs[0]["similarity"] = "0.5"
    else:
        pairs.append(pairs[0].copy())
    save_csv(batch / "duplicate_review.csv", PAIR_FIELDS, pairs)
    with pytest.raises(ValueError, match="duplicate review"):
        freeze(batch, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize("tampering", ["manifest", "csv_width", "csv_quote", "extra_accepted"])
def test_freeze_rejects_malformed_files_and_excess_acceptance(tmp_path, reviewed_batch, tampering):
    if tampering == "manifest":
        (reviewed_batch / "manifest.json").write_text("[]")
    elif tampering == "extra_accepted":
        pool = read_csv(reviewed_batch / "replacements.csv")
        pool[0].update(review_status="accepted", tariff_related="0")
        save_csv(reviewed_batch / "replacements.csv", CSV_FIELDS, pool)
    else:
        with (reviewed_batch / "labels.csv").open("a") as file:
            file.write('"unclosed' if tampering == "csv_quote" else "bad,row\n")
    with pytest.raises(ValueError, match="invalid labeling batch"):
        freeze(reviewed_batch, tmp_path / "datasets")
    assert not (tmp_path / "datasets").exists()


def test_freeze_bounds_local_input_size(tmp_path, reviewed_batch, monkeypatch):
    monkeypatch.setattr(dataset, "MAX_LABELING_BYTES", 1)
    with pytest.raises(ValueError, match="size limit"):
        freeze(reviewed_batch, tmp_path / "datasets")
    assert not (tmp_path / "datasets").exists()


@pytest.mark.parametrize("change", ["source_extra", "settings"])
def test_freeze_rejects_unsupported_provenance_or_settings(tmp_path, reviewed_batch, change):
    path = reviewed_batch / "manifest.json"
    manifest = json.loads(path.read_text())
    if change == "source_extra":
        manifest["source"]["unexpected_field"] = "Do not propagate arbitrary metadata"
    else:
        manifest["settings"]["near_duplicate_threshold"] = 0.99
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="unsupported|provenance"):
        freeze(reviewed_batch, tmp_path / "datasets")
    assert not (tmp_path / "datasets").exists()


def test_freeze_timestamps_take_precedence_over_ids(tmp_path, snapshot):
    from datetime import UTC, datetime, timedelta

    start = datetime(2025, 3, 20, tzinfo=UTC)
    source = snapshot(
        [
            post(i, f"Example {i}", created_at=(start + timedelta(minutes=300 - i)).isoformat())
            for i in range(1, 301)
        ]
    )
    batch = prepare_candidates(source, output_root=tmp_path / "labeling")
    rows = read_csv(batch / "labels.csv")
    for row in rows:
        row.update(review_status="accepted", tariff_related="0")
    save_csv(batch / "labels.csv", CSV_FIELDS, rows)
    result = freeze(batch, tmp_path / "datasets")
    splits = json.loads((result / "splits.json").read_text())
    assert splits["train"] == [str(i) for i in range(300, 100, -1)]
    assert splits["validation"] == [str(i) for i in range(100, 50, -1)]
    assert splits["test"] == [str(i) for i in range(50, 0, -1)]


def test_freeze_id_collision_does_not_overwrite(tmp_path, reviewed_batch, monkeypatch):
    # Freeze time and UUID to force the otherwise improbable output-name collision.
    from datetime import datetime
    from uuid import UUID

    class FixedTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2025, 5, 1, tzinfo=tz)

    monkeypatch.setattr(dataset, "datetime", FixedTime)
    monkeypatch.setattr(dataset, "uuid4", lambda: UUID(int=0))
    root = tmp_path / "datasets"
    first = freeze(reviewed_batch, root)
    before = {path.name: path.read_bytes() for path in first.iterdir()}
    with pytest.raises(FileExistsError, match="dataset already exists"):
        freeze(reviewed_batch, root)
    assert list(root.iterdir()) == [first]
    assert before == {path.name: path.read_bytes() for path in first.iterdir()}


def test_freeze_write_failure_never_publishes(tmp_path, reviewed_batch, monkeypatch):
    original = Path.write_text

    def fail_manifest(self, *args, **kwargs):
        if self.name == "manifest.json":
            raise OSError("disk full")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_manifest)
    with pytest.raises(OSError, match="disk full"):
        freeze(reviewed_batch, tmp_path / "datasets")
    assert not list((tmp_path / "datasets").iterdir())
