"""Offline candidate preparation and strict freezing of reviewed chronological data.

Rows are provisional until language, attribution, context, and duplicate review.
The preserved source remains the authority for original content.
"""

import csv
import hashlib
import io
import json
import math
import re
from datetime import UTC, datetime
from html import unescape
from html.parser import HTMLParser
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from kobalos.data.truth_social import TruthSocialSource

START = datetime(2025, 3, 20, tzinfo=UTC)
SELECTION_SIZE = 300
NEAR_DUPLICATE_THRESHOLD = 0.85
PREPARATION_SETTINGS = {
    "start_utc": START.isoformat(),
    "selection_size": SELECTION_SIZE,
    "order": ["UTC timestamp", "numeric post ID"],
    "normalization": "one strict Latin-1/UTF-8 repair; HTML/entities; whitespace",
    "exact_duplicates": "case-sensitive cleaned text; earliest eligible wins",
    "near_duplicates": "casefolded word-set Jaccard; minimum 5 distinct words",
    "near_duplicate_threshold": NEAR_DUPLICATE_THRESHOLD,
}
MAX_LABELING_BYTES = 128 * 1024 * 1024
CSV_FIELDS = (
    "selection_rank",
    "post_id",
    "created_at",
    "text",
    "source_url",
    "raw_record_index",
    "cleaning_actions",
    "review_flags",
    "tariff_related",
    "impact_bullish",
    "review_status",
    "review_notes",
)
EXCLUSION_FIELDS = ("post_id", "raw_record_index", "source_url", "reason", "duplicate_of")
PAIR_FIELDS = ("earlier_post_id", "later_post_id", "similarity", "decision", "review_notes")
# Observed Latin-1 mojibake plus common Windows-1252 punctuation variants.
MOJIBAKE = re.compile(r"[\u00c2-\u00f4][\u0080-\u00bf]|â[€™œž]|ðŸ")
BAD_ENCODING = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff\ufffd]"
    r"|\\(?:u[0-9a-fA-F]{4}|x[0-9a-fA-F]{2})"
)


class _HTMLText(HTMLParser):
    BLOCKS = {"p", "div", "br", "li", "ul", "ol", "blockquote", "h1", "h2", "h3", "hr"}
    INLINE = {"a", "span", "b", "strong", "i", "em", "u", "s", "del", "code", "pre"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = None
        self.problems = set()

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.hidden = tag
        if tag not in self.BLOCKS | self.INLINE:
            self.problems.add("unsupported_html")
        if tag in self.BLOCKS:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag == self.hidden:
            self.hidden = None
        if tag in self.BLOCKS:
            self.parts.append(" ")

    def handle_data(self, data):
        if self.hidden is None:
            self.parts.append(data)


def clean_text(raw: str) -> tuple[str, list[str], list[str]]:
    """Return text, actions, and blocking problems; never decode Unicode escapes.

    Repair exactly one whole-string Latin-1 -> UTF-8 round trip, only when a
    suspicious byte pattern exists and strict decoding succeeds. Mixed/doubly
    damaged text is excluded, not partially guessed. Detection is heuristic.
    """
    text = raw
    actions, problems = [], set()
    if MOJIBAKE.search(text):
        try:
            text = text.encode("latin-1").decode("utf-8")
            actions.append("latin1_utf8_repair")
        except UnicodeError:
            problems.add("unresolved_encoding")
    if re.search(r"</?[A-Za-z][^>]*>", text):
        parser = _HTMLText()
        parser.feed(text)
        parser.close()
        text = "".join(parser.parts)
        problems.update(parser.problems)
        actions.append("html_to_text")
    else:
        text = unescape(text)
    # Check before collapsing whitespace: C1 controls must not disappear silently.
    if MOJIBAKE.search(text) or BAD_ENCODING.search(text):
        problems.add("unresolved_encoding")
    cleaned = " ".join(text.split())
    if cleaned != raw and "html_to_text" not in actions:
        actions.append("entities_whitespace")
    return cleaned, actions, sorted(problems)


def _write_csv(path: Path, fields: tuple, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in fields} for row in rows)


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _near_duplicates(candidates: list[dict]) -> list[dict]:
    tokens = [set(re.findall(r"\w+", row["text"].casefold())) for row in candidates]
    pairs = []
    # ponytail: quadratic review for this small archive; use a token index if it grows.
    for later, right in enumerate(tokens):
        if len(right) < 5:
            continue
        for earlier in range(later):
            left = tokens[earlier]
            if min(len(left), len(right)) / max(len(left), len(right)) < NEAR_DUPLICATE_THRESHOLD:
                continue
            similarity = len(left & right) / len(left | right)
            if similarity >= NEAR_DUPLICATE_THRESHOLD:
                first, second = candidates[earlier], candidates[later]
                pairs.append(
                    {
                        "earlier_post_id": first["post_id"],
                        "later_post_id": second["post_id"],
                        "similarity": round(similarity, 6),
                        "decision": "",
                        "review_notes": "",
                    }
                )
                for row in (first, second):
                    if "near_duplicate" not in row["review_flags"]:
                        row["review_flags"] += ";near_duplicate"
    return pairs


def prepare_candidates(
    snapshot: str | Path, *, output_root: str | Path = "data/tariffs/labeling"
) -> Path:
    """Publish a unique review batch from a verified local snapshot, atomically.

    Exact cleaned-text repeats keep the earliest otherwise eligible record.
    Near-duplicates are flagged only, including the full replacement pool.
    Fewer than 300 candidates are exported honestly, never filled with labels.
    """
    source = TruthSocialSource(snapshot)
    records = list(enumerate(source.iter_records()))
    records.sort(
        key=lambda item: (
            datetime.fromisoformat(item[1]["created_at"]).astimezone(UTC),
            int(item[1]["id"]),
        )
    )
    posts, candidates, exclusions = [], [], []
    seen_ids, seen_texts = set(), {}
    for index, record in records:
        post_id = record["id"]
        reference = {
            "post_id": post_id,
            "raw_record_index": index,
            "source_url": record["url"],
        }
        if post_id in seen_ids:
            exclusions.append({**reference, "reason": "duplicate_id", "duplicate_of": post_id})
            continue
        seen_ids.add(post_id)
        text, actions, reasons = clean_text(record["content"])
        created_at = datetime.fromisoformat(record["created_at"]).astimezone(UTC)
        if created_at < START:
            reasons.append("before_start")
        if record["url"].split("/")[-2].casefold() != "@realdonaldtrump":
            reasons.append("account_mismatch")
        if not text:
            reasons.append("no_text")
        elif not re.search(r"\w", re.sub(r"https?://\S+", "", text)):
            reasons.append("link_only")
        elif re.fullmatch(r"RT\s+@\w+[:：]?", text, flags=re.IGNORECASE):
            reasons.append("missing_context")
        duplicate_of = ""
        if not reasons:
            if text in seen_texts:
                duplicate_of = seen_texts[text]
                reasons.append("exact_text_duplicate")
            else:
                seen_texts[text] = post_id
        row = {
            **reference,
            "created_at": created_at.isoformat(),
            "text": text,
            "cleaning_actions": ";".join(actions),
            "review_flags": "language_attribution_context"
            + (";media_context" if record["media"] else "")
            + (";encoding_repair" if "latin1_utf8_repair" in actions else "")
            + (";possible_repost" if re.match(r"RT\s+@", text, flags=re.IGNORECASE) else ""),
            "exclusion_reasons": reasons,
        }
        posts.append(row)
        for reason in reasons:
            exclusions.append({**reference, "reason": reason, "duplicate_of": duplicate_of})
        if not reasons:
            row.update(
                {
                    "selection_rank": len(candidates) + 1,
                    "tariff_related": "",
                    "impact_bullish": "",
                    "review_status": "pending",
                    "review_notes": "",
                }
            )
            candidates.append(row)

    pairs = _near_duplicates(candidates)
    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC)
    batch_id = f"{now:%Y%m%dT%H%M%S.%fZ}-{uuid4().hex[:8]}"
    with TemporaryDirectory(prefix=".prepare-", dir=root) as temporary:
        staged = Path(temporary) / "batch"
        staged.mkdir()
        _write_json(staged / "posts.json", posts)
        _write_csv(staged / "labels.csv", CSV_FIELDS, candidates[:SELECTION_SIZE])
        _write_csv(staged / "replacements.csv", CSV_FIELDS, candidates[SELECTION_SIZE:])
        _write_csv(staged / "exclusions.csv", EXCLUSION_FIELDS, exclusions)
        _write_csv(staged / "duplicate_review.csv", PAIR_FIELDS, pairs)
        guide = files("kobalos.tariffs").joinpath("labeling-guide.md").read_text(encoding="utf-8")
        (staged / "guide.md").write_text(guide, encoding="utf-8")
        _write_json(
            staged / "manifest.json",
            {
                "format_version": 1,
                "batch_id": batch_id,
                "prepared_at": now.isoformat(),
                "source": {
                    **source.provenance,
                    "snapshot_path": str(source.snapshot),
                    "manifest_sha256": hashlib.sha256(
                        (source.snapshot / "manifest.json").read_bytes()
                    ).hexdigest(),
                },
                "settings": PREPARATION_SETTINGS,
                "guide_status": "draft_pending_checkpoint_a",
                "counts": {
                    "source_records": len(records),
                    "unique_posts": len(posts),
                    "eligible_pending_review": len(candidates),
                    "selected": min(len(candidates), SELECTION_SIZE),
                    "replacements": max(0, len(candidates) - SELECTION_SIZE),
                    "exclusion_entries": len(exclusions),
                    "near_duplicate_pairs": len(pairs),
                },
                "initial_file_sha256": {
                    path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in sorted(staged.iterdir())
                },
            },
        )
        batch = root / batch_id
        if batch.exists():
            raise FileExistsError(f"labeling batch already exists: {batch}")
        staged.rename(batch)
    return batch


EDITABLE_FIELDS = {"tariff_related", "impact_bullish", "review_status", "review_notes"}
REVIEW_FILES = (
    "posts.json",
    "guide.md",
    "exclusions.csv",
    "labels.csv",
    "replacements.csv",
    "duplicate_review.csv",
)


def _read_review_csv(raw: bytes, fields: tuple, name: str) -> list[dict]:
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""), strict=True)
    if reader.fieldnames != list(fields):
        raise ValueError(f"invalid CSV header: {name}")
    rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"invalid CSV row width: {name}")
    return rows


def _post_order(row: dict) -> tuple[datetime, int]:
    timestamp = datetime.fromisoformat(row["created_at"])
    if timestamp.tzinfo is None:
        raise ValueError("post timestamp requires a timezone")
    return timestamp.astimezone(UTC), int(row["post_id"])


def _validate_duplicate_review(raw: bytes, candidates: list[dict], accepted: list[dict]) -> None:
    pairs = _read_review_csv(raw, PAIR_FIELDS, "duplicate_review.csv")
    ranks = {row["post_id"]: i for i, row in enumerate(candidates)}
    cutoff = max(ranks[row["post_id"]] for row in accepted)
    # Recompute the original lexical suggestions so deleting a review cannot hide leakage.
    required = {
        (pair["earlier_post_id"], pair["later_post_id"]): str(pair["similarity"])
        for pair in _near_duplicates(candidates)
    }
    seen = set()
    parents = list(range(len(candidates)))

    def group(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for pair in pairs:
        key = pair["earlier_post_id"], pair["later_post_id"]
        if key in seen or any(post_id not in ranks for post_id in key):
            raise ValueError("invalid duplicate review: repeated or unknown pair")
        seen.add(key)
        earlier, later = (ranks[post_id] for post_id in key)
        if earlier >= later:
            raise ValueError("invalid duplicate review: pairs must be chronological")
        similarity = pair["similarity"]
        if (key in required and similarity != required[key]) or (
            similarity and (not math.isfinite(float(similarity)) or not 0 <= float(similarity) <= 1)
        ):
            raise ValueError("invalid duplicate review: modified similarity")
        decision, notes = pair["decision"], pair["review_notes"].strip()
        if decision not in {"", "duplicate", "distinct"} or (decision and not notes):
            raise ValueError("invalid duplicate review: decision and notes required")
        if later <= cutoff and not decision:
            raise ValueError("unresolved duplicate review in selected prefix")
        if decision == "duplicate":
            left, right = group(earlier), group(later)
            parents[max(left, right)] = min(left, right)
    if required.keys() - seen:
        raise ValueError("invalid duplicate review: missing original pairs")
    for row in accepted:
        rank = ranks[row["post_id"]]
        if group(rank) != rank:
            raise ValueError(
                "duplicate group retains a later member; exclude it and replace in order"
            )


def _validate_review(inputs: dict[str, bytes], manifest: dict) -> list[dict]:
    if manifest["format_version"] != 1 or manifest["settings"] != PREPARATION_SETTINGS:
        raise ValueError("unsupported preparation format or settings")
    for name in ("posts.json", "guide.md", "exclusions.csv"):
        if hashlib.sha256(inputs[name]).hexdigest() != manifest["initial_file_sha256"][name]:
            raise ValueError(f"preparation checksum mismatch: {name}")
    source_ref = manifest["source"]
    source = TruthSocialSource(source_ref["snapshot_path"])
    if (
        source_ref.keys() != source.provenance.keys() | {"snapshot_path", "manifest_sha256"}
        or source.provenance != {key: source_ref[key] for key in source.provenance}
        or hashlib.sha256((source.snapshot / "manifest.json").read_bytes()).hexdigest()
        != source_ref["manifest_sha256"]
    ):
        raise ValueError("source provenance/manifest checksum mismatch")
    records = list(source.iter_records())
    posts = json.loads(inputs["posts.json"])
    candidates = sorted((row for row in posts if not row["exclusion_reasons"]), key=_post_order)
    rows = []
    for name, expected_count in (
        ("labels.csv", min(SELECTION_SIZE, len(candidates))),
        ("replacements.csv", max(0, len(candidates) - SELECTION_SIZE)),
    ):
        part = _read_review_csv(inputs[name], CSV_FIELDS, name)
        if len(part) != expected_count:
            raise ValueError(f"candidate IDs/count/order mismatch: {name}")
        rows.extend(part)
    if len({row["post_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate candidate IDs/count/order")
    for rank, (row, context) in enumerate(zip(rows, candidates, strict=True), 1):
        if context["selection_rank"] != rank or any(
            row[key] != str(context[key]) for key in CSV_FIELDS if key not in EDITABLE_FIELDS
        ):
            raise ValueError(f"modified candidate context at rank {rank}")
        # Join immutable cleaned context back to its preserved raw record, not CSV text alone.
        record = records[context["raw_record_index"]]
        if (
            record["id"] != row["post_id"]
            or record["url"] != row["source_url"]
            or datetime.fromisoformat(record["created_at"]).astimezone(UTC) != _post_order(row)[0]
            or clean_text(record["content"])[0] != row["text"]
        ):
            raise ValueError(f"candidate context does not match source at rank {rank}")
    accepted = [row for row in rows if row["review_status"] == "accepted"]
    if len(accepted) != SELECTION_SIZE:
        raise ValueError(f"expected 300 accepted posts, found {len(accepted)}")
    cutoff = max(int(row["selection_rank"]) for row in accepted)
    for rank, row in enumerate(rows, 1):
        status = row["review_status"]
        tariff, impact = row["tariff_related"], row["impact_bullish"]
        if status == "accepted":
            if tariff not in {"0", "1"}:
                raise ValueError(f"binary tariff label required at rank {rank}")
            if tariff == "1" and impact not in {"0", "1"}:
                raise ValueError(f"binary impact label required at rank {rank}")
            if tariff == "0" and impact != "":
                raise ValueError(f"non-tariff impact must be blank at rank {rank}")
        elif status == "excluded":
            if not row["review_notes"].strip() or tariff or impact:
                raise ValueError(f"exclusion notes and blank labels required at rank {rank}")
        elif status != "pending" or rank <= cutoff or tariff or impact:
            raise ValueError(f"unresolved review or skipped replacement at rank {rank}")
    if len({row["text"] for row in accepted}) != SELECTION_SIZE:
        raise ValueError("exact duplicate text in selected posts")
    _validate_duplicate_review(inputs["duplicate_review.csv"], candidates, accepted)
    return accepted


def freeze_dataset(
    labeling_directory: str | Path,
    *,
    output_root: str | Path = "data/tariffs/datasets",
    review_approved: bool = False,
) -> Path:
    """Validate reviewed labels and publish a unique 200/50/50 dataset atomically.

    Approval attests checkpoint A and label/exclusion/duplicate review, not human
    authorship of labels. Missing classes are reported, never rebalanced. Every
    frozen dataset still requires checkpoint B approval before training.
    """
    if not review_approved:
        raise ValueError("checkpoint A and label review approval required; use --approve-review")
    batch = Path(labeling_directory).resolve()
    try:
        # Capture the editable files once: validate, hash, and copy the same bytes.
        inputs = {}
        remaining = MAX_LABELING_BYTES
        for name in (*REVIEW_FILES, "manifest.json"):
            with (batch / name).open("rb") as file:
                raw = file.read(remaining + 1)
            if len(raw) > remaining:
                raise ValueError("labeling batch exceeds the 128 MiB size limit")
            inputs[name] = raw
            remaining -= len(raw)
        manifest = json.loads(inputs["manifest.json"])
        accepted = _validate_review(inputs, manifest)
    except (KeyError, TypeError, IndexError, UnicodeError, csv.Error, ValueError) as exc:
        raise ValueError(f"invalid labeling batch: {exc}") from exc

    posts = [
        {
            **{key: row[key] for key in CSV_FIELDS if key not in EDITABLE_FIELDS},
            "tariff_related": int(row["tariff_related"]),
            "impact_bullish": int(row["impact_bullish"]) if row["impact_bullish"] else None,
            "review_notes": row["review_notes"],
        }
        for row in accepted
    ]
    groups = {"train": posts[:200], "validation": posts[200:250], "test": posts[250:]}
    splits = {name: [row["post_id"] for row in group] for name, group in groups.items()}
    counts, warnings = {}, []
    for name, group in groups.items():
        counts[name] = {
            "total": len(group),
            "tariff_related": {
                str(label): sum(r["tariff_related"] == label for r in group) for label in (0, 1)
            },
            "impact_bullish": {
                str(label): sum(r["impact_bullish"] == label for r in group) for label in (0, 1)
            },
            "impact_not_applicable": sum(r["impact_bullish"] is None for r in group),
            "start_utc": group[0]["created_at"],
            "end_utc": group[-1]["created_at"],
        }
        for task in ("tariff_related", "impact_bullish"):
            for label, count in counts[name][task].items():
                if count == 0:
                    warnings.append(
                        f"{name}: no {task}={label} examples; review required before training"
                    )

    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC)
    dataset_id = f"{now:%Y%m%dT%H%M%S.%fZ}-{uuid4().hex[:8]}"
    with TemporaryDirectory(prefix=".freeze-", dir=root) as temporary:
        staged = Path(temporary) / "dataset"
        staged.mkdir()
        _write_json(staged / "posts.json", posts)
        _write_json(staged / "splits.json", splits)
        for name in REVIEW_FILES:
            if name != "posts.json":
                (staged / name).write_bytes(inputs[name])
        (staged / "preparation_manifest.json").write_bytes(inputs["manifest.json"])
        _write_json(
            staged / "manifest.json",
            {
                "format_version": 1,
                "dataset_id": dataset_id,
                "frozen_at": now.isoformat(),
                "source": manifest["source"],
                "labeling": {
                    "path": str(batch),
                    "manifest_sha256": hashlib.sha256(inputs["manifest.json"]).hexdigest(),
                    "file_sha256": {
                        name: hashlib.sha256(inputs[name]).hexdigest() for name in REVIEW_FILES
                    },
                },
                "review": {
                    "checkpoint_a_and_labels_approved": True,
                    "approval_basis": "caller attestation; not a claim of human annotation",
                    "guide_sha256": hashlib.sha256(inputs["guide.md"]).hexdigest(),
                    "checkpoint_b_approved": False,
                },
                "selection": {
                    "size": SELECTION_SIZE,
                    "order": ["UTC timestamp", "numeric post ID"],
                    "cutoff_rank": int(accepted[-1]["selection_rank"]),
                },
                "counts": counts,
                "class_warnings": warnings,
                "file_sha256": {
                    path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in sorted(staged.iterdir())
                },
            },
        )
        destination = root / dataset_id
        if destination.exists():
            raise FileExistsError(f"dataset already exists: {destination}")
        staged.rename(destination)
    return destination
