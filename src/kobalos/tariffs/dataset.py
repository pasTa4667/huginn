"""Conservative, offline candidate preparation; no labels or eligibility claims.

Rows are provisional until language, attribution, context, and duplicate review.
The preserved source remains the authority for original content.
"""

import csv
import hashlib
import json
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
                "settings": {
                    "start_utc": START.isoformat(),
                    "selection_size": SELECTION_SIZE,
                    "order": ["UTC timestamp", "numeric post ID"],
                    "normalization": "one strict Latin-1/UTF-8 repair; HTML/entities; whitespace",
                    "exact_duplicates": "case-sensitive cleaned text; earliest eligible wins",
                    "near_duplicates": "casefolded word-set Jaccard; minimum 5 distinct words",
                    "near_duplicate_threshold": NEAR_DUPLICATE_THRESHOLD,
                },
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
