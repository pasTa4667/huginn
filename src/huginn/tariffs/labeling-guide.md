# Tariff-post labeling guide (draft v1)

**Stop at checkpoint A before labeling.** Approve readable text, the eligibility
policy (including identifiable reposts/replies/quotes), duplicate decisions, and
this guide. Its copied bytes/hash bind each batch; do not edit the copy after
approval. This is a local learning experiment, not market forecasting or trading.

## Preparation and provenance

Only the verified local archive is read. `posts.json` preserves cleaned context
for each unique source ID, including exclusions. `raw_record_index` is a zero-based
index into the snapshot's unchanged `archive.json`; `source_url` preserves the
original link. The manifest binds the snapshot path, provenance, and checksum.
No images, linked articles, or scripts are fetched. No labels are generated.

Start at 2025-03-20 00:00 UTC and order by UTC time, then **numeric** post ID.
The URL must identify `@realDonaldTrump`; this identifies the archive account,
not necessarily the author of quoted/reposted words. `reblogs_count` is NOT a
post-type flag. The archive does not reliably identify originals, replies,
reposts, quotes, language, or complete coverage. Every candidate therefore needs
language, attribution, and context review. Automated eligibility is provisional.

Cleaning is conservative:
- An observed UTF-8-as-Latin-1 byte pattern triggers one strict whole-string
  Latin-1 encode / UTF-8 decode. A successful repair is flagged for inspection.
  Valid Unicode (accents, emoji, non-Latin text) is otherwise preserved. There is
  no `unicode_escape`, transliteration, case folding, or Unicode normalization
  of model text. Mixed, repeated, Windows-1252, or unresolved damage is excluded
  rather than guessed. Detection is heuristic, not proof that text is correct.
- HTML formatting becomes text; block tags/line breaks become spaces and entities
  are decoded once. Escaped literal markup is not parsed a second time. Script,
  style, embedded-media, and unsupported tags cause exclusion; nothing executes.
- Runs of whitespace, including newlines and nonbreaking spaces, become one space;
  leading/trailing whitespace is removed. No punctuation or lexical rewriting.
- Blank/media-only, link-only, and bare `RT @account` rows, unresolved encoding,
  pre-start rows, and mismatched accounts are excluded with reasons. Other `RT @`
  prefixes flag possible reposts for review without asserting post-type metadata.
  A text caption with attached media remains provisional and is flagged for
  missing-context review.

## Eligibility review (before assigning labels)

Read the **text alone**. Accept only understandable English text attributable to
the target account, with enough context for the task. Review preserved source
links where necessary to establish attribution, not to import missing image/video
content into the model input. Exclude text whose meaning depends on unseen media,
a missing thread, an unclear speaker, or an unresolved encoding repair. Exclude
non-English text; do not translate it. Long text stays intact here; truncation is
a later tokenizer review, not a reason to silently shorten text now.

Proposed post-type rule for checkpoint A: do not claim original-only coverage.
Identifiable replies, quotes, and reposts can remain only when the displayed text
is self-contained and the account's stance is clear; otherwise exclude with a
specific reason. **The user must approve or revise this rule before labeling.**

## Duplicates and deterministic replacements

Repeated identical IDs are recorded in `exclusions.csv`. Exact **case-sensitive
cleaned-text** duplicates keep the earliest otherwise eligible row. Their later
IDs reference the kept ID. This is not semantic deduplication.

`duplicate_review.csv` flags word-set Jaccard similarity >= 0.85 with at least
five distinct words (casefolded for comparison only), across both initial
candidates and replacements. It ignores word order and can miss paraphrases or
flag meaningful differences. Inspect both source texts, especially negations and
changed numbers. Set `decision` to `duplicate` or `distinct` and explain in
`review_notes`. Confirmed duplicate groups keep the earliest member; exclude
later repeats in the labeling CSVs, including transitive group members. Do not
move a later post into an earlier time split or automatically merge near matches.
Resolve every relevant pair before freezing. Record any extra manually found
near-duplicate pairs using the same ID columns and decisions.

`labels.csv` contains the earliest up-to-300 provisional candidates.
`replacements.csv` contains all later candidates in the same order. If a selected
row is excluded, record the reason and use the next eligible, nonexcluded row in
`selection_rank` order from the replacement pool. Keep exclusions in place; never
delete or reorder rows or search replacements by tariff keywords/expected labels.
Review/reject intervening unusable replacements with notes. Aim for exactly 300
accepted rows across both files. If there are too few, stop for a user decision.

## Labels

- `tariff_related=1`: the text substantively discusses import tariffs, duties,
  tariff increases/reductions/exemptions, or tariff negotiations/retaliation.
  `0`: it does not. Generic trade, taxes, stock markets, endorsements, or positive
  rhetoric alone do not establish a tariff reference. Unclear context goes to
  review/exclusion, not an invented label.
- For true tariff posts only, `impact_bullish=1` means the annotator expects the
  described tariff development to put upward pressure on the broad S&P 500;
  `0` means downward pressure. This is a subjective text interpretation, not a
  measured return. Positive political tone is not necessarily bullish impact.
  Lower trade barriers may suggest bullishness and escalating costs may suggest
  bearishness, but read the actual text rather than applying a keyword shortcut.
- Non-tariff rows **must leave impact blank**, never default to bearish.
- There is no neutral class. For mixed, ambiguous, or directionless tariff text,
  use review notes; resolve under this guide or exclude and replace. Never force
  a direction merely to finish the count or balance the classes.
- Do not consult future prices, later news, held-out model results, or automated
  labels. Record your interpretation consistently at annotation time.

Set `review_status` to `accepted` only after eligibility/duplicate review and
required labels are complete. Use `excluded` with a specific `review_notes`
reason, or `pending` while unresolved. Labels remain blank on excluded rows.

## Safe editing and artifacts

Use a UTF-8 **text/CSV editor**, preserving RFC-style CSV quoting: commas and
quotes within text are quoted, and an embedded quote is doubled. Do not split
lines on commas manually. Do not open untrusted archive CSVs in spreadsheets:
text beginning with `=`, `+`, `-`, or `@` may be interpreted as a formula, and long
numeric IDs can be rounded. Do not execute content or follow untrusted links
without normal browser precautions. Do not edit IDs, times, text, URLs, ranks,
flags, actions, or source references. Edit only the labels, status, and notes
in the two labeling CSVs and decisions/notes in the duplicate-review CSV.

`manifest.json` records **initial** hashes, not hashes of your subsequent edits.
`posts.json`, the manifest, exclusions, and guide are preserved preparation
context; a later freeze command must validate context and human decisions before
creating immutable 200/50/50 splits. Preparation does not implement freeze or
approve a dataset. Until then, preserve the entire batch and snapshot locally.
The source repository's CC0 does not clear all third-party post rights; do not
publish the posts, labels, or weights. Report archive/labeling limitations.
